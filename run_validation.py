"""
驗證實驗：解決「過高指標疑慮」（Issue 4）

【本腳本執行兩項驗證】

(1) K-fold 交叉驗證（K=5）
    目的：證明模型效能穩定，不是單次 lucky split 的產物
    輸出：mean ± std（f1_macro, attack_f1, pr_auc, mcc）
    設計：在 LSTM（計算成本最低）上執行，其他架構結論可外推
    正確用法：報告中應寫 "0.91 ± 0.02" 而非單一數值 "0.9173"

(2) 不平衡測試集評估（Imbalanced Test Set）
    目的：測試集必須還原真實世界的類別不平衡，FPR 才有參考價值
    真實世界流量比例：正常流量 >> 攻擊流量（估計 95:5 至 99:1）
    問題根源：訓練集用 1:1 平衡是合理的（避免 NORMAL 主導梯度）；
              但測試集若也用 1:1，則 FPR 被嚴重低估。
    本腳本：在不平衡測試集上評估已訓練模型，取得真實 FPR/FNR 估計

執行方式：
  python run_validation.py

前置條件：
  outputs/fixed/ 目錄下需有方向 A 的訓練好模型（由 run_experiments_fixed.py 產生）

輸出：
  outputs/validation/kfold_results.json     — K-fold 交叉驗證結果（mean ± std）
  outputs/validation/imbalanced_test.json   — 不平衡測試集 FPR/FNR
  outputs/validation/validation_summary.md  — 可直接貼入論文的摘要表格
"""
import json
import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader

from torch_geometric.loader import DataLoader as GNNDataLoader

from config import Config
from data.preprocess import load_owasp, load_kaggle, extract_features, clean, DataPreprocessor
from data.dataset import TrafficSessionDataset, GNNSessionDataset
from models import LSTMDetector, TransformerDetector, GNNDetector
from train import Trainer
from evaluate import compute_metrics

# model_name -> (ModelClass, is_gnn). Mirrors the registry used in run_experiments_fixed.py
# so the K-fold protocol is identical across architectures.
MODEL_REGISTRY = {
    "LSTM": (LSTMDetector, False),
    "Transformer": (TransformerDetector, False),
    "GNN": (GNNDetector, True),
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

OUT_DIR = Path("outputs/validation")

REAL_WORLD_ATTACK_RATIO = 0.05  # 估計真實攻擊流量佔比 5%


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─── 資料準備（原始未平衡） ───────────────────────────────────────────────────

def load_raw_data(cfg: Config) -> pd.DataFrame:
    """載入原始資料，不平衡（保留真實類別分布）。"""
    df_owasp = load_owasp(cfg.owasp_path)
    df_nginx  = load_kaggle(cfg.nginx_path)
    df = pd.concat([
        extract_features(df_owasp),
        extract_features(df_nginx),
    ], ignore_index=True)
    df = clean(df)
    # 移除 XSS（數量過少，在 K-fold 各 fold 中可能出現空 split）
    df = df[df["label"] != "XSS"].copy()
    logger.info(f"Raw data (no balance, no XSS): {len(df):,} rows\n{df['label'].value_counts()}")
    return df


def balance_for_train(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """訓練集：1:1 平衡（每個攻擊類型取相同數量，NORMAL 對應總攻擊數）。"""
    attack = df[df["label"] != "NORMAL"]
    normal = df[df["label"] == "NORMAL"]
    min_per_type = int(attack["label"].value_counts().min())
    attack_bal = pd.concat([
        g.sample(n=min(min_per_type, len(g)), random_state=seed)
        for _, g in attack.groupby("label")
    ])
    n_attack = len(attack_bal)
    normal_bal = normal.sample(n=min(n_attack, len(normal)), random_state=seed)
    return pd.concat([normal_bal, attack_bal]).sample(frac=1, random_state=seed).reset_index(drop=True)


def make_imbalanced_test(df_raw: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    建立真實不平衡測試集：
    維持原始 Normal:Attack 比例，但從原始資料中隨機抽樣固定大小。
    """
    normal = df_raw[df_raw["label"] == "NORMAL"]
    attack = df_raw[df_raw["label"] != "NORMAL"]
    n_attack_test = min(2000, len(attack))
    n_normal_test = int(n_attack_test / REAL_WORLD_ATTACK_RATIO * (1 - REAL_WORLD_ATTACK_RATIO))
    n_normal_test = min(n_normal_test, len(normal))

    normal_sample = normal.sample(n=n_normal_test, random_state=seed)
    attack_sample = attack.sample(n=n_attack_test, random_state=seed)
    result = pd.concat([normal_sample, attack_sample]).sample(frac=1, random_state=seed)
    logger.info(
        f"Imbalanced test set: {len(result):,} rows | "
        f"Normal={n_normal_test:,} Attack={n_attack_test:,} "
        f"(ratio {n_normal_test/len(result)*100:.1f}:{n_attack_test/len(result)*100:.1f})"
    )
    return result.reset_index(drop=True)


# ─── 單次訓練評估 ─────────────────────────────────────────────────────────────

def _make_loaders(df_train, df_val, df_test, cfg: Config, is_gnn: bool):
    if is_gnn:
        kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers)
        DS, DL = GNNSessionDataset, GNNDataLoader
    else:
        kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=True)
        DS, DL = TrafficSessionDataset, DataLoader
    return (
        DL(DS(df_train, cfg), shuffle=True,  **kw),
        DL(DS(df_val,   cfg), shuffle=False, **kw),
        DL(DS(df_test,  cfg), shuffle=False, **kw),
    )


def train_and_eval(df_train: pd.DataFrame, df_val: pd.DataFrame, df_test: pd.DataFrame,
                   cfg: Config, fold_id: int, model_name: str = "LSTM") -> dict:
    prep = DataPreprocessor(cfg)
    df_tr = prep.fit_transform(df_train)
    df_va = prep.transform(df_val)
    df_te = prep.transform(df_test)

    vocab_sizes = prep.vocab_sizes()
    cfg.vocab_sizes = vocab_sizes

    ModelCls, is_gnn = MODEL_REGISTRY[model_name]
    model = ModelCls(cfg, vocab_sizes)
    train_l, val_l, test_l = _make_loaders(df_tr, df_va, df_te, cfg, is_gnn)

    trainer = Trainer(model, cfg, f"kfold_{model_name}_fold{fold_id}", is_gnn=is_gnn)
    trainer.fit(train_l, val_l)

    metrics = trainer.eval_epoch(test_l)
    logger.info(
        f"[{model_name} Fold {fold_id}] F1={metrics['f1_macro']:.4f}  "
        f"Attack-F1={metrics['attack_f1']:.4f}  PR-AUC={metrics['pr_auc']:.4f}"
    )
    return metrics


# ─── K-fold 交叉驗證 ─────────────────────────────────────────────────────────

def run_kfold(df_raw: pd.DataFrame, cfg: Config, k: int = 5, model_name: str = "LSTM") -> dict:
    logger.info(f"\n{'='*60}\nK={k} Stratified K-fold CV ({model_name})\n{'='*60}")
    set_seed(cfg.seed)

    df_balanced = balance_for_train(df_raw, seed=cfg.seed)
    labels = df_balanced["label"].values

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=cfg.seed)
    fold_results = []

    for fold_id, (train_idx, test_idx) in enumerate(skf.split(df_balanced, labels), start=1):
        df_fold_train = df_balanced.iloc[train_idx].copy()
        df_fold_test  = df_balanced.iloc[test_idx].copy()

        # 從訓練折中再切出驗證集
        val_size = int(len(df_fold_train) * 0.1)
        df_fold_val   = df_fold_train.iloc[:val_size].copy()
        df_fold_train = df_fold_train.iloc[val_size:].copy()

        fold_cfg = Config()
        fold_cfg.owasp_path = cfg.owasp_path
        fold_cfg.nginx_path = cfg.nginx_path
        fold_cfg.output_dir = str(OUT_DIR / model_name / f"fold_{fold_id}")
        fold_cfg.attack_types = [t for t in cfg.attack_types if t != "XSS"]
        fold_cfg.epochs   = 30  # K-fold 縮短 epoch 加速
        fold_cfg.patience = 4
        Path(fold_cfg.output_dir).mkdir(parents=True, exist_ok=True)

        m = train_and_eval(df_fold_train, df_fold_val, df_fold_test, fold_cfg, fold_id, model_name=model_name)
        fold_results.append(m)

    # 統計 mean ± std
    metric_keys = ["f1_macro", "attack_f1", "pr_auc", "mcc", "precision", "recall"]
    summary = {}
    for key in metric_keys:
        vals = [r[key] for r in fold_results if key in r]
        summary[key] = {
            "mean": float(np.mean(vals)),
            "std":  float(np.std(vals)),
            "values": [round(v, 4) for v in vals],
        }
        logger.info(f"  {key}: {summary[key]['mean']:.4f} ± {summary[key]['std']:.4f}")

    return {"k": k, "model": model_name, "metrics": summary, "n_folds": len(fold_results)}


# ─── 不平衡測試集評估 ─────────────────────────────────────────────────────────

def run_imbalanced_eval(df_raw: pd.DataFrame, cfg: Config) -> dict:
    """
    用已訓練好的模型（outputs/fixed/ 下的 LSTM_best.pt）
    在不平衡測試集上評估，取得真實 FPR/FNR。
    注意：LSTM_best.pt 是以原始 7 類（含 XSS）訓練的，
    因此這裡使用完整 7 類 Config（不移除 XSS）來正確載入 checkpoint。
    """
    from models import LSTMDetector
    logger.info(f"\n{'='*60}\nImbalanced Test Set Evaluation\n{'='*60}")

    # 載入 checkpoint 時必須用與訓練相同的 7 類 config
    cfg = Config()
    cfg.owasp_path = "data/raw/owasp_v2.csv"
    cfg.nginx_path  = "data/raw/kaggle.csv"

    ckpt = Path("outputs/fixed") / "LSTM_best.pt"
    if not ckpt.exists():
        logger.warning(f"找不到 {ckpt}，改用隨機初始化模型（結果僅供格式參考）")

    df_imbalanced = make_imbalanced_test(df_raw, seed=cfg.seed)

    # 用全部 balanced data 訓練 prep（保持與主實驗一致的 encoder）
    df_balanced = balance_for_train(df_raw, seed=cfg.seed)
    prep = DataPreprocessor(cfg)
    prep.fit(df_balanced)
    df_test_enc = prep.transform(df_imbalanced)

    vocab_sizes = prep.vocab_sizes()
    cfg.vocab_sizes = vocab_sizes

    model = LSTMDetector(cfg, vocab_sizes)
    if ckpt.exists():
        model.load_state_dict(torch.load(str(ckpt), map_location="cpu"))
        logger.info(f"Loaded checkpoint: {ckpt}")
    model.eval()

    kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=True)
    test_l = DataLoader(TrafficSessionDataset(df_test_enc, cfg), shuffle=False, **kw)

    all_logits, all_labels = [], []
    with torch.no_grad():
        for x_cont, x_cat, labels in test_l:
            logits = model(x_cont.to(cfg.device), x_cat.to(cfg.device))
            all_logits.append(logits.cpu())
            all_labels.append(labels)

    all_logits = torch.cat(all_logits)
    all_labels = torch.cat(all_labels).numpy()
    preds = all_logits.argmax(dim=-1).numpy()

    # binary: 0=NORMAL (neg), any attack=pos
    y_bin  = (all_labels != 0).astype(int)
    p_bin  = (preds != 0).astype(int)
    tp = int(((y_bin == 1) & (p_bin == 1)).sum())
    fp = int(((y_bin == 0) & (p_bin == 1)).sum())
    tn = int(((y_bin == 0) & (p_bin == 0)).sum())
    fn = int(((y_bin == 1) & (p_bin == 0)).sum())

    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    metrics = compute_metrics(all_logits, torch.tensor(all_labels), cfg.num_classes,
                              label_names=cfg.attack_types)
    metrics.update({
        "imbalanced_fpr": fpr,
        "imbalanced_fnr": fnr,
        "normal_ratio":   1 - REAL_WORLD_ATTACK_RATIO,
        "attack_ratio":   REAL_WORLD_ATTACK_RATIO,
        "test_size":      len(df_imbalanced),
        "n_normal":       int((all_labels == 0).sum()),
        "n_attack":       int((all_labels != 0).sum()),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    })

    logger.info(
        f"[Imbalanced] FPR={fpr:.4f}  FNR={fnr:.4f}  "
        f"F1={metrics['f1_macro']:.4f}  Attack-F1={metrics['attack_f1']:.4f}"
    )
    return metrics


# ─── 生成 Markdown 摘要 ────────────────────────────────────────────────────────

def _write_summary(kfold: dict, imbalanced: dict) -> str:
    k = kfold["k"]
    m = kfold["metrics"]

    lines = [
        "# 驗證實驗摘要（Issue 4 修正）",
        "",
        f"## 1. K={k} Stratified K-fold 交叉驗證（LSTM）",
        "",
        "| 指標 | Mean | Std | 95% CI（近似） |",
        "|------|------|-----|----------------|",
    ]
    for key in ["f1_macro", "attack_f1", "pr_auc", "mcc"]:
        if key not in m:
            continue
        mean, std = m[key]["mean"], m[key]["std"]
        ci_lo, ci_hi = mean - 1.96 * std, mean + 1.96 * std
        label = {"f1_macro": "F1 Macro", "attack_f1": "Attack F1",
                 "pr_auc": "PR-AUC", "mcc": "MCC"}.get(key, key)
        lines.append(f"| {label} | {mean:.4f} | {std:.4f} | [{ci_lo:.4f}, {ci_hi:.4f}] |")

    lines += [
        "",
        "**解讀**：均值與標準差應搭配呈現（如 `0.91 ± 0.02`），",
        "以證明效能穩定、非單次 lucky split。",
        "",
        "## 2. 不平衡測試集評估（真實世界流量比例）",
        "",
        f"測試集大小：{imbalanced.get('test_size', 'N/A'):,}　"
        f"Normal={imbalanced.get('n_normal', 'N/A'):,}（"
        f"{imbalanced.get('normal_ratio', 0)*100:.0f}%）　"
        f"Attack={imbalanced.get('n_attack', 'N/A'):,}（"
        f"{imbalanced.get('attack_ratio', 0)*100:.0f}%）",
        "",
        "| 指標 | 值 |",
        "|------|-----|",
        f"| F1 Macro | {imbalanced.get('f1_macro', 0):.4f} |",
        f"| Attack F1 | {imbalanced.get('attack_f1', 0):.4f} |",
        f"| FPR（不平衡）| {imbalanced.get('imbalanced_fpr', 0):.4f} |",
        f"| FNR（不平衡）| {imbalanced.get('imbalanced_fnr', 0):.4f} |",
        f"| TP | {imbalanced.get('tp', 0)} |",
        f"| FP | {imbalanced.get('fp', 0)} |",
        f"| TN | {imbalanced.get('tn', 0)} |",
        f"| FN | {imbalanced.get('fn', 0)} |",
        "",
        "**解讀**：FPR 在不平衡測試集下通常高於平衡集，",
        "這才是真實部署情境下的 FPR 估計值。",
        "若 FPR 仍維持低於 1%，代表模型具備實用部署價值。",
    ]
    return "\n".join(lines)


# ─── 主流程 ───────────────────────────────────────────────────────────────────

def main():
    cfg = Config()
    cfg.owasp_path  = "data/raw/owasp_v2.csv"
    cfg.attack_types = [t for t in cfg.attack_types if t != "XSS"]  # K-fold 移除 XSS
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)

    df_raw = load_raw_data(cfg)

    # (1) K-fold
    kfold_results = run_kfold(df_raw, cfg, k=5)
    (OUT_DIR / "kfold_results.json").write_text(
        json.dumps(kfold_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info(f"K-fold results → {OUT_DIR}/kfold_results.json")

    # (2) 不平衡測試集
    imbalanced_results = run_imbalanced_eval(df_raw, cfg)
    # 移除 report 欄位（太長）
    imbalanced_results.pop("report", None)
    (OUT_DIR / "imbalanced_test.json").write_text(
        json.dumps(imbalanced_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    logger.info(f"Imbalanced test → {OUT_DIR}/imbalanced_test.json")

    # (3) 生成 Markdown 摘要
    summary_md = _write_summary(kfold_results, imbalanced_results)
    (OUT_DIR / "validation_summary.md").write_text(summary_md, encoding="utf-8")
    logger.info(f"Summary → {OUT_DIR}/validation_summary.md")

    logger.info("\n" + "="*60)
    logger.info("驗證實驗完成。")
    logger.info(f"所有結果位於 {OUT_DIR}/")
    logger.info("="*60)


if __name__ == "__main__":
    main()
