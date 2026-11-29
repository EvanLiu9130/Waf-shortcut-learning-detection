"""
單獨執行不平衡測試集評估（K-fold 已完成，只補這段）。

重要：使用與 run_experiments_fixed.py 完全相同的 prepare_data() 流程，
確保 DataPreprocessor 的 vocab_sizes 與 outputs/fixed/LSTM_best.pt 一致。
"""
import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import Config
from run_experiments_fixed import prepare_data, balance_fixed
from data.dataset import TrafficSessionDataset
from models import LSTMDetector
from evaluate import compute_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

OUT_DIR = Path("outputs/validation")
REAL_WORLD_ATTACK_RATIO = 0.05


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 完全複製 run_experiments_fixed.py 的 Config 設定
    cfg = Config()
    cfg.owasp_path = "data/raw/owasp_v2.csv"
    cfg.output_dir = "outputs/fixed"
    set_seed(cfg.seed)

    ckpt = Path("outputs/fixed/LSTM_best.pt")
    logger.info(f"\n{'='*60}\nImbalanced Test Set Evaluation\n{'='*60}")

    # ── 用與訓練完全相同的 prepare_data() 取得 prep 及 vocab_sizes ────────────
    logger.info("使用 run_experiments_fixed.prepare_data() 重建 DataPreprocessor...")
    df_train, df_val, df_test, prep = prepare_data(cfg)
    vocab_sizes = prep.vocab_sizes()
    cfg.vocab_sizes = vocab_sizes
    logger.info(f"vocab_sizes = {vocab_sizes}")

    # ── 建立不平衡測試集（直接對原始未平衡資料取樣）─────────────────────────────
    from data.preprocess import load_owasp, load_kaggle, extract_features, clean
    logger.info("載入原始資料建立不平衡測試集...")
    df_owasp = load_owasp(cfg.owasp_path)
    df_nginx  = load_kaggle(cfg.nginx_path)

    import pandas as pd
    df_raw = pd.concat([extract_features(df_owasp), extract_features(df_nginx)], ignore_index=True)
    df_raw = clean(df_raw)
    df_raw = df_raw[df_raw["label"] != "XSS"].copy()

    normal = df_raw[df_raw["label"] == "NORMAL"]
    attack = df_raw[df_raw["label"] != "NORMAL"]
    n_attack = min(2000, len(attack))
    n_normal = int(n_attack / REAL_WORLD_ATTACK_RATIO * (1 - REAL_WORLD_ATTACK_RATIO))
    n_normal = min(n_normal, len(normal))

    rng = np.random.RandomState(cfg.seed)
    normal_idx = rng.choice(len(normal), n_normal, replace=False)
    attack_idx = rng.choice(len(attack), n_attack, replace=False)
    df_imbalanced = pd.concat([
        normal.iloc[normal_idx].copy(),
        attack.iloc[attack_idx].copy(),
    ]).sample(frac=1, random_state=cfg.seed).reset_index(drop=True)

    logger.info(
        f"Imbalanced test: {len(df_imbalanced):,} rows | "
        f"Normal={n_normal:,} ({n_normal/len(df_imbalanced)*100:.1f}%) "
        f"Attack={n_attack:,} ({n_attack/len(df_imbalanced)*100:.1f}%)"
    )

    # ── 用訓練時的 prep 轉換（保持 vocab 一致）────────────────────────────────
    df_test_enc = prep.transform(df_imbalanced)

    # ── 載入模型 ─────────────────────────────────────────────────────────────
    model = LSTMDetector(cfg, vocab_sizes)
    if ckpt.exists():
        state = torch.load(str(ckpt), map_location="cpu")
        model.load_state_dict(state)
        logger.info(f"Loaded checkpoint: {ckpt}")
    else:
        logger.warning("Checkpoint not found, using random init (results for format only)")
    model.to(cfg.device)
    model.eval()

    # ── 推論 ─────────────────────────────────────────────────────────────────
    kw = dict(batch_size=cfg.batch_size, num_workers=0, pin_memory=False)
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

    # ── Binary FPR/FNR ───────────────────────────────────────────────────────
    y_bin = (all_labels != 0).astype(int)
    p_bin = (preds     != 0).astype(int)
    tp = int(((y_bin == 1) & (p_bin == 1)).sum())
    fp = int(((y_bin == 0) & (p_bin == 1)).sum())
    tn = int(((y_bin == 0) & (p_bin == 0)).sum())
    fn = int(((y_bin == 1) & (p_bin == 0)).sum())
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    metrics = compute_metrics(all_logits, torch.tensor(all_labels),
                              cfg.num_classes, label_names=cfg.attack_types)
    metrics.pop("report", None)
    metrics.update({
        "imbalanced_fpr":  fpr,
        "imbalanced_fnr":  fnr,
        "normal_ratio":    1 - REAL_WORLD_ATTACK_RATIO,
        "attack_ratio":    REAL_WORLD_ATTACK_RATIO,
        "test_size":       len(df_imbalanced),
        "n_normal":        int((all_labels == 0).sum()),
        "n_attack":        int((all_labels != 0).sum()),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    })

    logger.info(
        f"[Imbalanced] FPR={fpr:.4f}  FNR={fnr:.4f}  "
        f"F1={metrics['f1_macro']:.4f}  Attack-F1={metrics['attack_f1']:.4f}"
    )

    # ── 儲存結果 ─────────────────────────────────────────────────────────────
    out_path = OUT_DIR / "imbalanced_test.json"
    out_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"imbalanced_test.json → {out_path}")

    # ── 合併 kfold 結果生成完整 summary ──────────────────────────────────────
    kfold_path = OUT_DIR / "kfold_results.json"
    if kfold_path.exists():
        kfold = json.loads(kfold_path.read_text(encoding="utf-8"))
        lines = _write_summary(kfold, metrics)
        (OUT_DIR / "validation_summary.md").write_text(lines, encoding="utf-8")
        logger.info(f"validation_summary.md → {OUT_DIR}/validation_summary.md")

    logger.info("不平衡測試集評估完成。")
    return metrics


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
        "**解讀**：均值與標準差應搭配呈現（如 `0.90 ± 0.01`），以證明效能穩定、非單次 lucky split。",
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
        "**解讀**：FPR 在不平衡測試集下反映真實部署情境下的誤報率。",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
