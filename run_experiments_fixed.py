"""
修正版實驗執行腳本（保留原版結果不變）。

修正項目：
  1. GNN session_id 退化：使用 owasp_v2.csv（src_ip 作為 session 代理）
  2. XSS 瓶頸：balance_fixed() 排除 XSS，訓練集從 ~2,748 → ~38,320 筆

用法（全部方向自動執行）：
  python run_experiments_fixed.py

結果存至 outputs/fixed/，不覆蓋 outputs/ 下的原始結果。

前置條件：
  先執行 python data/parse_owasp_v2.py 產生 data/raw/owasp_v2.csv。
"""
import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torch_geometric.loader import DataLoader as GNNDataLoader

from config import Config
from data.preprocess import (
    load_owasp, load_kaggle, extract_features, clean, DataPreprocessor
)
from data.dataset import TrafficSessionDataset, GNNSessionDataset
from models import LSTMDetector, GNNDetector, TransformerDetector
from train import Trainer
from evaluate import compute_metrics, measure_inference_time
from adversarial import run_direction_c

import json

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ─── 工具 ─────────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_seq_loaders(df_train, df_val, df_test, cfg, cont_cols=None):
    kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=True)
    return (
        DataLoader(TrafficSessionDataset(df_train, cfg, cont_cols=cont_cols), shuffle=True,  **kw),
        DataLoader(TrafficSessionDataset(df_val,   cfg, cont_cols=cont_cols), shuffle=False, **kw),
        DataLoader(TrafficSessionDataset(df_test,  cfg, cont_cols=cont_cols), shuffle=False, **kw),
    )


def make_gnn_loaders(df_train, df_val, df_test, cfg, cont_cols=None):
    kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers)
    return (
        GNNDataLoader(GNNSessionDataset(df_train, cfg, cont_cols=cont_cols), shuffle=True,  **kw),
        GNNDataLoader(GNNSessionDataset(df_val,   cfg, cont_cols=cont_cols), shuffle=False, **kw),
        GNNDataLoader(GNNSessionDataset(df_test,  cfg, cont_cols=cont_cols), shuffle=False, **kw),
    )


def _save(results: dict, cfg: Config, tag: str) -> None:
    _strip_reports(results)
    path = Path(cfg.output_dir) / f"results_{tag}.json"
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    logger.info(f"Results saved → {path}")


def _strip_reports(d: dict) -> None:
    for k, v in list(d.items()):
        if isinstance(v, dict):
            _strip_reports(v)
        elif k == "report":
            d[k] = "(see log)"


# ─── Fix 2：balance_fixed（排除 XSS 瓶頸） ───────────────────────────────────

def balance_fixed(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    修正版平衡函數：將 XSS（231 筆）排除在平衡計算外。
    其餘 5 個攻擊類型的最小值為 SQLi ~3832，訓練集從 2748 → ~38320 筆。
    XSS 已在方向 D 的 dir_d_open_types 中處理，A/B/C 不需要它。
    """
    normal = df[df["label"] == "NORMAL"]
    attack = df[(df["label"] != "NORMAL") & (df["label"] != "XSS")]

    min_per_type = int(attack["label"].value_counts().min())
    attack_bal = pd.concat([
        g.sample(n=min(min_per_type, len(g)), random_state=seed)
        for _, g in attack.groupby("label")
    ])
    n_attack = len(attack_bal)
    normal_bal = normal.sample(n=min(n_attack, len(normal)), random_state=seed)

    result = pd.concat([normal_bal, attack_bal]).sample(frac=1, random_state=seed)
    logger.info(f"Balanced (XSS excluded):\n{result['label'].value_counts()}")
    return result.reset_index(drop=True)


# ─── 資料準備 ─────────────────────────────────────────────────────────────────

def prepare_data(cfg: Config):
    df_owasp = load_owasp(cfg.owasp_path)
    df_nginx  = load_kaggle(cfg.nginx_path)

    df = pd.concat([
        extract_features(df_owasp),
        extract_features(df_nginx),
    ], ignore_index=True)

    df = clean(df)
    df = balance_fixed(df, seed=cfg.seed)  # Fix 2

    df_train, df_tmp = train_test_split(df, test_size=cfg.val_ratio + cfg.test_ratio,
                                        random_state=cfg.seed, stratify=df["label"])
    test_frac = cfg.test_ratio / (cfg.val_ratio + cfg.test_ratio)
    df_val, df_test = train_test_split(df_tmp, test_size=test_frac,
                                       random_state=cfg.seed, stratify=df_tmp["label"])

    prep = DataPreprocessor(cfg)
    df_train = prep.fit_transform(df_train)
    df_val   = prep.transform(df_val)
    df_test  = prep.transform(df_test)

    logger.info(f"Split — train:{len(df_train):,} val:{len(df_val):,} test:{len(df_test):,}")
    return df_train, df_val, df_test, prep


# ─── 方向 A ──────────────────────────────────────────────────────────────────

def run_direction_a(df_train, df_val, df_test, cfg, vocab_sizes) -> dict:
    logger.info("\n" + "="*60 + "\nDirection A — Baseline Performance (Fixed)\n" + "="*60)
    results = {}
    models_store = {}

    architectures = {
        "LSTM":        (LSTMDetector(cfg, vocab_sizes),        False),
        "Transformer": (TransformerDetector(cfg, vocab_sizes),  False),
        "GNN":         (GNNDetector(cfg, vocab_sizes),          True),
    }

    for name, (model, is_gnn) in architectures.items():
        if is_gnn:
            train_l, val_l, test_l = make_gnn_loaders(df_train, df_val, df_test, cfg)
        else:
            train_l, val_l, test_l = make_seq_loaders(df_train, df_val, df_test, cfg)

        trainer = Trainer(model, cfg, name, is_gnn=is_gnn)
        trainer.fit(train_l, val_l)

        test_metrics = trainer.eval_epoch(test_l)
        inf_time = measure_inference_time(model, test_l, cfg, is_gnn=is_gnn)
        test_metrics["inference_ms"] = inf_time

        results[name] = test_metrics
        models_store[name] = model
        logger.info(f"[A/{name}] F1={test_metrics['f1_macro']:.4f}  AUC={test_metrics['roc_auc']:.4f}  {inf_time:.2f}ms/req")

    return results, models_store


# ─── 方向 B ──────────────────────────────────────────────────────────────────

def run_direction_b(df_train, df_val, df_test, cfg, vocab_sizes) -> dict:
    logger.info("\n" + "="*60 + "\nDirection B — Browser-Limited Features (Fixed)\n" + "="*60)
    results = {}

    for group_name, feature_list in cfg.feature_groups.items():
        cont_cols = [f for f in cfg.continuous_features if f in feature_list]

        sub_cfg = Config()
        sub_cfg.continuous_features = cont_cols
        sub_cfg.categorical_features = [c for c in cfg.categorical_features if c in feature_list]
        sub_cfg.embed_dims = [
            d for c, d in zip(cfg.categorical_features, cfg.embed_dims)
            if c in feature_list
        ]
        sub_cfg.output_dir = cfg.output_dir  # 確保 checkpoint 存到 outputs/fixed/

        group_results = {}
        for arch_name, (ModelCls, is_gnn) in {
            "LSTM":        (LSTMDetector,        False),
            "Transformer": (TransformerDetector,  False),
            "GNN":         (GNNDetector,          True),
        }.items():
            model = ModelCls(sub_cfg, vocab_sizes)

            if is_gnn:
                train_l, val_l, test_l = make_gnn_loaders(df_train, df_val, df_test, sub_cfg, cont_cols=cont_cols)
            else:
                train_l, val_l, test_l = make_seq_loaders(df_train, df_val, df_test, sub_cfg, cont_cols=cont_cols)

            trainer = Trainer(model, sub_cfg, f"{arch_name}_{group_name}", is_gnn=is_gnn)
            trainer.fit(train_l, val_l)
            metrics = trainer.eval_epoch(test_l)
            group_results[arch_name] = metrics
            logger.info(f"[B/{group_name}/{arch_name}] F1={metrics['f1_macro']:.4f}")

        results[group_name] = group_results

    logger.info("\n[B] ΔF1 vs Full feature set:")
    for arch in ["LSTM", "Transformer", "GNN"]:
        full_f1 = results["Full"][arch]["f1_macro"]
        for grp in ["Browser-Limited", "Minimal"]:
            delta = full_f1 - results[grp][arch]["f1_macro"]
            logger.info(f"  {arch} {grp}: ΔF1={delta:+.4f}")

    return results


# ─── 方向 D ──────────────────────────────────────────────────────────────────

def prepare_data_direction_d(cfg: Config, prep: DataPreprocessor):
    df_owasp = load_owasp(cfg.owasp_path)
    df_nginx  = load_kaggle(cfg.nginx_path)
    df = pd.concat([extract_features(df_owasp), extract_features(df_nginx)], ignore_index=True)
    df = clean(df)

    all_relevant = set(cfg.dir_d_train_types) | set(cfg.dir_d_open_types)
    df = df[df["label"].isin(all_relevant)].copy()

    df_trainval, df_test = train_test_split(
        df, test_size=cfg.test_ratio, random_state=cfg.seed, stratify=df["label"]
    )

    df_known = df_trainval[df_trainval["label"].isin(cfg.dir_d_train_types)].copy()
    df_known_bal = balance_fixed(df_known, seed=cfg.seed)  # Fix 2（dir_d_train_types 無 XSS，balance_fixed = balance）

    val_frac = cfg.val_ratio / (1 - cfg.test_ratio)
    df_train, df_val = train_test_split(
        df_known_bal, test_size=val_frac, random_state=cfg.seed, stratify=df_known_bal["label"]
    )

    df_train = prep.transform(df_train.reset_index(drop=True))
    df_val   = prep.transform(df_val.reset_index(drop=True))
    df_test  = prep.transform(df_test.reset_index(drop=True))

    logger.info(f"[D] Train:{len(df_train):,}  Val:{len(df_val):,}  Test:{len(df_test):,}")
    return df_train, df_val, df_test


def run_direction_d(df_train, df_val, df_test, cfg, vocab_sizes) -> dict:
    logger.info("\n" + "="*60 + "\nDirection D — Zero-day Attack Detection (Fixed)\n" + "="*60)

    known_ids = np.array([cfg.label2id[t] for t in cfg.dir_d_train_types])
    open_ids  = np.array([cfg.label2id[t] for t in cfg.dir_d_open_types])
    results   = {}

    architectures = {
        "LSTM":        (LSTMDetector(cfg, vocab_sizes),        False),
        "Transformer": (TransformerDetector(cfg, vocab_sizes),  False),
        "GNN":         (GNNDetector(cfg, vocab_sizes),          True),
    }

    for name, (model, is_gnn) in architectures.items():
        if is_gnn:
            train_l, val_l, test_l = make_gnn_loaders(df_train, df_val, df_test, cfg)
        else:
            train_l, val_l, test_l = make_seq_loaders(df_train, df_val, df_test, cfg)

        trainer = Trainer(model, cfg, f"D_{name}", is_gnn=is_gnn)
        trainer.fit(train_l, val_l)

        model.eval()
        all_logits, all_labels = [], []
        with torch.no_grad():
            for batch in test_l:
                if is_gnn:
                    d = batch.to(cfg.device)
                    logits = model(d.x_cont, d.x_cat, d.edge_index, d.batch)
                    labels = d.y
                else:
                    x_cont, x_cat, labels = [t.to(cfg.device) for t in batch]
                    logits = model(x_cont, x_cat)
                all_logits.append(logits.cpu())
                all_labels.append(labels.cpu())

        all_logits  = torch.cat(all_logits)
        all_labels  = torch.cat(all_labels).numpy()
        confidence  = torch.softmax(all_logits, dim=-1).max(dim=-1).values.numpy()

        mask_known = np.isin(all_labels, known_ids)
        mask_open  = np.isin(all_labels, open_ids)

        closed_f1 = compute_metrics(
            all_logits[mask_known], torch.tensor(all_labels[mask_known]), cfg.num_classes
        )["f1_macro"] if mask_known.any() else 0.0

        mask_eval = mask_known | mask_open
        try:
            binary = mask_open[mask_eval].astype(int)
            auroc = float(roc_auc_score(binary, 1.0 - confidence[mask_eval]))
        except ValueError:
            auroc = 0.0

        thresholds = np.linspace(0.3, 0.99, 50)
        fpr_list, fnr_list = [], []
        for thr in thresholds:
            rejected   = confidence < thr
            fpr = float(rejected[mask_known].mean()) if mask_known.any() else 0.0
            fnr = float((~rejected[mask_open]).mean()) if mask_open.any() else 0.0
            fpr_list.append(fpr)
            fnr_list.append(fnr)

        best_idx = int(np.argmin(np.array(fpr_list) + np.array(fnr_list)))

        results[name] = {
            "closed_set_f1":  closed_f1,
            "open_set_auroc": auroc,
            "best_threshold": float(thresholds[best_idx]),
            "best_fpr":       fpr_list[best_idx],
            "best_fnr":       fnr_list[best_idx],
            "fpr_curve":      fpr_list,
            "fnr_curve":      fnr_list,
            "thresholds":     thresholds.tolist(),
        }
        logger.info(
            f"[D/{name}] Closed-set F1={closed_f1:.4f}  "
            f"Open-set AUROC={auroc:.4f}  "
            f"Best thr={thresholds[best_idx]:.2f} "
            f"(FPR={fpr_list[best_idx]:.3f} FNR={fnr_list[best_idx]:.3f})"
        )

    return results


# ─── 方向 C（載入 A 的 checkpoint）────────────────────────────────────────────

def _load_direction_a_models(cfg: Config, vocab_sizes: list) -> dict:
    architectures = {
        "LSTM":        (LSTMDetector(cfg, vocab_sizes),       False),
        "Transformer": (TransformerDetector(cfg, vocab_sizes), False),
        "GNN":         (GNNDetector(cfg, vocab_sizes),         True),
    }
    loaded = {}
    for name, (model, is_gnn) in architectures.items():
        ckpt = Path(cfg.output_dir) / f"{name}_best.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"找不到 {ckpt}，請確認方向 A 已完成")
        model.load_state_dict(torch.load(ckpt, map_location=cfg.device))
        model.to(cfg.device)
        loaded[name] = (model, is_gnn)
    return loaded


# ─── 主流程（自動執行 A → B → C → D） ────────────────────────────────────────

def main():
    cfg = Config()
    cfg.owasp_path = "data/raw/owasp_v2.csv"   # Fix 1：使用修正 session_id 的資料集
    cfg.output_dir = "outputs/fixed"            # 不覆蓋原始結果

    set_seed(cfg.seed)
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    if not Path(cfg.owasp_path).exists():
        raise FileNotFoundError(
            f"找不到 {cfg.owasp_path}，請先執行：python data/parse_owasp_v2.py"
        )

    logger.info(f"Output dir: {cfg.output_dir}")
    logger.info(f"OWASP data: {cfg.owasp_path}")

    df_train, df_val, df_test, prep = prepare_data(cfg)
    vocab_sizes = prep.vocab_sizes()
    cfg.vocab_sizes = vocab_sizes

    # ── 方向 A ────────────────────────────────────────────────────────────────
    a_results, _ = run_direction_a(df_train, df_val, df_test, cfg, vocab_sizes)
    _save({"A": a_results}, cfg, "A")

    # ── 方向 B ────────────────────────────────────────────────────────────────
    b_results = run_direction_b(df_train, df_val, df_test, cfg, vocab_sizes)
    _save({"B": b_results}, cfg, "B")

    # ── 方向 C（需要 A 的 checkpoint）────────────────────────────────────────
    models = _load_direction_a_models(cfg, vocab_sizes)
    c_results = {}
    for name, (model, is_gnn) in models.items():
        if is_gnn:
            train_l, val_l, test_l = make_gnn_loaders(df_train, df_val, df_test, cfg)
        else:
            train_l, val_l, test_l = make_seq_loaders(df_train, df_val, df_test, cfg)
        c_results[name] = run_direction_c(
            model, train_l, val_l, test_l, cfg, model_name=name, is_gnn=is_gnn
        )
    _save({"C": c_results}, cfg, "C")

    # ── 方向 D ────────────────────────────────────────────────────────────────
    d_train, d_val, d_test = prepare_data_direction_d(cfg, prep)
    d_results = run_direction_d(d_train, d_val, d_test, cfg, vocab_sizes)
    _save({"D": d_results}, cfg, "D")

    logger.info("\n" + "="*60)
    logger.info("All fixed experiments complete.")
    logger.info(f"Results in: {cfg.output_dir}/results_{{A,B,C,D}}.json")
    logger.info("="*60)


if __name__ == "__main__":
    main()
