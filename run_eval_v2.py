"""
重新評估腳本（v2）— 不重新訓練，載入 outputs/fixed/ 的已訓練模型。

修正項目：
  1. AUC：evaluate.py 已修正，只對 y_true 出現的類別計算，不再 nan
  2. Direction D：加入 Temperature Scaling 校準信心分數，改善 FNR
  3. Direction C：重跑攻擊評估（載入 *_best.pt + *_adv_best.pt，不重跑對抗訓練）

輸出：outputs/fixed_v2/results_{A,B,C,D}.json（不覆蓋 fixed/）

用法：
  python run_eval_v2.py
"""
import json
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
from evaluate import compute_metrics, compare_standard_robust
from adversarial import evaluate_standard, evaluate_robust
from temperature_scaling import TemperatureScaler
from run_experiments_fixed import balance_fixed, make_seq_loaders, make_gnn_loaders

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODELS = ["LSTM", "Transformer", "GNN"]


# ─── 工具 ─────────────────────────────────────────────────────────────────────

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def _save(results, cfg, tag):
    def strip(d):
        for k, v in list(d.items()):
            if isinstance(v, dict): strip(v)
            elif k == "report": d[k] = "(see log)"
    strip(results)
    path = Path(cfg.output_dir) / f"results_{tag}.json"
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    logger.info(f"Saved → {path}")


def _load_model(name, cfg, vocab_sizes, ckpt_suffix=""):
    is_gnn = (name == "GNN")
    if name == "LSTM":
        model = LSTMDetector(cfg, vocab_sizes)
    elif name == "Transformer":
        model = TransformerDetector(cfg, vocab_sizes)
    else:
        model = GNNDetector(cfg, vocab_sizes)

    ckpt = Path("outputs/fixed") / f"{name}{ckpt_suffix}_best.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"找不到 {ckpt}")
    model.load_state_dict(torch.load(ckpt, map_location=cfg.device))
    model.to(cfg.device)
    model.eval()
    return model, is_gnn


# ─── 資料準備（與 run_experiments_fixed.py 相同設定）──────────────────────────

def prepare_data(cfg):
    df_owasp = load_owasp(cfg.owasp_path)
    df_nginx  = load_kaggle(cfg.nginx_path)
    df = pd.concat([extract_features(df_owasp), extract_features(df_nginx)], ignore_index=True)
    df = clean(df)
    df = balance_fixed(df, seed=cfg.seed)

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


def prepare_data_direction_d(cfg, prep):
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
    df_known_bal = balance_fixed(df_known, seed=cfg.seed)
    val_frac = cfg.val_ratio / (1 - cfg.test_ratio)
    df_train_d, df_val_d = train_test_split(
        df_known_bal, test_size=val_frac, random_state=cfg.seed, stratify=df_known_bal["label"]
    )
    df_train_d = prep.transform(df_train_d.reset_index(drop=True))
    df_val_d   = prep.transform(df_val_d.reset_index(drop=True))
    df_test    = prep.transform(df_test.reset_index(drop=True))
    return df_train_d, df_val_d, df_test


# ─── 方向 A：重新評估（修正 AUC）────────────────────────────────────────────

def eval_direction_a(df_train, df_val, df_test, cfg, vocab_sizes):
    logger.info("\n" + "="*60 + "\nDirection A — Re-eval (fixed AUC)\n" + "="*60)
    results = {}
    for name in MODELS:
        model, is_gnn = _load_model(name, cfg, vocab_sizes)
        if is_gnn:
            _, _, test_l = make_gnn_loaders(df_train, df_val, df_test, cfg)
        else:
            _, _, test_l = make_seq_loaders(df_train, df_val, df_test, cfg)
        metrics = evaluate_standard(model, test_l, cfg, is_gnn=is_gnn)
        results[name] = metrics
        logger.info(f"[A/{name}] F1={metrics['f1_macro']:.4f}  PR-AUC={metrics['pr_auc']:.4f}  MCC={metrics['mcc']:.4f}")
    return results


# ─── 方向 B：重新評估（修正 AUC）────────────────────────────────────────────

def eval_direction_b(df_train, df_val, df_test, cfg, vocab_sizes):
    logger.info("\n" + "="*60 + "\nDirection B — Re-eval (fixed AUC)\n" + "="*60)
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
        sub_cfg.output_dir = cfg.output_dir

        group_results = {}
        for name in MODELS:
            is_gnn = (name == "GNN")
            ckpt_name = f"{name}_{group_name}"
            ckpt = Path("outputs/fixed") / f"{ckpt_name}_best.pt"
            if not ckpt.exists():
                logger.warning(f"找不到 {ckpt}，跳過")
                continue

            if name == "LSTM":      model = LSTMDetector(sub_cfg, vocab_sizes)
            elif name == "Transformer": model = TransformerDetector(sub_cfg, vocab_sizes)
            else:                   model = GNNDetector(sub_cfg, vocab_sizes)

            model.load_state_dict(torch.load(ckpt, map_location=cfg.device))
            model.to(cfg.device); model.eval()

            if is_gnn:
                _, _, test_l = make_gnn_loaders(df_train, df_val, df_test, sub_cfg, cont_cols=cont_cols)
            else:
                _, _, test_l = make_seq_loaders(df_train, df_val, df_test, sub_cfg, cont_cols=cont_cols)

            metrics = evaluate_standard(model, test_l, sub_cfg, is_gnn=is_gnn)
            group_results[name] = metrics
            logger.info(f"[B/{group_name}/{name}] F1={metrics['f1_macro']:.4f}  PR-AUC={metrics['pr_auc']:.4f}  MCC={metrics['mcc']:.4f}")

        results[group_name] = group_results

    logger.info("\n[B] ΔF1 vs Full:")
    for name in MODELS:
        if name not in results.get("Full", {}): continue
        full_f1 = results["Full"][name]["f1_macro"]
        for grp in ["Browser-Limited", "Minimal"]:
            if name in results.get(grp, {}):
                delta = full_f1 - results[grp][name]["f1_macro"]
                logger.info(f"  {name} {grp}: ΔF1={delta:+.4f}")
    return results


# ─── 方向 C：重新評估（不重跑對抗訓練，只重跑攻擊評估）──────────────────────

def eval_direction_c(df_train, df_val, df_test, cfg, vocab_sizes):
    logger.info("\n" + "="*60 + "\nDirection C — Re-eval attacks (no re-training)\n" + "="*60)
    results = {}

    for name in MODELS:
        is_gnn = (name == "GNN")
        if is_gnn:
            _, _, test_l = make_gnn_loaders(df_train, df_val, df_test, cfg)
        else:
            _, _, test_l = make_seq_loaders(df_train, df_val, df_test, cfg)

        # 載入標準模型（訓練前）
        std_model, _ = _load_model(name, cfg, vocab_sizes, ckpt_suffix="")
        std_metrics  = evaluate_standard(std_model, test_l, cfg, is_gnn=is_gnn)
        fgsm_metrics = evaluate_robust(std_model, test_l, cfg, attack="fgsm", is_gnn=is_gnn)
        pgd_metrics  = evaluate_robust(std_model, test_l, cfg, attack="pgd",  is_gnn=is_gnn)

        def _delta(std, robust):
            return compare_standard_robust(std, robust)

        results[name] = {
            "before": {
                "standard": std_metrics,
                "fgsm":     _delta(std_metrics, fgsm_metrics),
                "pgd":      _delta(std_metrics, pgd_metrics),
            }
        }

        # 載入對抗訓練後模型（adv）
        adv_ckpt = Path("outputs/fixed") / f"{name}_adv_best.pt"
        if adv_ckpt.exists():
            if name == "LSTM":          adv_model = LSTMDetector(cfg, vocab_sizes)
            elif name == "Transformer": adv_model = TransformerDetector(cfg, vocab_sizes)
            else:                       adv_model = GNNDetector(cfg, vocab_sizes)
            adv_model.load_state_dict(torch.load(adv_ckpt, map_location=cfg.device))
            adv_model.to(cfg.device); adv_model.eval()

            std_after  = evaluate_standard(adv_model, test_l, cfg, is_gnn=is_gnn)
            pgd_after  = evaluate_robust(adv_model, test_l, cfg, attack="pgd", is_gnn=is_gnn)
            recovery   = pgd_after["f1_macro"] - pgd_metrics["f1_macro"]

            results[name]["after"] = {
                "standard": std_after,
                "pgd":      _delta(std_after, pgd_after),
                "recovery": recovery,
            }
            logger.info(
                f"[C/{name}] Std={std_metrics['f1_macro']:.4f}  "
                f"FGSM_ΔF1={results[name]['before']['fgsm']['delta_f1']:+.4f}  "
                f"PGD_ΔF1={results[name]['before']['pgd']['delta_f1']:+.4f}  "
                f"AdvStd={std_after['f1_macro']:.4f}  "
                f"AdvPGD={pgd_after['f1_macro']:.4f}  "
                f"Recovery={recovery:+.4f}"
            )
        else:
            logger.warning(f"找不到 {adv_ckpt}，跳過 after 評估")

    return results


# ─── 方向 D：Temperature Scaling 校準 ────────────────────────────────────────

def eval_direction_d_calibrated(df_train_d, df_val_d, df_test_d, cfg, vocab_sizes):
    logger.info("\n" + "="*60 + "\nDirection D — Re-eval with Temperature Scaling\n" + "="*60)

    known_ids = np.array([cfg.label2id[t] for t in cfg.dir_d_train_types])
    open_ids  = np.array([cfg.label2id[t] for t in cfg.dir_d_open_types])
    results   = {}

    for name in MODELS:
        is_gnn = (name == "GNN")
        ckpt = Path("outputs/fixed") / f"D_{name}_best.pt"
        if not ckpt.exists():
            logger.warning(f"找不到 {ckpt}，跳過"); continue

        if name == "LSTM":          model = LSTMDetector(cfg, vocab_sizes)
        elif name == "Transformer": model = TransformerDetector(cfg, vocab_sizes)
        else:                       model = GNNDetector(cfg, vocab_sizes)

        model.load_state_dict(torch.load(ckpt, map_location=cfg.device))
        model.to(cfg.device); model.eval()

        if is_gnn:
            _, val_l, test_l = make_gnn_loaders(df_train_d, df_val_d, df_test_d, cfg)
        else:
            _, val_l, test_l = make_seq_loaders(df_train_d, df_val_d, df_test_d, cfg)

        # Temperature Scaling：在 val set 上學 T
        scaler = TemperatureScaler()
        val_logits, val_labels = scaler.collect_val_logits(model, val_l, cfg, is_gnn=is_gnn)
        scaler.fit(val_logits, val_labels)
        T = float(scaler.temperature.clamp(min=0.01).item())

        # 用校準後的 logits 重新推論 test set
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
                all_logits.append(scaler.scale(logits.cpu()))
                all_labels.append(labels.cpu())

        all_logits = torch.cat(all_logits)
        all_labels = torch.cat(all_labels).numpy()
        confidence = torch.softmax(all_logits, dim=-1).max(dim=-1).values.numpy()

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
            rejected = confidence < thr
            fpr = float(rejected[mask_known].mean()) if mask_known.any() else 0.0
            fnr = float((~rejected[mask_open]).mean()) if mask_open.any() else 0.0
            fpr_list.append(fpr); fnr_list.append(fnr)

        best_idx = int(np.argmin(np.array(fpr_list) + np.array(fnr_list)))

        results[name] = {
            "temperature":    T,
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
            f"[D/{name}] T={T:.3f}  ClosedF1={closed_f1:.4f}  AUROC={auroc:.4f}  "
            f"thr={thresholds[best_idx]:.3f}  FPR={fpr_list[best_idx]:.3f}  FNR={fnr_list[best_idx]:.3f}"
        )

    return results


# ─── 主流程 ──────────────────────────────────────────────────────────────────

def main():
    cfg = Config()
    cfg.owasp_path = "data/raw/owasp_v2.csv"
    cfg.output_dir = "outputs/fixed_v2"

    set_seed(cfg.seed)
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    logger.info("Loading data (same splits as training)...")
    df_train, df_val, df_test, prep = prepare_data(cfg)
    vocab_sizes = prep.vocab_sizes()
    cfg.vocab_sizes = vocab_sizes

    # A
    a = eval_direction_a(df_train, df_val, df_test, cfg, vocab_sizes)
    _save({"A": a}, cfg, "A")

    # B
    b = eval_direction_b(df_train, df_val, df_test, cfg, vocab_sizes)
    _save({"B": b}, cfg, "B")

    # C（重跑攻擊評估，不重跑對抗訓練）
    c = eval_direction_c(df_train, df_val, df_test, cfg, vocab_sizes)
    _save({"C": c}, cfg, "C")

    # D（Temperature Scaling）
    df_train_d, df_val_d, df_test_d = prepare_data_direction_d(cfg, prep)
    d = eval_direction_d_calibrated(df_train_d, df_val_d, df_test_d, cfg, vocab_sizes)
    _save({"D": d}, cfg, "D")

    logger.info("\n" + "="*60)
    logger.info("Re-evaluation complete.")
    logger.info(f"Results in: {cfg.output_dir}/results_{{A,B,C,D}}.json")
    logger.info("="*60)


if __name__ == "__main__":
    main()
