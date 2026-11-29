"""
實驗執行入口。

用法：
  python run_experiments.py --direction A   # 只跑方向 A
  python run_experiments.py --direction B   # 只跑方向 B
  python run_experiments.py --direction C   # 只跑方向 C（需先完成 A）
  python run_experiments.py --direction D   # 只跑方向 D
"""
import argparse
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
    load_owasp, load_kaggle, extract_features, clean, balance, DataPreprocessor
)
from data.dataset import TrafficSessionDataset, GNNSessionDataset
from models import LSTMDetector, GNNDetector, TransformerDetector
from train import Trainer
from evaluate import compute_metrics, measure_inference_time
from adversarial import run_direction_c

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ─── 工具函數 ─────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_seq_loaders(df_train, df_val, df_test, cfg, cont_cols=None):
    train_ds = TrafficSessionDataset(df_train, cfg, cont_cols=cont_cols)
    val_ds   = TrafficSessionDataset(df_val,   cfg, cont_cols=cont_cols)
    test_ds  = TrafficSessionDataset(df_test,  cfg, cont_cols=cont_cols)
    kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=True)
    return (
        DataLoader(train_ds, shuffle=True,  **kw),
        DataLoader(val_ds,   shuffle=False, **kw),
        DataLoader(test_ds,  shuffle=False, **kw),
    )


def make_gnn_loaders(df_train, df_val, df_test, cfg, cont_cols=None):
    train_ds = GNNSessionDataset(df_train, cfg, cont_cols=cont_cols)
    val_ds   = GNNSessionDataset(df_val,   cfg, cont_cols=cont_cols)
    test_ds  = GNNSessionDataset(df_test,  cfg, cont_cols=cont_cols)
    kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers)
    return (
        GNNDataLoader(train_ds, shuffle=True,  **kw),
        GNNDataLoader(val_ds,   shuffle=False, **kw),
        GNNDataLoader(test_ds,  shuffle=False, **kw),
    )


# ─── 資料準備 ─────────────────────────────────────────────────────────────────

def prepare_data(cfg: Config):
    df_owasp = load_owasp(cfg.owasp_path)
    df_nginx  = load_kaggle(cfg.nginx_path)

    df = pd.concat([
        extract_features(df_owasp),
        extract_features(df_nginx),
    ], ignore_index=True)

    df = clean(df)
    df = balance(df, seed=cfg.seed)

    # 70/10/20 切分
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


# ─── 方向 A：基準性能 ────────────────────────────────────────────────────────

def run_direction_a(df_train, df_val, df_test, cfg, vocab_sizes) -> dict:
    logger.info("\n" + "="*60 + "\nDirection A — Baseline Performance\n" + "="*60)
    results = {}
    models_store = {}   # model_name → trained nn.Module（供後續 B/C 使用）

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


# ─── 方向 B：瀏覽器受限特徵 ──────────────────────────────────────────────────

def run_direction_b(df_train, df_val, df_test, cfg, vocab_sizes) -> dict:
    logger.info("\n" + "="*60 + "\nDirection B — Browser-Limited Features\n" + "="*60)
    results = {}

    for group_name, feature_list in cfg.feature_groups.items():
        # 判斷本組的連續 / 類別欄位（取交集）
        cont_cols = [f for f in cfg.continuous_features if f in feature_list]
        cat_enc   = [f"{c}_enc" for c in cfg.categorical_features if c in feature_list]

        # 臨時 config 覆寫 n_cont 以符合特徵子集
        sub_cfg = Config()
        sub_cfg.continuous_features = cont_cols
        sub_cfg.categorical_features = [c for c in cfg.categorical_features if c in feature_list]
        sub_cfg.embed_dims = [
            d for c, d in zip(cfg.categorical_features, cfg.embed_dims)
            if c in feature_list
        ]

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

    # 印出 ΔF1 衰退表
    logger.info("\n[B] ΔF1 vs Full feature set:")
    for arch in ["LSTM", "Transformer", "GNN"]:
        full_f1 = results["Full"][arch]["f1_macro"]
        for grp in ["Browser-Limited", "Minimal"]:
            delta = full_f1 - results[grp][arch]["f1_macro"]
            logger.info(f"  {arch} {grp}: ΔF1={delta:+.4f}")

    return results


# ─── 方向 D：零時差攻擊偵測 ──────────────────────────────────────────────────

def prepare_data_direction_d(cfg: Config, prep: DataPreprocessor):
    """
    方向 D 專用資料切分：
    - 訓練集：僅含 dir_d_train_types（SQLi/Bot/LFI + NORMAL），獨立平衡
    - 測試集：20% from 全部類別（closed + open-set 混合）
    """
    df_owasp = load_owasp(cfg.owasp_path)
    df_nginx  = load_kaggle(cfg.nginx_path)
    df = pd.concat([extract_features(df_owasp), extract_features(df_nginx)], ignore_index=True)
    df = clean(df)

    all_relevant = set(cfg.dir_d_train_types) | set(cfg.dir_d_open_types)
    df = df[df["label"].isin(all_relevant)].copy()

    # 測試集：20%，含全部類別（stratified）
    df_trainval, df_test = train_test_split(
        df, test_size=cfg.test_ratio, random_state=cfg.seed, stratify=df["label"]
    )

    # 訓練池：只用 known 類別，獨立平衡
    df_known = df_trainval[df_trainval["label"].isin(cfg.dir_d_train_types)].copy()
    df_known_bal = balance(df_known, seed=cfg.seed)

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
    logger.info("\n" + "="*60 + "\nDirection D — Zero-day Attack Detection\n" + "="*60)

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

        # 在完整測試集上推論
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

        # Closed-set F1（只評估 known 類別樣本）
        closed_f1 = compute_metrics(
            all_logits[mask_known], torch.tensor(all_labels[mask_known]), cfg.num_classes
        )["f1_macro"] if mask_known.any() else 0.0

        # Open-set AUROC（confidence 越低 → 越可能是 open-set）
        mask_eval = mask_known | mask_open
        try:
            binary = mask_open[mask_eval].astype(int)
            auroc = float(roc_auc_score(binary, 1.0 - confidence[mask_eval]))
        except ValueError:
            auroc = 0.0

        # FPR / FNR 曲線（掃描 confidence 閾值）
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


# ─── 工具 ────────────────────────────────────────────────────────────────────

import json

def _save(results: dict, cfg: Config, tag: str) -> None:
    _strip_reports(results)
    path = Path(cfg.output_dir) / f"results_{tag}.json"
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    logger.info(f"Results saved → {path}")


def _load_direction_a_models(cfg: Config, vocab_sizes: list) -> dict:
    """從 checkpoint 重新載入方向 A 訓練好的模型（供方向 C 使用）。"""
    architectures = {
        "LSTM":        (LSTMDetector(cfg, vocab_sizes),       False),
        "Transformer": (TransformerDetector(cfg, vocab_sizes), False),
        "GNN":         (GNNDetector(cfg, vocab_sizes),         True),
    }
    loaded = {}
    for name, (model, is_gnn) in architectures.items():
        ckpt = Path(cfg.output_dir) / f"{name}_best.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"找不到 {ckpt}，請先執行方向 A")
        model.load_state_dict(torch.load(ckpt, map_location=cfg.device))
        model.to(cfg.device)
        loaded[name] = (model, is_gnn)
    return loaded


# ─── 主流程 ───────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--direction", choices=["A", "B", "C", "D"], required=True)
    args = parser.parse_args()

    cfg = Config()
    set_seed(cfg.seed)
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    df_train, df_val, df_test, prep = prepare_data(cfg)
    vocab_sizes = prep.vocab_sizes()
    cfg.vocab_sizes = vocab_sizes

    if args.direction == "A":
        a_results, _ = run_direction_a(df_train, df_val, df_test, cfg, vocab_sizes)
        _save({"A": a_results}, cfg, "A")

    elif args.direction == "B":
        b_results = run_direction_b(df_train, df_val, df_test, cfg, vocab_sizes)
        _save({"B": b_results}, cfg, "B")

    elif args.direction == "C":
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

    elif args.direction == "D":
        d_train, d_val, d_test = prepare_data_direction_d(cfg, prep)
        d_results = run_direction_d(d_train, d_val, d_test, cfg, vocab_sizes)
        _save({"D": d_results}, cfg, "D")


def _strip_reports(d: dict) -> None:
    for k, v in list(d.items()):
        if isinstance(v, dict):
            _strip_reports(v)
        elif k == "report":
            d[k] = "(see log)"


if __name__ == "__main__":
    main()
