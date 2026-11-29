"""
不平衡測試集評估 -- 擴充到三個模型(LSTM/Transformer/GNN)。

沿用 run_imbalanced_eval.py 完全相同的抽樣邏輯(同 seed、同 95%/5% 比例、
同一批原始 raw Kaggle/OWASP pool),只是額外載入 Transformer_best.pt /
GNN_best.pt checkpoint 做推論比較。不重新訓練任何模型。
"""
import json
import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch_geometric.loader import DataLoader as GNNDataLoader

from config import Config
from run_experiments_fixed import prepare_data, balance_fixed
from data.dataset import TrafficSessionDataset, GNNSessionDataset
from data.preprocess import load_owasp, load_kaggle, extract_features, clean
from models import LSTMDetector, TransformerDetector, GNNDetector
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


def build_imbalanced_df(cfg: Config) -> pd.DataFrame:
    """與 run_imbalanced_eval.py 完全相同的抽樣邏輯(同 seed)。"""
    df_owasp = load_owasp(cfg.owasp_path)
    df_nginx = load_kaggle(cfg.nginx_path)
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
    return df_imbalanced


def eval_lstm_transformer(model, loader, cfg, num_classes):
    all_logits, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for x_cont, x_cat, labels in loader:
            logits = model(x_cont.to(cfg.device), x_cat.to(cfg.device))
            all_logits.append(logits.cpu())
            all_labels.append(labels)
    return torch.cat(all_logits), torch.cat(all_labels)


def eval_gnn(model, loader, cfg):
    all_logits, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            data = batch.to(cfg.device)
            logits = model(data.x_cont, data.x_cat, data.edge_index, data.batch)
            all_logits.append(logits.cpu())
            all_labels.append(data.y.cpu())
    return torch.cat(all_logits), torch.cat(all_labels)


def binary_fpr_fnr(all_labels: np.ndarray, preds: np.ndarray) -> dict:
    y_bin = (all_labels != 0).astype(int)
    p_bin = (preds != 0).astype(int)
    tp = int(((y_bin == 1) & (p_bin == 1)).sum())
    fp = int(((y_bin == 0) & (p_bin == 1)).sum())
    tn = int(((y_bin == 0) & (p_bin == 0)).sum())
    fn = int(((y_bin == 1) & (p_bin == 0)).sum())
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return {"fpr": fpr, "fnr": fnr, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = Config()
    cfg.owasp_path = "data/raw/owasp_v2.csv"
    cfg.output_dir = "outputs/fixed"
    set_seed(cfg.seed)

    logger.info(f"\n{'='*60}\nImbalanced Test Set Evaluation -- LSTM/Transformer/GNN\n{'='*60}")

    df_train, df_val, df_test, prep = prepare_data(cfg)
    vocab_sizes = prep.vocab_sizes()
    cfg.vocab_sizes = vocab_sizes
    logger.info(f"vocab_sizes = {vocab_sizes}")

    df_imbalanced = build_imbalanced_df(cfg)
    df_test_enc = prep.transform(df_imbalanced)

    results = {}

    # ── LSTM ──────────────────────────────────────────────────────────────
    ckpt = Path(cfg.output_dir) / "LSTM_best.pt"
    model = LSTMDetector(cfg, vocab_sizes)
    model.load_state_dict(torch.load(str(ckpt), map_location="cpu"))
    model.to(cfg.device)
    loader = DataLoader(TrafficSessionDataset(df_test_enc, cfg), shuffle=False,
                         batch_size=cfg.batch_size, num_workers=0, pin_memory=False)
    logits, labels = eval_lstm_transformer(model, loader, cfg, cfg.num_classes)
    preds = logits.argmax(dim=-1).numpy()
    y = labels.numpy()
    m = compute_metrics(logits, labels, cfg.num_classes, label_names=cfg.attack_types)
    m.pop("report", None)
    m.update(binary_fpr_fnr(y, preds))
    m["n_sessions"] = len(y)
    results["LSTM"] = m
    logger.info(f"[LSTM] FPR={m['fpr']:.4f} FNR={m['fnr']:.4f} F1={m['f1_macro']:.4f} AttackF1={m['attack_f1']:.4f} n={len(y)}")

    # ── Transformer ───────────────────────────────────────────────────────
    ckpt = Path(cfg.output_dir) / "Transformer_best.pt"
    model = TransformerDetector(cfg, vocab_sizes)
    model.load_state_dict(torch.load(str(ckpt), map_location="cpu"))
    model.to(cfg.device)
    loader = DataLoader(TrafficSessionDataset(df_test_enc, cfg), shuffle=False,
                         batch_size=cfg.batch_size, num_workers=0, pin_memory=False)
    logits, labels = eval_lstm_transformer(model, loader, cfg, cfg.num_classes)
    preds = logits.argmax(dim=-1).numpy()
    y = labels.numpy()
    m = compute_metrics(logits, labels, cfg.num_classes, label_names=cfg.attack_types)
    m.pop("report", None)
    m.update(binary_fpr_fnr(y, preds))
    m["n_sessions"] = len(y)
    results["Transformer"] = m
    logger.info(f"[Transformer] FPR={m['fpr']:.4f} FNR={m['fnr']:.4f} F1={m['f1_macro']:.4f} AttackF1={m['attack_f1']:.4f} n={len(y)}")

    # ── GNN ───────────────────────────────────────────────────────────────
    ckpt = Path(cfg.output_dir) / "GNN_best.pt"
    model = GNNDetector(cfg, vocab_sizes)
    model.load_state_dict(torch.load(str(ckpt), map_location="cpu"))
    model.to(cfg.device)
    loader = GNNDataLoader(GNNSessionDataset(df_test_enc, cfg), shuffle=False,
                            batch_size=cfg.batch_size, num_workers=0)
    logits, labels = eval_gnn(model, loader, cfg)
    preds = logits.argmax(dim=-1).numpy()
    y = labels.numpy()
    m = compute_metrics(logits, labels, cfg.num_classes, label_names=cfg.attack_types)
    m.pop("report", None)
    m.update(binary_fpr_fnr(y, preds))
    m["n_sessions"] = len(y)
    results["GNN"] = m
    logger.info(f"[GNN] FPR={m['fpr']:.4f} FNR={m['fnr']:.4f} F1={m['f1_macro']:.4f} AttackF1={m['attack_f1']:.4f} n={len(y)}")

    # ── 存檔 ──────────────────────────────────────────────────────────────
    out_path = OUT_DIR / "imbalanced_test_all_models.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"→ {out_path}")

    logger.info("完成。")
    return results


if __name__ == "__main__":
    main()
