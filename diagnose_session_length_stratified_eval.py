"""
診斷用：把主線 balanced test set 依「session 是否只有 1 筆真實請求」切成
multi-row / singleton 兩組，分別重新算 LSTM/Transformer/GNN/RandomForest 的指標。

目的：檢驗論文「session-level temporal context provides a measurable benefit」
這句話，在真正有連續請求可看的 session 上是否成立，或只是整體平均數字被
大量單筆 session 稀釋/掩蓋掉。

不重新訓練任何模型：LSTM/Transformer/GNN 沿用 outputs/fixed/*_best.pt，
RandomForest 用與 run_baselines.py 完全相同的 df_train 現場 fit（RF 本來就
沒有存 checkpoint，每次都是重訓練，這裡沿用相同做法）。

輸出獨立存到 outputs/validation/session_stratified/，不覆蓋任何既有結果檔。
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
from run_experiments_fixed import prepare_data
from run_baselines import load_raw_splits
from data.dataset import TrafficSessionDataset, GNNSessionDataset
from models import LSTMDetector, TransformerDetector, GNNDetector
from baselines import RandomForestBaseline
from evaluate import compute_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

OUT_DIR = Path("outputs/validation/session_stratified")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_by_session_size(df: pd.DataFrame):
    sizes = df.groupby("session_id").size()
    sess_size = df["session_id"].map(sizes)
    df_multi = df[sess_size >= 2].copy()
    df_single = df[sess_size == 1].copy()
    return df_multi, df_single


def eval_seq_model(model, df_subset, cfg):
    if len(df_subset) == 0:
        return None
    loader = DataLoader(TrafficSessionDataset(df_subset, cfg), shuffle=False,
                         batch_size=cfg.batch_size, num_workers=0, pin_memory=False)
    all_logits, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for x_cont, x_cat, labels in loader:
            logits = model(x_cont.to(cfg.device), x_cat.to(cfg.device))
            all_logits.append(logits.cpu())
            all_labels.append(labels)
    if not all_logits:
        return None
    logits, labels = torch.cat(all_logits), torch.cat(all_labels)
    m = compute_metrics(logits, labels, cfg.num_classes, label_names=cfg.attack_types)
    m.pop("report", None)
    m["n_examples"] = len(labels)
    return m


def eval_gnn_model(model, df_subset, cfg):
    ds = GNNSessionDataset(df_subset, cfg)
    if len(ds) == 0:
        return None
    loader = GNNDataLoader(ds, shuffle=False, batch_size=cfg.batch_size, num_workers=0)
    all_logits, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            data = batch.to(cfg.device)
            logits = model(data.x_cont, data.x_cat, data.edge_index, data.batch)
            all_logits.append(logits.cpu())
            all_labels.append(data.y.cpu())
    if not all_logits:
        return None
    logits, labels = torch.cat(all_logits), torch.cat(all_labels)
    m = compute_metrics(logits, labels, cfg.num_classes, label_names=cfg.attack_types)
    m.pop("report", None)
    m["n_examples"] = len(labels)
    return m


def eval_rf(rf, df_subset, cfg):
    if len(df_subset) == 0:
        return None
    m = rf.evaluate(df_subset, label_col="label", attack_types=cfg.attack_types)
    m.pop("report", None)
    m["n_examples"] = len(df_subset)
    return m


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = Config()
    cfg.owasp_path = "data/raw/owasp_v2.csv"
    cfg.output_dir = "outputs/fixed"
    set_seed(cfg.seed)

    logger.info("=" * 60)
    logger.info("Session-length stratified re-evaluation (diagnostic, isolated output)")
    logger.info("=" * 60)

    # ── NN 用：與 checkpoint 一致的 encoded/scaled test set ──────────────────
    df_train, df_val, df_test, prep = prepare_data(cfg)
    vocab_sizes = prep.vocab_sizes()
    cfg.vocab_sizes = vocab_sizes

    test_multi, test_single = split_by_session_size(df_test)
    logger.info(f"test set: n={len(df_test)} | multi-row session rows={len(test_multi)} "
                f"| singleton-session rows={len(test_single)}")

    results = {
        "meta": {
            "n_test_rows": len(df_test),
            "n_multi_rows": len(test_multi),
            "n_singleton_rows": len(test_single),
        }
    }

    # ── LSTM ──────────────────────────────────────────────────────────────
    model = LSTMDetector(cfg, vocab_sizes)
    model.load_state_dict(torch.load(str(Path(cfg.output_dir) / "LSTM_best.pt"), map_location="cpu"))
    model.to(cfg.device)
    results["LSTM"] = {
        "multi_row_sessions": eval_seq_model(model, test_multi, cfg),
        "singleton_sessions": eval_seq_model(model, test_single, cfg),
    }
    logger.info(f"[LSTM] multi f1_macro={results['LSTM']['multi_row_sessions']['f1_macro']:.4f} "
                f"(n={results['LSTM']['multi_row_sessions']['n_examples']}) | "
                f"singleton f1_macro={results['LSTM']['singleton_sessions']['f1_macro']:.4f} "
                f"(n={results['LSTM']['singleton_sessions']['n_examples']})")

    # ── Transformer ───────────────────────────────────────────────────────
    model = TransformerDetector(cfg, vocab_sizes)
    model.load_state_dict(torch.load(str(Path(cfg.output_dir) / "Transformer_best.pt"), map_location="cpu"))
    model.to(cfg.device)
    results["Transformer"] = {
        "multi_row_sessions": eval_seq_model(model, test_multi, cfg),
        "singleton_sessions": eval_seq_model(model, test_single, cfg),
    }
    logger.info(f"[Transformer] multi f1_macro={results['Transformer']['multi_row_sessions']['f1_macro']:.4f} "
                f"(n={results['Transformer']['multi_row_sessions']['n_examples']}) | "
                f"singleton f1_macro={results['Transformer']['singleton_sessions']['f1_macro']:.4f} "
                f"(n={results['Transformer']['singleton_sessions']['n_examples']})")

    # ── GNN ───────────────────────────────────────────────────────────────
    model = GNNDetector(cfg, vocab_sizes)
    model.load_state_dict(torch.load(str(Path(cfg.output_dir) / "GNN_best.pt"), map_location="cpu"))
    model.to(cfg.device)
    gnn_multi = eval_gnn_model(model, test_multi, cfg)
    gnn_single = eval_gnn_model(model, test_single, cfg)  # 預期為 None（n<2 全被丟棄）
    results["GNN"] = {
        "multi_row_sessions": gnn_multi,
        "singleton_sessions": gnn_single,
    }
    logger.info(f"[GNN] multi f1_macro={gnn_multi['f1_macro']:.4f} (n={gnn_multi['n_examples']}) | "
                f"singleton: {'N/A (n<2 dropped by construction)' if gnn_single is None else gnn_single}")

    # ── RandomForest（現場 fit，與 run_baselines.py 相同流程） ────────────────
    df_train_raw, _df_val_raw, df_test_raw = load_raw_splits(cfg)
    rf_test_multi, rf_test_single = split_by_session_size(df_test_raw)
    rf = RandomForestBaseline(n_estimators=200, max_depth=20, seed=cfg.seed)
    rf.fit(df_train_raw, label_col="label", attack_types=cfg.attack_types)
    results["RandomForest"] = {
        "multi_row_sessions": eval_rf(rf, rf_test_multi, cfg),
        "singleton_sessions": eval_rf(rf, rf_test_single, cfg),
    }
    logger.info(f"[RandomForest] multi f1_macro={results['RandomForest']['multi_row_sessions']['f1_macro']:.4f} "
                f"(n={results['RandomForest']['multi_row_sessions']['n_examples']}) | "
                f"singleton f1_macro={results['RandomForest']['singleton_sessions']['f1_macro']:.4f} "
                f"(n={results['RandomForest']['singleton_sessions']['n_examples']})")

    out_path = OUT_DIR / "session_stratified_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"→ {out_path}")
    logger.info("完成。")
    return results


if __name__ == "__main__":
    main()
