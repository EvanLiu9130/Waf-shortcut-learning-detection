"""
CSIC AUC 修正：載入已訓練的 checkpoint 重新評估，不重新訓練。
輸出覆蓋 outputs/csic/results_A.json 與 comparison_summary.txt。
"""
import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch_geometric.loader import DataLoader as GNNDataLoader

from run_csic_experiment import (
    _make_csic_config, set_seed, prepare_csic_data,
    _seq_loaders, _gnn_loaders, _print_comparison, CSIC_OUT_DIR,
)
from models import LSTMDetector, GNNDetector, TransformerDetector
from evaluate import compute_metrics, measure_inference_time

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def eval_only() -> None:
    cfg = _make_csic_config()
    set_seed(cfg.seed)

    df_train, df_val, df_test, prep = prepare_csic_data(cfg)
    vocab_sizes = prep.vocab_sizes()
    cfg.vocab_sizes = vocab_sizes

    architectures = {
        "LSTM":        (LSTMDetector(cfg, vocab_sizes),        False),
        "Transformer": (TransformerDetector(cfg, vocab_sizes),  False),
        "GNN":         (GNNDetector(cfg, vocab_sizes),          True),
    }

    results = {}
    for name, (model, is_gnn) in architectures.items():
        ckpt = Path(CSIC_OUT_DIR) / f"csic_{name}_best.pt"
        if not ckpt.exists():
            logger.error(f"找不到 {ckpt}，跳過")
            continue

        model.load_state_dict(torch.load(ckpt, map_location=cfg.device))
        model.to(cfg.device)
        model.eval()

        if is_gnn:
            _, _, test_l = _gnn_loaders(df_train, df_val, df_test, cfg)
        else:
            _, _, test_l = _seq_loaders(df_train, df_val, df_test, cfg)

        # 蒐集 logits 與 labels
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

        logits_cat = torch.cat(all_logits)
        labels_cat = torch.cat(all_labels)

        metrics = compute_metrics(logits_cat, labels_cat, cfg.num_classes)
        inf_time = measure_inference_time(model, test_l, cfg, is_gnn=is_gnn)
        metrics["inference_ms"] = inf_time
        results[name] = metrics

        logger.info(
            f"[CSIC-A/{name}] F1={metrics['f1_macro']:.4f}  "
            f"AUC={metrics['roc_auc']:.4f}  {inf_time:.2f}ms/req"
        )

    out_path = Path(CSIC_OUT_DIR) / "results_A.json"
    out_path.write_text(json.dumps({"A": results}, indent=2, ensure_ascii=False))
    logger.info(f"結果已更新 → {out_path}")

    summary = _print_comparison(results)
    summary_path = Path(CSIC_OUT_DIR) / "comparison_summary.txt"
    summary_path.write_text(summary, encoding="utf-8")
    logger.info(f"對照摘要已更新 → {summary_path}")


if __name__ == "__main__":
    eval_only()
