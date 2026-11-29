"""
一次性腳本：對既有 CSIC checkpoint（outputs/csic/csic_{LSTM,Transformer,GNN}_best.pt）
用目前版本的 evaluate.compute_metrics()（含 pr_auc/mcc/attack_f1）重新跑一次純推論評估。

背景：outputs/csic/results_A.json 是 05-27 指標重構前留下的舊結果，只有
f1_macro/precision/recall/roc_auc，沒有 pr_auc/mcc/attack_f1。不需要重新訓練——
checkpoint 都還在，只要重建同一份（seed=42）test split 並載入權重做推論即可。

輸出：outputs/csic/results_A_full_metrics.json（不覆蓋原始 results_A.json）
"""
import json
import logging
from pathlib import Path

import torch

from config import Config
from run_csic_experiment import (
    CSIC_CSV, CSIC_OUT_DIR, _make_csic_config, set_seed,
    prepare_csic_data, _seq_loaders, _gnn_loaders,
)
from models import LSTMDetector, GNNDetector, TransformerDetector
from train import Trainer
from evaluate import compute_metrics, measure_inference_time

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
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
        if is_gnn:
            _, _, test_l = _gnn_loaders(df_train, df_val, df_test, cfg)
        else:
            _, _, test_l = _seq_loaders(df_train, df_val, df_test, cfg)

        ckpt_path = Path(CSIC_OUT_DIR) / f"csic_{name}_best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"找不到 checkpoint：{ckpt_path}")

        trainer = Trainer(model, cfg, f"csic_{name}", is_gnn=is_gnn)
        trainer.model.load_state_dict(torch.load(ckpt_path, map_location=cfg.device))
        metrics = trainer.eval_epoch(test_l)
        inf_time = measure_inference_time(trainer.model, test_l, cfg, is_gnn=is_gnn)
        metrics["inference_ms"] = inf_time

        results[name] = metrics
        logger.info(
            f"[CSIC-full/{name}] f1_macro={metrics['f1_macro']:.4f}  "
            f"attack_f1={metrics['attack_f1']:.4f}  "
            f"pr_auc={metrics['pr_auc']:.4f}  mcc={metrics['mcc']:.4f}"
        )

    out_path = Path(CSIC_OUT_DIR) / "results_A_full_metrics.json"
    out_path.write_text(json.dumps({"A": results}, indent=2, ensure_ascii=False))
    logger.info(f"完整指標已存 -> {out_path}")


if __name__ == "__main__":
    main()
