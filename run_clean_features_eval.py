"""
run_clean_features_eval.py — "Clean" feature-group retrain (P1-1 follow-up, 2026-08-13)

背景：
  run_source_leakage_check.py（P1-1）發現 user_agent / referrer 在 Kaggle(NORMAL) 與
  OWASP(ATTACK) 兩側詞彙幾乎完全不相交（Jaccard≈0.027 / 0.001），只做了 RandomForest
  的消融驗證。使用者要求進一步實際重新訓練論文的三個深度學習模型（LSTM/Transformer/
  GNN），在排除 user_agent 與 referrer 這兩個最大已知洩漏來源之後，觀察 Attack F1 是
  否仍然近乎完美。

做法：
  完全重用 run_experiments_fixed.py 既有的機器（Config / prepare_data / balance_fixed /
  make_seq_loaders / make_gnn_loaders / Trainer / compute_metrics），只新增一個
  feature group："Clean" = Full 的 9 個特徵扣除 user_agent、referrer：
    ["url_depth", "query_string_len", "post_body_len", "inter_request_time",
     "request_method", "status_code", "content_type"]
  訓練迴圈完全比照 run_direction_b() 對每個 feature group 的處理方式（sub_cfg 建構、
  cont_cols/categorical_features 子集邏輯、單次訓練+early stopping，非 5-fold CV）。

  不修改 config.py / run_experiments_fixed.py / baselines.py / run_baselines.py /
  run_source_leakage_check.py，這些檔案維持原樣以保持既有結果可重現。

輸出：
  outputs/validation/results_clean_features.json

用法：
  python run_clean_features_eval.py
"""
import json
import logging
import random
from pathlib import Path

import numpy as np
import torch

from config import Config
from models import LSTMDetector, GNNDetector, TransformerDetector
from train import Trainer
from run_experiments_fixed import (
    prepare_data, make_seq_loaders, make_gnn_loaders, balance_fixed,  # noqa: F401 (re-exported for parity)
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ─── "Clean" feature group：Full 減去 user_agent、referrer ────────────────────
CLEAN_FEATURES = [
    "url_depth", "query_string_len", "post_body_len", "inter_request_time",
    "request_method", "status_code", "content_type",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _save(results: dict, out_path: Path) -> None:
    def strip(d):
        for k, v in list(d.items()):
            if isinstance(v, dict):
                strip(v)
            elif k == "report":
                d[k] = "(see log)"
    strip(results)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"Results saved -> {out_path}")


def run_clean_group(df_train, df_val, df_test, cfg: Config, vocab_sizes: list) -> dict:
    """
    完全比照 run_experiments_fixed.run_direction_b() 內對單一 feature group 的處理方式，
    但只跑我們新增的 "Clean" 這一組（非 5-fold CV，訓練一次，與 Direction B 的
    Full/Browser-Limited/Minimal 三組原本的作法一致）。
    """
    feature_list = CLEAN_FEATURES
    cont_cols = [f for f in cfg.continuous_features if f in feature_list]

    sub_cfg = Config()
    sub_cfg.continuous_features = cont_cols
    sub_cfg.categorical_features = [c for c in cfg.categorical_features if c in feature_list]
    sub_cfg.embed_dims = [
        d for c, d in zip(cfg.categorical_features, cfg.embed_dims)
        if c in feature_list
    ]
    sub_cfg.output_dir = cfg.output_dir  # checkpoint 存到 outputs/validation/clean_features_ckpt

    logger.info(f"[Clean] cont_cols={cont_cols}")
    logger.info(f"[Clean] categorical_features={sub_cfg.categorical_features}")
    logger.info(f"[Clean] embed_dims={sub_cfg.embed_dims}")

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

        trainer = Trainer(model, sub_cfg, f"{arch_name}_Clean", is_gnn=is_gnn)
        trainer.fit(train_l, val_l)
        metrics = trainer.eval_epoch(test_l)
        group_results[arch_name] = metrics
        logger.info(
            f"[Clean/{arch_name}] F1_macro={metrics['f1_macro']:.4f}  "
            f"AttackF1={metrics['attack_f1']:.4f}  MCC={metrics['mcc']:.4f}"
        )

    return group_results


def main():
    cfg = Config()
    cfg.owasp_path = "data/raw/owasp_v2.csv"                       # 與 run_experiments_fixed.main() 相同
    cfg.output_dir = "outputs/validation/clean_features_ckpt"       # 獨立的 checkpoint 目錄，不覆蓋 outputs/fixed

    set_seed(cfg.seed)
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    out_dir = Path("outputs/validation")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not Path(cfg.owasp_path).exists():
        raise FileNotFoundError(f"找不到 {cfg.owasp_path}，請先執行：python data/parse_owasp_v2.py")

    logger.info(f"Output dir (checkpoints): {cfg.output_dir}")
    logger.info(f"OWASP data: {cfg.owasp_path}")
    logger.info(f"Clean feature list (Full minus user_agent, referrer): {CLEAN_FEATURES}")

    # 與 run_experiments_fixed.prepare_data() 完全相同（seed=42），確保切分與 Direction A/B 可比較
    df_train, df_val, df_test, prep = prepare_data(cfg)
    vocab_sizes = prep.vocab_sizes()
    cfg.vocab_sizes = vocab_sizes

    clean_results = run_clean_group(df_train, df_val, df_test, cfg, vocab_sizes)

    results = {"Clean": clean_results}
    _save(results, out_dir / "results_clean_features.json")

    logger.info("\n" + "=" * 60)
    logger.info("Clean-features retrain complete.")
    logger.info(f"Results in: {out_dir / 'results_clean_features.json'}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
