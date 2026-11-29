"""
黑箱攻擊評估腳本 — 不重新訓練，載入 outputs/fixed/ 的已訓練模型（*_best.pt）。

補齊 Issue 2（威脅模型）的量化結果：
  對每個模型（LSTM / Transformer / GNN）在測試集上比較
    - White-box：FGSM / PGD（已於 outputs/fixed/results_C.json 產生過，這裡重新計算以確保同一次執行可直接比較）
    - Black-box：perturb_blackbox_cat + perturb_blackbox_cont（evaluate_blackbox，無梯度）

輸出：outputs/fixed/results_C_blackbox.json（不覆蓋既有 results_C.json）

用法：
  python run_blackbox_eval.py
"""
import json
import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from config import Config
from data.preprocess import load_owasp, load_kaggle, extract_features, clean, DataPreprocessor
from models import LSTMDetector, GNNDetector, TransformerDetector
from evaluate import compare_standard_robust
from adversarial import evaluate_standard, evaluate_robust, evaluate_blackbox
from run_experiments_fixed import balance_fixed, make_seq_loaders, make_gnn_loaders

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODELS = ["LSTM", "Transformer", "GNN"]


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def prepare_data(cfg):
    df_owasp = load_owasp(cfg.owasp_path)
    df_nginx = load_kaggle(cfg.nginx_path)
    df = pd.concat([extract_features(df_owasp), extract_features(df_nginx)], ignore_index=True)
    df = clean(df)
    df = balance_fixed(df, seed=cfg.seed)

    df_train, df_tmp = train_test_split(
        df, test_size=cfg.val_ratio + cfg.test_ratio, random_state=cfg.seed, stratify=df["label"]
    )
    test_frac = cfg.test_ratio / (cfg.val_ratio + cfg.test_ratio)
    df_val, df_test = train_test_split(
        df_tmp, test_size=test_frac, random_state=cfg.seed, stratify=df_tmp["label"]
    )
    prep = DataPreprocessor(cfg)
    df_train = prep.fit_transform(df_train)
    df_val = prep.transform(df_val)
    df_test = prep.transform(df_test)
    logger.info(f"Split — train:{len(df_train):,} val:{len(df_val):,} test:{len(df_test):,}")
    return df_train, df_val, df_test, prep


def _load_model(name, cfg, vocab_sizes):
    is_gnn = (name == "GNN")
    if name == "LSTM":
        model = LSTMDetector(cfg, vocab_sizes)
    elif name == "Transformer":
        model = TransformerDetector(cfg, vocab_sizes)
    else:
        model = GNNDetector(cfg, vocab_sizes)

    ckpt = Path("outputs/fixed") / f"{name}_best.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"找不到 {ckpt}")
    model.load_state_dict(torch.load(ckpt, map_location=cfg.device))
    model.to(cfg.device)
    model.eval()
    return model, is_gnn


def main():
    cfg = Config()
    cfg.owasp_path = "data/raw/owasp_v2.csv"
    cfg.output_dir = "outputs/fixed"

    set_seed(cfg.seed)

    logger.info("Loading data (same splits as training)...")
    df_train, df_val, df_test, prep = prepare_data(cfg)
    vocab_sizes = prep.vocab_sizes()
    cfg.vocab_sizes = vocab_sizes

    results = {}
    for name in MODELS:
        is_gnn = (name == "GNN")
        if is_gnn:
            _, _, test_l = make_gnn_loaders(df_train, df_val, df_test, cfg)
        else:
            _, _, test_l = make_seq_loaders(df_train, df_val, df_test, cfg)

        model, _ = _load_model(name, cfg, vocab_sizes)

        std_m = evaluate_standard(model, test_l, cfg, is_gnn=is_gnn)
        fgsm_m = evaluate_robust(model, test_l, cfg, attack="fgsm", is_gnn=is_gnn)
        pgd_m = evaluate_robust(model, test_l, cfg, attack="pgd", is_gnn=is_gnn)
        bb_m = evaluate_blackbox(model, test_l, cfg, is_gnn=is_gnn, perturb_rate=0.3, noise_std=0.3)

        results[name] = {
            "standard": std_m,
            "fgsm": compare_standard_robust(std_m, fgsm_m),
            "pgd": compare_standard_robust(std_m, pgd_m),
            "blackbox": compare_standard_robust(std_m, bb_m),
        }
        logger.info(
            f"[{name}] Std F1={std_m['f1_macro']:.4f}  "
            f"FGSM ΔF1={results[name]['fgsm']['delta_f1']:+.4f}  "
            f"PGD ΔF1={results[name]['pgd']['delta_f1']:+.4f}  "
            f"BlackBox ΔF1={results[name]['blackbox']['delta_f1']:+.4f}  "
            f"(Std AttackF1={std_m.get('attack_f1')}  BB AttackF1={bb_m.get('attack_f1')})"
        )

    def strip(d):
        for k, v in list(d.items()):
            if isinstance(v, dict):
                strip(v)
            elif k == "report":
                d[k] = "(see log)"
    strip(results)

    out_path = Path(cfg.output_dir) / "results_C_blackbox.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    logger.info(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
