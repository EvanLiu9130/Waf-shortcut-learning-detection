"""
補測 Fixed_v2 的推論時間，並寫入 outputs/fixed_v2/results_A.json。

使用與 run_eval_v2.py 完全相同的資料管線與模型載入方式，
確保 test loader 與正式評估一致。

用法：
  python measure_inference_fixed_v2.py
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
from evaluate import measure_inference_time
from run_experiments_fixed import balance_fixed, make_seq_loaders, make_gnn_loaders

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODELS = ["LSTM", "Transformer", "GNN"]
FIXED_DIR  = Path("outputs/fixed")
FIXV2_JSON = Path("outputs/fixed_v2/results_A.json")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_data(cfg):
    df_owasp = load_owasp(cfg.owasp_path)
    df_nginx  = load_kaggle(cfg.nginx_path)
    df = pd.concat([extract_features(df_owasp), extract_features(df_nginx)], ignore_index=True)
    df = clean(df)
    df = balance_fixed(df, seed=cfg.seed)

    df_train, df_tmp = train_test_split(
        df, test_size=cfg.val_ratio + cfg.test_ratio,
        random_state=cfg.seed, stratify=df["label"]
    )
    test_frac = cfg.test_ratio / (cfg.val_ratio + cfg.test_ratio)
    df_val, df_test = train_test_split(
        df_tmp, test_size=test_frac,
        random_state=cfg.seed, stratify=df_tmp["label"]
    )
    prep = DataPreprocessor(cfg)
    df_train = prep.fit_transform(df_train)
    df_val   = prep.transform(df_val)
    df_test  = prep.transform(df_test)
    logger.info(f"Split — train:{len(df_train):,} val:{len(df_val):,} test:{len(df_test):,}")
    return df_train, df_val, df_test, prep


def load_model(name, cfg, vocab_sizes):
    if name == "LSTM":
        model = LSTMDetector(cfg, vocab_sizes)
    elif name == "Transformer":
        model = TransformerDetector(cfg, vocab_sizes)
    else:
        model = GNNDetector(cfg, vocab_sizes)

    ckpt = FIXED_DIR / f"{name}_best.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"找不到 {ckpt}")
    model.load_state_dict(torch.load(ckpt, map_location=cfg.device))
    model.to(cfg.device)
    model.eval()
    return model


def main():
    cfg = Config()
    cfg.output_dir = "outputs/fixed_v2"
    set_seed(cfg.seed)

    logger.info("準備資料...")
    df_train, df_val, df_test, prep = prepare_data(cfg)

    # 從 checkpoint embedding 層反推訓練時的 vocab_sizes（避免重新分割後 vocab 不一致）
    ref_ckpt = FIXED_DIR / "LSTM_best.pt"
    sd = torch.load(ref_ckpt, map_location="cpu")
    vocab_sizes = [
        v.shape[0] - 1  # model 建立時用 vocab_size + 1
        for k, v in sd.items() if k.startswith("embeddings.") and k.endswith(".weight")
    ]
    logger.info(f"vocab_sizes (from checkpoint) = {vocab_sizes}")

    timings = {}
    for name in MODELS:
        is_gnn = (name == "GNN")
        logger.info(f"載入模型 {name}...")
        model = load_model(name, cfg, vocab_sizes)

        if is_gnn:
            _, _, test_l = make_gnn_loaders(df_train, df_val, df_test, cfg)
        else:
            _, _, test_l = make_seq_loaders(df_train, df_val, df_test, cfg)

        logger.info(f"測量 {name} 推論時間（warmup=5）...")
        ms = measure_inference_time(model, test_l, cfg, is_gnn=is_gnn, n_warmup=5)
        timings[name] = ms
        logger.info(f"  {name}: {ms:.4f} ms/req")

    # 讀入現有 results_A.json 並寫入 inference_ms
    if not FIXV2_JSON.exists():
        logger.error(f"{FIXV2_JSON} 不存在，請先執行 run_eval_v2.py")
        return

    data = json.loads(FIXV2_JSON.read_text(encoding="utf-8"))
    for name, ms in timings.items():
        data["A"][name]["inference_ms"] = ms

    FIXV2_JSON.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"\n已更新 {FIXV2_JSON}")

    print("\n=== 推論時間摘要 ===")
    for name, ms in timings.items():
        print(f"  {name:12s}: {ms:.4f} ms/req")


if __name__ == "__main__":
    main()
