"""
範圍限定的驗證實驗：只重訓 LSTM/Transformer 的 padding-mask 修正版
（LSTMDetectorMasked / TransformerDetectorMasked），驗證修掉 padding 污染後，
單筆 session（原本輸給 RandomForest 的那組）是否有改善。

不動：
  - models/lstm_model.py 的 LSTMDetector、models/transformer_model.py 的
    TransformerDetector 本體（新類別是繼承後 override forward，原類別完全
    沒改）
  - outputs/fixed/*_best.pt（既有 checkpoint 不覆蓋）
  - Direction B/C/D、CSIC、baselines 等其他腳本都還是用原本的 LSTMDetector/
    TransformerDetector，不受影響

輸出全部存到 outputs/fixed_masked/、outputs/validation/session_stratified_masked/，
與既有結果完全隔開。
"""
import logging
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch_geometric.loader import DataLoader as GNNDataLoader

from config import Config
from run_experiments_fixed import prepare_data
from run_baselines import load_raw_splits
from data.dataset import TrafficSessionDataset
from models import LSTMDetectorMasked, TransformerDetectorMasked
from train import Trainer
from baselines import RandomForestBaseline
from evaluate import compute_metrics
import json

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MASKED_DIR = Path("outputs/fixed_masked")
DIAG_DIR = Path("outputs/validation/session_stratified_masked")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_by_session_size(df):
    sizes = df.groupby("session_id").size()
    sess_size = df["session_id"].map(sizes)
    return df[sess_size >= 2].copy(), df[sess_size == 1].copy()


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
    logits, labels = torch.cat(all_logits), torch.cat(all_labels)
    m = compute_metrics(logits, labels, cfg.num_classes, label_names=cfg.attack_types)
    m.pop("report", None)
    m["n_examples"] = len(labels)
    return m


def main():
    MASKED_DIR.mkdir(parents=True, exist_ok=True)
    DIAG_DIR.mkdir(parents=True, exist_ok=True)

    cfg = Config()
    cfg.owasp_path = "data/raw/owasp_v2.csv"
    cfg.output_dir = str(MASKED_DIR)   # Trainer 存 checkpoint 用這個路徑，不會碰 outputs/fixed/
    set_seed(cfg.seed)

    logger.info("=" * 60)
    logger.info("Direction A 範圍限定重訓：LSTMDetectorMasked / TransformerDetectorMasked")
    logger.info("=" * 60)

    df_train, df_val, df_test, prep = prepare_data(cfg)
    vocab_sizes = prep.vocab_sizes()
    cfg.vocab_sizes = vocab_sizes

    results = {}

    for name, ModelCls in [("LSTM_masked", LSTMDetectorMasked),
                            ("Transformer_masked", TransformerDetectorMasked)]:
        logger.info(f"\n--- 訓練 {name} ---")
        model = ModelCls(cfg, vocab_sizes)
        train_loader = DataLoader(TrafficSessionDataset(df_train, cfg), shuffle=True,
                                   batch_size=cfg.batch_size, num_workers=0, pin_memory=True)
        val_loader = DataLoader(TrafficSessionDataset(df_val, cfg), shuffle=False,
                                 batch_size=cfg.batch_size, num_workers=0, pin_memory=True)
        trainer = Trainer(model, cfg, name, is_gnn=False)
        trainer.fit(train_loader, val_loader)

        test_metrics = trainer.eval_epoch(
            DataLoader(TrafficSessionDataset(df_test, cfg), shuffle=False,
                       batch_size=cfg.batch_size, num_workers=0, pin_memory=True)
        )
        logger.info(f"[{name}] full test f1_macro={test_metrics['f1_macro']:.4f} "
                    f"attack_f1={test_metrics.get('attack_f1', float('nan')):.4f}")
        results[name] = {"full_test": test_metrics}

    # ── 分層診斷（沿用跟未修版本一模一樣的 test set 切分方式） ────────────────
    test_multi, test_single = split_by_session_size(df_test)
    logger.info(f"test set: multi-row rows={len(test_multi)} singleton rows={len(test_single)}")

    for name, ModelCls in [("LSTM_masked", LSTMDetectorMasked),
                            ("Transformer_masked", TransformerDetectorMasked)]:
        model = ModelCls(cfg, vocab_sizes)
        model.load_state_dict(torch.load(str(MASKED_DIR / f"{name}_best.pt"), map_location="cpu"))
        model.to(cfg.device)
        multi_m = eval_seq_model(model, test_multi, cfg)
        single_m = eval_seq_model(model, test_single, cfg)
        results[name]["multi_row_sessions"] = multi_m
        results[name]["singleton_sessions"] = single_m
        logger.info(f"[{name}] multi f1_macro={multi_m['f1_macro']:.4f} (n={multi_m['n_examples']}) | "
                    f"singleton f1_macro={single_m['f1_macro']:.4f} (n={single_m['n_examples']})")

    # ── RandomForest 對照（沿用之前跑出來的邏輯，重新 fit 一次） ───────────────
    df_train_raw, _df_val_raw, df_test_raw = load_raw_splits(cfg)
    rf_multi, rf_single = split_by_session_size(df_test_raw)
    rf = RandomForestBaseline(n_estimators=200, max_depth=20, seed=cfg.seed)
    rf.fit(df_train_raw, label_col="label", attack_types=cfg.attack_types)
    rf_multi_m = rf.evaluate(rf_multi, label_col="label", attack_types=cfg.attack_types)
    rf_single_m = rf.evaluate(rf_single, label_col="label", attack_types=cfg.attack_types)
    rf_multi_m.pop("report", None)
    rf_single_m.pop("report", None)
    rf_multi_m["n_examples"] = len(rf_multi)
    rf_single_m["n_examples"] = len(rf_single)
    results["RandomForest"] = {"multi_row_sessions": rf_multi_m, "singleton_sessions": rf_single_m}
    logger.info(f"[RandomForest] multi f1_macro={rf_multi_m['f1_macro']:.4f} | "
                f"singleton f1_macro={rf_single_m['f1_macro']:.4f}")

    out_path = DIAG_DIR / "masked_vs_rf_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"→ {out_path}")
    logger.info("完成。")


if __name__ == "__main__":
    main()
