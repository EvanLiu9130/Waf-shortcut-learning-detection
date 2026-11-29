"""
診斷用：拆解 Direction D 的 open-set AUROC，依「未知類別」（XSS / Command_Injection / Scanner）
個別計算 binary AUROC（known vs 該類別），檢驗 GNN 的整體崩潰（AUROC=0.5103）
是否集中在特定未知類別（例如 XSS）身上，還是三類別一致低。

不重新訓練，載入 outputs/fixed/D_*_best.pt，沿用 run_eval_v2.py 的
prepare_data_direction_d / eval_direction_d_calibrated 邏輯，只是把
mask_open 依 label 拆開後分別算 AUROC。

用法：
  python run_eval_direction_d_perclass.py
"""
import json
import logging
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from config import Config
from data.preprocess import DataPreprocessor
from run_eval_v2 import (
    prepare_data, prepare_data_direction_d, make_seq_loaders, make_gnn_loaders,
    set_seed, MODELS,
)
from temperature_scaling import TemperatureScaler
from models import LSTMDetector, GNNDetector, TransformerDetector

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    cfg = Config()
    cfg.owasp_path = "data/raw/owasp_v2.csv"
    cfg.output_dir = "outputs/validation"
    set_seed(cfg.seed)

    logger.info("Loading data (Direction A split, to fit the shared preprocessor)...")
    _, _, _, prep = prepare_data(cfg)
    vocab_sizes = prep.vocab_sizes()
    cfg.vocab_sizes = vocab_sizes

    logger.info("Loading Direction D split...")
    df_train_d, df_val_d, df_test_d = prepare_data_direction_d(cfg, prep)

    known_ids = np.array([cfg.label2id[t] for t in cfg.dir_d_train_types])
    open_ids_by_class = {t: cfg.label2id[t] for t in cfg.dir_d_open_types}

    results = {}
    for name in MODELS:
        is_gnn = (name == "GNN")
        ckpt = Path("outputs/fixed") / f"D_{name}_best.pt"
        if not ckpt.exists():
            logger.warning(f"找不到 {ckpt}，跳過")
            continue

        if name == "LSTM":
            model = LSTMDetector(cfg, vocab_sizes)
        elif name == "Transformer":
            model = TransformerDetector(cfg, vocab_sizes)
        else:
            model = GNNDetector(cfg, vocab_sizes)

        model.load_state_dict(torch.load(ckpt, map_location=cfg.device))
        model.to(cfg.device)
        model.eval()

        if is_gnn:
            _, val_l, test_l = make_gnn_loaders(df_train_d, df_val_d, df_test_d, cfg)
        else:
            _, val_l, test_l = make_seq_loaders(df_train_d, df_val_d, df_test_d, cfg)

        scaler = TemperatureScaler()
        val_logits, val_labels = scaler.collect_val_logits(model, val_l, cfg, is_gnn=is_gnn)
        scaler.fit(val_logits, val_labels)
        T = float(scaler.temperature.clamp(min=0.01).item())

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

        per_class = {}
        for cls_name, cls_id in open_ids_by_class.items():
            mask_cls = all_labels == cls_id
            n_cls = int(mask_cls.sum())
            if n_cls == 0 or not mask_known.any():
                per_class[cls_name] = {"n": n_cls, "auroc": None}
                continue
            mask_eval = mask_known | mask_cls
            binary = mask_cls[mask_eval].astype(int)
            try:
                auroc = float(roc_auc_score(binary, 1.0 - confidence[mask_eval]))
            except ValueError:
                auroc = None
            per_class[cls_name] = {"n": n_cls, "auroc": auroc}

        results[name] = {"temperature": T, "per_open_class_auroc": per_class}
        logger.info(f"\n[{name}] T={T:.4f}")
        for cls_name, v in per_class.items():
            logger.info(f"   {cls_name:20s} n={v['n']:6d}  AUROC={v['auroc']}")

    out_path = Path(cfg.output_dir) / "direction_d_perclass_auroc.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    logger.info(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
