"""
Direction D — Binary 2×2 Confusion Matrix (Known vs. Unknown)

At best_threshold:
  confidence >= threshold → Accepted (treated as Known)
  confidence <  threshold → Rejected

Rows: Known / Unknown (true class)
Cols: Accepted / Rejected (predicted outcome)

TP = Unknown correctly Rejected
TN = Known correctly Accepted
FP = Known incorrectly Rejected
FN = Unknown incorrectly Accepted

生成：
  outputs/fixed_v2/cm_D_binary_LSTM.png
  outputs/fixed_v2/cm_D_binary_Transformer.png
  outputs/fixed_v2/cm_D_binary_GNN.png
"""
import json, logging, random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from config import Config
from data.preprocess import load_owasp, load_kaggle, extract_features, clean, DataPreprocessor
from models import LSTMDetector, TransformerDetector, GNNDetector
from temperature_scaling import TemperatureScaler
from run_experiments_fixed import balance_fixed, make_seq_loaders, make_gnn_loaders

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SAVE_DIR = Path("outputs/fixed_v2")
CKPT_DIR = Path("outputs/fixed")


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def prepare_data(cfg):
    df_owasp = load_owasp(cfg.owasp_path)
    df_nginx  = load_kaggle(cfg.nginx_path)
    df = pd.concat([extract_features(df_owasp), extract_features(df_nginx)], ignore_index=True)
    df = clean(df)
    df = balance_fixed(df, seed=cfg.seed)
    df_train, df_tmp = train_test_split(df, test_size=cfg.val_ratio + cfg.test_ratio,
                                        random_state=cfg.seed, stratify=df["label"])
    test_frac = cfg.test_ratio / (cfg.val_ratio + cfg.test_ratio)
    df_val, df_test = train_test_split(df_tmp, test_size=test_frac,
                                       random_state=cfg.seed, stratify=df_tmp["label"])
    prep = DataPreprocessor(cfg)
    df_train = prep.fit_transform(df_train)
    df_val   = prep.transform(df_val)
    df_test  = prep.transform(df_test)
    return df_train, df_val, df_test, prep


def prepare_data_direction_d(cfg, prep):
    df_owasp = load_owasp(cfg.owasp_path)
    df_nginx  = load_kaggle(cfg.nginx_path)
    df = pd.concat([extract_features(df_owasp), extract_features(df_nginx)], ignore_index=True)
    df = clean(df)
    all_relevant = set(cfg.dir_d_train_types) | set(cfg.dir_d_open_types)
    df = df[df["label"].isin(all_relevant)].copy()
    df_trainval, df_test = train_test_split(
        df, test_size=cfg.test_ratio, random_state=cfg.seed, stratify=df["label"]
    )
    df_known = df_trainval[df_trainval["label"].isin(cfg.dir_d_train_types)].copy()
    df_known_bal = balance_fixed(df_known, seed=cfg.seed)
    val_frac = cfg.val_ratio / (1 - cfg.test_ratio)
    df_train_d, df_val_d = train_test_split(
        df_known_bal, test_size=val_frac, random_state=cfg.seed, stratify=df_known_bal["label"]
    )
    df_train_d = prep.transform(df_train_d.reset_index(drop=True))
    df_val_d   = prep.transform(df_val_d.reset_index(drop=True))
    df_test    = prep.transform(df_test.reset_index(drop=True))
    return df_train_d, df_val_d, df_test


def plot_binary_cm(tn, fp, fn, tp, model_name, threshold, save_path):
    total_known   = tn + fp
    total_unknown = fn + tp

    cm = np.array([[tn, fp], [fn, tp]])
    # row-normalize
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm  = cm / row_sums

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks([0, 1]); ax.set_xticklabels(["Accepted", "Rejected"], fontsize=11)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Known", "Unknown"], fontsize=11)
    ax.set_xlabel("Predicted Outcome", fontsize=11)
    ax.set_ylabel("True Class", fontsize=11)
    ax.set_title(f"Direction D — {model_name}\n(threshold = {threshold:.3f})", fontsize=11)

    labels = [
        [f"TN\n{tn:,}\n({cm_norm[0,0]:.2%})", f"FP\n{fp:,}\n({cm_norm[0,1]:.2%})"],
        [f"FN\n{fn:,}\n({cm_norm[1,0]:.2%})", f"TP\n{tp:,}\n({cm_norm[1,1]:.2%})"],
    ]
    for i in range(2):
        for j in range(2):
            color = "white" if cm_norm[i, j] > 0.55 else "black"
            ax.text(j, i, labels[i][j], ha="center", va="center",
                    fontsize=10, color=color, fontweight="bold")

    # 統計資訊
    tpr = tp / max(total_unknown, 1)
    tnr = tn / max(total_known, 1)
    fpr = fp / max(total_known, 1)
    fnr = fn / max(total_unknown, 1)
    fig.text(0.5, -0.04,
             f"TPR(Recall)={tpr:.3f}  TNR={tnr:.3f}  FPR={fpr:.3f}  FNR={fnr:.3f}",
             ha="center", fontsize=9, color="#444")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {save_path}  TP={tp} TN={tn} FP={fp} FN={fn}")


def main():
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    cfg = Config()
    cfg.owasp_path = "data/raw/owasp_v2.csv"
    cfg.output_dir = str(SAVE_DIR)
    set_seed(cfg.seed)

    results_d = json.loads((SAVE_DIR / "results_D.json").read_text(encoding="utf-8"))["D"]

    logger.info("Loading data...")
    df_train, df_val, df_test_main, prep = prepare_data(cfg)
    vocab_sizes = prep.vocab_sizes(); cfg.vocab_sizes = vocab_sizes
    df_train_d, df_val_d, df_test_d = prepare_data_direction_d(cfg, prep)

    known_ids = np.array([cfg.label2id[t] for t in cfg.dir_d_train_types])
    open_ids  = np.array([cfg.label2id[t] for t in cfg.dir_d_open_types])
    all_ids   = np.concatenate([known_ids, open_ids])

    for name in ["LSTM", "Transformer", "GNN"]:
        is_gnn = (name == "GNN")
        logger.info(f"Processing {name}...")

        ckpt = CKPT_DIR / f"D_{name}_best.pt"
        if name == "LSTM":          model = LSTMDetector(cfg, vocab_sizes)
        elif name == "Transformer": model = TransformerDetector(cfg, vocab_sizes)
        else:                       model = GNNDetector(cfg, vocab_sizes)
        model.load_state_dict(torch.load(ckpt, map_location=cfg.device))
        model.to(cfg.device); model.eval()

        if is_gnn:
            _, val_l, test_l = make_gnn_loaders(df_train_d, df_val_d, df_test_d, cfg)
        else:
            _, val_l, test_l = make_seq_loaders(df_train_d, df_val_d, df_test_d, cfg)

        T_val = float(results_d[name].get("temperature", 1.0))
        scaler = TemperatureScaler(init_T=T_val)
        best_thr = float(results_d[name]["best_threshold"])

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

        logits_all = torch.cat(all_logits)
        labels_all = torch.cat(all_labels).numpy()
        confidence = torch.softmax(logits_all, dim=-1).max(dim=-1).values.numpy()

        # 只保留 known + open-set 樣本
        mask       = np.isin(labels_all, all_ids)
        labels_all = labels_all[mask]
        confidence = confidence[mask]

        is_known   = np.isin(labels_all, known_ids)
        is_unknown = np.isin(labels_all, open_ids)
        rejected   = confidence < best_thr

        tn = int(( is_known & ~rejected).sum())   # Known + Accepted
        fp = int(( is_known &  rejected).sum())   # Known + Rejected (wrong)
        fn = int((is_unknown & ~rejected).sum())  # Unknown + Accepted (leaked)
        tp = int((is_unknown &  rejected).sum())  # Unknown + Rejected (correct)

        plot_binary_cm(tn, fp, fn, tp, name, best_thr,
                       save_path=SAVE_DIR / f"cm_D_binary_{name}.png")

    logger.info("Done.")


if __name__ == "__main__":
    main()
