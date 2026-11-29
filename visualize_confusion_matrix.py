"""
Confusion Matrix 視覺化

生成：
  outputs/fixed_v2/cm_A_LSTM.png
  outputs/fixed_v2/cm_A_Transformer.png
  outputs/fixed_v2/cm_A_GNN.png
  outputs/fixed_v2/cm_C_LSTM_standard.png
  outputs/fixed_v2/cm_C_LSTM_fgsm.png      (adversarial → 顯示攻擊如何讓模型誤判)
"""
import json
import logging
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from config import Config
from data.preprocess import load_owasp, load_kaggle, extract_features, clean, DataPreprocessor
from models import LSTMDetector, TransformerDetector, GNNDetector
from adversarial import fgsm, fgsm_gnn
from run_experiments_fixed import balance_fixed, make_seq_loaders, make_gnn_loaders

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SAVE_DIR = Path("outputs/fixed_v2")
CKPT_DIR = Path("outputs/fixed")
DISPLAY_LABELS = ["NORMAL", "SQLi", "XSS*", "LFI", "Cmd_Inj", "Bot", "Scanner"]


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


def load_model(name, cfg, vocab_sizes, suffix=""):
    if name == "LSTM":          m = LSTMDetector(cfg, vocab_sizes)
    elif name == "Transformer": m = TransformerDetector(cfg, vocab_sizes)
    else:                       m = GNNDetector(cfg, vocab_sizes)
    ckpt = CKPT_DIR / f"{name}{suffix}_best.pt"
    m.load_state_dict(torch.load(ckpt, map_location=cfg.device))
    m.to(cfg.device); m.eval()
    return m


def collect_preds(model, loader, cfg, is_gnn):
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            if is_gnn:
                d = batch.to(cfg.device)
                logits = model(d.x_cont, d.x_cat, d.edge_index, d.batch)
                labels = d.y
            else:
                x_cont, x_cat, labels = [t.to(cfg.device) for t in batch]
                logits = model(x_cont, x_cat)
            all_preds.append(logits.argmax(dim=-1).cpu())
            all_labels.append(labels.cpu())
    return torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy()


def collect_preds_fgsm(model, loader, cfg, is_gnn):
    all_preds, all_labels = [], []
    for batch in loader:
        if is_gnn:
            d = batch.to(cfg.device)
            x_cont_adv, x_cat_adv = fgsm_gnn(model, d, cfg)
            with torch.no_grad():
                logits = model(x_cont_adv, x_cat_adv, d.edge_index, d.batch)
            labels = d.y
        else:
            x_cont, x_cat, labels = [t.to(cfg.device) for t in batch]
            x_cont_adv, x_cat_adv = fgsm(model, x_cont, x_cat, labels, cfg)
            with torch.no_grad():
                logits = model(x_cont_adv, x_cat_adv)
        all_preds.append(logits.argmax(dim=-1).cpu())
        all_labels.append(labels.cpu())
    return torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy()


def plot_cm(preds, labels, title, save_path, num_classes=7):
    cm = confusion_matrix(labels, preds, labels=list(range(num_classes)))
    # row-normalize (recall per class)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.where(row_sums > 0, cm / row_sums, 0.0)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="Recall (row-normalized)")

    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(DISPLAY_LABELS, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(DISPLAY_LABELS, fontsize=9)
    ax.set_xlabel("Predicted", fontsize=10)
    ax.set_ylabel("True", fontsize=10)
    ax.set_title(title, fontsize=11)

    for i in range(num_classes):
        for j in range(num_classes):
            val = cm_norm[i, j]
            count = cm[i, j]
            if row_sums[i, 0] == 0:
                continue
            text = f"{val:.2f}\n({count})"
            color = "white" if val > 0.55 else "black"
            ax.text(j, i, text, ha="center", va="center", fontsize=7, color=color)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    logger.info(f"Saved: {save_path}")


def main():
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    cfg = Config()
    cfg.owasp_path = "data/raw/owasp_v2.csv"
    cfg.output_dir = str(SAVE_DIR)
    set_seed(cfg.seed)

    logger.info("Loading data...")
    df_train, df_val, df_test, prep = prepare_data(cfg)
    vocab_sizes = prep.vocab_sizes()
    cfg.vocab_sizes = vocab_sizes

    # ── Direction A：3 個模型 ──────────────────────────────────────────────
    logger.info("Direction A confusion matrices...")
    for name in ["LSTM", "Transformer", "GNN"]:
        is_gnn = (name == "GNN")
        model = load_model(name, cfg, vocab_sizes)
        if is_gnn:
            _, _, test_l = make_gnn_loaders(df_train, df_val, df_test, cfg)
        else:
            _, _, test_l = make_seq_loaders(df_train, df_val, df_test, cfg)
        preds, labels = collect_preds(model, test_l, cfg, is_gnn)
        plot_cm(preds, labels,
                title=f"Direction A — {name} (Standard)",
                save_path=SAVE_DIR / f"cm_A_{name}.png")

    # ── Direction C：LSTM standard vs FGSM ────────────────────────────────
    logger.info("Direction C LSTM standard vs FGSM confusion matrices...")
    _, _, test_l = make_seq_loaders(df_train, df_val, df_test, cfg)

    lstm = load_model("LSTM", cfg, vocab_sizes)
    preds_std, labels = collect_preds(lstm, test_l, cfg, is_gnn=False)
    plot_cm(preds_std, labels,
            title="Direction C — LSTM Standard",
            save_path=SAVE_DIR / "cm_C_LSTM_standard.png")

    _, _, test_l = make_seq_loaders(df_train, df_val, df_test, cfg)
    preds_fgsm, labels = collect_preds_fgsm(lstm, test_l, cfg, is_gnn=False)
    plot_cm(preds_fgsm, labels,
            title="Direction C — LSTM under FGSM Attack",
            save_path=SAVE_DIR / "cm_C_LSTM_fgsm.png")

    logger.info("Done. 5 confusion matrices saved.")


if __name__ == "__main__":
    main()
