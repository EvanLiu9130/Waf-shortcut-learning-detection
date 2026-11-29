"""
Direction D Confusion Matrix at Best Threshold

每個樣本的判斷邏輯：
  confidence >= best_threshold → 預測為 argmax known class
  confidence <  best_threshold → 標記為 "Rejected"

Rows = true class (NORMAL / SQLi / Bot / LFI / XSS / CmdInj / Scanner)
Cols = predicted outcome (NORMAL / SQLi / Bot / LFI / Rejected)

生成：
  outputs/fixed_v2/cm_D_LSTM.png
  outputs/fixed_v2/cm_D_Transformer.png
  outputs/fixed_v2/cm_D_GNN.png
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


def plot_cm_d(conf_matrix, row_labels, col_labels, title, save_path):
    """Row-normalized confusion matrix，最後一欄為 Rejected。"""
    row_sums = conf_matrix.sum(axis=1, keepdims=True)
    cm_norm  = np.where(row_sums > 0, conf_matrix / row_sums, 0.0)

    n_rows, n_cols = cm_norm.shape
    fig, ax = plt.subplots(figsize=(n_cols * 1.3 + 1.5, n_rows * 1.0 + 1.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax, label="Recall (row-normalized)")

    ax.set_xticks(range(n_cols)); ax.set_xticklabels(col_labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(n_rows)); ax.set_yticklabels(row_labels, fontsize=9)
    ax.set_xlabel("Predicted Outcome", fontsize=10)
    ax.set_ylabel("True Class", fontsize=10)
    ax.set_title(title, fontsize=11)

    # 分隔線：known / open-set 區域
    known_count = sum(1 for r in row_labels if r not in ("XSS", "Cmd_Inj", "Scanner"))
    ax.axhline(known_count - 0.5, color="red", linewidth=1.2, linestyle="--")
    ax.text(n_cols - 0.45, known_count - 0.55, "↑ known   ↓ open-set",
            ha="right", va="bottom", fontsize=7, color="red")

    # 數值標註
    for i in range(n_rows):
        for j in range(n_cols):
            val   = cm_norm[i, j]
            count = conf_matrix[i, j]
            if row_sums[i, 0] == 0: continue
            text  = f"{val:.2f}\n({count})"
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

    # 載入 best_threshold 和 temperature 從 results_D.json
    results_d = json.loads((SAVE_DIR / "results_D.json").read_text(encoding="utf-8"))["D"]

    logger.info("Loading data...")
    df_train, df_val, df_test_main, prep = prepare_data(cfg)
    vocab_sizes = prep.vocab_sizes(); cfg.vocab_sizes = vocab_sizes
    df_train_d, df_val_d, df_test_d = prepare_data_direction_d(cfg, prep)

    known_ids = np.array([cfg.label2id[t] for t in cfg.dir_d_train_types])
    open_ids  = np.array([cfg.label2id[t] for t in cfg.dir_d_open_types])
    all_ids   = np.concatenate([known_ids, open_ids])

    # Row labels（known 在上，open-set 在下）
    id2label  = {v: k for k, v in cfg.label2id.items()}
    short     = {"Command_Injection": "Cmd_Inj"}
    def shorten(name): return short.get(name, name)
    row_labels = [shorten(id2label[i]) for i in sorted(known_ids)] + \
                 [shorten(id2label[i]) for i in sorted(open_ids)]

    # Col labels：known classes + Rejected
    col_labels = [shorten(id2label[i]) for i in sorted(known_ids)] + ["Rejected"]
    n_cols = len(col_labels)
    n_rows = len(row_labels)
    # col index map: known_id → col position, Rejected → last col
    known_sorted = sorted(known_ids.tolist())
    col_map = {kid: ci for ci, kid in enumerate(known_sorted)}
    rejected_col = len(known_sorted)

    for name in ["LSTM", "Transformer", "GNN"]:
        is_gnn = (name == "GNN")
        logger.info(f"Processing {name}...")

        # 載入模型
        ckpt = CKPT_DIR / f"D_{name}_best.pt"
        if name == "LSTM":          model = LSTMDetector(cfg, vocab_sizes)
        elif name == "Transformer": model = TransformerDetector(cfg, vocab_sizes)
        else:                       model = GNNDetector(cfg, vocab_sizes)
        model.load_state_dict(torch.load(ckpt, map_location=cfg.device))
        model.to(cfg.device); model.eval()

        # Temperature Scaling
        if is_gnn:
            _, val_l, test_l = make_gnn_loaders(df_train_d, df_val_d, df_test_d, cfg)
        else:
            _, val_l, test_l = make_seq_loaders(df_train_d, df_val_d, df_test_d, cfg)

        T_val = float(results_d[name].get("temperature", 1.0))
        scaler = TemperatureScaler(init_T=T_val)

        best_thr = float(results_d[name]["best_threshold"])
        logger.info(f"  T={T_val:.4f}  best_threshold={best_thr:.3f}")

        # 收集 predictions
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
        probs      = torch.softmax(logits_all, dim=-1).numpy()
        confidence = probs.max(axis=1)
        preds      = probs.argmax(axis=1)

        # 只保留 known + open-set 樣本
        mask = np.isin(labels_all, all_ids)
        labels_all = labels_all[mask]
        confidence = confidence[mask]
        preds      = preds[mask]

        # 套用 threshold → outcome
        # outcome: col index (known class prediction or rejected)
        outcome = np.where(confidence < best_thr, rejected_col, np.array([col_map.get(p, rejected_col) for p in preds]))

        # 建 confusion matrix
        # row order: sorted known_ids + sorted open_ids
        row_order = sorted(known_ids.tolist()) + sorted(open_ids.tolist())
        cm = np.zeros((n_rows, n_cols), dtype=int)
        for ri, true_id in enumerate(row_order):
            mask_row = (labels_all == true_id)
            for ci in range(n_cols):
                cm[ri, ci] = (outcome[mask_row] == ci).sum()

        plot_cm_d(
            cm, row_labels, col_labels,
            title=f"Direction D — {name} at threshold={best_thr:.3f}",
            save_path=SAVE_DIR / f"cm_D_{name}.png",
        )

    logger.info("Done. 3 Direction D confusion matrices saved.")


if __name__ == "__main__":
    main()
