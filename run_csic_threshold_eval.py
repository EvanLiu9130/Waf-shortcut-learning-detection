"""
CSIC threshold 選擇：在 validation split 上挑選最大化 attack F1 的門檻，
再套用到 test split 重報一次 F1（並繪製 PR curve）。

背景（老師建議，2026-09-04）：
  outputs/csic/results_A_full_metrics.json 顯示 LSTM/Transformer 的 PR-AUC 已達
  0.85–0.86，但預設 argmax（等同 threshold=0.5）算出的 attack_f1 只有 0.52/0.54 —
  代表門檻沒選對，不是模型本身鑑別力差。做法：
    1. 用已訓練好的 checkpoint 對 validation split 跑推論，取得攻擊類別機率。
    2. 用 sklearn precision_recall_curve 在 validation 上掃描門檻，選出使
       attack F1 最大的門檻（完全不碰 test set，方法上站得住腳）。
    3. 用該門檻對 test split 重新算一次 F1，與 threshold=0.5 的結果並列比較。
    4. 另外畫出 test set 的 PR curve（含 AP 分數與挑選出的操作點），可直接放論文。

不重新訓練，沿用 outputs/csic/csic_{LSTM,Transformer,GNN}_best.pt。
輸出：
  outputs/csic/results_A_threshold_tuned.json
  outputs/csic/pr_curve_<model>.png （3 張）
  outputs/csic/pr_curve_combined.png （3 模型疊圖）
"""
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import precision_recall_curve, average_precision_score

from run_csic_experiment import (
    CSIC_OUT_DIR, _make_csic_config, set_seed,
    prepare_csic_data, _seq_loaders, _gnn_loaders,
)
from models import LSTMDetector, GNNDetector, TransformerDetector
from evaluate import compute_metrics, select_best_threshold

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

COLORS = {"LSTM": "#C0392B", "Transformer": "#8E44AD", "GNN": "#1A5276"}


@torch.no_grad()
def _collect_logits(model, loader, cfg, is_gnn):
    model.eval()
    all_logits, all_labels = [], []
    for batch in loader:
        if is_gnn:
            d = batch.to(cfg.device)
            logits = model(d.x_cont, d.x_cat, d.edge_index, d.batch)
            labels = d.y
        else:
            x_cont, x_cat, labels = [t.to(cfg.device) for t in batch]
            logits = model(x_cont, x_cat)
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())
    return torch.cat(all_logits), torch.cat(all_labels)


def _plot_pr_curve(ax, name, y_test, probs_test_pos, best_threshold, test_at_best):
    precisions, recalls, thresholds = precision_recall_curve(y_test, probs_test_pos)
    ap = average_precision_score(y_test, probs_test_pos)
    ax.plot(recalls, precisions, color=COLORS[name], linewidth=2,
            label=f"{name} (AP={ap:.3f})")
    ax.scatter([test_at_best["recall_pos"]], [test_at_best["precision_pos"]],
               color=COLORS[name], marker="*", s=160, zorder=5,
               label=f"tuned thr={best_threshold:.3f}")
    ax.set_xlabel("Recall (attack)")
    ax.set_ylabel("Precision (attack)")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, 1.05)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title(f"CSIC 2010 — PR Curve ({name})")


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
    fig_combined, ax_combined = plt.subplots(figsize=(6, 5))
    fig_each, axes_each = plt.subplots(1, 3, figsize=(16, 5))

    for i, (name, (model, is_gnn)) in enumerate(architectures.items()):
        ckpt_path = Path(CSIC_OUT_DIR) / f"csic_{name}_best.pt"
        if not ckpt_path.exists():
            logger.error(f"找不到 {ckpt_path}，跳過 {name}")
            continue

        model.load_state_dict(torch.load(ckpt_path, map_location=cfg.device))
        model.to(cfg.device)

        if is_gnn:
            _, val_l, test_l = _gnn_loaders(df_train, df_val, df_test, cfg)
        else:
            _, val_l, test_l = _seq_loaders(df_train, df_val, df_test, cfg)

        val_logits, val_labels = _collect_logits(model, val_l, cfg, is_gnn)
        test_logits, test_labels = _collect_logits(model, test_l, cfg, is_gnn)

        val_probs_pos = torch.softmax(val_logits, dim=-1)[:, 1].numpy()
        val_y_bin = val_labels.numpy()

        best_threshold, sel_info = select_best_threshold(val_probs_pos, val_y_bin)

        metrics_default = compute_metrics(test_logits, test_labels, cfg.num_classes)
        metrics_tuned = compute_metrics(
            test_logits, test_labels, cfg.num_classes, threshold=best_threshold
        )

        test_probs_pos = torch.softmax(test_logits, dim=-1)[:, 1].numpy()
        test_y_bin = test_labels.numpy()
        # 用 attack-class 專屬 precision/recall（而非 macro）標出 PR curve 上的操作點
        preds_at_best = (test_probs_pos >= best_threshold).astype(int)
        tp = int(((preds_at_best == 1) & (test_y_bin == 1)).sum())
        fp = int(((preds_at_best == 1) & (test_y_bin == 0)).sum())
        fn = int(((preds_at_best == 0) & (test_y_bin == 1)).sum())
        test_at_best = {
            "precision_pos": tp / (tp + fp) if (tp + fp) > 0 else 0.0,
            "recall_pos":    tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        }

        results[name] = {
            "threshold_selection": sel_info,   # 在 validation split 上選出的門檻與對應指標
            "test_default_thr0.5": metrics_default,
            "test_tuned_threshold": metrics_tuned,
            "delta_attack_f1": metrics_tuned["attack_f1"] - metrics_default["attack_f1"],
            "delta_f1_macro":  metrics_tuned["f1_macro"] - metrics_default["f1_macro"],
        }

        logger.info(
            f"[{name}] val-selected threshold={best_threshold:.4f}  "
            f"attack_f1: default={metrics_default['attack_f1']:.4f} -> "
            f"tuned={metrics_tuned['attack_f1']:.4f}  "
            f"(f1_macro: {metrics_default['f1_macro']:.4f} -> {metrics_tuned['f1_macro']:.4f})"
        )

        _plot_pr_curve(ax_combined, name, test_y_bin, test_probs_pos, best_threshold, test_at_best)
        _plot_pr_curve(axes_each[i], name, test_y_bin, test_probs_pos, best_threshold, test_at_best)

    ax_combined.set_title("CSIC 2010 — PR Curve (test split, threshold tuned on val)")
    fig_combined.tight_layout()
    combined_path = Path(CSIC_OUT_DIR) / "pr_curve_combined.png"
    fig_combined.savefig(combined_path, dpi=150)
    plt.close(fig_combined)
    logger.info(f"Saved: {combined_path}")

    fig_each.tight_layout()
    each_path = Path(CSIC_OUT_DIR) / "pr_curve_each.png"
    fig_each.savefig(each_path, dpi=150)
    plt.close(fig_each)
    logger.info(f"Saved: {each_path}")

    out_path = Path(CSIC_OUT_DIR) / "results_A_threshold_tuned.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    logger.info(f"門檻調校結果已存 -> {out_path}")

    # 文字摘要，方便貼進論文/回信老師
    lines = [
        "=" * 78,
        "CSIC 2010 — Validation-split threshold tuning -> Test F1 (再報一次)",
        "=" * 78,
        f"{'模型':<14}{'val-thr':>10}{'F1@0.5':>10}{'F1@tuned':>10}{'ΔF1':>8}"
        f"{'attackF1@0.5':>14}{'attackF1@tuned':>16}",
        "-" * 78,
    ]
    for name in ["LSTM", "Transformer", "GNN"]:
        if name not in results:
            continue
        r = results[name]
        lines.append(
            f"{name:<14}{r['threshold_selection']['threshold']:>10.4f}"
            f"{r['test_default_thr0.5']['f1_macro']:>10.4f}"
            f"{r['test_tuned_threshold']['f1_macro']:>10.4f}"
            f"{r['delta_f1_macro']:>+8.4f}"
            f"{r['test_default_thr0.5']['attack_f1']:>14.4f}"
            f"{r['test_tuned_threshold']['attack_f1']:>16.4f}"
        )
    lines += [
        "-" * 78,
        "門檻挑選方式：在 validation split 上以 sklearn precision_recall_curve 掃描，",
        "取使 attack-class F1 最大的門檻；未使用 test set，故不構成資料洩漏。",
        "=" * 78,
    ]
    summary = "\n".join(lines)
    print(summary)
    summary_path = Path(CSIC_OUT_DIR) / "threshold_tuning_summary.txt"
    summary_path.write_text(summary, encoding="utf-8")
    logger.info(f"摘要已存 -> {summary_path}")


if __name__ == "__main__":
    main()
