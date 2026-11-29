"""
補充圖表：MCC (Direction A) + PR-AUC (Direction B)

生成：
  outputs/fixed_v2/A_mcc.png          Direction A MCC bar chart
  outputs/fixed_v2/B_prauc_groups.png  Direction B PR-AUC by feature group
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SAVE_DIR = Path("outputs/fixed_v2")
MODELS = ["LSTM", "Transformer", "GNN"]
COLORS = {"LSTM": "#4C72B0", "Transformer": "#DD8452", "GNN": "#55A868"}


def load(path):
    import re
    text = Path(path).read_text(encoding="utf-8")
    text = re.sub(r'\bNaN\b', '"NaN"', text)
    d = json.loads(text)
    def _fix(obj):
        if isinstance(obj, dict): return {k: _fix(v) for k, v in obj.items()}
        if isinstance(obj, list): return [_fix(v) for v in obj]
        if obj == "NaN": return float("nan")
        return obj
    return _fix(d)


def safe(v, default=float("nan")):
    if v is None: return default
    try:
        f = float(v)
        return default if math.isnan(f) else f
    except (TypeError, ValueError):
        return default


# ── Direction A：MCC ──────────────────────────────────────────────────────

def plot_A_mcc(data_a):
    mccs = [safe(data_a[m]["mcc"]) for m in MODELS]
    x = np.arange(len(MODELS))

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(x, mccs, width=0.5, color=[COLORS[m] for m in MODELS], alpha=0.88)
    for bar, val in zip(bars, mccs):
        if not math.isnan(val):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
                    f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, fontsize=10)
    ax.set_ylabel("Matthews Correlation Coefficient (MCC)", fontsize=10)
    ax.set_ylim(0, 1.08)
    ax.set_title("Direction A — MCC", fontsize=11)
    ax.axhline(0, color="black", linewidth=0.5)
    plt.tight_layout()
    path = SAVE_DIR / "A_mcc.png"
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")
    print(f"  MCC: " + "  ".join(f"{m}={v:.4f}" for m, v in zip(MODELS, mccs)))


# ── Direction B：PR-AUC by feature group ─────────────────────────────────

def plot_B_prauc(data_b):
    groups = ["Full", "Browser-Limited", "Minimal"]
    group_colors = ["#2196F3", "#FF9800", "#9E9E9E"]
    x = np.arange(len(MODELS))
    n_groups = len(groups)
    w = 0.72 / n_groups

    fig, ax = plt.subplots(figsize=(8, 5))
    for gi, grp in enumerate(groups):
        aucs = [safe(data_b[grp][m].get("pr_auc")) for m in MODELS]
        offset = (gi - n_groups/2 + 0.5) * w
        bars = ax.bar(x + offset, [v if not math.isnan(v) else 0 for v in aucs],
                      width=w, color=group_colors[gi], label=grp, alpha=0.85)
        for bar, val in zip(bars, aucs):
            if not math.isnan(val):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, fontsize=10)
    ax.set_ylabel("PR-AUC", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_title("Direction B — PR-AUC by Feature Group", fontsize=11)
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = SAVE_DIR / "B_prauc_groups.png"
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")

    # ΔPR-AUC 衰退
    fig, ax = plt.subplots(figsize=(7, 4))
    w2 = 0.35
    for gi, (compare, offset) in enumerate([("Browser-Limited", -w2/2), ("Minimal", w2/2)]):
        deltas = [
            safe(data_b["Full"][m].get("pr_auc")) - safe(data_b[compare][m].get("pr_auc"))
            for m in MODELS
        ]
        c = "#FF9800" if compare == "Browser-Limited" else "#9E9E9E"
        bars = ax.bar(x + offset, [v if not math.isnan(v) else 0 for v in deltas],
                      width=w2, color=c, label=f"ΔPR-AUC (Full→{compare})", alpha=0.85)
        for bar, val in zip(bars, deltas):
            if not math.isnan(val):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                        f"{val:+.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, fontsize=10)
    ax.set_ylabel("ΔPR-AUC (positive = degradation)", fontsize=10)
    ax.set_title("Direction B — ΔPR-AUC Feature Restriction", fontsize=11)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = SAVE_DIR / "B_prauc_delta.png"
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")


def main():
    r_A = load(SAVE_DIR / "results_A.json")["A"]
    r_B = load(SAVE_DIR / "results_B.json")["B"]
    plot_A_mcc(r_A)
    plot_B_prauc(r_B)
    print("\nDone.")


if __name__ == "__main__":
    main()
