"""
White-box vs Black-box Attack F1 degradation 圖表（對應論文 Table III / Fig. 5）。

讀取 outputs/fixed/results_C_blackbox.json，輸出：
  outputs/fixed/fig5_whitebox_vs_blackbox.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SAVE_DIR = Path("outputs/fixed")
MODELS = ["LSTM", "Transformer", "GNN"]
COLORS = {"LSTM": "#4C72B0", "Transformer": "#DD8452", "GNN": "#55A868"}


def main():
    data = json.loads((SAVE_DIR / "results_C_blackbox.json").read_text(encoding="utf-8"))

    standard = [data[m]["standard"]["attack_f1"] for m in MODELS]
    whitebox = [data[m]["pgd"]["robust_attack_f1"] for m in MODELS]
    blackbox = [data[m]["blackbox"]["robust_attack_f1"] for m in MODELS]

    x = np.arange(len(MODELS))
    w = 0.25

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - w, standard, width=w, color="#95a5a6", label="Standard (no attack)", alpha=0.9)
    ax.bar(x, whitebox, width=w, color="#c0392b", label="White-box (PGD)", alpha=0.9)
    ax.bar(x + w, blackbox, width=w, color="#2980b9", label="Black-box (random)", alpha=0.9)

    for i, m in enumerate(MODELS):
        for xi, v in zip([x[i] - w, x[i], x[i] + w], [standard[i], whitebox[i], blackbox[i]]):
            ax.text(xi, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(MODELS)
    ax.set_ylabel("Attack F1 (binary)")
    ax.set_ylim(0, 1.15)
    ax.set_title("Direction C: White-box vs. Black-box Adversarial Degradation")
    ax.legend(loc="lower left", framealpha=0.9)
    ax.axhline(0, color="black", linewidth=0.5)

    plt.tight_layout()
    out_path = SAVE_DIR / "fig5_whitebox_vs_blackbox.png"
    plt.savefig(out_path, dpi=300)
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
