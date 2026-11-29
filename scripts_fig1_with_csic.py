"""
Regenerate Fig. 1 (Direction A) to add a 4th bar series: CSIC 2010 cross-dataset
F1 Macro, alongside the existing F1 Macro / Attack F1 / Attack FNR bars.
Output overwrites the image used as Fig. 1 in the ICCE v5 manuscript.
"""
import json
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS = ["LSTM", "Transformer", "GNN"]


def load(path):
    text = Path(path).read_text(encoding="utf-8")
    text = re.sub(r'\bNaN\b', '"NaN"', text)
    d = json.loads(text)
    def _fix(obj):
        if isinstance(obj, dict):
            return {k: _fix(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_fix(v) for v in obj]
        if obj == "NaN":
            return float("nan")
        return obj
    return _fix(d)


def safe(v, default=float("nan")):
    if v is None:
        return default
    try:
        f = float(v)
        return default if math.isnan(f) else f
    except (TypeError, ValueError):
        return default


def main():
    main_a = load("outputs/fixed_v2/results_A.json")["A"]
    csic_a = load("outputs/csic/results_A.json")["A"]

    f1_macros = [safe(main_a[m]["f1_macro"]) for m in MODELS]
    atk_f1s   = [safe(main_a[m]["attack_f1"]) for m in MODELS]
    atk_fnrs  = [safe(main_a[m].get("attack_fnr")) for m in MODELS]
    csic_f1s  = [safe(csic_a[m]["f1_macro"]) for m in MODELS]

    x = np.arange(len(MODELS))
    w = 0.2
    fig, ax = plt.subplots(figsize=(7.5, 4))
    b1 = ax.bar(x - 1.5*w, f1_macros, width=w, color="#95a5a6", label="F1 Macro (incl. NORMAL)", alpha=0.9)
    b2 = ax.bar(x - 0.5*w, atk_f1s,   width=w, color="#e74c3c", label="Attack F1 (binary, excl. NORMAL)", alpha=0.9)
    b3 = ax.bar(x + 0.5*w, atk_fnrs,  width=w, color="#3498db", label="Attack FNR (binary, lower is better)", alpha=0.9)
    b4 = ax.bar(x + 1.5*w, csic_f1s,  width=w, color="#8e44ad", label="CSIC 2010 F1 Macro (cross-dataset)", alpha=0.9)

    for bars, vals, color, bold in [
        (b1, f1_macros, "black", False),
        (b2, atk_f1s, "#c0392b", True),
        (b3, atk_fnrs, "#1f618d", True),
        (b4, csic_f1s, "#6c3483", True),
    ]:
        for bar, val in zip(bars, vals):
            if not math.isnan(val):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=7.5,
                        color=color, fontweight=("bold" if bold else "normal"))

    ax.set_xticks(x)
    ax.set_xticklabels(MODELS)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.12)
    ax.set_title("Direction A — Baseline Performance, incl. CSIC 2010 Cross-Dataset Check")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    ax.axhline(0, color="black", linewidth=0.5)
    plt.tight_layout()

    out = Path("outputs/fig1_with_csic.png")
    plt.savefig(out, dpi=300)
    plt.close()
    print("Saved:", out, "size:", plt.imread(out).shape)


if __name__ == "__main__":
    main()
