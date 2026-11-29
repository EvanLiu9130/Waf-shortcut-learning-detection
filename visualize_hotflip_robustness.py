"""
生成 HotFlip robustness 圖，存至 outputs/fixed_v2/hotflip_robustness.png

4 個分組：
  Before (Attack F1)  |  Under Attack (Attack F1)  ||  AdvTrain Standard (F1 Macro)  |  AdvTrain Robust (F1 Macro)
垂直虛線區隔「攻擊階段」與「對抗訓練階段」。
"""
import json, math, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SAVE_DIR = Path("outputs/fixed_v2")
MODELS   = ["LSTM", "Transformer", "GNN"]
COLORS   = {"LSTM": "#4C72B0", "Transformer": "#DD8452", "GNN": "#55A868"}
DPI      = 300


def load(path):
    text = Path(path).read_text(encoding="utf-8")
    text = re.sub(r'\bNaN\b', '"NaN"', text)
    d = json.loads(text)
    def _fix(obj):
        if isinstance(obj, dict): return {k: _fix(v) for k, v in obj.items()}
        if isinstance(obj, list): return [_fix(v) for v in obj]
        if obj == "NaN": return float("nan")
        return obj
    return _fix(d)

def safe(v):
    if v is None: return float("nan")
    try:
        f = float(v)
        return float("nan") if math.isnan(f) else f
    except: return float("nan")


def main():
    data_c = load(SAVE_DIR / "results_C.json")["C"]

    categories = [
        "Before\n(Attack F1)",
        "Under Attack\n(Attack F1)",
        "AdvTrain\nStandard F1",
        "AdvTrain\nRobust F1",
    ]

    x = np.arange(len(categories))
    n = len(MODELS)
    w = 0.22

    fig, ax = plt.subplots(figsize=(10, 5))

    for mi, m in enumerate(MODELS):
        md     = data_c[m]
        before = md["before"]
        after  = md["after"]

        vals = [
            safe(before["standard"]["attack_f1"]),           # 0.990 / 0.995 / 1.000
            safe(before["fgsm"]["robust_attack_f1"]),        # 0.445 / 0.493 / 0.832
            safe(after["standard"]["f1_macro"]),             # 0.896 / 0.388 / 0.899
            safe(after["pgd"]["robust_f1"]),                 # 0.603 / 0.238 / 0.019
        ]

        offset = (mi - n / 2 + 0.5) * w
        bars = ax.bar(x + offset, [v if not math.isnan(v) else 0 for v in vals],
                      width=w, color=COLORS[m], label=m, alpha=0.88)

        for bar, val in zip(bars, vals):
            if not math.isnan(val):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.012,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=7.5,
                        fontweight="bold" if val < 0.1 else "normal")

    # 垂直虛線區隔兩個階段
    ax.axvline(1.5, color="gray", linestyle="--", linewidth=1.0)
    ax.text(1.55, 1.06, "adversarial training →", fontsize=8, color="gray")

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.13)
    ax.set_title("Direction C — Adversarial Robustness (HotFlip / FGSM)")
    ax.legend(loc="upper right")
    ax.axhline(0, color="black", linewidth=0.5)

    plt.tight_layout()
    out = SAVE_DIR / "hotflip_robustness.png"
    plt.savefig(out, dpi=DPI)
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
