"""
生成 CSIC 對照實驗圖表，存至 outputs/csic/。
  csic/A_f1.png        — CSIC F1 Macro bar chart
  csic/A_auc.png       — CSIC ROC-AUC bar chart
  csic/A_inference.png — CSIC 推論時間 bar chart
  compare_A_csic.png   — Fixed_v2 vs CSIC 比較圖（F1 + AUC）

用法：
  python visualize_csic.py
"""
import json, math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS = ["LSTM", "Transformer", "GNN"]
COLORS_CSIC  = {"LSTM": "#C0392B", "Transformer": "#8E44AD", "GNN": "#1A5276"}
COLORS_MAIN  = {"LSTM": "#6c3483", "Transformer": "#784212", "GNN": "#0e6251"}

CSIC_DIR  = Path("outputs/csic")
MAIN_DIR  = Path("outputs/fixed_v2")
OUT_DIR   = Path("outputs")


def load(path):
    text = Path(path).read_text(encoding="utf-8")
    import re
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
    except (TypeError, ValueError):
        return float("nan")


def annotate(ax, bars, vals, fmt="{:.3f}"):
    for bar, val in zip(bars, vals):
        if not math.isnan(val):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
                    fmt.format(val), ha="center", va="bottom", fontsize=9)


# ── 1. CSIC 單獨圖表 ──────────────────────────────────────────────────────────

def plot_csic_f1(data):
    f1s = [safe(data[m]["f1_macro"]) for m in MODELS]
    x = np.arange(len(MODELS))
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(x, f1s, width=0.5, color=[COLORS_CSIC[m] for m in MODELS])
    ax.set_xticks(x); ax.set_xticklabels(MODELS)
    ax.set_ylabel("F1 Macro")
    ax.set_ylim(0, 1.05)
    ax.set_title("Direction A — F1 Macro (CSIC 2010)")
    annotate(ax, bars, f1s)
    ax.axhline(0, color="black", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(CSIC_DIR / "A_f1.png", dpi=150)
    plt.close()
    print(f"  Saved: {CSIC_DIR / 'A_f1.png'}")


def plot_csic_auc(data):
    aucs = [safe(data[m]["roc_auc"]) for m in MODELS]
    x = np.arange(len(MODELS))
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(x, aucs, width=0.5, color=[COLORS_CSIC[m] for m in MODELS])
    ax.set_xticks(x); ax.set_xticklabels(MODELS)
    ax.set_ylabel("ROC-AUC")
    ax.set_ylim(0, 1.05)
    ax.set_title("Direction A — ROC-AUC (CSIC 2010)")
    annotate(ax, bars, aucs)
    plt.tight_layout()
    plt.savefig(CSIC_DIR / "A_auc.png", dpi=150)
    plt.close()
    print(f"  Saved: {CSIC_DIR / 'A_auc.png'}")


def plot_csic_inference(data):
    times = [safe(data[m]["inference_ms"]) for m in MODELS]
    x = np.arange(len(MODELS))
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(x, times, width=0.5, color=[COLORS_CSIC[m] for m in MODELS])
    ax.set_xticks(x); ax.set_xticklabels(MODELS)
    ax.set_ylabel("Inference Time (ms/req)")
    ax.set_title("Direction A — Inference Time (CSIC 2010)")
    annotate(ax, bars, times, fmt="{:.3f}")
    plt.tight_layout()
    plt.savefig(CSIC_DIR / "A_inference.png", dpi=150)
    plt.close()
    print(f"  Saved: {CSIC_DIR / 'A_inference.png'}")


# ── 2. Fixed_v2 vs CSIC 比較圖 ───────────────────────────────────────────────

def plot_compare_csic(main_data, csic_data):
    x = np.arange(len(MODELS))
    w = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 左：F1 Macro
    ax = axes[0]
    main_f1 = [safe(main_data[m]["f1_macro"]) for m in MODELS]
    csic_f1 = [safe(csic_data[m]["f1_macro"]) for m in MODELS]
    b1 = ax.bar(x - w/2, main_f1, width=w, color="#6c3483", label="Main (Fixed_v2)", alpha=0.9)
    b2 = ax.bar(x + w/2, csic_f1, width=w, color="#C0392B", label="CSIC 2010",       alpha=0.9)
    annotate(ax, b1, main_f1)
    annotate(ax, b2, csic_f1)
    ax.set_xticks(x); ax.set_xticklabels(MODELS)
    ax.set_ylabel("F1 Macro")
    ax.set_ylim(0, 1.1)
    ax.set_title("Direction A — F1 Macro: Main vs CSIC")
    ax.legend()

    # 右：AUC（主實驗用 pr_auc，CSIC 用 roc_auc）
    ax = axes[1]
    pr_key = "pr_auc" if "pr_auc" in main_data[MODELS[0]] else "roc_auc"
    main_auc = [safe(main_data[m][pr_key]) for m in MODELS]
    csic_auc = [safe(csic_data[m]["roc_auc"]) for m in MODELS]
    b1 = ax.bar(x - w/2, main_auc, width=w, color="#6c3483",
                label=f"Main ({pr_key.upper().replace('_','-')})", alpha=0.9)
    b2 = ax.bar(x + w/2, csic_auc, width=w, color="#C0392B",
                label="CSIC ROC-AUC", alpha=0.9)
    annotate(ax, b1, main_auc)
    annotate(ax, b2, csic_auc)
    ax.set_xticks(x); ax.set_xticklabels(MODELS)
    ax.set_ylabel("AUC")
    ax.set_ylim(0, 1.1)
    ax.set_title("Direction A — AUC: Main vs CSIC")
    ax.legend()

    plt.tight_layout()
    out = OUT_DIR / "compare_A_csic.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved: {out}")


# ── 3. ΔF1 分佈移轉圖（直觀顯示 distribution mismatch） ─────────────────────

def plot_delta_csic(main_data, csic_data):
    deltas = [safe(main_data[m]["f1_macro"]) - safe(csic_data[m]["f1_macro"])
              for m in MODELS]
    x = np.arange(len(MODELS))
    fig, ax = plt.subplots(figsize=(6, 4))
    colors = ["#e74c3c" if d > 0 else "#2ecc71" for d in deltas]
    bars = ax.bar(x, deltas, width=0.5, color=colors)
    ax.set_xticks(x); ax.set_xticklabels(MODELS)
    ax.set_ylabel("ΔF1 (Main − CSIC)")
    ax.set_ylim(-0.05, 0.4)
    ax.set_title("Direction A — F1 Drop: Main vs CSIC\n(positive = main better, reflects distribution mismatch)")
    annotate(ax, bars, deltas, fmt="{:+.3f}")
    ax.axhline(0, color="black", linewidth=0.8)
    plt.tight_layout()
    out = CSIC_DIR / "A_delta_main_vs_csic.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Saved: {out}")


def main():
    csic_json = CSIC_DIR / "results_A.json"
    main_json = MAIN_DIR / "results_A.json"

    if not csic_json.exists():
        print(f"ERROR: {csic_json} not found.")
        return

    csic_data = load(csic_json)["A"]

    print("Generating CSIC charts...")
    plot_csic_f1(csic_data)
    plot_csic_auc(csic_data)
    plot_csic_inference(csic_data)

    if main_json.exists():
        main_data = load(main_json)["A"]
        print("Generating comparison charts...")
        plot_compare_csic(main_data, csic_data)
        plot_delta_csic(main_data, csic_data)
    else:
        print(f"WARNING: {main_json} not found, skipping comparison charts.")

    print("\nDone.")


if __name__ == "__main__":
    main()
