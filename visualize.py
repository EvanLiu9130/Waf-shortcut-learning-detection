"""
實驗結果視覺化腳本
執行：python visualize.py
輸出：outputs/visualization.png
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

OUT = Path("outputs")
MODELS = ["LSTM", "Transformer", "GNN"]
COLORS = {"LSTM": "#4C72B0", "Transformer": "#DD8452", "GNN": "#55A868"}
HATCHES = {"LSTM": "", "Transformer": "//", "GNN": "xx"}

# ─── 載入資料 ─────────────────────────────────────────────────────────────────

def load(tag):
    path = OUT / f"results_{tag}.json"
    return json.loads(path.read_text(encoding="utf-8"))


A = load("A")["A"]
B = load("B")["B"]
C = load("C")["C"]
D = load("D")["D"]

# ─── 畫布設置 ─────────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(18, 16))
fig.suptitle("Web Attack Detection — Experimental Results", fontsize=16, fontweight="bold", y=0.98)

gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.35)
ax_a  = fig.add_subplot(gs[0, 0])      # Direction A：F1 & AUC
ax_b  = fig.add_subplot(gs[0, 1:])     # Direction B：特徵受限 F1
ax_c1 = fig.add_subplot(gs[1, :2])     # Direction C：攻擊前後 F1
ax_c2 = fig.add_subplot(gs[1, 2])      # Direction C：ΔF1 對比
ax_d1 = fig.add_subplot(gs[2, :2])     # Direction D：FPR/FNR 曲線
ax_d2 = fig.add_subplot(gs[2, 2])      # Direction D：AUROC bar

# ─── Direction A ─────────────────────────────────────────────────────────────

f1s  = [A[m]["f1_macro"] for m in MODELS]
aucs = [A[m]["roc_auc"] if not math.isnan(A[m]["roc_auc"]) else 0 for m in MODELS]

x = np.arange(len(MODELS))
w = 0.35
bars1 = ax_a.bar(x - w/2, f1s,  w, label="F1 (macro)", color=[COLORS[m] for m in MODELS], alpha=0.85)
bars2 = ax_a.bar(x + w/2, aucs, w, label="AUC",        color=[COLORS[m] for m in MODELS], alpha=0.45,
                 edgecolor="black", linewidth=0.8)

for bar, v in zip(bars1, f1s):
    ax_a.text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
for bar, v in zip(bars2, aucs):
    label = f"{v:.3f}" if v > 0 else "nan"
    ax_a.text(bar.get_x() + bar.get_width()/2, v + 0.01, label, ha="center", va="bottom", fontsize=8)

ax_a.set_xticks(x); ax_a.set_xticklabels(MODELS)
ax_a.set_ylim(0, 1.12); ax_a.set_ylabel("Score")
ax_a.set_title("A — Baseline Performance", fontweight="bold")
ax_a.legend(fontsize=8); ax_a.grid(axis="y", alpha=0.3)
ax_a.axhline(0, color="black", linewidth=0.5)

# ─── Direction B ─────────────────────────────────────────────────────────────

groups = ["Full", "Browser-Limited", "Minimal"]
x = np.arange(len(groups))
w = 0.25

for i, m in enumerate(MODELS):
    vals = [B[g][m]["f1_macro"] for g in groups]
    offset = (i - 1) * w
    bars = ax_b.bar(x + offset, vals, w, label=m, color=COLORS[m],
                    hatch=HATCHES[m], alpha=0.85, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax_b.text(bar.get_x() + bar.get_width()/2, v + 0.005, f"{v:.2f}",
                  ha="center", va="bottom", fontsize=7.5)

# ΔF1 annotation arrows
for i, m in enumerate(MODELS):
    full_f1 = B["Full"][m]["f1_macro"]
    min_f1  = B["Minimal"][m]["f1_macro"]
    delta   = full_f1 - min_f1
    ax_b.annotate(f"Δ={delta:.3f}", xy=(2 + (i-1)*w, min_f1),
                  xytext=(2 + (i-1)*w, min_f1 - 0.07),
                  fontsize=7, ha="center", color=COLORS[m],
                  arrowprops=dict(arrowstyle="-", color=COLORS[m], lw=0.8))

ax_b.set_xticks(x); ax_b.set_xticklabels(groups)
ax_b.set_ylim(0, 0.65); ax_b.set_ylabel("F1 (macro)")
ax_b.set_title("B — Browser-Limited Feature Degradation", fontweight="bold")
ax_b.legend(fontsize=8); ax_b.grid(axis="y", alpha=0.3)

# ─── Direction C（左：攻擊前後 grouped bar）────────────────────────────────────

c_models = ["LSTM", "Transformer"]   # GNN 結果退化，不放主圖
categories = ["Standard\n(before)", "FGSM Robust\n(before)", "PGD Robust\n(before)",
              "Standard\n(after)",   "PGD Robust\n(after)"]

def c_vals(m):
    b = C[m]["before"]
    a = C[m]["after"]
    return [
        b["standard"]["f1_macro"],
        b["fgsm"]["robust_f1"],
        b["pgd"]["robust_f1"],
        a["standard"]["f1_macro"],
        a["pgd"]["robust_f1"],
    ]

x = np.arange(len(categories))
w = 0.35
for i, m in enumerate(c_models):
    vals = c_vals(m)
    offset = (i - 0.5) * w
    bars = ax_c1.bar(x + offset, vals, w, label=m, color=COLORS[m],
                     hatch=HATCHES[m], alpha=0.85, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax_c1.text(bar.get_x() + bar.get_width()/2, v + 0.003, f"{v:.3f}",
                   ha="center", va="bottom", fontsize=7.5)

# 分隔線區分 before / after
ax_c1.axvline(2.5, color="gray", linestyle="--", linewidth=1, alpha=0.6)
ax_c1.text(1.0, ax_c1.get_ylim()[1] if ax_c1.get_ylim()[1] > 0.05 else 0.3,
           "Before Adv. Training", ha="center", fontsize=8, color="gray")
ax_c1.text(3.5, ax_c1.get_ylim()[1] if ax_c1.get_ylim()[1] > 0.05 else 0.3,
           "After Adv. Training", ha="center", fontsize=8, color="gray")

ax_c1.set_xticks(x + w/4); ax_c1.set_xticklabels(categories, fontsize=8)
ax_c1.set_ylim(0, 0.45); ax_c1.set_ylabel("F1 (macro)")
ax_c1.set_title("C — Adversarial Robustness (HotFlip + PGD, ε=0.1)", fontweight="bold")
ax_c1.legend(fontsize=8); ax_c1.grid(axis="y", alpha=0.3)

# ─── Direction C（右：ΔF1 橫條圖）────────────────────────────────────────────

attack_types = ["FGSM", "PGD"]
bar_labels, bar_vals, bar_cols = [], [], []
for m in c_models:
    for atk in attack_types:
        bar_labels.append(f"{m}\n{atk}")
        bar_vals.append(C[m]["before"][atk.lower()]["delta_f1"])
        bar_cols.append(COLORS[m])

y = np.arange(len(bar_labels))
hbars = ax_c2.barh(y, bar_vals, color=bar_cols, alpha=0.85, edgecolor="white")
for bar, v in zip(hbars, bar_vals):
    ax_c2.text(v + 0.002, bar.get_y() + bar.get_height()/2,
               f"{v:.3f}", va="center", fontsize=8)

ax_c2.set_yticks(y); ax_c2.set_yticklabels(bar_labels, fontsize=8)
ax_c2.set_xlabel("ΔF1 (Standard − Robust)"); ax_c2.set_xlim(0, 0.32)
ax_c2.set_title("C — Attack Effect\n(higher = more vulnerable)", fontweight="bold", fontsize=9)
ax_c2.grid(axis="x", alpha=0.3)
ax_c2.axvline(0, color="black", linewidth=0.5)

# ─── Direction D（左：FPR/FNR 曲線）──────────────────────────────────────────

linestyles = {"LSTM": "-", "Transformer": "--"}
for m in ["LSTM", "Transformer"]:
    thrs = D[m]["thresholds"]
    fpr  = D[m]["fpr_curve"]
    fnr  = D[m]["fnr_curve"]
    ax_d1.plot(thrs, fpr, color=COLORS[m], linestyle=linestyles[m],
               linewidth=2, label=f"{m} FPR")
    ax_d1.plot(thrs, fnr, color=COLORS[m], linestyle=linestyles[m],
               linewidth=2, alpha=0.45, label=f"{m} FNR")
    best_idx = int(np.argmin(np.array(fpr) + np.array(fnr)))
    ax_d1.scatter(thrs[best_idx], fpr[best_idx], color=COLORS[m], marker="o", s=60, zorder=5)
    ax_d1.scatter(thrs[best_idx], fnr[best_idx], color=COLORS[m], marker="x", s=60, zorder=5)

ax_d1.set_xlabel("Confidence Threshold"); ax_d1.set_ylabel("Rate")
ax_d1.set_title("D — Zero-day: FPR / FNR Tradeoff Curve\n(● best FPR  ✕ best FNR at optimal threshold)",
                fontweight="bold", fontsize=9)
ax_d1.legend(fontsize=8, ncol=2); ax_d1.grid(alpha=0.3)
ax_d1.set_xlim(0.3, 1.0); ax_d1.set_ylim(-0.02, 1.05)

# ─── Direction D（右：Closed-set F1 + Open-set AUROC）────────────────────────

d_models = ["LSTM", "Transformer"]
cf1   = [D[m]["closed_set_f1"]  for m in d_models]
auroc = [D[m]["open_set_auroc"] for m in d_models]

x = np.arange(len(d_models))
w = 0.35
bars_f1    = ax_d2.bar(x - w/2, cf1,   w, label="Closed-set F1",   color=[COLORS[m] for m in d_models], alpha=0.85)
bars_auroc = ax_d2.bar(x + w/2, auroc, w, label="Open-set AUROC",  color=[COLORS[m] for m in d_models], alpha=0.45,
                       edgecolor="black", linewidth=0.8)

for bar, v in zip(bars_f1,    cf1):
    ax_d2.text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
for bar, v in zip(bars_auroc, auroc):
    ax_d2.text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

ax_d2.set_xticks(x); ax_d2.set_xticklabels(d_models)
ax_d2.set_ylim(0, 1.12); ax_d2.set_ylabel("Score")
ax_d2.set_title("D — Zero-day Detection\nClosed-set F1 vs Open-set AUROC", fontweight="bold", fontsize=9)
ax_d2.legend(fontsize=8); ax_d2.grid(axis="y", alpha=0.3)
ax_d2.axhline(0, color="black", linewidth=0.5)

# ─── 標注圖例（GNN 說明）─────────────────────────────────────────────────────

fig.text(0.01, 0.01,
         "⚠ GNN excluded from C/D plots: degenerate session graph (all OWASP requests share one session_id → AUC=NaN)",
         fontsize=8, color="gray", style="italic")

# ─── 儲存 ─────────────────────────────────────────────────────────────────────

out_path = OUT / "visualization.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"Saved → {out_path}")
