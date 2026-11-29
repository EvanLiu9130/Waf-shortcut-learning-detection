"""
重新生成 outputs/fixed_v2/ 的所有原始圖表（DPI 300，無版本標記）。
覆蓋：A_f1, A_auc, A_per_class_f1, B_f1_groups, B_delta_f1,
       C_adversarial, D_closed_f1, D_open_auroc, D_fpr_fnr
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

def safe(v, default=float("nan")):
    if v is None: return default
    try:
        f = float(v)
        return default if math.isnan(f) else f
    except: return default


# ── A ────────────────────────────────────────────────────────────────────

def plot_A(data_a):
    f1s  = [safe(data_a[m]["f1_macro"]) for m in MODELS]
    aucs = [safe(data_a[m]["pr_auc"])   for m in MODELS]
    x, w = np.arange(len(MODELS)), 0.5

    for vals, ylabel, title, fname in [
        (f1s,  "F1 Macro",  "Direction A — F1 Macro",  "A_f1.png"),
        (aucs, "PR-AUC",    "Direction A — PR-AUC",    "A_auc.png"),
    ]:
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(x, [v if not math.isnan(v) else 0 for v in vals],
                      width=w, color=[COLORS[m] for m in MODELS])
        ax.set_xticks(x); ax.set_xticklabels(MODELS)
        ax.set_ylabel(ylabel); ax.set_ylim(0, 1.08)
        ax.set_title(title)
        for bar, val in zip(bars, vals):
            if not math.isnan(val):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=9)
        plt.tight_layout()
        plt.savefig(SAVE_DIR / fname, dpi=DPI); plt.close()
        print(f"Saved: {SAVE_DIR/fname}")


def plot_per_class_f1(data_a):
    classes = ["NORMAL","SQLi","XSS","LFI","Command_Injection","Bot","Scanner"]
    display = ["NORMAL","SQLi","XSS*","LFI","Cmd_Inj","Bot","Scanner"]
    x = np.arange(len(classes)); n = len(MODELS); w = 0.7/n

    fig, ax = plt.subplots(figsize=(12, 5))
    for mi, m in enumerate(MODELS):
        per = data_a[m].get("f1_per_class", {})
        f1s = [safe(per.get(c, 0.0)) for c in classes]
        offset = (mi - n/2 + 0.5) * w
        bars = ax.bar(x+offset, f1s, width=w, color=COLORS[m], label=m, alpha=0.85)
        for bar, val in zip(bars, f1s):
            if val > 0.02:
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=7)

    ax.axvspan(1.5, 2.5, alpha=0.07, color="red")
    ax.text(2, 1.08, "excluded", ha="center", va="bottom", fontsize=8, color="red")
    ax.set_xticks(x); ax.set_xticklabels(display, fontsize=9)
    ax.set_ylabel("F1 Score"); ax.set_ylim(0, 1.15)
    ax.set_title("Direction A — Per-class F1  (* XSS excluded from training)")
    ax.legend(); ax.axhline(0, color="black", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(SAVE_DIR / "A_per_class_f1.png", dpi=DPI); plt.close()
    print(f"Saved: {SAVE_DIR/'A_per_class_f1.png'}")


# ── B ────────────────────────────────────────────────────────────────────

def plot_B(data_b):
    groups = ["Full","Browser-Limited","Minimal"]
    gcols  = ["#2196F3","#FF9800","#9E9E9E"]
    x = np.arange(len(MODELS)); n_g = len(groups); w = 0.7/n_g

    # F1 groups
    fig, ax = plt.subplots(figsize=(8, 5))
    for gi, grp in enumerate(groups):
        f1s = [safe(data_b[grp][m]["f1_macro"]) for m in MODELS]
        offset = (gi - n_g/2 + 0.5) * w
        bars = ax.bar(x+offset, f1s, width=w, color=gcols[gi], label=grp, alpha=0.85)
        for bar, val in zip(bars, f1s):
            if not math.isnan(val):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(MODELS)
    ax.set_ylabel("F1 Macro"); ax.set_ylim(0, 1.05)
    ax.set_title("Direction B — F1 by Feature Group"); ax.legend()
    plt.tight_layout()
    plt.savefig(SAVE_DIR / "B_f1_groups.png", dpi=DPI); plt.close()
    print(f"Saved: {SAVE_DIR/'B_f1_groups.png'}")

    # ΔF1
    fig, ax = plt.subplots(figsize=(7, 4)); w2 = 0.35
    for gi, (compare, offset) in enumerate([("Browser-Limited",-w2/2),("Minimal",w2/2)]):
        deltas = [safe(data_b["Full"][m]["f1_macro"])-safe(data_b[compare][m]["f1_macro"])
                  for m in MODELS]
        c = "#FF9800" if compare=="Browser-Limited" else "#9E9E9E"
        bars = ax.bar(x+offset, [v if not math.isnan(v) else 0 for v in deltas],
                      width=w2, color=c, label=f"ΔF1 (Full→{compare})", alpha=0.85)
        for bar, val in zip(bars, deltas):
            if not math.isnan(val):
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
                        f"{val:+.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(MODELS)
    ax.set_ylabel("ΔF1 (positive = degradation)")
    ax.set_title("Direction B — ΔF1 Feature Restriction")
    ax.axhline(0, color="black", linewidth=0.8); ax.legend()
    plt.tight_layout()
    plt.savefig(SAVE_DIR / "B_delta_f1.png", dpi=DPI); plt.close()
    print(f"Saved: {SAVE_DIR/'B_delta_f1.png'}")


# ── C ────────────────────────────────────────────────────────────────────

def plot_C(data_c):
    categories = ["Standard\n(before)","FGSM\nRobust","PGD\nRobust",
                  "AdvTrain\nStandard","AdvTrain\nPGD Robust"]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(categories)); n = len(MODELS); w = 0.75/n

    for mi, m in enumerate(MODELS):
        md = data_c.get(m, {})
        before = md.get("before", {}); after = md.get("after", {})
        vals = [
            safe(before.get("standard",{}).get("f1_macro")),
            safe(before.get("fgsm",    {}).get("robust_f1")),
            safe(before.get("pgd",     {}).get("robust_f1")),
            safe(after.get("standard", {}).get("f1_macro")),
            safe(after.get("pgd",      {}).get("robust_f1")),
        ]
        offset = (mi - n/2 + 0.5) * w
        bars = ax.bar(x+offset, [v if not math.isnan(v) else 0 for v in vals],
                      width=w, color=COLORS[m], label=m, alpha=0.85)
        for bar, val in zip(bars, vals):
            label = f"{val:.3f}" if not math.isnan(val) else "nan"
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                    label, ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x); ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylabel("F1 Macro"); ax.set_ylim(0, 1.1)
    ax.set_title("Direction C — Adversarial Robustness")
    ax.legend()
    ax.axvline(2.5, color="gray", linestyle="--", linewidth=0.8)
    ax.text(2.55, 1.05, "adv training →", fontsize=8, color="gray")
    plt.tight_layout()
    plt.savefig(SAVE_DIR / "C_adversarial.png", dpi=DPI); plt.close()
    print(f"Saved: {SAVE_DIR/'C_adversarial.png'}")


# ── D ────────────────────────────────────────────────────────────────────

def plot_D(data_d):
    f1s    = [safe(data_d[m]["closed_set_f1"])  for m in MODELS]
    aurocs = [safe(data_d[m]["open_set_auroc"]) for m in MODELS]
    x, w   = np.arange(len(MODELS)), 0.5

    for vals, ylabel, title, fname, hline in [
        (f1s,   "Closed-set F1 Macro", "Direction D — Closed-set F1",   "D_closed_f1.png",  None),
        (aurocs,"Open-set AUROC",      "Direction D — Open-set AUROC",  "D_open_auroc.png", 0.95),
    ]:
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(x, [v if not math.isnan(v) else 0 for v in vals],
                      width=w, color=[COLORS[m] for m in MODELS])
        ax.set_xticks(x); ax.set_xticklabels(MODELS)
        ax.set_ylabel(ylabel); ax.set_ylim(0, 1.08)
        ax.set_title(title)
        for bar, val in zip(bars, vals):
            label = f"{val:.4f}" if not math.isnan(val) else "nan"
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                    label, ha="center", va="bottom", fontsize=9)
        if hline:
            ax.axhline(hline, color="red", linestyle="--", linewidth=0.8,
                       alpha=0.6, label=f"{hline} line")
            ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(SAVE_DIR / fname, dpi=DPI); plt.close()
        print(f"Saved: {SAVE_DIR/fname}")

    # FPR/FNR 曲線
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in MODELS:
        md   = data_d.get(m, {})
        thrs = md.get("thresholds", [])
        fprs = md.get("fpr_curve",  [])
        fnrs = md.get("fnr_curve",  [])
        if thrs and fprs and fnrs:
            ax.plot(thrs, fprs, color=COLORS[m], linestyle="-",  label=f"{m} FPR")
            ax.plot(thrs, fnrs, color=COLORS[m], linestyle="--", label=f"{m} FNR")
            best = md.get("best_threshold")
            if best is not None:
                ax.axvline(best, color=COLORS[m], linestyle=":", alpha=0.5)
    ax.set_xlabel("Confidence Threshold"); ax.set_ylabel("Rate")
    ax.set_title("Direction D — FPR/FNR Curves")
    ax.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(SAVE_DIR / "D_fpr_fnr.png", dpi=DPI); plt.close()
    print(f"Saved: {SAVE_DIR/'D_fpr_fnr.png'}")


# ── main ─────────────────────────────────────────────────────────────────

def main():
    r_A = load(SAVE_DIR / "results_A.json")["A"]
    r_B = load(SAVE_DIR / "results_B.json")["B"]
    r_C = load(SAVE_DIR / "results_C.json")["C"]
    r_D = load(SAVE_DIR / "results_D.json")["D"]

    plot_A(r_A)
    plot_per_class_f1(r_A)
    plot_B(r_B)
    plot_C(r_C)
    plot_D(r_D)
    print("\nAll fixed_v2 plots regenerated at DPI 300.")


if __name__ == "__main__":
    main()
