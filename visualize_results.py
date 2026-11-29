"""
視覺化實驗結果（原版 vs 修正版）。

每張圖獨立存檔，不合併。
  outputs/plots/orig_A_f1_auc.png
  outputs/plots/orig_B_delta_f1.png
  outputs/plots/orig_C_adversarial.png
  outputs/plots/orig_D_openset.png
  outputs/plots/fix_A_f1_auc.png
  outputs/plots/fix_B_delta_f1.png
  outputs/plots/fix_C_adversarial.png
  outputs/plots/fix_D_openset.png
  outputs/plots/compare_A_f1.png    (原版 vs 修正版對比)

用法：
  python visualize_results.py
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

COMPARE_DIR = Path("outputs")  # 跨版本對比圖放這裡

MODELS = ["LSTM", "Transformer", "GNN"]
COLORS = {"LSTM": "#4C72B0", "Transformer": "#DD8452", "GNN": "#55A868"}
COLORS_FIX = {"LSTM": "#1a5276", "Transformer": "#a04000", "GNN": "#1e8449"}
COLORS_FIX_V2 = {"LSTM": "#6c3483", "Transformer": "#784212", "GNN": "#0e6251"}

# ─── 載入 JSON ────────────────────────────────────────────────────────────────

def load(path: str) -> dict:
    text = Path(path).read_text(encoding="utf-8")
    # JSON 不支援 NaN，但 Python json 預設不解析；用 eval trick
    import re
    text = re.sub(r'\bNaN\b', '"NaN"', text)
    d = json.loads(text)
    # 還原 NaN string → float nan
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


# ─── 方向 A ───────────────────────────────────────────────────────────────────

def plot_A(data_a: dict, save_dir: Path, colors: dict, title_suffix: str):
    """F1 macro 和 AUC 各一張 bar chart。"""
    f1s  = [safe(data_a[m]["f1_macro"]) for m in MODELS]
    auc_key   = "pr_auc" if "pr_auc" in data_a[MODELS[0]] else "roc_auc"
    auc_label = "PR-AUC" if auc_key == "pr_auc" else "ROC-AUC"
    aucs = [safe(data_a[m][auc_key]) for m in MODELS]
    x = np.arange(len(MODELS))
    w = 0.5

    # F1
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(x, f1s, width=w, color=[colors[m] for m in MODELS])
    ax.set_xticks(x); ax.set_xticklabels(MODELS)
    ax.set_ylabel("F1 Macro")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Direction A — F1 Macro {title_suffix}")
    for bar, val in zip(bars, f1s):
        if not math.isnan(val):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(0, color="black", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(save_dir / "A_f1.png", dpi=150)
    plt.close()

    # AUC
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(x, [v if not math.isnan(v) else 0 for v in aucs],
                  width=w, color=[colors[m] for m in MODELS])
    ax.set_xticks(x); ax.set_xticklabels(MODELS)
    ax.set_ylabel(auc_label)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Direction A — {auc_label} {title_suffix}")
    for bar, val in zip(bars, aucs):
        label = f"{val:.3f}" if not math.isnan(val) else "nan"
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                label, ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_dir / "A_auc.png", dpi=150)
    plt.close()


def plot_per_class_f1(data_a: dict, save_dir: Path, colors: dict, title_suffix: str):
    """各攻擊類別 F1 grouped bar chart（x 軸 = 類別，每組三個模型）。"""
    classes       = ["NORMAL", "SQLi", "XSS", "LFI", "Command_Injection", "Bot", "Scanner"]
    display_names = ["NORMAL", "SQLi", "XSS*", "LFI", "Cmd_Inj", "Bot", "Scanner"]

    x = np.arange(len(classes))
    n = len(MODELS)
    w = 0.7 / n

    fig, ax = plt.subplots(figsize=(12, 5))
    for mi, m in enumerate(MODELS):
        per_class = data_a[m].get("f1_per_class", {})
        f1s = [safe(per_class.get(c, 0.0)) for c in classes]
        offset = (mi - n / 2 + 0.5) * w
        bars = ax.bar(x + offset, f1s, width=w, color=colors[m], label=m, alpha=0.85)
        for bar, val in zip(bars, f1s):
            if val > 0.02:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f"{val:.2f}", ha="center", va="bottom", fontsize=7)

    ax.axvspan(1.5, 2.5, alpha=0.07, color="red")
    ax.text(2, 1.08, "excluded", ha="center", va="bottom", fontsize=8, color="red")
    ax.set_xticks(x)
    ax.set_xticklabels(display_names, fontsize=9)
    ax.set_ylabel("F1 Score")
    ax.set_ylim(0, 1.15)
    ax.set_title(f"Per-class F1 {title_suffix}  (* XSS excluded from training)")
    ax.legend()
    ax.axhline(0, color="black", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(save_dir / "A_per_class_f1.png", dpi=150)
    plt.close()


# ─── 方向 B ───────────────────────────────────────────────────────────────────

def plot_B(data_b: dict, save_dir: Path, colors: dict, title_suffix: str):
    """Full F1 bar chart 和 ΔF1 衰退 grouped bar chart。"""
    groups = ["Full", "Browser-Limited", "Minimal"]

    # Full / Browser-Limited / Minimal F1 grouped by model
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(MODELS))
    n_groups = len(groups)
    total_w = 0.7
    w = total_w / n_groups
    group_colors = ["#2196F3", "#FF9800", "#9E9E9E"]

    for gi, grp in enumerate(groups):
        f1s = [safe(data_b[grp][m]["f1_macro"]) for m in MODELS]
        offset = (gi - n_groups/2 + 0.5) * w
        bars = ax.bar(x + offset, f1s, width=w,
                      color=group_colors[gi], label=grp, alpha=0.85)
        for bar, val in zip(bars, f1s):
            if not math.isnan(val):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x); ax.set_xticklabels(MODELS)
    ax.set_ylabel("F1 Macro")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Direction B — F1 by Feature Group {title_suffix}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_dir / "B_f1_groups.png", dpi=150)
    plt.close()

    # ΔF1 衰退（Full → Minimal / Full → Browser-Limited）
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(MODELS))
    w = 0.35
    for gi, (compare, offset) in enumerate([("Browser-Limited", -w/2), ("Minimal", w/2)]):
        deltas = [
            safe(data_b["Full"][m]["f1_macro"]) - safe(data_b[compare][m]["f1_macro"])
            for m in MODELS
        ]
        c = "#FF9800" if compare == "Browser-Limited" else "#9E9E9E"
        bars = ax.bar(x + offset, deltas, width=w, color=c, label=f"ΔF1 (Full→{compare})", alpha=0.85)
        for bar, val in zip(bars, deltas):
            if not math.isnan(val):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                        f"{val:+.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x); ax.set_xticklabels(MODELS)
    ax.set_ylabel("ΔF1 (positive = degradation)")
    ax.set_title(f"Direction B — ΔF1 Feature Restriction {title_suffix}")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend()
    plt.tight_layout()
    plt.savefig(save_dir / "B_delta_f1.png", dpi=150)
    plt.close()


# ─── 方向 C ───────────────────────────────────────────────────────────────────

def plot_C(data_c: dict, save_dir: Path, colors: dict, title_suffix: str):
    """Standard F1 / Robust F1（前後對比）grouped bar chart。"""
    categories = ["Standard\n(before)", "FGSM\nRobust", "PGD\nRobust",
                  "Adv-Train\nStandard", "Adv-Train\nPGD Robust"]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(categories))
    n = len(MODELS)
    total_w = 0.75
    w = total_w / n

    for mi, m in enumerate(MODELS):
        md = data_c.get(m, {})
        before = md.get("before", {})
        after  = md.get("after",  {})
        vals = [
            safe(before.get("standard",    {}).get("f1_macro")),
            safe(before.get("fgsm",        {}).get("robust_f1")),
            safe(before.get("pgd",         {}).get("robust_f1")),
            safe(after.get("standard",     {}).get("f1_macro")),
            safe(after.get("pgd",          {}).get("robust_f1")),
        ]
        offset = (mi - n/2 + 0.5) * w
        bars = ax.bar(x + offset, [v if not math.isnan(v) else 0 for v in vals],
                      width=w, color=colors[m], label=m, alpha=0.85)
        for bar, val in zip(bars, vals):
            label = f"{val:.3f}" if not math.isnan(val) else "nan"
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    label, ha="center", va="bottom", fontsize=7, rotation=0)

    ax.set_xticks(x); ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylabel("F1 Macro")
    ax.set_ylim(0, 1.1)
    ax.set_title(f"Direction C — Adversarial Robustness {title_suffix}")
    ax.legend()
    ax.axvline(2.5, color="gray", linestyle="--", linewidth=0.8, label="adv training →")
    plt.tight_layout()
    plt.savefig(save_dir / "C_adversarial.png", dpi=150)
    plt.close()


# ─── 方向 D ───────────────────────────────────────────────────────────────────

def plot_D(data_d: dict, save_dir: Path, colors: dict, title_suffix: str):
    """Closed-set F1 和 Open-set AUROC 各一張，另一張 FPR/FNR 曲線。"""
    f1s   = [safe(data_d[m]["closed_set_f1"])  for m in MODELS]
    aurocs = [safe(data_d[m]["open_set_auroc"]) for m in MODELS]
    x = np.arange(len(MODELS))
    w = 0.5

    # Closed-set F1
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(x, f1s, width=w, color=[colors[m] for m in MODELS])
    ax.set_xticks(x); ax.set_xticklabels(MODELS)
    ax.set_ylabel("Closed-set F1 Macro")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Direction D — Closed-set F1 {title_suffix}")
    for bar, val in zip(bars, f1s):
        if not math.isnan(val):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_dir / "D_closed_f1.png", dpi=150)
    plt.close()

    # Open-set AUROC
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(x, [v if not math.isnan(v) else 0 for v in aurocs],
                  width=w, color=[colors[m] for m in MODELS])
    ax.set_xticks(x); ax.set_xticklabels(MODELS)
    ax.set_ylabel("Open-set AUROC")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Direction D — Open-set AUROC {title_suffix}")
    for bar, val in zip(bars, aurocs):
        label = f"{val:.4f}" if not math.isnan(val) else "nan"
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                label, ha="center", va="bottom", fontsize=9)
    ax.axhline(0.95, color="red", linestyle="--", linewidth=0.8, alpha=0.6, label="0.95 line")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(save_dir / "D_open_auroc.png", dpi=150)
    plt.close()

    # FPR/FNR 曲線
    fig, ax = plt.subplots(figsize=(7, 4))
    for m, color in colors.items():
        md = data_d.get(m, {})
        thrs = md.get("thresholds", [])
        fprs = md.get("fpr_curve",  [])
        fnrs = md.get("fnr_curve",  [])
        if thrs and fprs and fnrs:
            ax.plot(thrs, fprs, color=color, linestyle="-",  label=f"{m} FPR")
            ax.plot(thrs, fnrs, color=color, linestyle="--", label=f"{m} FNR")
            best_thr = md.get("best_threshold")
            if best_thr is not None:
                ax.axvline(best_thr, color=color, linestyle=":", alpha=0.5)
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Rate")
    ax.set_title(f"Direction D — FPR/FNR Curves {title_suffix}")
    ax.legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(save_dir / "D_fpr_fnr.png", dpi=150)
    plt.close()


# ─── 對比圖（原版 vs 修正版） ──────────────────────────────────────────────────

def plot_compare_A(orig_a: dict, fix_a: dict):
    """並排比較 F1 macro。"""
    x = np.arange(len(MODELS))
    w = 0.35
    orig_f1 = [safe(orig_a[m]["f1_macro"]) for m in MODELS]
    fix_f1  = [safe(fix_a[m]["f1_macro"])  for m in MODELS]

    fig, ax = plt.subplots(figsize=(7, 4))
    b1 = ax.bar(x - w/2, orig_f1, width=w, color="#95a5a6", label="Original", alpha=0.9)
    b2 = ax.bar(x + w/2, fix_f1,  width=w, color="#2ecc71", label="Fixed",    alpha=0.9)
    for bar, val in zip(b1, orig_f1):
        if not math.isnan(val):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    for bar, val in zip(b2, fix_f1):
        if not math.isnan(val):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(MODELS)
    ax.set_ylabel("F1 Macro")
    ax.set_ylim(0, 1.1)
    ax.set_title("Direction A — F1 Macro: Original vs Fixed")
    ax.legend()
    plt.tight_layout()
    plt.savefig(COMPARE_DIR / "compare_A_f1.png", dpi=150)
    plt.close()


def plot_compare_D(orig_d: dict, fix_d: dict):
    """並排比較 Closed-set F1 和 Open-set AUROC。"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(MODELS))
    w = 0.35

    for ax, key, ylabel, title in [
        (axes[0], "closed_set_f1",  "F1 Macro",    "Dir D — Closed-set F1"),
        (axes[1], "open_set_auroc", "AUROC",        "Dir D — Open-set AUROC"),
    ]:
        orig_v = [safe(orig_d[m][key]) for m in MODELS]
        fix_v  = [safe(fix_d[m][key])  for m in MODELS]
        b1 = ax.bar(x - w/2, [v if not math.isnan(v) else 0 for v in orig_v],
                    width=w, color="#95a5a6", label="Original", alpha=0.9)
        b2 = ax.bar(x + w/2, [v if not math.isnan(v) else 0 for v in fix_v],
                    width=w, color="#2ecc71", label="Fixed",    alpha=0.9)
        for bar, val in zip(b1, orig_v):
            label = f"{val:.3f}" if not math.isnan(val) else "nan"
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    label, ha="center", va="bottom", fontsize=8)
        for bar, val in zip(b2, fix_v):
            label = f"{val:.3f}" if not math.isnan(val) else "nan"
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    label, ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(MODELS)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1.1)
        ax.set_title(title)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(COMPARE_DIR / "compare_D.png", dpi=150)
    plt.close()


def plot_compare_D_v2(fix_d: dict, fixv2_d: dict):
    """Fix vs Fix_v2 Direction D：展示 Temperature Scaling 的效果（FNR 改善）。"""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    x = np.arange(len(MODELS))
    w = 0.35

    for ax, key, ylabel, title in [
        (axes[0], "closed_set_f1",  "F1 Macro", "Dir D — Closed-set F1"),
        (axes[1], "open_set_auroc", "AUROC",     "Dir D — Open-set AUROC"),
        (axes[2], "best_fnr",       "FNR",       "Dir D — Best FNR (lower=better)"),
    ]:
        v1 = [safe(fix_d[m].get(key))   for m in MODELS]
        v2 = [safe(fixv2_d[m].get(key)) for m in MODELS]
        b1 = ax.bar(x - w/2, [v if not math.isnan(v) else 0 for v in v1],
                    width=w, color="#2ecc71", label="Fixed (no T-scaling)", alpha=0.9)
        b2 = ax.bar(x + w/2, [v if not math.isnan(v) else 0 for v in v2],
                    width=w, color="#6c3483", label="Fixed_v2 (T-scaling)", alpha=0.9)
        for bar, val in zip(b1, v1):
            label = f"{val:.3f}" if not math.isnan(val) else "nan"
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    label, ha="center", va="bottom", fontsize=8)
        for bar, val in zip(b2, v2):
            label = f"{val:.3f}" if not math.isnan(val) else "nan"
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    label, ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels(MODELS)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 1.1)
        ax.set_title(title)
        ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(COMPARE_DIR / "compare_D_v2.png", dpi=150)
    plt.close()


def plot_compare_A_three(orig_a: dict, fix_a: dict, fixv2_a: dict):
    """三版本 F1 並排比較（Original / Fixed / Fixed_v2）。"""
    x = np.arange(len(MODELS))
    w = 0.25
    v_orig  = [safe(orig_a[m]["f1_macro"])  for m in MODELS]
    v_fix   = [safe(fix_a[m]["f1_macro"])   for m in MODELS]
    v_fixv2 = [safe(fixv2_a[m]["f1_macro"]) for m in MODELS]

    fig, ax = plt.subplots(figsize=(8, 4))
    b1 = ax.bar(x - w, v_orig,  width=w, color="#95a5a6", label="Original",   alpha=0.9)
    b2 = ax.bar(x,     v_fix,   width=w, color="#2ecc71", label="Fixed",       alpha=0.9)
    b3 = ax.bar(x + w, v_fixv2, width=w, color="#6c3483", label="Fixed_v2",    alpha=0.9)
    for bars, vals in [(b1, v_orig), (b2, v_fix), (b3, v_fixv2)]:
        for bar, val in zip(bars, vals):
            if not math.isnan(val):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x); ax.set_xticklabels(MODELS)
    ax.set_ylabel("F1 Macro")
    ax.set_ylim(0, 1.1)
    ax.set_title("Direction A — F1 Macro: Original vs Fixed vs Fixed_v2")
    ax.legend()
    plt.tight_layout()
    plt.savefig(COMPARE_DIR / "compare_A_three.png", dpi=150)
    plt.close()


# ─── 主流程 ──────────────────────────────────────────────────────────────────

def main():
    orig_dir  = Path("outputs")
    fix_dir   = Path("outputs/fixed")
    fixv2_dir = Path("outputs/fixed_v2")

    # ── 原版結果 → outputs/ ───────────────────────────────────────────────────
    print("Plotting original results...")
    r_A = load(orig_dir / "results_A.json")["A"]
    r_B = load(orig_dir / "results_B.json")["B"]
    r_C = load(orig_dir / "results_C.json")["C"]
    r_D = load(orig_dir / "results_D.json")["D"]
    plot_A(r_A, orig_dir, COLORS, "(Original)")
    plot_B(r_B, orig_dir, COLORS, "(Original)")
    plot_C(r_C, orig_dir, COLORS, "(Original)")
    plot_D(r_D, orig_dir, COLORS, "(Original)")

    # ── 修正版結果 → outputs/fixed/ ──────────────────────────────────────────
    if all((fix_dir / f"results_{k}.json").exists() for k in "ABCD"):
        print("Plotting fixed results...")
        rf_A = load(fix_dir / "results_A.json")["A"]
        rf_B = load(fix_dir / "results_B.json")["B"]
        rf_C = load(fix_dir / "results_C.json")["C"]
        rf_D = load(fix_dir / "results_D.json")["D"]
        plot_A(rf_A, fix_dir, COLORS_FIX, "(Fixed)")
        plot_B(rf_B, fix_dir, COLORS_FIX, "(Fixed)")
        plot_C(rf_C, fix_dir, COLORS_FIX, "(Fixed)")
        plot_D(rf_D, fix_dir, COLORS_FIX, "(Fixed)")
        plot_compare_A(r_A, rf_A)
        plot_compare_D(r_D, rf_D)
    else:
        print("Fixed results not available, skipping.")

    # ── fixed_v2 結果 → outputs/fixed_v2/ ────────────────────────────────────
    if all((fixv2_dir / f"results_{k}.json").exists() for k in "ABCD"):
        print("Plotting fixed_v2 results...")
        rv2_A = load(fixv2_dir / "results_A.json")["A"]
        rv2_B = load(fixv2_dir / "results_B.json")["B"]
        rv2_C = load(fixv2_dir / "results_C.json")["C"]
        rv2_D = load(fixv2_dir / "results_D.json")["D"]
        plot_A(rv2_A, fixv2_dir, COLORS_FIX_V2, "(Fixed_v2)")
        plot_B(rv2_B, fixv2_dir, COLORS_FIX_V2, "(Fixed_v2)")
        plot_C(rv2_C, fixv2_dir, COLORS_FIX_V2, "(Fixed_v2)")
        plot_D(rv2_D, fixv2_dir, COLORS_FIX_V2, "(Fixed_v2)")
        plot_per_class_f1(rv2_A, fixv2_dir, COLORS_FIX_V2, "(Fixed_v2)")

        if all((fix_dir / f"results_{k}.json").exists() for k in ["A", "D"]):
            rf_A2 = load(fix_dir / "results_A.json")["A"]
            rf_D2 = load(fix_dir / "results_D.json")["D"]
            plot_compare_D_v2(rf_D2, rv2_D)
            plot_compare_A_three(r_A, rf_A2, rv2_A)
    else:
        print("Fixed_v2 results not available, skipping.")

    all_pngs = (
        list(orig_dir.glob("*.png")) +
        list(fix_dir.glob("*.png")) +
        list(fixv2_dir.glob("*.png")) +
        list(COMPARE_DIR.glob("compare_*.png"))
    )
    seen = set()
    unique_pngs = [p for p in all_pngs if not (p in seen or seen.add(p))]
    print(f"\nSaved {len(unique_pngs)} plots total:")
    for p in sorted(unique_pngs):
        print(f"  {p}")


if __name__ == "__main__":
    main()
