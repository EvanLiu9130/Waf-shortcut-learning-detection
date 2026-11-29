"""
Attack F1 視覺化腳本（v2）

Attack F1（binary）= F1 for class "attack" in binary setting
  - NORMAL（id=0） → negative
  - 任何攻擊類（SQLi/XSS/LFI/CmdInj/Bot/Scanner） → positive
  由 evaluate.py compute_metrics 計算，存在結果 JSON 的 "attack_f1" 欄位。

從 outputs/fixed_v2/ 讀取，生成：
  outputs/fixed_v2/attack_f1_A_vs_macro.png       方向A：Attack F1 vs F1 Macro
  outputs/fixed_v2/attack_f1_A_per_class_heatmap.png  各攻擊類別 F1 heatmap
  outputs/fixed_v2/attack_f1_B_groups.png          方向B：Attack F1 by feature group
  outputs/fixed_v2/attack_f1_B_delta.png           方向B：ΔAttack F1 特徵衰退
  outputs/fixed_v2/attack_f1_C.png                 方向C：Attack F1 adversarial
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
ATTACK_CLASSES = ["SQLi", "XSS", "LFI", "Command_Injection", "Bot", "Scanner"]
COLORS = {"LSTM": "#4C72B0", "Transformer": "#DD8452", "GNN": "#55A868"}


def load(path):
    text = Path(path).read_text(encoding="utf-8")
    import re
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


# ── 方向 A：Attack F1 vs F1 Macro ─────────────────────────────────────────

def plot_A_vs_macro(data_a: dict):
    f1_macros = [safe(data_a[m]["f1_macro"])   for m in MODELS]
    atk_f1s   = [safe(data_a[m]["attack_f1"])  for m in MODELS]
    atk_fnrs  = [safe(data_a[m].get("attack_fnr")) for m in MODELS]

    x = np.arange(len(MODELS))
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.5, 4))
    b1 = ax.bar(x - w, f1_macros, width=w, color="#95a5a6", label="F1 Macro (incl. NORMAL)", alpha=0.9)
    b2 = ax.bar(x,     atk_f1s,   width=w, color="#e74c3c", label="Attack F1 (binary, excl. NORMAL)", alpha=0.9)
    b3 = ax.bar(x + w, atk_fnrs,  width=w, color="#3498db", label="Attack FNR (binary, lower is better)", alpha=0.9)
    for bar, val in zip(b1, f1_macros):
        if not math.isnan(val):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    for bar, val in zip(b2, atk_f1s):
        if not math.isnan(val):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8,
                    color="#c0392b", fontweight="bold")
    for bar, val in zip(b3, atk_fnrs):
        if not math.isnan(val):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8,
                    color="#1f618d", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.12)
    ax.set_title("Direction A — F1 Macro vs Attack F1 vs Attack FNR")
    ax.legend(fontsize=8)
    ax.axhline(0, color="black", linewidth=0.5)
    plt.tight_layout()
    path = SAVE_DIR / "attack_f1_A_vs_macro.png"
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")

    print("\n=== Direction A Attack F1 / FNR (binary) ===")
    for m, f1m, af1, fnr in zip(MODELS, f1_macros, atk_f1s, atk_fnrs):
        diff = f1m - af1 if not (math.isnan(f1m) or math.isnan(af1)) else float("nan")
        print(f"  {m:12s}  F1_macro={f1m:.4f}  Attack_F1={af1:.4f}  diff={diff:+.4f}  Attack_FNR={fnr:.4f}")


# ── 方向 A：各攻擊類別 F1 heatmap ─────────────────────────────────────────

def plot_A_heatmap(data_a: dict):
    display = ["SQLi", "XSS", "LFI", "Cmd_Inj", "Bot", "Scanner"]
    mat = np.array([
        [safe(data_a[m].get("f1_per_class", {}).get(c, float("nan"))) for c in ATTACK_CLASSES]
        for m in MODELS
    ])

    fig, ax = plt.subplots(figsize=(9, 3.5))
    masked = np.ma.array(mat, mask=np.isnan(mat))
    cmap = plt.cm.RdYlGn
    cmap.set_bad(color="#cccccc")
    im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    plt.colorbar(im, ax=ax, label="F1 Score")
    ax.set_xticks(range(len(display)))
    ax.set_xticklabels(display, fontsize=10)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels(MODELS, fontsize=10)
    ax.set_title("Direction A — Per-Attack-Class F1 Heatmap")
    for i in range(len(MODELS)):
        for j, c in enumerate(ATTACK_CLASSES):
            val = mat[i, j]
            text = f"{val:.2f}" if not math.isnan(val) else "N/A"
            color = "white" if (not math.isnan(val) and val < 0.4) else "black"
            ax.text(j, i, text, ha="center", va="center", fontsize=9, color=color)
    plt.tight_layout()
    path = SAVE_DIR / "attack_f1_A_per_class_heatmap.png"
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")


# ── 方向 B：Attack F1 by feature group ────────────────────────────────────

def plot_B(data_b: dict):
    groups = ["Full", "Browser-Limited", "Minimal"]
    group_colors = ["#2196F3", "#FF9800", "#9E9E9E"]
    x = np.arange(len(MODELS))
    n_groups = len(groups)
    w = 0.72 / n_groups

    fig, ax = plt.subplots(figsize=(8, 5))
    for gi, grp in enumerate(groups):
        atk_f1s = [safe(data_b[grp][m].get("attack_f1")) for m in MODELS]
        offset = (gi - n_groups/2 + 0.5) * w
        bars = ax.bar(x + offset, [v if not math.isnan(v) else 0 for v in atk_f1s],
                      width=w, color=group_colors[gi], label=grp, alpha=0.85)
        for bar, val in zip(bars, atk_f1s):
            if not math.isnan(val):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.006,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS)
    ax.set_ylabel("Attack F1 (binary)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Direction B — Attack F1 by Feature Group")
    ax.legend()
    plt.tight_layout()
    path = SAVE_DIR / "attack_f1_B_groups.png"
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")

    # ΔAttack F1 衰退
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(MODELS))
    w2 = 0.35
    for gi, (compare, offset) in enumerate([("Browser-Limited", -w2/2), ("Minimal", w2/2)]):
        deltas = [
            safe(data_b["Full"][m].get("attack_f1")) - safe(data_b[compare][m].get("attack_f1"))
            for m in MODELS
        ]
        c = "#FF9800" if compare == "Browser-Limited" else "#9E9E9E"
        bars = ax.bar(x + offset, [v if not math.isnan(v) else 0 for v in deltas],
                      width=w2, color=c, label=f"ΔAttack F1 (Full→{compare})", alpha=0.85)
        for bar, val in zip(bars, deltas):
            if not math.isnan(val):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                        f"{val:+.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS)
    ax.set_ylabel("ΔAttack F1 (positive = degradation)")
    ax.set_title("Direction B — ΔAttack F1 Feature Restriction")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend()
    plt.tight_layout()
    path = SAVE_DIR / "attack_f1_B_delta.png"
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")

    print("\n=== Direction B Attack F1 (binary) ===")
    for m in MODELS:
        vals = {g: safe(data_b[g][m].get("attack_f1")) for g in groups}
        print(f"  {m:12s}  Full={vals['Full']:.4f}  BL={vals['Browser-Limited']:.4f}  Min={vals['Minimal']:.4f}")


# ── 方向 C：Attack F1 adversarial ─────────────────────────────────────────

def plot_C(data_c: dict):
    categories = ["Standard\n(before)", "FGSM\nRobust", "PGD\nRobust",
                  "AdvTrain\nStandard", "AdvTrain\nPGD Robust"]

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(categories))
    n = len(MODELS)
    w = 0.75 / n

    for mi, m in enumerate(MODELS):
        md = data_c.get(m, {})
        before = md.get("before", {})
        after  = md.get("after",  {})
        vals = [
            safe(before.get("standard", {}).get("attack_f1")),
            safe(before.get("fgsm", {}).get("robust_attack_f1")),
            safe(before.get("pgd",  {}).get("robust_attack_f1")),
            safe(after.get("standard", {}).get("attack_f1")),
            safe(after.get("pgd",      {}).get("robust_attack_f1")),
        ]
        offset = (mi - n/2 + 0.5) * w
        bars = ax.bar(x + offset, [v if not math.isnan(v) else 0 for v in vals],
                      width=w, color=COLORS[m], label=m, alpha=0.85)
        for bar, val in zip(bars, vals):
            label = f"{val:.3f}" if not math.isnan(val) else "nan"
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.006,
                    label, ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylabel("Attack F1 (binary)")
    ax.set_ylim(0, 1.1)
    ax.set_title("Direction C — Adversarial Robustness (Attack F1)")
    ax.legend()
    ax.axvline(2.5, color="gray", linestyle="--", linewidth=0.8)
    ax.text(2.55, 1.05, "adv training →", fontsize=8, color="gray")
    plt.tight_layout()
    path = SAVE_DIR / "attack_f1_C.png"
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")

    print("\n=== Direction C Attack F1 (standard before adv training) ===")
    for m in MODELS:
        std = data_c.get(m, {}).get("before", {}).get("standard", {})
        af1 = safe(std.get("attack_f1"))
        f1m = safe(std.get("f1_macro"))
        print(f"  {m:12s}  F1_macro={f1m:.4f}  Attack_F1={af1:.4f}")


# ── 主流程 ────────────────────────────────────────────────────────────────

def main():
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    r_A = load(SAVE_DIR / "results_A.json")["A"]
    r_B = load(SAVE_DIR / "results_B.json")["B"]
    r_C = load(SAVE_DIR / "results_C.json")["C"]

    # 確認新欄位是否存在
    sample_af1 = r_A.get(MODELS[0], {}).get("attack_f1")
    if sample_af1 is None:
        print("WARNING: 'attack_f1' field not found in results_A.json")
        print("  → results may be from old eval run. Re-run run_eval_v2.py first.")
        return

    print("=== Generating Attack F1 charts (binary) ===\n")
    plot_A_vs_macro(r_A)
    plot_A_heatmap(r_A)
    plot_B(r_B)
    plot_C(r_C)

    pngs = list(SAVE_DIR.glob("attack_f1_*.png"))
    print(f"\nTotal: {len(pngs)} Attack F1 charts")
    for p in sorted(pngs):
        print(f"  {p}")


if __name__ == "__main__":
    main()
