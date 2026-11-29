"""
run_source_leakage_check.py — P1-1 Dataset Source-Leakage Sanity Check
（第二輪模擬審查 2026-08-13，進度.md P1-1）

【背景】
  NORMAL 流量 100% 來自 Kaggle e-commerce access-log 資料集（data/raw/kaggle.csv），
  ATTACK 流量（SQLi/XSS/LFI/Command_Injection/Bot/Scanner）100% 來自 OWASP ModSecurity
  WAF log（data/raw/owasp_v2.csv）。因此「資料集來源」（Kaggle vs OWASP）與「攻擊 label
  （NORMAL vs ATTACK）」在此資料集的建構方式下數學上完全等價 —— 若直接訓練一個
  「來源分類器」（source-as-label），只會重現既有 Direction A 的 Attack F1≈0.99，
  完全沒有新資訊，也回答不了審稿人真正關心的問題。

  因此本腳本改採兩段式診斷，label 欄位自始至終都是真實的 7 類攻擊 label（不是另外造
  一個 source 欄位 —— 因為兩者等價，沒有必要也沒有意義）：

  Part A — 類別特徵詞彙重疊分析（不訓練模型，純描述統計）
           針對 config.py categorical_features 的 5 個欄位，比較 Kaggle(NORMAL) 側
           與 OWASP(ATTACK) 側的唯一值集合有多少重疊。重疊度趨近 0，代表模型有機會
           單純背「看到這個 token → 判斷為這個來源／這個 label」，而非學到攻擊語意。

  Part B — 限制特徵集的 RandomForest 消融實驗（沿用 baselines.py 的
           RandomForestBaseline.fit/evaluate 介面 与 _compute_baseline_metrics 指標定義）
           1. Full features（對照組，應重現 outputs/fixed/results_Baselines.json 中
              RandomForest 的 F1 Macro≈0.88 / Attack F1≈0.995 數字，驗證本腳本管線正確）
           2. Artifact-only：僅 request_method + content_type
              （這兩個欄位理論上不該足以區分合法流量與惡意流量；若單靠它們就能預測
              label，就是資料集蒐集方式造成 artifact 洩漏的紅旗）
           3. All except status_code（進度.md 2026-05-31 已記載 status_code 經由 WAF
              403 回應造成已知洩漏；此變體排除 status_code，觀察其餘非語意特徵
              〔尤其 request_method/content_type〕是否仍獨立貢獻洩漏）

  使用與 run_baselines.py 完全相同的原始（未編碼）train/test 分割（load_raw_splits，
  seed=42），確保 Full-features 對照組數字可與 outputs/fixed/results_Baselines.json
  直接比較。

  本腳本為純診斷用途：不重新訓練任何深度學習模型，不修改 baselines.py /
  run_baselines.py / run_experiments_fixed.py。

輸出：
  outputs/validation/source_leakage_check.json — 機器可讀結果
  outputs/validation/source_leakage_check.md    — 論文/進度報告用摘要表格
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

from config import Config
from baselines import RandomForestBaseline, ATTACK_TYPES, _compute_baseline_metrics
from run_baselines import load_raw_splits, set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

OUT_DIR = Path("outputs/validation")

CATEGORICAL_FEATURES = ["request_method", "status_code", "content_type", "user_agent", "referrer"]
_ALL_CONT = ["url_depth", "query_string_len", "post_body_len", "inter_request_time"]
_ALL_CAT = ["request_method", "status_code", "content_type", "user_agent", "referrer"]


# ─────────────────────────────────────────────────────────────────────────────
# Part A — 類別特徵詞彙重疊分析
# ─────────────────────────────────────────────────────────────────────────────

def vocab_overlap_analysis(df: pd.DataFrame) -> dict:
    """
    df 為 balance_fixed() 之後的完整平衡資料集（train+val+test 合併，未編碼原始欄位）。
    由於資料集建構方式保證 NORMAL 100% 來自 Kaggle、ATTACK(非 NORMAL) 100% 來自 OWASP，
    這裡直接以 label=='NORMAL' 作為 Kaggle 來源的代理、label!='NORMAL' 作為 OWASP 來源
    的代理 —— 這正是 source label 與 attack label 等價這件事本身帶來的簡化，不是額外假設。
    """
    kaggle_df = df[df["label"] == "NORMAL"]
    owasp_df = df[df["label"] != "NORMAL"]

    results = {}
    for feat in CATEGORICAL_FEATURES:
        k_vals = kaggle_df[feat].astype(str)
        o_vals = owasp_df[feat].astype(str)

        k_set = set(k_vals.unique())
        o_set = set(o_vals.unique())
        inter = k_set & o_set
        union = k_set | o_set

        jaccard = len(inter) / len(union) if union else 0.0
        frac_owasp_in_kaggle = len(inter) / len(o_set) if o_set else 0.0
        frac_kaggle_in_owasp = len(inter) / len(k_set) if k_set else 0.0

        top5_kaggle = k_vals.value_counts().head(5)
        top5_owasp = o_vals.value_counts().head(5)

        results[feat] = {
            "n_unique_kaggle": len(k_set),
            "n_unique_owasp": len(o_set),
            "n_shared": len(inter),
            "jaccard": round(jaccard, 6),
            "frac_owasp_values_also_in_kaggle": round(frac_owasp_in_kaggle, 6),
            "frac_kaggle_values_also_in_owasp": round(frac_kaggle_in_owasp, 6),
            "top5_kaggle": {str(k): int(v) for k, v in top5_kaggle.items()},
            "top5_owasp": {str(k): int(v) for k, v in top5_owasp.items()},
        }
        logger.info(
            f"[VocabOverlap] {feat:15s} kaggle_uniq={len(k_set):6d} owasp_uniq={len(o_set):6d} "
            f"shared={len(inter):6d} jaccard={jaccard:.6f}"
        )
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Part B — 限制特徵集 RandomForest 消融
# ─────────────────────────────────────────────────────────────────────────────

def _encode_restricted(df: pd.DataFrame, cont_features: list, cat_features: list,
                        encoders: dict, fit: bool) -> np.ndarray:
    """
    與 baselines.RandomForestBaseline._encode 相同的編碼邏輯（連續特徵原值 + 類別特徵
    LabelEncoder 單欄整數編碼），但特徵集合可自由限制。不修改 baselines.py，只在此
    獨立複製鏡射邏輯，確保消融實驗的編碼方式與主要 RF baseline 一致、結果可比較。
    """
    parts = []
    if cont_features:
        cont = df[[c for c in cont_features if c in df.columns]].fillna(0).values
        parts.append(cont.astype(np.float32))
    for col in cat_features:
        col_str = df[col].astype(str).fillna("unknown")
        if fit:
            le = LabelEncoder()
            le.fit(col_str)
            encoders[col] = le
        else:
            le = encoders[col]
            known = set(le.classes_)
            col_str = col_str.apply(lambda v: v if v in known else le.classes_[0])
        le = encoders[col]
        encoded = le.transform(col_str).reshape(-1, 1).astype(np.float32)
        parts.append(encoded)
    return np.hstack(parts) if parts else np.zeros((len(df), 0), dtype=np.float32)


def fit_eval_restricted_rf(
    df_train: pd.DataFrame, df_test: pd.DataFrame,
    cont_features: list, cat_features: list,
    label_col: str = "label", attack_types: list = None, seed: int = 42,
) -> dict:
    """
    獨立的小型 RandomForest pipeline，特徵集可限制成任意 continuous/categorical 子集。
    重用 baselines._compute_baseline_metrics 計算指標，確保 F1 Macro / Attack F1 / MCC
    的定義與主線 RandomForestBaseline.evaluate() 完全一致，數字可直接比較。
    """
    if attack_types is None:
        attack_types = ATTACK_TYPES
    label2id = {lbl: i for i, lbl in enumerate(attack_types)}

    encoders: dict = {}
    X_train = _encode_restricted(df_train, cont_features, cat_features, encoders, fit=True)
    y_train = df_train[label_col].map(label2id).fillna(0).astype(int).values

    rf = RandomForestClassifier(
        n_estimators=200, max_depth=20, n_jobs=-1,
        random_state=seed, class_weight="balanced",
    )
    rf.fit(X_train, y_train)

    X_test = _encode_restricted(df_test, cont_features, cat_features, encoders, fit=False)
    y_test = df_test[label_col].map(label2id).fillna(0).astype(int).values
    y_pred = rf.predict(X_test)

    n_classes = len(attack_types)
    raw_proba = rf.predict_proba(X_test)
    proba = np.zeros((len(df_test), n_classes), dtype=np.float32)
    for col_idx, cls_id in enumerate(rf.classes_):
        cid = int(cls_id)
        if cid < n_classes:
            proba[:, cid] = raw_proba[:, col_idx]

    metrics = _compute_baseline_metrics(y_test, y_pred, attack_types, proba=proba)
    metrics["n_features"] = int(X_train.shape[1])
    metrics["cont_features"] = cont_features
    metrics["cat_features"] = cat_features
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Markdown 報告
# ─────────────────────────────────────────────────────────────────────────────

def _fmt(val, fmt=".4f"):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return format(val, fmt)


def render_md(vocab_results: dict, rf_results: dict) -> str:
    lines = [
        "# Dataset Source-Leakage Sanity Check（P1-1，2026-08-13 第二輪模擬審查）",
        "",
        "> 生成自 `run_source_leakage_check.py`。",
        "",
        "## 背景與方法說明",
        "",
        "NORMAL 流量 100% 來自 Kaggle e-commerce access-log，ATTACK 流量 100% 來自 OWASP "
        "ModSecurity WAF log，因此「資料集來源」與「攻擊 label」在此資料集中數學上完全等價。"
        "直接訓練「來源分類器」只會重現既有 Attack F1≈0.99，沒有新資訊。本檢查改採兩段式診斷：",
        "",
        "- **Part A**：類別特徵在 Kaggle(NORMAL) vs OWASP(ATTACK) 兩側的詞彙重疊度（純統計，不訓練模型）",
        "- **Part B**：限制特徵集的 RandomForest 消融（label 欄位仍是真實 7 類攻擊 label，"
        "因為與 source label 等價，沒有另造欄位的必要）",
        "",
        "## Part A — 類別特徵詞彙重疊分析",
        "",
        "| 特徵 | Kaggle 唯一值數 | OWASP 唯一值數 | 共同值數 | Jaccard | OWASP 值也在 Kaggle 的比例 | Kaggle 值也在 OWASP 的比例 |",
        "|------|-----------------|-----------------|----------|---------|------------------------------|------------------------------|",
    ]
    for feat, r in vocab_results.items():
        lines.append(
            f"| {feat} | {r['n_unique_kaggle']:,} | {r['n_unique_owasp']:,} | {r['n_shared']:,} "
            f"| {_fmt(r['jaccard'])} | {_fmt(r['frac_owasp_values_also_in_kaggle'])} "
            f"| {_fmt(r['frac_kaggle_values_also_in_owasp'])} |"
        )

    lines += ["", "### Top-5 最常見值（每個來源）", ""]
    for feat, r in vocab_results.items():
        lines.append(f"**{feat}**")
        lines.append("")
        lines.append("| 來源 | Top-5（值:次數） |")
        lines.append("|------|-------------------|")
        kaggle_top = ", ".join(f"`{k}`:{v}" for k, v in r["top5_kaggle"].items())
        owasp_top = ", ".join(f"`{k}`:{v}" for k, v in r["top5_owasp"].items())
        lines.append(f"| Kaggle(NORMAL) | {kaggle_top} |")
        lines.append(f"| OWASP(ATTACK) | {owasp_top} |")
        lines.append("")

    lines += [
        "## Part B — 限制特徵集 RandomForest 消融",
        "",
        "使用與 `run_baselines.py`（`load_raw_splits`）完全相同的 train/test 分割（seed=42）。"
        "label 為真實 7 類攻擊 label（NORMAL 排除，XSS 依 `balance_fixed` 排除）。",
        "",
        "| 變體 | 特徵 | 特徵數 | F1 Macro | Attack F1 | MCC | Precision | Recall |",
        "|------|------|--------|----------|-----------|-----|-----------|--------|",
    ]

    def _row(name, feat_desc, m):
        return (
            f"| {name} | {feat_desc} | {m.get('n_features', 'N/A')} "
            f"| {_fmt(m.get('f1_macro'))} | {_fmt(m.get('attack_f1'))} | {_fmt(m.get('mcc'))} "
            f"| {_fmt(m.get('precision'))} | {_fmt(m.get('recall'))} |"
        )

    full = rf_results["Full_features_control"]
    artifact = rf_results["Artifact_only_method_contenttype"]
    no_status = rf_results["All_except_status_code"]

    lines.append(_row("1. Full features（對照組）", "全部 4 連續 + 5 類別特徵", full))
    lines.append(_row("2. Artifact-only", "僅 request_method + content_type", artifact))
    lines.append(_row("3. All except status_code", "4 連續 + 4 類別（排除 status_code）", no_status))

    lines += [
        "",
        "### Per-class F1",
        "",
        "| 攻擊類型 | Full | Artifact-only | No-status_code |",
        "|---------|------|----------------|-----------------|",
    ]
    classes = list(full.get("f1_per_class", {}).keys())
    for cls in classes:
        lines.append(
            f"| {cls} | {_fmt(full['f1_per_class'].get(cls))} "
            f"| {_fmt(artifact['f1_per_class'].get(cls))} "
            f"| {_fmt(no_status['f1_per_class'].get(cls))} |"
        )

    lines += [
        "",
        "## 解讀",
        "",
        "- 若 **Artifact-only**（僅 request_method + content_type，兩個直覺上不該足以區分合法／"
        "惡意流量的欄位）就能達到接近 Full-features 的 F1，這是資料集蒐集方式造成 artifact 洩漏"
        "（而非攻擊語意學習）的直接證據。",
        "- **All except status_code** 用來隔離「除了已知的 status_code 洩漏之外，其餘非語意特徵"
        "是否仍獨立貢獻洩漏」。若其 F1 仍遠高於合理基準（如規則式 WAF），代表洩漏不只來自 "
        "status_code 一個因子。",
        "- Part A 的重疊度數字提供機制解釋：Jaccard 越接近 0，代表模型有更多「捷徑」可以不學語意"
        "就分辨兩個來源／兩個 label。",
    ]
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = Config()
    cfg.owasp_path = "data/raw/owasp_v2.csv"
    cfg.output_dir = str(OUT_DIR)
    set_seed(cfg.seed)

    logger.info("\n" + "=" * 60)
    logger.info("run_source_leakage_check.py — P1-1 Dataset Source-Leakage Check")
    logger.info("=" * 60)

    # ── 與 run_baselines.py 完全相同的原始資料分割 ──────────────────────────────
    df_train, df_val, df_test = load_raw_splits(cfg)
    attack_types = cfg.attack_types

    # ── Part A — 詞彙重疊分析 ────────────────────────────────────────────────────
    logger.info("\n[Part A] 類別特徵詞彙重疊分析（train+val+test 合併的平衡資料集）...")
    df_full = pd.concat([df_train, df_val, df_test], ignore_index=True)
    vocab_results = vocab_overlap_analysis(df_full)

    # ── Part B — 限制特徵集 RF 消融 ──────────────────────────────────────────────
    logger.info("\n[Part B] 限制特徵集 RandomForest 消融實驗...")

    logger.info("  [B1/3] Full features（對照組，應重現 results_Baselines.json 的 RF 數字）...")
    rf_full = RandomForestBaseline(n_estimators=200, max_depth=20, seed=cfg.seed)
    rf_full.fit(df_train, label_col="label", attack_types=attack_types)
    full_metrics = rf_full.evaluate(df_test, label_col="label", attack_types=attack_types)
    full_metrics["n_features"] = len(_ALL_CONT) + len(_ALL_CAT)
    full_metrics["cont_features"] = _ALL_CONT
    full_metrics["cat_features"] = _ALL_CAT
    logger.info(
        f"  [Full]           F1={full_metrics['f1_macro']:.4f}  "
        f"AttackF1={full_metrics['attack_f1']:.4f}  MCC={full_metrics['mcc']:.4f}"
    )

    logger.info("  [B2/3] Artifact-only（request_method + content_type）...")
    artifact_metrics = fit_eval_restricted_rf(
        df_train, df_test, cont_features=[], cat_features=["request_method", "content_type"],
        attack_types=attack_types, seed=cfg.seed,
    )
    logger.info(
        f"  [Artifact-only]  F1={artifact_metrics['f1_macro']:.4f}  "
        f"AttackF1={artifact_metrics['attack_f1']:.4f}  MCC={artifact_metrics['mcc']:.4f}"
    )

    logger.info("  [B3/3] All except status_code...")
    no_status_cat = [c for c in _ALL_CAT if c != "status_code"]
    no_status_metrics = fit_eval_restricted_rf(
        df_train, df_test, cont_features=_ALL_CONT, cat_features=no_status_cat,
        attack_types=attack_types, seed=cfg.seed,
    )
    logger.info(
        f"  [No-status_code] F1={no_status_metrics['f1_macro']:.4f}  "
        f"AttackF1={no_status_metrics['attack_f1']:.4f}  MCC={no_status_metrics['mcc']:.4f}"
    )

    rf_results = {
        "Full_features_control": full_metrics,
        "Artifact_only_method_contenttype": artifact_metrics,
        "All_except_status_code": no_status_metrics,
    }

    # ── 組合輸出 ──────────────────────────────────────────────────────────────
    output = {
        "note": (
            "Source label (Kaggle vs OWASP) is mathematically identical to the attack label "
            "(NORMAL vs ATTACK) by dataset construction, so no separate source-classifier was "
            "trained. Part A reports categorical vocabulary overlap between Kaggle(NORMAL) and "
            "OWASP(ATTACK) rows. Part B reports RandomForest ablations restricted to subsets of "
            "features to probe whether non-semantic artifact features alone predict the label."
        ),
        "part_a_vocab_overlap": vocab_results,
        "part_b_rf_ablation": rf_results,
    }

    out_json = OUT_DIR / "source_leakage_check.json"
    out_json.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"\nsource_leakage_check.json → {out_json}")

    md = render_md(vocab_results, rf_results)
    out_md = OUT_DIR / "source_leakage_check.md"
    out_md.write_text(md, encoding="utf-8")
    logger.info(f"source_leakage_check.md → {out_md}")

    # ── 最終摘要 ──────────────────────────────────────────────────────────────
    logger.info("\n" + "=" * 60)
    logger.info("完成！F1 Macro / Attack F1 對比摘要：")
    logger.info(f"  Full features       : F1={full_metrics['f1_macro']:.4f}  AttackF1={full_metrics['attack_f1']:.4f}")
    logger.info(f"  Artifact-only        : F1={artifact_metrics['f1_macro']:.4f}  AttackF1={artifact_metrics['attack_f1']:.4f}")
    logger.info(f"  All except status_code: F1={no_status_metrics['f1_macro']:.4f}  AttackF1={no_status_metrics['attack_f1']:.4f}")
    logger.info("=" * 60)

    return output


if __name__ == "__main__":
    main()
