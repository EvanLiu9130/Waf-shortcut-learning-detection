"""
run_csic_vocab_overlap_check.py — CSIC vs. Kaggle+OWASP 類別特徵重疊度對照（2026-08-28）

背景：
  run_source_leakage_check.py（P1-1）發現 Kaggle(NORMAL) 與 OWASP(ATTACK) 兩側的
  user_agent/referrer 詞彙幾乎完全不相交（Jaccard≈0.027 / 0.001），這是異源設計
  造成洩漏的直接證據。

  今天新做的 run_csic_style_neutralized_eval.py 用「中和 status_code/referrer」
  模擬 CSIC 的結構，但沒有驗證一件事：CSIC 本身的 NORMAL vs ATTACK 在其餘欄位
  （尤其 user_agent、request_method、content_type）是否也有類似的洩漏型態？
  如果 CSIC 的 user_agent 兩側重疊度也很低，那 CSIC 作為「同源對照組」的說服力
  就要打折扣——因為它一樣可能靠 artifact 而非語意達到高分。反之，如果 CSIC 的
  user_agent 重疊度遠高於 Kaggle/OWASP，就能佐證 CSIC 是更乾淨的同源基準，
  今天中和實驗的結果（F1 Macro 掉幅比拿掉 UA/referrer 小）更可信。

做法：
  完全重用 run_source_leakage_check.py 既有的 vocab_overlap_analysis() 函數，
  套用在 CSIC 的 NORMAL/ATTACK 兩側（而非 Kaggle/OWASP），不修改該檔案。
  同時讀取既有 outputs/validation/source_leakage_check.json 的 Kaggle/OWASP
  結果，並列輸出對照表。

不修改任何既有結果檔案（source_leakage_check.json/.md、csic 相關檔案）。

輸出：
  outputs/validation/csic_vocab_overlap_check.json
  outputs/validation/csic_vocab_overlap_check.md

用法：
  "/c/Users/user/rtx5060_env/Scripts/python.exe" run_csic_vocab_overlap_check.py
"""
import json
import logging
from pathlib import Path

import pandas as pd

from data.preprocess import extract_features, clean, balance
from run_source_leakage_check import vocab_overlap_analysis, CATEGORICAL_FEATURES

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

OUT_DIR = Path("outputs/validation")
CSIC_CSV = "data/raw/csic/csic.csv"
KAGGLE_OWASP_RESULT = OUT_DIR / "source_leakage_check.json"


def prepare_csic_balanced() -> pd.DataFrame:
    """比照 run_csic_experiment.prepare_csic_data 的前三步（載入/擷取/清洗/平衡），
    但不切分、不編碼——只需要原始（未編碼）欄位供詞彙重疊分析使用。"""
    df_raw = pd.read_csv(CSIC_CSV, low_memory=False)
    df = extract_features(df_raw)
    df = clean(df)
    df = balance(df, seed=42)
    logger.info(f"CSIC balanced: {len(df):,} rows\n{df['label'].value_counts()}")
    return df


def _fmt(v, fmt=".4f"):
    return format(v, fmt) if isinstance(v, (int, float)) else "N/A"


def render_md(csic_results: dict, ko_results: dict) -> str:
    lines = [
        "# CSIC vs. Kaggle+OWASP — 類別特徵重疊度對照（2026-08-28）",
        "",
        "> 生成自 `run_csic_vocab_overlap_check.py`。比較 CSIC 2010（同源，NORMAL/ATTACK",
        "> 來自同一 web app）與 Kaggle+OWASP（異源，`source_leakage_check.md`，P1-1）",
        "> 在同一組類別特徵上的 NORMAL/ATTACK 兩側詞彙重疊度（Jaccard）。",
        "> 目的：檢驗 CSIC 是否真的是「乾淨」的同源對照組，而非同樣帶有 artifact 洩漏。",
        "",
        "| 特徵 | CSIC Jaccard | Kaggle+OWASP Jaccard | 解讀 |",
        "|------|--------------|------------------------|------|",
    ]
    for feat in CATEGORICAL_FEATURES:
        c = csic_results.get(feat, {})
        k = ko_results.get(feat, {})
        c_j = c.get("jaccard")
        k_j = k.get("jaccard")
        if c_j is not None and k_j is not None:
            if c_j > k_j + 0.05:
                note = "CSIC 重疊度明顯較高 → 該欄位在 CSIC 上較不構成 source-artifact 捷徑"
            elif c_j < k_j - 0.05:
                note = "CSIC 重疊度明顯較低 → CSIC 在該欄位上洩漏風險可能更高"
            else:
                note = "兩者相近"
        else:
            note = "N/A"
        lines.append(f"| {feat} | {_fmt(c_j)} | {_fmt(k_j)} | {note} |")

    lines += [
        "",
        "## 各特徵唯一值數與重疊值數",
        "",
        "| 特徵 | CSIC NORMAL 唯一值 | CSIC ATTACK 唯一值 | CSIC 共同值 | K+O Kaggle 唯一值 | K+O OWASP 唯一值 | K+O 共同值 |",
        "|------|---------------------|---------------------|-------------|---------------------|---------------------|-------------|",
    ]
    for feat in CATEGORICAL_FEATURES:
        c = csic_results.get(feat, {})
        k = ko_results.get(feat, {})
        lines.append(
            f"| {feat} | {c.get('n_unique_kaggle', 'N/A')} | {c.get('n_unique_owasp', 'N/A')} "
            f"| {c.get('n_shared', 'N/A')} | {k.get('n_unique_kaggle', 'N/A')} "
            f"| {k.get('n_unique_owasp', 'N/A')} | {k.get('n_shared', 'N/A')} |"
        )
    lines += [
        "",
        "（註：`vocab_overlap_analysis()` 欄位命名沿用 Kaggle/OWASP 情境的",
        "`n_unique_kaggle`/`n_unique_owasp`，套用在 CSIC 時分別對應 CSIC 的",
        "NORMAL 側／ATTACK 側，並非真的來自 Kaggle 或 OWASP。)",
        "",
        "## 解讀（依實際數字填寫，先看數字再判斷方向）",
        "",
        "- 若 CSIC 的 `user_agent`／`referrer` Jaccard 明顯高於 Kaggle+OWASP，代表 CSIC",
        "  的 NORMAL/ATTACK 兩側确實共用同一套來源慣例（同一 web app 產生），是比",
        "  Kaggle+OWASP 更乾淨的同源基準，今天 `run_csic_style_neutralized_eval.py`",
        "  的中和實驗結果（F1 Macro 掉幅小於拿掉 UA/referrer 的 Clean 消融）更值得信任。",
        "- 若 CSIC 的 Jaccard 同樣偏低，代表 CSIC 本身也可能有其他形式的 artifact",
        "  洩漏（例如攻擊流量是自動化工具產生、UA 字串本身就與正常瀏覽器不同），",
        "  此時 CSIC 對照組的說服力需要更保守地看待，不能簡單視為「同源=乾淨」。",
        "",
        "本檔案不含最終結論判斷——請先核對實際數字再寫入論文或待決策文件。",
    ]
    return "\n".join(lines)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not KAGGLE_OWASP_RESULT.exists():
        raise FileNotFoundError(
            f"找不到 {KAGGLE_OWASP_RESULT}，請先執行 run_source_leakage_check.py"
        )
    ko_full = json.loads(KAGGLE_OWASP_RESULT.read_text(encoding="utf-8"))
    ko_results = ko_full["part_a_vocab_overlap"]

    df_csic = prepare_csic_balanced()
    csic_results = vocab_overlap_analysis(df_csic)

    output = {
        "note": (
            "CSIC-side NORMAL/ATTACK vocabulary overlap, using the same "
            "vocab_overlap_analysis() logic as source_leakage_check.json's "
            "part_a_vocab_overlap (Kaggle vs OWASP), applied instead to CSIC 2010's "
            "own NORMAL vs ATTACK split. Field names n_unique_kaggle/n_unique_owasp "
            "are reused from that function and correspond to CSIC's NORMAL/ATTACK "
            "sides respectively, not to Kaggle or OWASP."
        ),
        "csic_vocab_overlap": csic_results,
        "kaggle_owasp_vocab_overlap_reference": ko_results,
    }
    out_json = OUT_DIR / "csic_vocab_overlap_check.json"
    out_json.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"-> {out_json}")

    md = render_md(csic_results, ko_results)
    out_md = OUT_DIR / "csic_vocab_overlap_check.md"
    out_md.write_text(md, encoding="utf-8")
    logger.info(f"-> {out_md}")

    logger.info("\n" + "=" * 60)
    logger.info("Jaccard comparison (CSIC vs Kaggle+OWASP):")
    for feat in CATEGORICAL_FEATURES:
        c_j = csic_results.get(feat, {}).get("jaccard")
        k_j = ko_results.get(feat, {}).get("jaccard")
        logger.info(f"  {feat:15s} CSIC={_fmt(c_j)}  K+O={_fmt(k_j)}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
