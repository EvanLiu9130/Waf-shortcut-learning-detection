"""
run_csic_style_neutralized_eval.py — "CSIC-style neutralization" retrain (2026-08-28)

背景：
  TODO_v5審稿問題_2026-08-28.md 第 2 點：Kaggle(NORMAL, 2019電商) 與 OWASP(ATTACK, 2025)
  異源設計是否讓論文的高分部分來自「資料集格式痕跡」而非攻擊語意，審稿人質疑摘要承諾的
  CSIC 對照也一直沒有兌現。

  outputs/csic/（run_csic_experiment.py，已完成，2026-05-26）用外部 CSIC 2010 資料集
  做「同源」對照，但 CSIC 年代久遠、與主資料集完全不同筆資料，說服力有限。

  本腳本改用使用者的想法：不換資料集，而是把 Kaggle+OWASP 這組真正要投稿的資料，
  處理成「結構上類似 CSIC」的樣子——即中和已知洩漏最大的兩個欄位：
    - status_code → 全部設為常數 200（CSIC 因為只有 request 沒有 response，parse_csic.py
      本來就是把 status_code 統一設 200，兩個類別因此天生無法用這個欄位區分）
    - referrer    → 全部設為空字串（CSIC 資料集沒有 Referer 欄位，parse_csic.py 本來就是
      設成 ""，兩個類別因此天生無法用這個欄位區分）
  其餘 7 個欄位（含 user_agent、request_method、content_type 等）維持原樣、不刪除。
  這跟先前 run_clean_features_eval.py（P1-1 追加驗證）不同：那次是「直接把 user_agent/
  referrer 兩個欄位從特徵集拿掉」，這次是「保留全部 9 個特徵、不改變模型輸入維度，只把
  status_code/referrer 的『值』中和成單一常數」，模擬 CSIC 資料本身在這兩個欄位上天生沒有
  區分力的狀態，是更接近 CSIC 結構、但用的是本論文真正要投稿的 Kaggle+OWASP 資料。

做法：
  完全重用 run_experiments_fixed.py 既有的機器（Config / load_owasp / load_kaggle /
  extract_features / clean / balance_fixed / DataPreprocessor / make_seq_loaders /
  make_gnn_loaders / Trainer / measure_inference_time），只在 clean() 之後、
  balance_fixed() 之前插入一步「中和」，其餘管線（切分比例、seed、平衡邏輯、訓練超參數）
  與 Direction A 的 Full 完全相同，確保與 outputs/fixed/results_A.json 的 Full 數字可直接
  比較。

  不修改 config.py / data/preprocess.py / run_experiments_fixed.py / run_csic_experiment.py /
  run_clean_features_eval.py，這些檔案與其既有結果維持原樣、不覆蓋。

輸出（獨立目錄，不覆蓋任何既有結果）：
  outputs/validation/csic_style_neutralized/results_csic_style_neutralized.json
  outputs/validation/csic_style_neutralized/csic_style_neutralized_summary.md
  outputs/validation/csic_style_neutralized/ckpt/*_best.pt（獨立 checkpoint，不覆蓋 outputs/fixed/）

用法：
  "/c/Users/user/rtx5060_env/Scripts/python.exe" run_csic_style_neutralized_eval.py
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from config import Config
from data.preprocess import load_owasp, load_kaggle, extract_features, clean, DataPreprocessor
from models import LSTMDetector, GNNDetector, TransformerDetector
from train import Trainer
from evaluate import measure_inference_time
from run_experiments_fixed import set_seed, balance_fixed, make_seq_loaders, make_gnn_loaders

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

OUT_DIR = Path("outputs/validation/csic_style_neutralized")
CKPT_DIR = OUT_DIR / "ckpt"

# 參考基準：既有 Direction A（Full features，異源，未中和）結果，僅供最後列印對照，不參與訓練
MAIN_RESULT_A = Path("outputs/fixed/results_A.json")


# ─── 中和：把 status_code / referrer 改成 CSIC 天生具備的常數值 ─────────────────

def neutralize_csic_style(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["status_code"] = 200        # 比照 parse_csic.py：request-only 資料集統一設 200
    df["referrer"] = ""            # 比照 parse_csic.py：此資料集無 Referer 欄位
    return df


def prepare_data_neutralized(cfg: Config):
    df_owasp = load_owasp(cfg.owasp_path)
    df_nginx = load_kaggle(cfg.nginx_path)

    df = pd.concat([
        extract_features(df_owasp),
        extract_features(df_nginx),
    ], ignore_index=True)

    df = clean(df)
    df = neutralize_csic_style(df)          # ← 唯一與 run_experiments_fixed.prepare_data() 的差異
    df = balance_fixed(df, seed=cfg.seed)

    df_train, df_tmp = train_test_split(
        df, test_size=cfg.val_ratio + cfg.test_ratio,
        random_state=cfg.seed, stratify=df["label"],
    )
    test_frac = cfg.test_ratio / (cfg.val_ratio + cfg.test_ratio)
    df_val, df_test = train_test_split(
        df_tmp, test_size=test_frac, random_state=cfg.seed, stratify=df_tmp["label"],
    )

    prep = DataPreprocessor(cfg)
    df_train = prep.fit_transform(df_train)
    df_val = prep.transform(df_val)
    df_test = prep.transform(df_test)

    logger.info(f"[Neutralized] Split — train:{len(df_train):,} val:{len(df_val):,} test:{len(df_test):,}")
    logger.info(f"[Neutralized] status_code unique (raw pre-encode): constant=200")
    logger.info(f"[Neutralized] referrer unique (raw pre-encode): constant=''")
    return df_train, df_val, df_test, prep


def _save(results: dict, out_path: Path) -> None:
    def strip(d):
        for k, v in list(d.items()):
            if isinstance(v, dict):
                strip(v)
            elif k == "report":
                d[k] = "(see log)"
    strip(results)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"Results saved -> {out_path}")


def run_neutralized(df_train, df_val, df_test, cfg: Config, vocab_sizes: list) -> dict:
    results = {}
    architectures = {
        "LSTM":        (LSTMDetector(cfg, vocab_sizes),        False),
        "Transformer": (TransformerDetector(cfg, vocab_sizes), False),
        "GNN":         (GNNDetector(cfg, vocab_sizes),         True),
    }
    for name, (model, is_gnn) in architectures.items():
        if is_gnn:
            train_l, val_l, test_l = make_gnn_loaders(df_train, df_val, df_test, cfg)
        else:
            train_l, val_l, test_l = make_seq_loaders(df_train, df_val, df_test, cfg)

        trainer = Trainer(model, cfg, f"{name}_CSICStyle", is_gnn=is_gnn)
        trainer.fit(train_l, val_l)

        metrics = trainer.eval_epoch(test_l)
        inf_time = measure_inference_time(model, test_l, cfg, is_gnn=is_gnn)
        metrics["inference_ms"] = inf_time

        results[name] = metrics
        logger.info(
            f"[CSICStyle/{name}] F1_macro={metrics['f1_macro']:.4f}  "
            f"AttackF1={metrics['attack_f1']:.4f}  MCC={metrics['mcc']:.4f}  "
            f"AUC={metrics.get('roc_auc', float('nan'))}"
        )
    return results


def render_summary_md(neutralized: dict) -> str:
    main_a = {}
    if MAIN_RESULT_A.exists():
        main_a = json.loads(MAIN_RESULT_A.read_text(encoding="utf-8")).get("A", {})

    lines = [
        "# CSIC-Style Neutralization Retrain Summary（2026-08-28）",
        "",
        "> 生成自 `run_csic_style_neutralized_eval.py`。",
        "> 回應審稿意見 #2（`TODO_v5審稿問題_2026-08-28.md`）：把 Kaggle+OWASP 這組真正要投稿的",
        "> 資料，中和 `status_code`（→常數 200）與 `referrer`（→常數空字串）這兩個已知洩漏最大",
        "> 的欄位（source-leakage 分析中合計佔 78% feature importance），模擬 CSIC 資料本身在",
        "> 這兩個欄位上天生沒有區分力的狀態，藉此用同一批投稿資料而非外部 CSIC 資料集，直接檢驗",
        "> 「異源設計是否讓分數虛高」這個疑慮。",
        "",
        "## 設定",
        "",
        "- 與 Direction A 完全相同的資料前處理與切分（seed=42, owasp_v2.csv + kaggle.csv,",
        "  `balance_fixed`, val_ratio/test_ratio 相同）",
        "- 特徵集維持 Full（9 個特徵、embedding 維度全部不變），只中和 `status_code`／`referrer`",
        "  的『值』，不刪除欄位",
        "- 訓練方式與 Direction A 相同：單次訓練 + early stopping（非 5-fold CV）",
        "",
        "## 結果：Full（異源，未中和） vs CSIC-Style（異源，已中和）",
        "",
        "| 模型 | 指標 | Full | CSIC-Style Neutralized | Δ (Full − Neutralized) |",
        "|---|---|---|---|---|",
    ]

    for arch in ["LSTM", "Transformer", "GNN"]:
        full = main_a.get(arch, {})
        neu = neutralized.get(arch, {})
        for metric_key, metric_label in [
            ("f1_macro", "F1 Macro"), ("attack_f1", "Attack F1"),
            ("pr_auc", "PR-AUC"), ("mcc", "MCC"), ("roc_auc", "ROC-AUC"),
        ]:
            fv = full.get(metric_key)
            nv = neu.get(metric_key)
            if fv is None or nv is None:
                continue
            lines.append(f"| {arch} | {metric_label} | {fv:.4f} | {nv:.4f} | {fv - nv:+.4f} |")

    lines += [
        "",
        "## 解讀（依實際數字填寫，先看數字再判斷方向）",
        "",
        "- 若 Neutralized 版本 F1 Macro／MCC 明顯低於 Full（類似 P1-1 拿掉 user_agent/referrer",
        "  欄位、或拿掉 status_code 的消融結果），代表這兩個欄位對「異源」資料集的高分有實質貢獻，",
        "  支持「部分高分來自資料集格式痕跡」的疑慮，可作為比外部 CSIC 對照更有力的證據放進",
        "  Section IV 或 Limitations。",
        "- 若 Neutralized 版本分數幾乎不變，代表模型主要依賴其餘欄位（如 user_agent、",
        "  request_method）學習，`status_code`／`referrer` 本身不是主要洩漏來源——但這與先前",
        "  `outputs/validation/source_leakage_check.md` 的 RF feature importance（status_code",
        "  44% + referrer 34% = 78%）矛盾，若出現這種結果需要進一步排查（例如深度模型的",
        "  embedding 是否仍能從其他欄位重建等價資訊）。",
        "",
        "本檔案不含最終結論判斷——結果數字由本次執行的 log 與",
        "`results_csic_style_neutralized.json` 決定，撰寫論文段落前請先核對實際數字。",
    ]
    return "\n".join(lines)


def main():
    cfg = Config()
    cfg.owasp_path = "data/raw/owasp_v2.csv"           # 與 run_experiments_fixed.main() 相同
    cfg.output_dir = str(CKPT_DIR)                      # 獨立 checkpoint 目錄，不覆蓋 outputs/fixed

    set_seed(cfg.seed)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not Path(cfg.owasp_path).exists():
        raise FileNotFoundError(f"找不到 {cfg.owasp_path}，請先執行：python data/parse_owasp_v2.py")

    logger.info(f"Output dir (checkpoints): {cfg.output_dir}")
    logger.info(f"Results dir: {OUT_DIR}")
    logger.info("Neutralizing status_code -> 200 (constant), referrer -> '' (constant)")

    df_train, df_val, df_test, prep = prepare_data_neutralized(cfg)
    vocab_sizes = prep.vocab_sizes()
    cfg.vocab_sizes = vocab_sizes

    neutralized_results = run_neutralized(df_train, df_val, df_test, cfg, vocab_sizes)

    results = {"CSICStyleNeutralized": neutralized_results}
    _save(results, OUT_DIR / "results_csic_style_neutralized.json")

    md = render_summary_md(neutralized_results)
    (OUT_DIR / "csic_style_neutralized_summary.md").write_text(md, encoding="utf-8")

    logger.info("\n" + "=" * 60)
    logger.info("CSIC-style neutralization retrain complete.")
    logger.info(f"Results in: {OUT_DIR}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
