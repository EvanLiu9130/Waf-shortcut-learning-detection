"""
CSIC 2010 歷史演算法基準對照實驗（完全獨立於主實驗）

【定位聲明 — 重要】
  本實驗使用 CSIC 2010 資料集（西班牙高等科學研究院，2010 年）。
  CSIC 2010 屬於「歷史演算法基準（Historical Algorithm Baseline）」，
  其用途為：
    ✓ 驗證本文演算法架構在同源（homogeneous）資料上的區別能力
    ✓ 與早期文獻（2010–2016）進行演算法層面的橫向比較
    ✗ 【不代表現代真實環境驗證】
    ✗ 【不代表 TLS 1.3 / HTTP/2 加密流量的泛化能力】

  理由（限制，Limitations）：
    - CSIC 2010 不含 HTTP/2、HTTP/3 或 TLS 握手特徵
    - 缺乏現代 Web 框架（React、Next.js、GraphQL）的請求模式
    - 攻擊流量為 2010 年前的 WAF 繞過手法，不涵蓋零時差漏洞
    - 現代 WAF（如 ModSecurity CRS v4）已可規則式封鎖 CSIC 2010 中的多數攻擊

  在論文撰寫時，CSIC 2010 的結果必須置於獨立的「歷史基準對照」小節，
  並在 Limitations 章節主動承認上述時間局限性。

目的：
  主實驗（Kaggle NGINX + OWASP）的正常流量與攻擊流量來源不同（Distribution Mismatch）。
  本腳本使用 CSIC 2010（同一 web app 產生的正常 + 攻擊流量）作為對照，
  驗證模型在無分布差異的同源資料上具備更高的區別能力。
  此結果僅用於說明分布差異的影響，不作為現代環境泛化能力的佐證。

隔離原則：
  - 輸出目錄：outputs/csic/（不觸碰 outputs/、outputs/fixed/、outputs/fixed_v2/）
  - 資料來源：data/raw/csic/csic.csv（由 data/parse_csic.py 產生）
  - 不修改任何主實驗檔案（config.py、preprocess.py、run_experiments_fixed.py 等）

執行前置：
  1. 下載 Kaggle miroslavgasparek/csic-2010-http-dataset
     將 normalTrafficTraining.txt / normalTrafficTest.txt / anomalousTrafficTest.txt
     放入 data/raw/csic_raw/
  2. python data/parse_csic.py          → 產生 data/raw/csic/csic.csv
  3. python run_csic_experiment.py      → 結果存入 outputs/csic/

輸出：
  outputs/csic/results_A.json          — CSIC 歷史基準結果（NORMAL vs ATTACK 二元分類）
  outputs/csic/comparison_summary.txt  — 與主實驗 Fixed_v2 的對照摘要（含限制聲明）
"""
import json
import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torch_geometric.loader import DataLoader as GNNDataLoader

# ── 從主實驗 import 純工具函式（不 import 主實驗資料流程）────────────────────────
from config import Config
from data.preprocess import extract_features, clean, balance, DataPreprocessor
from data.dataset import TrafficSessionDataset, GNNSessionDataset
from models import LSTMDetector, GNNDetector, TransformerDetector
from train import Trainer
from evaluate import compute_metrics, measure_inference_time

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ── CSIC 專用設定（不影響任何主實驗 Config 欄位）─────────────────────────────────
CSIC_CSV      = "data/raw/csic/csic.csv"
CSIC_OUT_DIR  = "outputs/csic"

# 主實驗 Fixed_v2 結果路徑（僅用於最後列印對照表，不參與訓練）
MAIN_RESULT_A = "outputs/fixed_v2/results_A.json"


def _make_csic_config() -> Config:
    """建立 CSIC 專屬 Config 實例，不修改全域預設值。"""
    cfg = Config()
    # 只覆蓋與 CSIC 不同的欄位
    cfg.attack_types = ["NORMAL", "ATTACK"]   # 二元：num_classes 自動變為 2
    cfg.output_dir   = CSIC_OUT_DIR
    # 其餘超參數（session_len, batch_size, lr, ...）沿用主實驗預設值，確保可比性
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── 資料載入（CSIC 專用，不呼叫 load_owasp / load_kaggle）────────────────────────

def load_csic(path: str) -> pd.DataFrame:
    """載入 parse_csic.py 產生的 CSV，label 欄位已含 NORMAL / ATTACK。"""
    df = pd.read_csv(path, low_memory=False)
    # 確認 label 欄位正確
    unexpected = set(df["label"].unique()) - {"NORMAL", "ATTACK"}
    if unexpected:
        logger.warning(f"意外的 label 值：{unexpected}，將移除")
        df = df[df["label"].isin(["NORMAL", "ATTACK"])].copy()
    logger.info(f"CSIC loaded: {len(df):,} rows\n{df['label'].value_counts()}")
    return df


# ── 資料準備（CSIC 獨立流程）─────────────────────────────────────────────────────

def prepare_csic_data(cfg: Config):
    """
    CSIC 資料準備流程：
      載入 → 特徵擷取 → 清洗 → 平衡（NORMAL vs ATTACK 二元）→ 切分 → 編碼
    """
    df_raw = load_csic(CSIC_CSV)
    df = extract_features(df_raw)
    df = clean(df)
    df = balance(df, seed=cfg.seed)   # 標準平衡（NORMAL : ATTACK = 1:1）

    df_train, df_tmp = train_test_split(
        df, test_size=cfg.val_ratio + cfg.test_ratio,
        random_state=cfg.seed, stratify=df["label"],
    )
    test_frac = cfg.test_ratio / (cfg.val_ratio + cfg.test_ratio)
    df_val, df_test = train_test_split(
        df_tmp, test_size=test_frac,
        random_state=cfg.seed, stratify=df_tmp["label"],
    )

    prep = DataPreprocessor(cfg)
    df_train = prep.fit_transform(df_train)
    df_val   = prep.transform(df_val)
    df_test  = prep.transform(df_test)

    logger.info(f"CSIC Split — train:{len(df_train):,} val:{len(df_val):,} test:{len(df_test):,}")
    return df_train, df_val, df_test, prep


# ── DataLoader 工廠（與主實驗相同的建構邏輯，獨立定義）─────────────────────────────

def _seq_loaders(df_train, df_val, df_test, cfg):
    kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, pin_memory=True)
    return (
        DataLoader(TrafficSessionDataset(df_train, cfg), shuffle=True,  **kw),
        DataLoader(TrafficSessionDataset(df_val,   cfg), shuffle=False, **kw),
        DataLoader(TrafficSessionDataset(df_test,  cfg), shuffle=False, **kw),
    )


def _gnn_loaders(df_train, df_val, df_test, cfg):
    kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers)
    return (
        GNNDataLoader(GNNSessionDataset(df_train, cfg), shuffle=True,  **kw),
        GNNDataLoader(GNNSessionDataset(df_val,   cfg), shuffle=False, **kw),
        GNNDataLoader(GNNSessionDataset(df_test,  cfg), shuffle=False, **kw),
    )


# ── 方向 A（CSIC 版本）：NORMAL vs ATTACK 二元基準性能 ─────────────────────────────

def run_csic_direction_a(df_train, df_val, df_test, cfg, vocab_sizes) -> dict:
    logger.info("\n" + "="*60 + "\nCSIC Direction A — Binary Detection (NORMAL vs ATTACK)\n" + "="*60)
    results = {}

    architectures = {
        "LSTM":        (LSTMDetector(cfg, vocab_sizes),        False),
        "Transformer": (TransformerDetector(cfg, vocab_sizes),  False),
        "GNN":         (GNNDetector(cfg, vocab_sizes),          True),
    }

    for name, (model, is_gnn) in architectures.items():
        if is_gnn:
            train_l, val_l, test_l = _gnn_loaders(df_train, df_val, df_test, cfg)
        else:
            train_l, val_l, test_l = _seq_loaders(df_train, df_val, df_test, cfg)

        trainer = Trainer(model, cfg, f"csic_{name}", is_gnn=is_gnn)
        trainer.fit(train_l, val_l)

        test_metrics = trainer.eval_epoch(test_l)
        inf_time = measure_inference_time(model, test_l, cfg, is_gnn=is_gnn)
        test_metrics["inference_ms"] = inf_time

        results[name] = test_metrics
        logger.info(
            f"[CSIC-A/{name}] F1={test_metrics['f1_macro']:.4f}  "
            f"AUC={test_metrics['roc_auc']:.4f}  "
            f"{inf_time:.2f}ms/req"
        )

    return results


# ── 對照摘要（不修改主實驗任何檔案，只讀取結果 JSON）────────────────────────────────

def _print_comparison(csic_results: dict) -> str:
    lines = [
        "",
        "=" * 70,
        "對照摘要：主實驗（Fixed_v2）vs CSIC 2010 對照實驗",
        "=" * 70,
        f"{'模型':<14} {'主實驗 F1':>10} {'CSIC F1':>10} {'ΔF1':>8}  {'主實驗 AUC':>11} {'CSIC AUC':>10}",
        "-" * 70,
    ]

    main_a = {}
    if Path(MAIN_RESULT_A).exists():
        try:
            with open(MAIN_RESULT_A, encoding="utf-8") as f:
                data = json.load(f)
            main_a = data.get("A", data)
        except Exception as e:
            logger.warning(f"無法載入主實驗結果：{e}")

    for arch in ["LSTM", "Transformer", "GNN"]:
        csic = csic_results.get(arch, {})
        main = main_a.get(arch, {})

        csic_f1  = csic.get("f1_macro", float("nan"))
        main_f1  = main.get("f1_macro", float("nan"))
        csic_auc = csic.get("roc_auc", float("nan"))
        main_auc = main.get("roc_auc", float("nan"))
        delta_f1 = csic_f1 - main_f1 if not (np.isnan(csic_f1) or np.isnan(main_f1)) else float("nan")

        lines.append(
            f"{arch:<14} {main_f1:>10.4f} {csic_f1:>10.4f} {delta_f1:>+8.4f}  "
            f"{main_auc:>11.4f} {csic_auc:>10.4f}"
        )

    lines += [
        "-" * 70,
        "注：主實驗為異源資料（Kaggle NGINX 2019 + OWASP 2025）",
        "    CSIC 為同源資料（同一 web app 的正常 + 攻擊，2010）",
        "    正 ΔF1 表示同源資料上性能更高，支持 Distribution Mismatch 解釋",
        "",
        "【限制聲明 — 論文必讀】",
        "  CSIC 2010 在本研究中定位為「歷史演算法基準（Historical Algorithm Baseline）」，",
        "  而非現代真實環境驗證。理由：",
        "  1. 資料年代：2010 年，不含 HTTP/2、TLS 1.3、現代 JS 框架請求模式",
        "  2. 攻擊手法：2010 年前的 WAF 繞過手法，不涵蓋近年零時差漏洞",
        "  3. 規模限制：~36K 筆請求，遠小於現代生產環境流量",
        "  此結果僅可用於：演算法架構能力驗證、早期文獻橫向比較。",
        "  在論文 Limitations 章節須主動承認上述時間局限性。",
        "=" * 70,
        "",
    ]
    summary = "\n".join(lines)
    print(summary)
    return summary


# ── 主流程 ────────────────────────────────────────────────────────────────────────

def main() -> None:
    cfg = _make_csic_config()
    set_seed(cfg.seed)
    Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    if not Path(CSIC_CSV).exists():
        raise FileNotFoundError(
            f"找不到 {CSIC_CSV}。\n"
            "請先執行：\n"
            "  1. 下載 Kaggle miroslavgasparek/csic-2010-http-dataset\n"
            "  2. 將 .txt 檔放入 data/raw/csic_raw/\n"
            "  3. python data/parse_csic.py"
        )

    logger.info(f"CSIC 對照實驗開始 | 輸出目錄：{cfg.output_dir}")
    logger.info(f"num_classes={cfg.num_classes}  attack_types={cfg.attack_types}")
    logger.info(f"（主實驗資料與結果完全不受影響）")

    df_train, df_val, df_test, prep = prepare_csic_data(cfg)
    vocab_sizes = prep.vocab_sizes()
    cfg.vocab_sizes = vocab_sizes

    # 方向 A：CSIC 二元基準性能
    a_results = run_csic_direction_a(df_train, df_val, df_test, cfg, vocab_sizes)

    # 儲存 CSIC 結果到獨立目錄
    out_path = Path(cfg.output_dir) / "results_A.json"
    out_path.write_text(json.dumps({"A": a_results}, indent=2, ensure_ascii=False))
    logger.info(f"CSIC 結果已儲存 → {out_path}")

    # 列印並儲存對照摘要
    summary = _print_comparison(a_results)
    summary_path = Path(cfg.output_dir) / "comparison_summary.txt"
    summary_path.write_text(summary, encoding="utf-8")
    logger.info(f"對照摘要已儲存 → {summary_path}")

    logger.info("\n" + "="*60)
    logger.info("CSIC 對照實驗完成。主實驗結果未受影響。")
    logger.info(f"結果目錄：{cfg.output_dir}/")
    logger.info("="*60)


if __name__ == "__main__":
    main()
