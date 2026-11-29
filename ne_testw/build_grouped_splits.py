# -*- coding: utf-8 -*-
"""
ne_testw — 修正版資料切分：session_id 不跨 train/val/test（group-aware split）。

跟原本 run_experiments_fixed.py::prepare_data() 的差異：
  原本：先用 balance_fixed() 全域平衡 → 逐 row 隨機 train_test_split
        （同一個 session_id 的 row 可能被切到不同 split，見 進度.md 2026-08-27 討論）
  這版：先把每個 session_id 的 row 數上限裁到 MAX_ROWS_PER_SESSION（避免單一超大
        session_id 主宰某個 split，例如清洗後有 IP 帶了近千筆請求）
        → 對 session_id 做 stratified group split（整組進同一個 split，不會被切散）
        → 在每個 split 內部各自套用 balance_fixed() 邏輯做類別平衡

跟原始版本不同，這裡不是把同一份 13,700 筆 pool 重新分配，而是三個 split
各自獨立平衡，因此總筆數、每類筆數都會跟原本的 13,700 / 1,370-per-class 略有出入
——這是刻意的：分組切分後每個 split 能拿到的各類別最小樣本數本來就不同，
硬要湊出跟原本一樣的總數，反而會需要跨 split 借用同一組樣本，等於繞回洩漏問題。

輸出：
  ne_testw/data/train.csv / val.csv / test.csv   （未編碼原始欄位，供之後訓練用）
  ne_testw/data/split_report.md                  （切分統計 + 與原版對照）

本腳本刻意不 import config.py / run_experiments_fixed.py（會拉進 torch），
只依賴 data/preprocess.py（純 pandas/sklearn），確保在沒有 PyTorch 的環境也能跑。
"""
import sys
import time
from pathlib import Path

PROJ = Path(r"C:\Users\user\Desktop\prj for claude\論文實驗_Kaggle_驗證修改")
sys.path.insert(0, str(PROJ))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from data.preprocess import load_owasp, load_kaggle, extract_features, clean

t0 = time.time()

SEED = 42
VAL_RATIO = 0.1
TEST_RATIO = 0.2
MAX_ROWS_PER_SESSION = 50   # 避免單一 session_id（例如活躍掃描器 IP）主宰某個 split
OWASP_PATH = str(PROJ / "data" / "raw" / "owasp_v2.csv")
NGINX_PATH = str(PROJ / "data" / "raw" / "kaggle.csv")
OUT_DIR = Path(__file__).parent / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def log(msg):
    print(f"[{time.time()-t0:.1f}s] {msg}", flush=True)


def balance_fixed(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """與 run_experiments_fixed.py::balance_fixed() 邏輯相同，獨立複製以避免 import torch。"""
    normal = df[df["label"] == "NORMAL"]
    attack = df[(df["label"] != "NORMAL") & (df["label"] != "XSS")]
    if len(attack) == 0 or len(normal) == 0:
        return df.iloc[0:0].copy()
    min_per_type = int(attack["label"].value_counts().min())
    attack_bal = pd.concat([
        g.sample(n=min(min_per_type, len(g)), random_state=seed)
        for _, g in attack.groupby("label")
    ])
    n_attack = len(attack_bal)
    normal_bal = normal.sample(n=min(n_attack, len(normal)), random_state=seed)
    result = pd.concat([normal_bal, attack_bal]).sample(frac=1, random_state=seed)
    return result.reset_index(drop=True)


def cap_session_size(df: pd.DataFrame, max_rows: int, seed: int) -> pd.DataFrame:
    """
    每個 session_id 最多保留 max_rows 筆（隨機抽樣），避免超大 group 主宰某個 split。
    效能考量：NORMAL 池有 850 萬+ 筆、可能有數百萬個 session_id，若對「每一組」都跑
    groupby-apply 會非常慢；這裡用 transform('size') 先篩出「真正超標」的少數 group，
    只對這一小撮做 apply-sample，其餘直接原樣保留。
    """
    sizes = df.groupby("session_id")["session_id"].transform("size")
    small = df[sizes <= max_rows]
    big = df[sizes > max_rows]
    if len(big) == 0:
        return small.reset_index(drop=True)
    big_sampled = (
        big.groupby("session_id", group_keys=False)
           .apply(lambda g: g.sample(n=max_rows, random_state=seed))
    )
    return pd.concat([small, big_sampled], ignore_index=True)


def group_aware_split(df: pd.DataFrame, val_ratio: float, test_ratio: float, seed: int):
    """
    依 session_id 分組後做 stratified split（以組內代表 label 分層），組不會被切散。
    效能考量：資料量到百萬列時，groupby(...).agg(lambda: mode()) 對每組都跑一次
    Python callable 會非常慢；改用「每個 session_id 只取第一筆的 label」代表整組
    ——因為 OWASP（攻擊）與 Kaggle（正常）是完全不同的 IP 位址空間，同一個
    session_id 混到兩種資料源 label 的機率應為 0，下面會先檢查這個假設是否成立。
    """
    n_mixed = int((df.groupby("session_id")["label"].nunique() > 1).sum())
    if n_mixed:
        log(f"  WARNING: {n_mixed} session_id 混有多種 label，代表 label 用眾數而非首筆")
        grp_label = df.groupby("session_id")["label"].agg(lambda s: s.mode().iloc[0])
    else:
        grp_label = df.drop_duplicates("session_id", keep="first").set_index("session_id")["label"]
    uniq_ids = grp_label.index.to_numpy()
    uniq_lbl = grp_label.to_numpy()

    test_frac = test_ratio / (val_ratio + test_ratio)
    try:
        ids_train, ids_tmp, lbl_train, lbl_tmp = train_test_split(
            uniq_ids, uniq_lbl, test_size=val_ratio + test_ratio,
            random_state=seed, stratify=uniq_lbl,
        )
        ids_val, ids_test = train_test_split(
            ids_tmp, test_size=test_frac, random_state=seed, stratify=lbl_tmp,
        )
    except ValueError:
        # 某些類別的 unique session_id 數太少，無法分層時退回不分層
        ids_train, ids_tmp = train_test_split(
            uniq_ids, test_size=val_ratio + test_ratio, random_state=seed,
        )
        ids_val, ids_test = train_test_split(
            ids_tmp, test_size=test_frac, random_state=seed,
        )

    id_sets = {"train": set(ids_train), "val": set(ids_val), "test": set(ids_test)}
    splits = {name: df[df["session_id"].isin(ids)].copy() for name, ids in id_sets.items()}
    return splits, id_sets


# ─── 1. 載入 + 清洗（跟原版完全一樣） ──────────────────────────────────────────
log("Loading OWASP + Kaggle, extracting features, cleaning ...")
df_owasp = load_owasp(OWASP_PATH)
df_nginx = load_kaggle(NGINX_PATH)
df = pd.concat([extract_features(df_owasp), extract_features(df_nginx)], ignore_index=True)
del df_owasp, df_nginx
df = clean(df)
log(f"Cleaned pool: {len(df):,} rows, {df['session_id'].nunique():,} unique session_id")

# ─── 2. 裁掉超大 session_id（先只對非 NORMAL 做，NORMAL 池太大不需要裁也裁不動全部） ──
log(f"Capping session_id group size at {MAX_ROWS_PER_SESSION} rows ...")
attack_pool = df[(df["label"] != "NORMAL") & (df["label"] != "XSS")]
xss_pool    = df[df["label"] == "XSS"]
normal_pool = df[df["label"] == "NORMAL"]

attack_capped = cap_session_size(attack_pool, MAX_ROWS_PER_SESSION, SEED)
# NORMAL 池是 8.5M+ 筆，session_id 分布相對分散（多為個別使用者），且後面 balance_fixed
# 只會抽極小比例，這裡仍裁一次上限以防萬一有極端活躍的來源被整組選中
normal_capped = cap_session_size(normal_pool, MAX_ROWS_PER_SESSION, SEED)
log(f"  attack rows after cap: {len(attack_capped):,} (before: {len(attack_pool):,})")
log(f"  normal rows after cap: {len(normal_capped):,} (before: {len(normal_pool):,})")

capped_pool = pd.concat([attack_capped, normal_capped], ignore_index=True)

# ─── 3. Group-aware split（session_id 整組分派，不跨 split） ──────────────────
log("Group-aware split by session_id ...")
splits, id_sets = group_aware_split(capped_pool, VAL_RATIO, TEST_RATIO, SEED)
for name in ("train", "val", "test"):
    log(f"  {name}: {len(splits[name]):,} rows / {len(id_sets[name]):,} session_ids")

overlap_tv = id_sets["train"] & id_sets["val"]
overlap_tt = id_sets["train"] & id_sets["test"]
overlap_vt = id_sets["val"] & id_sets["test"]
log(f"  session_id overlap check -> train&val:{len(overlap_tv)} train&test:{len(overlap_tt)} val&test:{len(overlap_vt)}")
assert not overlap_tv and not overlap_tt and not overlap_vt, "分組切分出現重疊，邏輯有誤！"

# ─── 4. 各 split 內部各自平衡（XSS 排除，跟原版 Fix 2 一致） ──────────────────
log("Balancing each split independently (XSS excluded, same as Fix 2) ...")
balanced = {}
for name in ("train", "val", "test"):
    b = balance_fixed(splits[name], seed=SEED)
    balanced[name] = b
    log(f"  {name} balanced: {len(b):,} rows")
    log("    " + b["label"].value_counts().to_string().replace("\n", "\n    "))

# ─── 5. 存檔 ──────────────────────────────────────────────────────────────────
for name, d in balanced.items():
    out_path = OUT_DIR / f"{name}.csv"
    d.to_csv(out_path, index=False)
    log(f"Saved {name} -> {out_path} ({len(d):,} rows)")

total_rows = sum(len(d) for d in balanced.values())
report_lines = [
    "# ne_testw — Group-aware Split Report",
    "",
    f"生成時間: 本次執行 | seed={SEED} | MAX_ROWS_PER_SESSION={MAX_ROWS_PER_SESSION}",
    "",
    "## 修法摘要",
    "",
    "1. 先把每個 session_id 的 row 數裁到上限 (避免單一活躍來源主宰某個 split)",
    "2. 對 session_id 做 stratified group split (train/val/test 整組分派，不切散)",
    "3. 各 split 內部各自套用 balance_fixed() 做類別平衡 (XSS 排除)",
    "",
    "## 與原版 (outputs/fixed, row-level split) 對照",
    "",
    "| | 原版 (row-level split) | 本版 (group-aware split) |",
    "|---|---|---|",
    f"| Train rows | 9,589 | {len(balanced['train']):,} |",
    f"| Val rows | 1,370 | {len(balanced['val']):,} |",
    f"| Test rows | 2,741 | {len(balanced['test']):,} |",
    f"| Total rows | 13,700 | {total_rows:,} |",
    "| session_id 跨 split 重疊 | train&val 272 / train&test 461 / val&test 174 | 0 / 0 / 0 |",
    "",
    "## 各 split 類別分布",
    "",
]
for name in ("train", "val", "test"):
    report_lines.append(f"### {name}")
    report_lines.append("")
    report_lines.append(balanced[name]["label"].value_counts().to_string())
    report_lines.append("")

report_lines += [
    "## 後續步驟（需要 PyTorch/GPU 環境）",
    "",
    "1. 用 `ne_testw/run_experiments_grouped.py`（讀取本資料夾的 train/val/test.csv，",
    "   套用跟 run_experiments_fixed.py 相同的 DataPreprocessor + LSTM/Transformer/GNN + ",
    "   TrafficSessionDataset/GNNSessionDataset）重新訓練三個模型。",
    "2. 把新的 F1 Macro / Attack F1 / MCC 拿去跟 `outputs/fixed/results_A.json`",
    "   （原版 row-level split 的結果）逐項比對，量化 session-level 洩漏對實際數字的影響。",
    "3. 若差異在合理誤差範圍內（例如 <0.02 F1），可以直接引用本報告作為",
    "   Limitations 段落的量化佐證；若差異明顯，則改用這組結果取代 Table II-IV。",
]

report_path = OUT_DIR / "split_report.md"
report_path.write_text("\n".join(report_lines), encoding="utf-8")
log(f"Report saved -> {report_path}")
log("Done.")
