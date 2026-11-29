"""
CSIC 2010 HTTP Dataset → CSV 解析器
（本檔案與主實驗完全獨立，只服務 run_csic_experiment.py）

輸入：data/raw/csic_raw/csic_database.csv（Kaggle ispangler 版本）
輸出：data/raw/csic/csic.csv

欄位對應：
  第 0 欄（無名）: Normal / Anomalous → label (NORMAL / ATTACK)
  Method          → request_method
  URL             → url_path + query_string（去除 http://host 前綴與 HTTP/1.1 後綴）
  content-type    → content_type
  content         → post_body
  User-Agent      → http_user_agent
  cookie          → session_id（擷取 JSESSIONID 值）
  status_code     → 200（此資料集僅有 request，無 response）

執行：python data/parse_csic.py
"""
import logging
import re
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

logger = logging.getLogger(__name__)

_JSESSIONID_RE = re.compile(r'JSESSIONID=([A-F0-9]+)', re.IGNORECASE)
_SESSION_BLOCK  = 10   # 無 JSESSIONID 時每幾筆歸一組


def _parse_url(raw_url: str) -> tuple[str, str]:
    """
    把 'http://localhost:8080/path?query HTTP/1.1' 拆成 (url_path, query_string)。
    """
    # 去掉結尾的 ' HTTP/1.x'
    url = re.sub(r'\s+HTTP/\S+$', '', str(raw_url).strip())
    try:
        parsed = urlparse(url)
        return parsed.path or "/", parsed.query or ""
    except Exception:
        return "/", ""


def _extract_session(cookie: str, fallback_id: str) -> str:
    """
    CSIC 2010 中每筆請求的 JSESSIONID 均不同（自動產生流量，非真實瀏覽器 session）。
    因此不使用 JSESSIONID，改以連續 block 分組確保每組有足夠筆數供 LSTM/GNN 使用。
    """
    return fallback_id


def parse(
    src_path: str = "data/raw/csic_raw/csic_database.csv",
    out_path: str = "data/raw/csic/csic.csv",
) -> None:
    src_path = Path(src_path)
    out_path = Path(out_path)

    if not src_path.exists():
        raise FileNotFoundError(
            f"找不到 {src_path}。\n"
            "請下載 Kaggle ispangler/csic-2010-web-application-attacks\n"
            "並將 csic_database.csv 放入 data/raw/csic_raw/"
        )

    logger.info(f"讀取 {src_path} ...")
    df_raw = pd.read_csv(
        src_path,
        header=0,
        low_memory=False,
        # 第 0 欄無欄位名，重新命名
        names=[
            "label_raw", "Method", "User-Agent", "Pragma", "Cache-Control",
            "Accept", "Accept-encoding", "Accept-charset", "language", "host",
            "cookie", "content-type", "connection", "lenght", "content",
            "classification", "URL",
        ],
        skiprows=1,   # 跳過原始 header 行
    )
    logger.info(f"原始資料：{len(df_raw):,} 筆")

    out_rows = []

    for i, row in df_raw.iterrows():
        url_path, query_string = _parse_url(row["URL"])
        fallback = f"block_{i // _SESSION_BLOCK}"
        session_id = _extract_session(row.get("cookie", ""), fallback)

        label_raw = str(row["label_raw"]).strip().lower()
        label = "NORMAL" if label_raw == "normal" else "ATTACK"

        out_rows.append({
            "request_method":  str(row["Method"]).strip().upper() if pd.notna(row["Method"]) else "GET",
            "url_path":        url_path,
            "query_string":    query_string,
            "post_body":       str(row["content"]).strip() if pd.notna(row["content"]) else "",
            "http_user_agent": str(row["User-Agent"]).strip()[:64] if pd.notna(row["User-Agent"]) else "unknown",
            "http_referer":    "",          # 此資料集無 Referer 欄位
            "content_type":    str(row["content-type"]).strip() if pd.notna(row["content-type"]) else "unknown",
            "status_code":     200,         # request-only 資料集，統一設 200
            "session_id":      session_id,
            "label":           label,
        })

    out_df = pd.DataFrame(out_rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    logger.info(f"\n完成：共 {len(out_df):,} 筆 → {out_path}")
    logger.info(f"Label 分布：\n{out_df['label'].value_counts()}")
    logger.info(f"Method 分布：\n{out_df['request_method'].value_counts()}")
    logger.info(f"Session 數量：{out_df['session_id'].nunique():,}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parse()
