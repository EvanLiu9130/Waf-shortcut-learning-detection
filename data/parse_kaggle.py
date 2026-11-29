"""
Kaggle Web Server Access Logs → CSV 解析器
資料集：https://www.kaggle.com/datasets/eliasdabbas/web-server-access-logs
格式：NGINX Combined Log Format
執行：python data/parse_kaggle.py
輸出：data/raw/kaggle.csv
放置原始 log 檔：data/raw/kaggle_raw/（支援 *.log / access* 等命名）
"""
import logging
import re
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# NGINX Combined Log Format
_LOG_RE = re.compile(
    r'(?P<remote_addr>\S+)'
    r' \S+ \S+ '
    r'\[(?P<time_local>[^\]]+)\]'
    r' "(?P<request>[^"]*)"'
    r' (?P<status>\d{3})'
    r' (?P<bytes>\d+|-)'
    r' "(?P<referer>[^"]*)"'
    r' "(?P<user_agent>[^"]*)"'
)
_REQ_RE = re.compile(r'(?P<method>\S+) (?P<uri>\S+)')


def _parse_line(line: str) -> dict | None:
    m = _LOG_RE.match(line.strip())
    if not m:
        return None
    d = m.groupdict()

    req = _REQ_RE.match(d.get("request", ""))
    if req:
        uri = req.group("uri")
        path, qs = (uri.split("?", 1) + [""])[:2] if "?" in uri else (uri, "")
        method = req.group("method")
    else:
        path, qs, method = "/", "", "GET"

    return {
        "remote_addr":     d["remote_addr"],
        "timestamp":       d["time_local"],
        "request_method":  method,
        "url_path":        path,
        "query_string":    qs,
        "status_code":     int(d["status"]),
        "post_body_len":   0,
        "http_referer":    "" if d["referer"] in ("-", "") else d["referer"],
        "http_user_agent": d["user_agent"],
        "content_type":    "unknown",
    }


def parse(raw_dir: str = "data/raw/archive",
          out_path: str = "data/raw/kaggle.csv") -> None:
    raw_dir = Path(raw_dir)
    log_files = sorted(set(
        list(raw_dir.glob("*.log")) +
        list(raw_dir.glob("*.log.*")) +
        list(raw_dir.glob("access*"))
    ))
    if not log_files:
        raise FileNotFoundError(
            f"No log files found in {raw_dir}\n"
            "Please download the Kaggle dataset and place log files there:\n"
            "  https://www.kaggle.com/datasets/eliasdabbas/web-server-access-logs"
        )

    rows = []
    for f in log_files:
        logger.info(f"Parsing {f.name} ...")
        with open(f, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                row = _parse_line(line)
                if row:
                    rows.append(row)

    df = pd.DataFrame(rows)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info(f"Saved {len(df):,} rows → {out_path}")
    logger.info(f"Status code distribution:\n{df['status_code'].value_counts().head(10)}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parse()
