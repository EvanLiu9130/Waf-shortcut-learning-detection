"""
將 OWASP ModSecurity Audit Log（modsec_audit.anon.log）解析為 CSV。

用法：
  python data/parse_owasp.py
  → 輸出 data/raw/owasp.csv
"""
import re
import csv
import os
from pathlib import Path
from datetime import datetime

# ─── Rule ID → 攻擊類別對應 ───────────────────────────────────────────────────
# OWASP CRS 規則 ID 範圍參考：https://coreruleset.org/docs/
def rule_to_category(rule_id: str) -> str:
    rid = int(rule_id)
    if rid == 444444:                       return "Bot"
    if 910000 <= rid <= 912999:             return "Bot"       # IP Reputation / DoS
    if 913000 <= rid <= 913999:             return "Scanner"   # Scanner Detection
    if 920000 <= rid <= 921999:             return "Scanner"   # Protocol Enforcement / Attack
    if 930000 <= rid <= 931999:             return "LFI"       # LFI / RFI
    if 932000 <= rid <= 934999:             return "Command_Injection"  # RCE / PHP / Node
    if 941000 <= rid <= 941999:             return "XSS"
    if 942000 <= rid <= 943999:             return "SQLi"
    if 944000 <= rid <= 944999:             return "SQLi"      # Java Deserialization → SQLi bucket
    return "Other"


# ─── 單一 audit log 區塊解析 ─────────────────────────────────────────────────

SECTION_RE = re.compile(r"--[a-f0-9]+-([A-Z])--")
TS_RE      = re.compile(r"\[(.+?)\]")
RULE_RE    = re.compile(r'\[id "(\d+)"\]')
MSG_RE     = re.compile(r'\[msg "(.+?)"\]')
STOP_RE    = re.compile(r"^Stopwatch:\s+(\d+)")


def parse_entry(sections: dict) -> dict | None:
    """
    sections: {'A': str, 'B': str, 'C': str, 'F': str, 'H': str}
    回傳單筆請求的字典，若解析失敗回傳 None。
    """
    row = {}

    # ── Section A：時間戳、IP ────────────────────────────────────────────────
    a = sections.get("A", "").strip()
    ts_match = TS_RE.search(a)
    if not ts_match:
        return None
    try:
        row["timestamp"] = datetime.strptime(ts_match.group(1), "%d/%b/%Y:%H:%M:%S %z").isoformat()
    except ValueError:
        row["timestamp"] = ts_match.group(1)

    parts = a.split()
    row["session_id"] = parts[1] if len(parts) > 1 else ""  # unique_id as session proxy

    # ── Section B：請求行 + 標頭 ─────────────────────────────────────────────
    b_lines = sections.get("B", "").strip().splitlines()
    if not b_lines:
        return None

    req_line = b_lines[0].split()
    row["request_method"] = req_line[0] if req_line else "GET"
    raw_url = req_line[1] if len(req_line) > 1 else "/"
    if "?" in raw_url:
        path, qs = raw_url.split("?", 1)
        row["url_path"]         = path
        row["query_string_len"] = len(qs)
    else:
        row["url_path"]         = raw_url
        row["query_string_len"] = 0

    row["url_depth"] = max(0, len(row["url_path"].split("/")) - 1)

    headers = {}
    for line in b_lines[1:]:
        if ": " in line:
            k, v = line.split(": ", 1)
            headers[k.lower()] = v
    row["user_agent"]    = headers.get("user-agent", "unknown")[:128]
    row["referrer"]      = headers.get("referer", "")[:128]
    row["content_type"]  = headers.get("content-type", "unknown").split(";")[0]

    # ── Section C：POST body ──────────────────────────────────────────────────
    c = sections.get("C", "")
    row["post_body_len"] = len(c.strip())

    # ── Section F：回應狀態碼 ─────────────────────────────────────────────────
    f_lines = sections.get("F", "").strip().splitlines()
    row["status_code"] = 0
    if f_lines:
        f_parts = f_lines[0].split()
        if len(f_parts) >= 2 and f_parts[1].isdigit():
            row["status_code"] = int(f_parts[1])

    # ── Section H：攻擊類別 + Stopwatch ──────────────────────────────────────
    h = sections.get("H", "")
    rule_ids = RULE_RE.findall(h)

    # 取攻擊優先級最高的規則（非通用協議規則優先）
    category = "Other"
    for rid in rule_ids:
        cat = rule_to_category(rid)
        if cat not in ("Other", "Scanner"):   # 具體攻擊類別優先
            category = cat
            break
    if category == "Other" and rule_ids:
        category = rule_to_category(rule_ids[0])

    row["label"] = category

    # Stopwatch → 解析時間（微秒 epoch）
    stop_match = STOP_RE.search(h)
    row["_stopwatch_us"] = int(stop_match.group(1)) if stop_match else 0

    return row


# ─── 主流程 ──────────────────────────────────────────────────────────────────

def parse_log_file(path: str) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")

    # 切分 entries（以 --xxxx-A-- 為起點）
    entry_pattern = re.compile(r"(--[a-f0-9]+-A--.*?)(?=--[a-f0-9]+-A--|$)", re.DOTALL)
    full_entry_re = re.compile(r"--([\da-f]+)-([A-Z])--\n(.*?)(?=--[\da-f]+-[A-Z]--|$)", re.DOTALL)

    rows = []
    for entry_match in entry_pattern.finditer(text):
        entry_text = entry_match.group(1)
        sections = {}
        for sec in full_entry_re.finditer(entry_text):
            sections[sec.group(2)] = sec.group(3)

        row = parse_entry(sections)
        if row and row["label"] != "Other":
            rows.append(row)

    return rows


def main():
    log_root = Path("data/raw/owasp_tmp")
    out_path  = Path("data/raw/owasp.csv")

    all_rows = []
    log_files = sorted(log_root.rglob("modsec_audit.anon.log"))
    print(f"Found {len(log_files)} log files")

    for i, lf in enumerate(log_files, 1):
        rows = parse_log_file(str(lf))
        all_rows.extend(rows)
        print(f"  [{i:02d}/{len(log_files)}] {lf.parent.name}: {len(rows)} entries")

    # inter_request_time：按 session_id 排序後計算相鄰請求的時間差
    all_rows.sort(key=lambda r: (r["session_id"], r["_stopwatch_us"]))
    prev_us = {}
    for row in all_rows:
        sid = row["session_id"]
        cur = row["_stopwatch_us"]
        if sid in prev_us and cur > prev_us[sid]:
            row["inter_request_time"] = (cur - prev_us[sid]) / 1_000_000
        else:
            row["inter_request_time"] = 0.0
        prev_us[sid] = cur

    # 移除內部欄位
    for row in all_rows:
        row.pop("_stopwatch_us", None)

    # 寫出 CSV
    if not all_rows:
        print("No rows parsed!")
        return

    fieldnames = [
        "timestamp", "session_id", "request_method", "url_path", "url_depth",
        "query_string_len", "post_body_len", "status_code", "user_agent",
        "referrer", "content_type", "inter_request_time", "label",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nDone: {len(all_rows):,} rows → {out_path}")
    # 印出標籤分布
    from collections import Counter
    counts = Counter(r["label"] for r in all_rows)
    for label, cnt in counts.most_common():
        print(f"  {label:20s}: {cnt:6,}")


if __name__ == "__main__":
    main()
