"""
將 OWASP ModSecurity Audit Log 解析為 CSV（v2，修正 session_id）。

修正說明：
  原版 parse_owasp.py 使用 parts[1]（時區後綴 +0200]）作為 session_id，
  導致所有攻擊行共用同一個 session，GNN 圖結構退化。
  本版改用 parts[3]（source IP，攻擊者 IP）作為 session 代理，
  使同一攻擊者的多筆請求被分入同一 session，GNN 可建出有意義的多節點圖。

用法：
  python data/parse_owasp_v2.py
  → 輸出 data/raw/owasp_v2.csv
"""
import re
import csv
import os
from pathlib import Path
from datetime import datetime

# ─── Rule ID → 攻擊類別對應 ───────────────────────────────────────────────────
def rule_to_category(rule_id: str) -> str:
    rid = int(rule_id)
    if rid == 444444:                       return "Bot"
    if 910000 <= rid <= 912999:             return "Bot"
    if 913000 <= rid <= 913999:             return "Scanner"
    if 920000 <= rid <= 921999:             return "Scanner"
    if 930000 <= rid <= 931999:             return "LFI"
    if 932000 <= rid <= 934999:             return "Command_Injection"
    if 941000 <= rid <= 941999:             return "XSS"
    if 942000 <= rid <= 943999:             return "SQLi"
    if 944000 <= rid <= 944999:             return "SQLi"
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

    # ── Section A：時間戳、session_id ─────────────────────────────────────────
    # Section A 格式：[timestamp] unique_id src_ip src_port dst_ip dst_port
    # parts[0] = "[DD/Mon/YYYY:HH:MM:SS"
    # parts[1] = "+HHMM]"  ← 時區後綴（原版誤用為 session_id）
    # parts[2] = unique_id
    # parts[3] = src_ip    ← 攻擊者 IP，用作 session 代理
    a = sections.get("A", "").strip()
    ts_match = TS_RE.search(a)
    if not ts_match:
        return None
    try:
        row["timestamp"] = datetime.strptime(ts_match.group(1), "%d/%b/%Y:%H:%M:%S %z").isoformat()
    except ValueError:
        row["timestamp"] = ts_match.group(1)

    parts = a.split()
    # 使用 source IP（parts[3]）作為 session 代理，讓同一 IP 的請求形成 session
    if len(parts) > 3:
        row["session_id"] = parts[3]      # src_ip
    elif len(parts) > 2:
        row["session_id"] = parts[2]      # unique_id（fallback）
    else:
        row["session_id"] = "unknown"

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

    category = "Other"
    for rid in rule_ids:
        cat = rule_to_category(rid)
        if cat not in ("Other", "Scanner"):
            category = cat
            break
    if category == "Other" and rule_ids:
        category = rule_to_category(rule_ids[0])

    row["label"] = category

    stop_match = STOP_RE.search(h)
    row["_stopwatch_us"] = int(stop_match.group(1)) if stop_match else 0

    return row


# ─── 主流程 ──────────────────────────────────────────────────────────────────

def parse_log_file(path: str) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")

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
    out_path  = Path("data/raw/owasp_v2.csv")

    all_rows = []
    log_files = sorted(log_root.rglob("modsec_audit.anon.log"))
    print(f"Found {len(log_files)} log files")

    for i, lf in enumerate(log_files, 1):
        rows = parse_log_file(str(lf))
        all_rows.extend(rows)
        print(f"  [{i:02d}/{len(log_files)}] {lf.parent.name}: {len(rows)} entries")

    # inter_request_time：按 session_id（src_ip）排序後計算相鄰請求的時間差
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

    for row in all_rows:
        row.pop("_stopwatch_us", None)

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
    from collections import Counter
    counts = Counter(r["label"] for r in all_rows)
    for label, cnt in counts.most_common():
        print(f"  {label:20s}: {cnt:6,}")

    # 印出 session 統計（確認 IP 分群效果）
    from collections import Counter as Ctr
    sessions = Ctr(r["session_id"] for r in all_rows)
    multi_session = sum(1 for v in sessions.values() if v >= 2)
    print(f"\nSession stats: {len(sessions)} unique IPs, "
          f"{multi_session} IPs with 2+ requests "
          f"({100*multi_session/max(len(sessions),1):.1f}%)")


if __name__ == "__main__":
    main()
