# -*- coding: utf-8 -*-
"""
一次性腳本：套用 TODO_v5審稿問題_2026-08-28.md §B1（溫度縮放 / AUROC 自相矛盾）
的措辭修正，涵蓋審稿意見要求的「統一 Abstract / Section IV / Discussion / Table IV
對這個現象的敘述」。

四處編輯：
  1. Abstract (paragraph 4)：GNN AUROC 崩潰改為明講是「校準後」崩潰，並補上未校準的
     0.9547 對照值。
  2. Section IV, Direction D (paragraph 50)：拿掉未經驗證的「session graph structure
     became a liability」因果宣稱，改成跟 Discussion 一致的真正機制（校準目標把 T
     推到數值下界、信心分布飽和導致排序資訊在浮點精度下消失），並補上 0.9547。
  3. Discussion (paragraph 59)：修正核心矛盾——「monotonic transformation 不改變
     排序」的宣稱跟 GNN AUROC 崩潰之間的邏輯落差，說明極端 T 值下數值飽和才是真正
     原因，不是架構本身的判別力不足。
  4. Table IV, GNN 列 Open-set AUROC 欄：從單一數字「0.5103」改為同時標出未校準值
     「0.5103 (0.9547 pre-cal.)」，不新增欄位，避免加重頁數問題。

Related Work (paragraph 11) 提到 GraphSAGE AUROC collapse 但沒有引用具體數字，
不構成矛盾，本次不修改。

執行前會先備份成 *.backup_20260828_before_b1_temperature_fix.docx（與 A1 那次
*.backup_20260828_before_a1_leakage_limitation.docx 分開保留，不覆蓋）。
"""
import shutil
import sys

import docx

sys.stdout.reconfigure(encoding="utf-8")

SRC = "Adversarial_Robustness_ICCE_v5.docx"
BACKUP = "Adversarial_Robustness_ICCE_v5.backup_20260828_before_b1_temperature_fix.docx"


def replace_text(paragraph, new_text):
    runs = paragraph.runs
    if not runs:
        paragraph.add_run(new_text)
        return
    runs[0].text = new_text
    for r in runs[1:]:
        r.text = ""


# ── P4: Abstract ─────────────────────────────────────────────────────────────
P4_OLD = (
    "they exhibit near-random open-set discrimination (AUROC: 0.5103)."
)
P4_NEW = (
    "their open-set discrimination collapses to near-random after confidence "
    "calibration (AUROC: 0.5103 vs. 0.9547 pre-calibration)."
)

# ── P50: Section IV, Direction D ───────────────────────────────────────────────
P50_OLD = (
    "GNN performed no better than chance in open-set detection (AUROC: 0.5103), "
    "as the session graph structure became a liability when unknown class node "
    "features deviated from the training distribution, causing calibration "
    "collapse."
)
P50_NEW = (
    "GNN's post-calibration open-set AUROC collapses to near-chance (0.5103), "
    "down from a pre-calibration AUROC of 0.9547 that is comparable to LSTM and "
    "Transformer; this collapse reflects a failure of the calibration procedure "
    "itself rather than a lack of underlying discriminative capacity — GNN's "
    "saturated validation-set confidence distribution drives the Temperature "
    "Scaling objective to its numerical lower bound (Section V), destroying the "
    "confidence ranking that the pre-calibration score relies on."
)

# ── P59: Discussion ────────────────────────────────────────────────────────────
P59_OLD = (
    "collapsing its open-set AUROC from 0.9547 to 0.5103 which the calibration "
    "collapse visualized in Fig. 5(b)."
)
P59_NEW = (
    "collapsing its open-set AUROC from 0.9547 to 0.5103. This apparent "
    "violation of rank-preservation arises because T is driven to its numerical "
    "lower bound (T → 0.01): at this extreme, softmax(z/T) saturates almost "
    "every sample's confidence toward 1.0 in finite floating-point precision, so "
    "the original logit-gap ordering — though theoretically still monotonic "
    "— is no longer numerically distinguishable, unlike the well-conditioned "
    "T values found for LSTM and Transformer. The collapse visualized in Fig. "
    "5(b) therefore reflects a calibration-procedure failure mode specific to "
    "already-saturated confidence distributions, not an inherent limitation of "
    "the GNN architecture's discriminative capacity (Section IV reports its "
    "pre-calibration AUROC of 0.9547, comparable to LSTM and Transformer)."
)


def main():
    shutil.copy(SRC, BACKUP)
    print(f"Backed up -> {BACKUP}")

    d = docx.Document(SRC)
    p = d.paragraphs

    for idx, old, new, label in [
        (4, P4_OLD, P4_NEW, "P4 (Abstract)"),
        (50, P50_OLD, P50_NEW, "P50 (Direction D)"),
        (59, P59_OLD, P59_NEW, "P59 (Discussion)"),
    ]:
        full = p[idx].text
        assert old in full, f"{label} anchor 找不到，中止以避免誤改：{old[:60]!r}"
        new_full = full.replace(old, new)
        replace_text(p[idx], new_full)
        print(f"{label}: OK")

    # Table IV, row 3 (GNN, 0-indexed), col 5 (Open-set AUROC)
    table_iv = d.tables[4]
    cell = table_iv.rows[3].cells[5]
    assert cell.text.strip() == "0.5103", f"Table IV GNN AUROC cell 內容不符，中止：{cell.text!r}"
    cell.paragraphs[0].runs[0].text = "0.5103 (0.9547 pre-cal.)"
    print("Table IV GNN AUROC cell: OK")

    d.save(SRC)
    print("\nSaved.")

    print("\n--- P4 (Abstract) ---")
    print(d.paragraphs[4].text)
    print("\n--- P50 (Direction D) ---")
    print(d.paragraphs[50].text)
    print("\n--- P59 (Discussion) ---")
    print(d.paragraphs[59].text)
    print("\n--- Table IV GNN row ---")
    print([c.text for c in d.tables[4].rows[3].cells])


if __name__ == "__main__":
    main()
