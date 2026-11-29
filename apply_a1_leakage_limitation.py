# -*- coding: utf-8 -*-
"""
一次性腳本：套用 TODO_v5審稿問題_2026-08-28.md §A1 決定的措辭（Option A 加強版）。

兩處編輯：
  1. Methodology (III-A, paragraph 15)：把「異源設計降低洩漏風險」這句方向可能講反
     的宣稱，改成誠實承認這是取捨、把量化結果導向 Limitations。
  2. Study Limitations (V-B, paragraph 63)：延伸既有「Second」限制點（benign/attack
     corpus 分離），把今天兩個消融實驗（Clean、Neutralized）的證據寫進去，不新增
     第五點限制、不新增表格（避免加重 A3 頁數問題）。

執行前會先備份成 *.backup_20260828_before_a1_leakage_limitation.docx。
"""
import shutil
import sys

import docx

sys.stdout.reconfigure(encoding="utf-8")

SRC = "Adversarial_Robustness_ICCE_v5.docx"
BACKUP = "Adversarial_Robustness_ICCE_v5.backup_20260828_before_a1_leakage_limitation.docx"

METHODOLOGY_ANCHOR = "rather than the intrinsic semantics of the attack itself [4]. "
METHODOLOGY_NEW_TAIL = (
    "Because these two corpora are independently collected, this design is itself "
    "susceptible to the same failure mode it seeks to avoid — namely, a classifier "
    "that exploits collection-format artifacts rather than attack semantics; we "
    "quantify the extent of this residual risk in Section V-B."
)

LIMITATIONS_ANCHOR = "does not eliminate. "
LIMITATIONS_INSERT = (
    "Because NORMAL and ATTACK traffic additionally originate from disjoint "
    "collection systems (Section III-A), classifiers may exploit non-semantic "
    "collection-format artifacts rather than attack semantics; two independent "
    "feature-ablation probes confirm a real, non-trivial component of this risk: "
    "removing User-Agent/Referrer reduces multi-class F1 Macro by 7-12 points while "
    "leaving binary Attack F1 within one point of baseline, whereas neutralizing "
    "status_code/Referrer to constant values conversely reduces Attack F1 by up to "
    "4.7 points while reducing F1 Macro by at most 4.7 points, indicating that "
    "different non-semantic fields disproportionately support different aspects of "
    "detection and that neither claim is fully artifact-free. All ablated "
    "configurations nonetheless remain far above a payload-semantics-only "
    "rule-based WAF baseline (F1 Macro = 0.117), indicating genuine learned signal "
    "beyond dataset artifacts. "
)


def main():
    shutil.copy(SRC, BACKUP)
    print(f"Backed up -> {BACKUP}")

    d = docx.Document(SRC)
    p = d.paragraphs

    # ── 1. Methodology paragraph 15 (single run) ──────────────────────────────
    p15 = p[15]
    assert len(p15.runs) == 1, f"預期 P15 只有 1 個 run，實際 {len(p15.runs)} 個，中止"
    text15 = p15.runs[0].text
    assert METHODOLOGY_ANCHOR in text15, "P15 anchor 找不到，中止以避免誤改"
    idx = text15.index(METHODOLOGY_ANCHOR) + len(METHODOLOGY_ANCHOR)
    p15.runs[0].text = text15[:idx] + METHODOLOGY_NEW_TAIL

    # ── 2. Limitations paragraph 63 (anchor is in the 3rd run, index 2) ───────
    p63 = p[63]
    target_run = None
    for r in p63.runs:
        if LIMITATIONS_ANCHOR in r.text:
            target_run = r
            break
    assert target_run is not None, "P63 anchor 找不到，中止以避免誤改"
    text63 = target_run.text
    idx2 = text63.index(LIMITATIONS_ANCHOR) + len(LIMITATIONS_ANCHOR)
    target_run.text = text63[:idx2] + LIMITATIONS_INSERT + text63[idx2:]

    d.save(SRC)
    print("Saved.")

    print("\n--- Updated paragraph 15 ---")
    print(d.paragraphs[15].text)
    print("\n--- Updated paragraph 63 ---")
    print(d.paragraphs[63].text)


if __name__ == "__main__":
    main()
