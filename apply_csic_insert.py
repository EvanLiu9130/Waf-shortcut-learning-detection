# -*- coding: utf-8 -*-
"""
一次性腳本：把 outputs/csic/results_A.json 的 CSIC 2010 對照實驗數字，
補進 Adversarial_Robustness_ICCE_v5.docx 的 Section IV（Direction A 段落末尾）。

背景：摘要（paragraph 4）承諾 "cross-validate against a CSIC 2010 control set"，
但 Section IV 正文從未出現任何 CSIC 數字，只有 Limitations（paragraph 63）一句
定性描述。CSIC 實驗本身已於 2026-05-26 執行完畢（outputs/csic/results_A.json、
comparison_summary.txt），本腳本只是把既有結果的數字寫進正文，不重新訓練、
不更動任何實驗結果檔案。

注意（措辭上的謹慎）：
  outputs/csic/comparison_summary.txt 把主實驗的 6-class F1 Macro 與 CSIC 的
  2-class（NORMAL vs ATTACK）F1 Macro 直接相減算 ΔF1，任務粒度不同，不是嚴謹的
  同一指標比較。本次插入的文字刻意不引用那個 ΔF1 數字，只各自陳述數字、明講
  CSIC 是二元分類，並將解釋收斂在「這兩個架構在此 single-source 語料上仍保有
  顯著優於隨機的判別力」，同時明講差距不能單獨歸因於資料集配對造成的痕跡
  （因為 CSIC 也在年代、規模、應用系統上與主語料不同），呼應既有 Limitations
  段落（paragraph 63）已經寫的保留態度。

執行前會先備份成 *.backup_20260828_before_csic_insert.docx。
"""
import shutil
import sys

import docx

sys.stdout.reconfigure(encoding="utf-8")

SRC = "Adversarial_Robustness_ICCE_v5.docx"
BACKUP = "Adversarial_Robustness_ICCE_v5.backup_20260828_before_csic_insert.docx"

CSIC_ADDENDUM = (
    " To assess whether this Attack F1 is inflated by the two-source (Kaggle/OWASP) "
    "study design rather than genuine attack semantics, we additionally cross-validate "
    "the same three architectures on the CSIC 2010 HTTP Dataset [15], a single-source, "
    "single-web-application corpus in which benign and malicious traffic originate from "
    "an identical collection process (Section III-A). Trained and evaluated on an "
    "equivalent balanced NORMAL-vs-ATTACK binary split, all three architectures retain "
    "substantially above-chance discrimination (F1 Macro: LSTM 0.653, Transformer 0.667, "
    "GNN 0.748; ROC-AUC: 0.860-0.893), confirming that attack-vs-normal separability is "
    "not an artifact confined to the two-source corpus. These figures are nonetheless "
    "noticeably lower than the corresponding two-source results above; because CSIC 2010 "
    "also differs from the primary corpus in era, scale, and web application, this gap "
    "cannot be attributed to dataset-pairing artifacts alone, and we discuss it further "
    "as a limitation (Section V-B)."
)


def append_text(paragraph, extra_text):
    if paragraph.runs:
        paragraph.runs[-1].text += extra_text
    else:
        paragraph.add_run(extra_text)


def main():
    shutil.copy(SRC, BACKUP)
    print(f"Backed up -> {BACKUP}")

    d = docx.Document(SRC)
    p = d.paragraphs

    target = p[37]
    assert target.text.rstrip().endswith("not directly comparable to one another."), (
        "段落 37 內容跟預期不符，中止以避免誤改：" + repr(target.text[-120:])
    )

    append_text(target, CSIC_ADDENDUM)

    d.save(SRC)
    print("Saved.")
    print("\n--- Updated paragraph 37 (last 600 chars) ---")
    print(d.paragraphs[37].text[-600:])


if __name__ == "__main__":
    main()
