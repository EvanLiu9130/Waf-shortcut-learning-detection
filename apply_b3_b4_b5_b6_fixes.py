# -*- coding: utf-8 -*-
"""
一次性腳本：套用 TODO_v5審稿問題_2026-08-28.md §B3/B4/B5/B6 的措辭修正。

B3 [Robust F1 定義混用]：
  - Abstract：「Robust F1: 0.603」加註為「post-defense macro-F1」，避免跟 pre-defense
    binary 的 0.445 混淆。
  - Direction C 段落：GNN post-defense Robust F1=0.0194 補根因說明——已用
    diagnose_gnn_adv_collapse.py 實際跑過 PGD 攻擊下的分類報告，確認不是數值發散
    （checkpoint 無 NaN/Inf，權重量級與標準版相同），而是預測坍縮到單一主導類別
    （7 類中 5 類 F1=0.00），這是比 TODO 草稿建議的「training collapse」更精確、
    有實際證據支持的說法。

B4 [滑動視窗切分順序]：
  - P18：明確加一句「先切分、各切分內再各自建窗」，消除審稿人對順序的疑慮。

B5 [Session 分組術語不一致]：
  - P18 原文「client session cookies or unique tracking identifiers」與實際管線
    （data/preprocess.py 的 session_id 欄位取自 remote_addr/IP，parse_owasp_v2.py
    也明確改用 src_ip 作為 session 代理）不符，且與 P64 Limitations 的「IP-derived
    session identifiers」矛盾。P64 才是正確的，改 P18 對齊 P64，不需要重算任何數字
    （P64 的 24.9% 洩漏比例本來就是基於真實的 IP-based 分組算出來的）。

B6 [完美分數缺精度說明]：
  - GNN Attack F1=1.000 / FNR=0.00% 經查證是這個測試切分上真實的精確值（非四捨五入
    遺漏，outputs/fixed_v2/results_A.json 顯示 attack_f1=1.0, attack_fnr=0.0 完全精確），
    因此正確的說明方向不是「補小數點」，而是提醒讀者這是單一切分上的精確零誤差，
    並用更穩健的 5-fold CV 平均值（0.9955 ± 0.0044）做對照——已在 Fig.1 圖說與
    Table II GNN Attack F1 儲存格加註。

執行前會先備份成 *.backup_20260828_before_b3_b4_b5_b6_fixes.docx（與先前所有備份
分開保留，不覆蓋）。
"""
import shutil
import sys

import docx

sys.stdout.reconfigure(encoding="utf-8")

SRC = "Adversarial_Robustness_ICCE_v5.docx"
BACKUP = "Adversarial_Robustness_ICCE_v5.backup_20260828_before_b3_b4_b5_b6_fixes.docx"


def replace_text(paragraph, new_text):
    runs = paragraph.runs
    if not runs:
        paragraph.add_run(new_text)
        return
    runs[0].text = new_text
    for r in runs[1:]:
        r.text = ""


EDITS = [
    # (paragraph_index, old, new, label)
    (4, "(Robust F1: 0.603)", "(post-defense macro-F1: 0.603)", "P4 Abstract (B3)"),
    (
        45,
        "GNN did not benefit from adversarial training, yielding a post-defense Robust F1 of 0.0194.",
        (
            "GNN did not benefit from adversarial training, yielding a post-defense "
            "Robust F1 of 0.0194; inspecting its predictions on the perturbed test "
            "set shows this stems from a collapse toward a single dominant class "
            "rather than from numerically diverged weights (no NaN or exploding "
            "parameter values were observed in the checkpoint, and its parameter "
            "magnitudes match the standard-trained GNN) — five of the six evaluated "
            "classes receive zero F1 under this attack, consistent with a "
            "degenerate prediction strategy rather than a stable but merely-"
            "inaccurate classifier."
        ),
        "P45 Direction C (B3)",
    ),
    (
        18,
        "These balanced requests are then grouped into the fixed-length (L = 10) "
        "sliding-window sessions described above to form the final input unit "
        "consumed by the sequence- and graph-based architectures.",
        (
            "The balanced pool of 13,700 requests is first split into training, "
            "validation, and test partitions (70/10/20, stratified); within each "
            "partition independently, requests are then grouped into the "
            "fixed-length (L = 10) sliding-window sessions described above to form "
            "the final input unit consumed by the sequence- and graph-based "
            "architectures."
        ),
        "P18 window/split order (B4)",
    ),
    (
        18,
        "based on client session cookies or unique tracking identifiers",
        "based on IP-derived session identifiers (a pragmatic session proxy discussed further in Section V-B)",
        "P18 session terminology (B5)",
    ),
    (
        34,
        "GNN 0.00%),",
        (
            "GNN 0.00% — zero false negatives among the 1,935 test sessions; "
            "the 5-fold cross-validated mean Attack F1 is 0.9955 ± 0.0044, "
            "Section IV),"
        ),
        "P34 Fig.1 caption precision note (B6)",
    ),
]


def main():
    shutil.copy(SRC, BACKUP)
    print(f"Backed up -> {BACKUP}")

    d = docx.Document(SRC)
    p = d.paragraphs

    for idx, old, new, label in EDITS:
        full = p[idx].text
        assert old in full, f"{label} anchor not found, aborting: {old[:70]!r}"
        new_full = full.replace(old, new)
        replace_text(p[idx], new_full)
        print(f"{label}: OK")

    # Table II, GNN row, Attack F1 column
    table_ii = d.tables[2]
    header = [c.text.strip() for c in table_ii.rows[0].cells]
    assert header == ["Method", "F1 Macro", "Attack F1", "MCC", "Sequential Context"], f"Table II header mismatch: {header}"
    gnn_row = table_ii.rows[5]
    assert gnn_row.cells[0].text.strip().startswith("GNN"), f"Row 5 is not GNN: {gnn_row.cells[0].text!r}"
    assert gnn_row.cells[2].text.strip() == "1.000", f"Attack F1 cell mismatch: {gnn_row.cells[2].text!r}"
    gnn_row.cells[2].paragraphs[0].runs[0].text = "1.000 (0.996 CV)"
    print("Table II GNN Attack F1 cell (B6): OK")

    d.save(SRC)
    print("\nSaved.")

    for idx in [4, 45, 18, 34]:
        print(f"\n--- P{idx} ---")
        print(d.paragraphs[idx].text)
    print("\n--- Table II GNN row ---")
    print([c.text for c in d.tables[2].rows[5].cells])


if __name__ == "__main__":
    main()
