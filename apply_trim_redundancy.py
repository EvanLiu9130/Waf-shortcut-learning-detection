# -*- coding: utf-8 -*-
"""
一次性腳本：精簡今天（A1/B1/B3/B4/B7）新增文字裡的重複表達，保持論述完整但拿掉
同一件事在同一段（或緊鄰段落）裡講兩次的部分。不改變任何數字或結論，只改措辭。
不影響今天已經改過的 anchor-based 文字內容本身（引用關係仍然成立）。

備份已在呼叫此腳本前另外做好（*.backup_20260828_before_trim_redundancy.docx），
本腳本不重複備份。
"""
import docx

SRC = "Adversarial_Robustness_ICCE_v5.docx"

EDITS = [
    # P15 — 拿掉跟前一句重複的「namely...」子句
    (
        15,
        "this design is itself susceptible to the same failure mode it seeks to "
        "avoid — namely, a classifier that exploits collection-format artifacts "
        "rather than attack semantics; we quantify",
        "this design is itself susceptible to the same failure mode it seeks to "
        "avoid; we quantify",
        "P15",
    ),
    # P18 — 「13,700 requests」剛講過，不用再重複一次
    (
        18,
        "The balanced pool of 13,700 requests is first split into training",
        "This balanced pool is first split into training",
        "P18",
    ),
    # P45 — 拿掉跟前面同義重複的收尾子句，改成把兩個證據直接放進主句
    (
        45,
        "inspecting its predictions on the perturbed test set shows this stems "
        "from a collapse toward a single dominant class rather than from "
        "numerically diverged weights (no NaN or exploding parameter values were "
        "observed in the checkpoint, and its parameter magnitudes match the "
        "standard-trained GNN) — five of the six evaluated classes receive zero "
        "F1 under this attack, consistent with a degenerate prediction strategy "
        "rather than a stable but merely-inaccurate classifier.",
        "inspecting its predictions on the perturbed test set shows this stems "
        "from a collapse toward a single dominant class — five of six evaluated "
        "classes receive zero F1 — rather than from numerically diverged weights "
        "(no NaN or exploding parameter values were observed, and parameter "
        "magnitudes match the standard-trained GNN).",
        "P45",
    ),
    # P50 — 拿掉跟 Discussion (P59) 完整機制重述重複的部分，改為指向 Section V
    (
        50,
        "this collapse reflects a failure of the calibration procedure itself "
        "rather than a lack of underlying discriminative capacity — GNN's "
        "saturated validation-set confidence distribution drives the Temperature "
        "Scaling objective to its numerical lower bound (Section V), destroying "
        "the confidence ranking that the pre-calibration score relies on.",
        "Section V attributes this to a calibration-procedure failure — GNN's "
        "saturated confidence distribution drives Temperature Scaling to its "
        "numerical lower bound — rather than a lack of underlying discriminative "
        "capacity.",
        "P50",
    ),
    # P59 — 拿掉段內第二次重複的「0.9547」括號註記（同段第一句已講過）
    (
        59,
        "not an inherent limitation of the GNN architecture's discriminative "
        "capacity (Section IV reports its pre-calibration AUROC of 0.9547, "
        "comparable to LSTM and Transformer). As a direct confirmation",
        "not an inherent limitation of the GNN architecture's discriminative "
        "capacity. As a direct confirmation",
        "P59a",
    ),
    # P59 — 拿掉重複列出 T=1.26/1.30（同段開頭已講過）
    (
        59,
        "while LSTM and Transformer are unaffected by the constraint (their "
        "unconstrained optima, T = 1.26 and T = 1.30, already exceed 0.5)",
        "while LSTM and Transformer are unaffected, since their unconstrained "
        "optima already exceed 0.5",
        "P59b",
    ),
    # P61 — 精簡「Second」點，拿掉跟前面剛講過的 CPU 數字重複的鋪陳
    (
        61,
        "Second, the single-thread CPU latency and small checkpoint footprint "
        "reported above are compatible with the constrained CPU and memory "
        "envelopes typical of consumer router and IoT gateway SoCs, where "
        "offloading detection to the cloud carries added round-trip latency and "
        "privacy exposure of user browsing metadata.",
        "Second, this CPU/memory compatibility with consumer router and "
        "IoT-gateway SoCs avoids the round-trip latency and privacy exposure "
        "that cloud-offloaded detection would incur.",
        "P61a",
    ),
    # P61 — 精簡 CPU proxy 的免責聲明，跟段落結尾的整體 hedge 重複
    (
        61,
        "This single-thread CPU measurement is a proxy, not a test on physical "
        "ARM-based consumer hardware (e.g., a Raspberry Pi or router SoC), so "
        "validation on actual target devices remains an open item.",
        "This is a single-thread CPU proxy, not a physical ARM-device test "
        "(e.g., a Raspberry Pi or router SoC).",
        "P61b",
    ),
]


def main():
    d = docx.Document(SRC)
    p = d.paragraphs

    for idx, old, new, label in EDITS:
        full = p[idx].text
        assert old in full, f"{label} anchor not found, aborting: {old[:70]!r}"
        new_full = full.replace(old, new)
        runs = p[idx].runs
        runs[0].text = new_full
        for r in runs[1:]:
            r.text = ""
        print(f"{label}: OK  (-{len(old.split()) - len(new.split())} words)")

    d.save(SRC)
    print("\nSaved.")


if __name__ == "__main__":
    main()
