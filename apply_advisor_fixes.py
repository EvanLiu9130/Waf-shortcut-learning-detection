# -*- coding: utf-8 -*-
"""
一次性腳本：依 outputs/advisor_review_response.md 的核實結果，處理
(newest).docx 裡使用者留下的 11 處中文待辦註記，並把 Threat Model
Definition 段落從 Discussion 搬到 Methodology。

執行前會先備份成 *.backup_20260822_before_advisor_fixes.docx。
"""
import shutil
import sys

import docx
from docx.oxml.ns import qn

sys.stdout.reconfigure(encoding="utf-8")

SRC = "Adversarial_Robustness_and_Zero_day_Attack_Detection_in_Web_Applications_using_Deep_Learning_Models(newest).docx"
BACKUP = "Adversarial_Robustness_and_Zero_day_Attack_Detection_in_Web_Applications_using_Deep_Learning_Models.backup_20260822_before_advisor_fixes.docx"
OUT = SRC  # 直接覆寫 (newest).docx；正式檔名的合併留到最後一步再做

XSS_SENTENCE = None  # 由呼叫端在 import 後設定，或用命令列參數傳入


def replace_text(paragraph, new_text):
    runs = paragraph.runs
    if not runs:
        paragraph.add_run(new_text)
        return
    runs[0].text = new_text
    for r in runs[1:]:
        r.text = ""


def blank_runs(paragraph, start_idx):
    for r in paragraph.runs[start_idx:]:
        r.text = ""


def main(xss_sentence):
    shutil.copy(SRC, BACKUP)
    print(f"Backed up -> {BACKUP}")

    d = docx.Document(SRC)
    p = d.paragraphs

    # 1. Fig.1 caption：加入 FNR 說明，澄清非 threshold/temperature 校準
    replace_text(p[30],
        "Fig. 1: Comparison between Binary Attack F1, Macro F1, and Attack "
        "False-Negative Rate (FNR) across different architectures (Step 1). "
        "The baseline data confirms that while all models achieve near-perfect "
        "binary attack detection (Attack FNR ≤ 1.6%: LSTM 1.57%, Transformer "
        "0.63%, GNN 0.00%), GNN exhibits superior multi-class classification "
        "capability and processing efficiency in feature-rich environments. "
        "The gap between Binary Attack F1 (~0.99) and Macro F1 (~0.90–0.96) is "
        "driven primarily by inter-attack-class confusion and the zero F1-score "
        "on the XSS class (excluded from training), which Macro F1 weights "
        "equally with the well-classified NORMAL and majority attack classes. "
        "Unlike the confidence-threshold-tunable FPR/FNR trade-off reported for "
        "the open-set setting (Fig. 5), this closed-set Attack FNR is computed "
        "under standard argmax classification, with no threshold or temperature "
        "calibration applied."
    )

    # 2. Direction A body：具體化 rule-based WAF 描述
    replace_text(p[34],
        "Under the standard balanced evaluation protocol, GNN attains the highest "
        "baseline performance (F1 Macro = 0.963, PR-AUC = 0.962, MCC = 0.944), "
        "followed by LSTM (F1 Macro = 0.917, PR-AUC = 0.948, MCC = 0.932) and "
        "Transformer (F1 Macro = 0.901, PR-AUC = 0.946, MCC = 0.924). Because a "
        "single train/test split can overstate stability, we additionally "
        "validate all three architectures via 5-fold stratified cross-validation. "
        "Across folds, LSTM attains a mean F1 Macro of 0.895 ± 0.011 (95% CI: "
        "[0.873, 0.917]) and a mean Attack F1 of 0.994 ± 0.002 (95% CI: [0.990, "
        "0.998]); Transformer attains 0.892 ± 0.016 and 0.989 ± 0.005; and GNN "
        "attains 0.942 ± 0.017 and 0.996 ± 0.004. The cross-validated ranking "
        "(GNN > LSTM > Transformer) matches the single-split ranking reported "
        "above, confirming that the relative standing of all three architectures "
        "is not an artifact of a favorable data partition; GNN shows the largest "
        "fold-to-fold standard deviation of the three, consistent with the more "
        "volatile early-stopping behavior observed during its training. To "
        "further verify operational realism, we evaluate LSTM under a "
        "class-imbalanced test set that mirrors production traffic (95% normal / "
        "5% attack, n = 40,000). Under this setting, LSTM achieves FPR = 0.16% "
        "and FNR = 1.58% — i.e., of every 10,000 legitimate requests only 16 are "
        "falsely flagged, and only 15 of 949 attacks evade detection — a "
        "false-positive rate well within the tolerance of production WAF "
        "deployments and substantially lower than the 1–5% commonly reported in "
        "the literature. Table II further situates these results against two "
        "non-neural baselines: a rule-based WAF — a 6-category, approximately "
        "58-signature simplified re-implementation of representative ModSecurity "
        "CRS keyword rules (command-injection, SQLi, XSS, LFI, Bot, and Scanner "
        "signatures) — and a Random Forest classifier trained on identical "
        "tabular features but without session-level sequential context. The "
        "rule-based WAF attains only F1 Macro = 0.117 (Attack F1 = 0.160), "
        "confirming that static signature matching cannot capture the semantic "
        "diversity of modern L7 attacks; the Random Forest baseline reaches F1 "
        "Macro = 0.881 (Attack F1 = 0.995) but trails all three sequence- or "
        "graph-aware architectures, indicating that session-level temporal "
        "context provides a measurable benefit beyond tabular feature richness "
        "alone."
    )

    # 3. TABLE II heading：移除註記（格線格式另外用 XML 處理，見下方）
    replace_text(p[35], "TABLE II: Baseline Comparison")

    # 3b. Direction B 段落：原本是留給 AI 潤飾的草稿（含「請AI加這段」字樣），
    #     補上 advisor 3.5 建議的 Browser-Limited/Minimal 定義，並移除
    #     「數字要與圖一致」的查核註記（已用 advisor_review_response.md 3.7
    #     核對過：Attack F1 >= 0.98、Minimal Macro F1 約 0.40 皆與
    #     results_B.json / Fig.2 一致）。
    replace_text(p[38],
        "To understand the factors behind the high Attack F1 observed in Table "
        "II, we dissect the feature space into two increasingly restricted "
        "subsets that simulate real-world visibility constraints. "
        "Browser-Limited retains only fields observable via client-side "
        "JavaScript APIs — URL path depth, inter-request timing, HTTP status "
        "code, and User-Agent identity — approximating what a browser "
        "extension or edge gateway without payload access can see; Minimal "
        "further strips URL path depth and User-Agent, leaving only "
        "inter-request timing and status code, representing the lower bound of "
        "a purely timing-based anomaly detector. All three models — LSTM, "
        "Transformer, and GNN — retained high efficacy (Attack F1 ≥ 0.98) when "
        "restricted to the Browser-Limited feature set. However, the Minimal "
        "feature set caused Macro F1 scores to collapse to approximately 0.40 "
        "(LSTM 0.422, Transformer 0.382, GNN 0.398). Because the "
        "Browser-Limited group differs from Minimal only by the addition of "
        "URL path depth and User-Agent identity, this demonstrates that "
        "request structure (path depth) and client identity (User-Agent) — "
        "rather than the semantic content of the URL string, which is not "
        "modeled directly — carry the primary signal, while full-payload deep "
        "packet inspection is unnecessary for robust L7 detection."
    )

    # 4. Direction C body：Robust F1 定義、Fig.3/4 內文引用、adv training 動機、
    #    GNN 對黑箱攻擊最穩健的假設性解釋
    replace_text(p[42],
        "We report two distinct robustness metrics in this section: a "
        "pre-defense Robust Attack-F1 — the binary attack-vs-normal F1 of the "
        "standardly-trained model under adversarial input (Table III, Fig. 4) — "
        "and a post-defense Robust F1 — the 7-class macro-F1 of the "
        "adversarially-trained model, re-evaluated on freshly generated "
        "adversarial inputs (this subsection and the Abstract). As shown in "
        "Fig. 3, the PGD+HotFlip attack, which simultaneously perturbs "
        "continuous features via PGD and substitutes categorical tokens via "
        "gradient-guided HotFlip — simulating an adversary capable of header "
        "manipulation — critically impacted model integrity: LSTM's Attack F1 "
        "dropped from 0.990 to 0.445. Given this substantial degradation, we "
        "test whether adversarial training — augmenting the training loss with "
        "PGD-perturbed examples (AdversarialTrainer) — can recover robustness "
        "without sacrificing clean accuracy, a standard defense evaluated here "
        "for the first time across sequence and graph architectures on WAF "
        "traffic. Post-adversarial training, LSTM showed the strongest recovery, "
        "reaching a post-defense Robust F1 of 0.603. Conversely, GNN proved "
        "fundamentally incapable of learning from continuous perturbations, "
        "yielding a substantially degraded post-defense Robust F1 of 0.0194. The "
        "Transformer exhibited a significant “clean-robust tradeoff,” where "
        "gains in resilience led to a sharp decline in standard accuracy. To "
        "assess how much of this degradation depends on white-box gradient "
        "access, we additionally evaluate a black-box threat model in which the "
        "adversary randomly substitutes categorical tokens (30% rate) and "
        "injects Gaussian noise into permitted continuous fields without any "
        "gradient information (Table III, Fig. 4). Degradation under this "
        "weaker but more realistic threat model is substantially smaller: "
        "LSTM's Attack F1 falls only to 0.648 (Δ=0.342, versus Δ=0.545 under the "
        "white-box PGD+HotFlip attack), Transformer falls to 0.702 (Δ=0.294, "
        "versus Δ=0.502), and GNN — the most resilient — falls only to 0.968 "
        "(Δ=0.032, versus Δ=0.304). We hypothesize this asymmetry arises because "
        "GNN's mean-aggregation over the session graph averages each node's "
        "representation across its neighbors, diluting the impact of the "
        "random, non-gradient-guided token substitutions used in the black-box "
        "attack; the same averaging mechanism, however, gives a white-box "
        "adversary with gradient access a shared aggregation pathway to exploit, "
        "consistent with GNN's substantially larger white-box degradation "
        "(Δ=0.304) reported above. Black-box degradation is 37–89% smaller than "
        "white-box degradation across the three architectures, confirming that "
        "the PGD+HotFlip results represent a theoretical upper bound rather than "
        "the risk faced by a WAF against an adversary without model access."
    )

    # 5. Fig.3 caption：移除註記（引用已在內文加入）
    replace_text(p[44],
        "Fig. 3: Impact of white-box (PGD+HotFlip) attacks and adversarial "
        "training recovery (Step 3)."
    )

    # 6. Direction D body：XSS 開放集問題（依 run_eval_direction_d_perclass.py 結果）
    assert xss_sentence, "xss_sentence 必須提供"
    replace_text(p[49],
        "In open-set scenarios, LSTM achieved superior sorting (AUROC: 0.9917). "
        "The Transformer provided the most balanced operational metrics with a "
        "post-calibration FPR of 0.063 and FNR of 0.010. GNN failed entirely in "
        "open-set detection (AUROC: 0.5103) as the session graph structure "
        "became a liability when unknown class node features deviated from the "
        "training distribution, causing calibration collapse. "
        + xss_sentence
    )

    # 7. Fig.5 sub-caption：校準前/後標註
    # run0 是獨立的前導 tab（11pt），run1 起才是實際 9pt 圖說字體，
    # 保留 run0 原樣，只把新文字放進 run1 以維持原本的字級。
    p[51].runs[1].text = "(a) AUROC Comparison\t(b) Post-calibration FPR/FNR Trade-off Curve (Temperature Scaling; T learned per architecture)"
    for r in p[51].runs[2:]:
        r.text = ""

    # 8. Discussion 開頭校準段落：Section IV -> Fig. 5(b)，補 0.95-confidence 數字
    replace_text(p[57],
        "A strategic necessity in deep learning deployment is “Confidence "
        "Calibration.” Our models initially exhibited overconfidence in unknown "
        "samples: raw softmax scores clustered near 1.0 for both known and "
        "unknown classes, making a single global rejection threshold difficult "
        "to tune. We address this via Temperature Scaling — a post-hoc technique "
        "that rescales a trained network's logits by a single scalar T learned "
        "on the validation set, without altering the model's ranking of "
        "examples. For LSTM, T = 1.26 reduces the Direction D False Negative "
        "Rate (FNR) at the deployed threshold from 0.637 to 0.380, a 40% "
        "relative reduction, while leaving the underlying AUROC (0.9917) "
        "unchanged since the transformation is monotonic. The effect is larger "
        "for Transformer (T = 1.30), where FNR falls from 0.099 to 0.010 at "
        "FPR = 0.063. GNN is not amenable to this correction: because its "
        "validation-set confidence distribution is already near-saturated, the "
        "calibration objective drives T toward its lower bound (T → 0.01), "
        "collapsing its open-set AUROC from 0.9547 to 0.5103 — the calibration "
        "collapse visualized in Fig. 5(b). At a fixed 0.95-confidence threshold, "
        "this same calibration step improves the Transformer's FNR from 0.619 "
        "to 0.125 but degrades GNN's from 0.451 to 0.995, underscoring that the "
        "benefit of Temperature Scaling is architecture-dependent rather than "
        "universal. We therefore recommend Temperature Scaling as a lightweight, "
        "retraining-free deployment step for sequence-based architectures, but "
        "caution against applying it to graph-based models without first "
        "verifying that the calibration objective converges to a stable "
        "temperature."
    )

    # 9. Threat Model Definition：搬到 Methodology，並更新標題字母
    heading_58 = p[58]._p
    body_59 = p[59]._p
    body_60 = p[60]._p
    body_61 = p[61]._p
    body_62 = p[62]._p
    anchor = p[29]._p  # Fig.1 圖片所在段落，搬到它前面

    for elem in (heading_58, body_59, body_60, body_61, body_62):
        anchor.addprevious(elem)

    # 標題字母改成 D（Methodology 的第 4 個小節）
    p[58].runs[0].text = "D. Threat Model "
    blank_runs(p[58], 2)  # 清掉空白與註記，保留 run1 "Definition"

    # para 62 只清掉尾端註記，保留公式相關本文 + 斜體格式
    blank_runs(p[62], 5)

    # 10. Discussion 小節字母遞補：B->A, C->B
    p[63].runs[0].text = "A. Implications for Consumer Edge Deployment"
    blank_runs(p[63], 1)
    p[65].runs[0].text = "B. Study Limitations"

    # 11. Consumer Edge Deployment 內文：寫保守一點
    replace_text(p[64],
        "The Direction B ablation and the sub-millisecond inference times "
        "reported in Section IV (<0.01 ms for GNN, 0.012 ms for LSTM, 0.029 ms "
        "for Transformer) suggest that this framework may be feasible to deploy "
        "on consumer-grade network hardware, in addition to enterprise WAF "
        "appliances, though we have not validated this on actual consumer "
        "hardware. Three deployment surfaces are potentially relevant to the "
        "consumer electronics domain. First, home and small-office routers and "
        "IoT security gateways typically expose only request-level metadata "
        "(URL, method, status, timing) rather than full decrypted payloads — "
        "approximately the “Browser-Limited” feature set evaluated in Direction "
        "B — and our results show that this restricted view retains Attack F1 "
        "≥ 0.98 on our evaluation set, tentatively suggesting that meaningful L7 "
        "protection may not require the payload-inspection compute budget of a "
        "rack-mounted appliance. Second, the sub-millisecond inference latency "
        "measured for all three architectures is compatible with the "
        "constrained CPU and memory envelopes typical of consumer router and "
        "IoT gateway SoCs, where offloading detection to the cloud carries "
        "added round-trip latency and privacy exposure of user browsing "
        "metadata. Third, this same restricted feature set could in principle "
        "be exposed to a browser-integrated security extension observing only "
        "client-side request metadata, which would be compatible with the "
        "browser-native deployment path outlined in Section VI, though we have "
        "not implemented or tested such an extension. Given its favorable "
        "adversarial-recovery profile (Direction C) and its resilience under "
        "feature restriction, LSTM appears to be the more suitable candidate "
        "for resource-constrained consumer deployments, while the "
        "Transformer's superior open-set FPR/FNR balance (Direction D) may "
        "better suit gateway deployments where periodic cloud-assisted "
        "retraining remains feasible. These deployment implications are "
        "exploratory and should be validated on target hardware before "
        "informing product decisions."
    )

    # 12. Related Work 交叉引用小修正 + 移除註記
    replace_text(p[12],
        "Graph-based modeling of network and security telemetry has gained "
        "traction as an alternative to purely sequential architectures. Lo et "
        "al. [10] introduce E-GraphSAGE, which represents network flows as a "
        "graph over IP-address nodes and applies GraphSAGE-style neighborhood "
        "aggregation to incorporate topological context into NetFlow-based "
        "intrusion detection, reporting state-of-the-art closed-set accuracy "
        "across four benchmark datasets. Our Methodology (Section III, "
        "Subsection B) adapts the same GraphSAGE aggregator to a different "
        "graph construction — individual HTTP requests within a session as "
        "nodes, connected by temporal adjacency and path-depth similarity, "
        "rather than hosts connected by flow records — and, unlike [10], "
        "evaluates the resulting model beyond closed-set accuracy alone. This "
        "broader evaluation surfaces a limitation not reported in the "
        "E-GraphSAGE literature: although GraphSAGE attains the highest "
        "closed-set F1 of the three architectures tested here (Direction A), it "
        "is simultaneously the least robust to adversarial perturbation "
        "(Direction C) and exhibits near-random open-set discrimination after "
        "calibration (Direction D) — evidence that its topological inductive "
        "bias does not transfer to adversarial or open-world settings."
    )

    replace_text(p[13],
        "Adversarial robustness for text- and security-oriented classifiers has "
        "been studied predominantly under black-box assumptions in the NLP "
        "literature. Jin et al. [11] propose TextFooler, a black-box "
        "word-substitution attack that queries only a target classifier's "
        "output probabilities to construct semantically-preserving adversarial "
        "text, in contrast to the white-box, gradient-guided HotFlip "
        "substitution [1] adopted for Direction C of this study. Alatwi and "
        "Aldweesh [12] survey black-box adversarial attacks specifically "
        "against network intrusion detection systems and identify the "
        "empirical gap between white-box and black-box degradation as an open "
        "question with little quantitative treatment in the security "
        "literature. This study directly addresses that gap for L7 web-attack "
        "classifiers: by evaluating the same three architectures under both a "
        "white-box PGD(Projected Gradient Descent [16])+HotFlip attack and a "
        "gradient-free, black-box random-substitution attack (Table III), we "
        "quantify the resulting degradation reduction (Table III; Section IV) "
        "— the kind of head-to-head white-box/black-box comparison identified in "
        "[12] as missing from prior network-intrusion adversarial-robustness "
        "studies. Open-set recognition — rejecting inputs from classes unseen "
        "during training — has its methodological roots in the computer-vision "
        "literature. Bendale and Boult [13] introduce OpenMax, replacing the "
        "terminal softmax layer with a Weibull-calibrated rejection score to "
        "separate known from unknown classes, a foundational alternative to the "
        "temperature-scaled softmax calibration of Hendrycks and Gimpel [5] "
        "adopted for Direction D of this study. Within network security "
        "specifically, Soltani et al. [14] combine deep feature extraction with "
        "a Deep Open Classification (DOC++) layer to flag zero-day flows on the "
        "CIC-IDS2017 and CSE-CIC-IDS2018 benchmarks, reporting strong open-set "
        "separation for flow-based features. Neither [13] nor [14], however, "
        "compares open-set behavior across multiple competing sequence and "
        "graph architectures side-by-side, nor investigates whether a "
        "calibration procedure that succeeds for one architecture generalizes "
        "to another. Direction D of this study fills that gap: Temperature "
        "Scaling benefits the sequence-based architectures but collapses "
        "GraphSAGE's AUROC (Section V), which is a calibration failure mode not "
        "previously documented for graph-based security classifiers. Finally, "
        "the possibility that reported detection accuracy on heterogeneous-"
        "source security datasets partly reflects memorized collection "
        "artifacts rather than attack semantics is a specific instance of the "
        "broader shortcut-learning phenomenon described by Geirhos et al. [15], "
        "and directly motivates the explicit benign/malicious source "
        "segregation and cross-dataset CSIC control described in Section III "
        "and revisited in the Study Limitations (Section V, Subsection B)."
    )

    # 13. Conclusion 交叉引用：Section V-B -> Section V-A（Implications 現在是 A）
    p[69].runs[3].text = p[69].runs[3].text.replace("Section V-B", "Section V-A")

    # 14. TABLE II 邊框改成 IEEE 三線表
    fix_table_borders(d.tables[2])

    # 15. TABLE I「Role in Study」欄位語意修正（advisor 3.6）：
    #     Scanner / Command_Injection 同時屬於 Dir A-C 封閉集訓練/測試，
    #     也是 Dir D 的開放集測試類別，原本只標 "Open-Set (Dir D)" 會誤導；
    #     同時修正註腳的 "~1,370/class x 6 classes" 措辭（advisor 1.3）。
    t1 = d.tables[1]

    def set_cell_text(cell, text):
        first = cell.paragraphs[0]
        if first.runs:
            first.runs[0].text = text
            for r in first.runs[1:]:
                r.text = ""
        else:
            first.add_run(text)
        for extra_p in cell.paragraphs[1:]:
            for r in extra_p.runs:
                r.text = ""

    set_cell_text(t1.rows[2].cells[3], "Closed-Set Training/Test (Dir A–C)")   # LFI
    set_cell_text(t1.rows[3].cells[3], "Closed-Set Training/Test (Dir A–C)")   # Bot
    set_cell_text(t1.rows[4].cells[3],
        "Closed-Set Training/Test (Dir A–C) + Open-Set Test (Dir D)")          # Scanner
    set_cell_text(t1.rows[5].cells[3],
        "Closed-Set Training/Test (Dir A–C) + Open-Set Test (Dir D)")          # Cmd Inj
    set_cell_text(t1.rows[6].cells[3], "Closed-Set Training/Test (Dir A–C)")   # SQLi
    set_cell_text(t1.rows[7].cells[3], "Open-Set Test only (Dir D)")           # XSS
    set_cell_text(t1.rows[9].cells[3],
        "1,370/attack-class × 5 attack classes = 6,850 attacks, balanced 1:1 "
        "against 6,850 NORMAL = 13,700 total (XSS excluded)")

    d.save(OUT)
    print(f"Saved -> {OUT}")


def _set_border(borders_el, edge, val="single", sz=12, color="000000"):
    tag = qn(f"w:{edge}")
    el = borders_el.find(tag)
    if el is None:
        el = borders_el.makeelement(tag, {})
        borders_el.append(el)
    el.set(qn("w:val"), val)
    el.set(qn("w:sz"), str(sz))
    el.set(qn("w:space"), "0")
    el.set(qn("w:color"), color)


def fix_table_borders(table):
    """IEEE 三線表：頂線+表頭下橫線+底線，其餘格線移除。"""
    from docx.oxml import OxmlElement

    tbl = table._tbl
    tblPr = tbl.tblPr
    borders = tblPr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tblPr.append(borders)
    else:
        for child in list(borders):
            borders.remove(child)

    _set_border(borders, "top", sz=18)
    _set_border(borders, "bottom", sz=18)
    _set_border(borders, "insideH", val="nil", sz=0)
    _set_border(borders, "insideV", val="nil", sz=0)
    _set_border(borders, "left", val="nil", sz=0)
    _set_border(borders, "right", val="nil", sz=0)

    # 表頭列（第一列）下方加一條細線
    header_row = table.rows[0]
    for cell in header_row.cells:
        tcPr = cell._tc.get_or_add_tcPr()
        tcBorders = tcPr.find(qn("w:tcBorders"))
        if tcBorders is None:
            tcBorders = OxmlElement("w:tcBorders")
            tcPr.append(tcBorders)
        _set_border(tcBorders, "bottom", sz=8)


if __name__ == "__main__":
    xss = sys.argv[1] if len(sys.argv) > 1 else None
    main(xss)
