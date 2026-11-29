# -*- coding: utf-8 -*-
"""
一次性腳本：套用剛才展示給使用者看、並得到「先套用」確認的第二輪精簡（P59, P61）。
目標：Word COM 逐段定位發現第 7 頁溢出的內容其實是被第 6 頁的 Discussion(P59)/
V-A(P61) 這兩段擠出去的，Limitations/Conclusion/References 本身空間充足。
本輪只精簡措辭，不刪任何數字或結論。

備份已在呼叫前另外做好（*.backup_20260828_before_page6_trim.docx）。
"""
import docx

SRC = "Adversarial_Robustness_ICCE_v5.docx"

EDITS = [
    (
        59,
        "As a direct confirmation, constraining the calibration objective to T "
        ">= 0.5 anchors GNN at this floor (T = 0.500) and recovers its "
        "open-set AUROC to 0.9551 — essentially matching the pre-calibration "
        "value — while LSTM and Transformer are unaffected, since their "
        "unconstrained optima already exceed 0.5; the recovered configuration "
        "nonetheless yields a markedly worse fixed-threshold FNR (0.530 at "
        "the 0.99 threshold used for direct comparison) than the unconstrained "
        "T -> 0.01 setting, so the lower bound serves as a useful diagnostic "
        "rather than a recommended deployment configuration without also "
        "re-tuning the rejection threshold.",
        "Confirming this, constraining T ≥ 0.5 anchors GNN at the floor "
        "(T = 0.500) and recovers AUROC to 0.9551 — matching the "
        "pre-calibration value, at the cost of a markedly worse "
        "fixed-threshold FNR (0.530); LSTM and Transformer are unaffected "
        "since their optima already exceed 0.5. This lower bound is a "
        "diagnostic, not a recommended deployment setting.",
        "P59a",
    ),
    (
        59,
        "This apparent violation of rank-preservation arises because, at "
        "this extreme, softmax(z/T) saturates almost every sample's "
        "confidence toward 1.0 in finite floating-point precision, so the "
        "original logit-gap ordering — though theoretically still monotonic "
        "— is no longer numerically distinguishable, unlike the "
        "well-conditioned T values found for LSTM and Transformer.",
        "This apparent violation of rank-preservation arises because such "
        "extreme T saturates nearly every confidence score toward 1.0 in "
        "finite floating-point precision, erasing the still-theoretically-"
        "monotonic logit-gap ordering — unlike the well-conditioned T "
        "values for LSTM and Transformer.",
        "P59b",
    ),
    (
        61,
        "The Direction B ablation and the sub-millisecond inference times "
        "reported in Section IV (<0.01 ms for GNN, 0.012 ms for LSTM, 0.029 "
        "ms for Transformer, measured on a single NVIDIA RTX 5060 GPU at "
        "batch size 64) suggest that this framework may be feasible to "
        "deploy on consumer-grade network hardware, in addition to "
        "enterprise WAF appliances. As a first proxy for resource-"
        "constrained edge hardware, we additionally benchmark all three "
        "architectures under a single-thread CPU constraint (batch size 1, "
        "forward pass only): per-request latency remains sub-millisecond "
        "for all three (LSTM 0.38 ms, Transformer 0.81 ms, GNN 0.31 ms), "
        "with checkpoint sizes under 3.2 MB (106K-826K parameters). This is "
        "a single-thread CPU proxy, not a physical ARM-device test (e.g., "
        "a Raspberry Pi or router SoC).",
        "The Direction B ablation and sub-millisecond GPU inference times "
        "(Section IV: <0.01– 0.029 ms, RTX 5060, batch=64) suggest "
        "feasibility beyond enterprise WAF appliances. As a proxy for "
        "resource-constrained edge hardware, we additionally benchmark all "
        "three under a single-thread CPU constraint (batch=1): latency "
        "remains sub-millisecond (LSTM 0.38 ms, Transformer 0.81 ms, GNN "
        "0.31 ms; checkpoints under 3.2 MB, 106K–826K parameters) — "
        "a CPU proxy, not a physical ARM-device (e.g., Raspberry Pi) test.",
        "P61a",
    ),
    (
        61,
        "First, home and small-office routers and IoT security gateways "
        "typically expose only request-level metadata (URL, method, "
        "status, timing) rather than full decrypted payloads approximately "
        "the “Browser-Limited” feature set evaluated in Direction "
        "B  and our results show that this restricted view retains Attack "
        "F1 ≥ 0.98 on our evaluation set, tentatively suggesting that "
        "meaningful L7 protection may not require the payload-inspection "
        "compute budget of a rack-mounted appliance.",
        "First, home/small-office routers and IoT security gateways "
        "typically expose only request-level metadata (URL, method, "
        "status, timing) — approximately the “Browser-Limited” "
        "feature set (Direction B), which retains Attack F1 ≥ 0.98, "
        "tentatively suggesting meaningful L7 protection may not require "
        "full payload-inspection compute.",
        "P61b",
    ),
    (
        61,
        "Third, this same restricted feature set could in principle be "
        "exposed to a browser-integrated security extension observing only "
        "client-side request metadata, which would be compatible with the "
        "browser-native deployment path outlined in Section VI, though we "
        "have not implemented or tested such an extension.",
        "Third, this restricted feature set could in principle support a "
        "browser-integrated security extension observing only client-side "
        "metadata, compatible with the browser-native path in Section VI, "
        "though not yet implemented or tested.",
        "P61c",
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
        print(f"{label}: OK  ({len(old.split())} -> {len(new.split())} words)")

    d.save(SRC)
    print("\nSaved.")


if __name__ == "__main__":
    main()
