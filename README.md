# Adversarial Robustness and Zero-day Detection for Web Application Firewalls using Deep Learning Models

Code for the paper presented at **IEEE/IEIE ICCE-Asia 2026** (Gangneung, South Korea, Oct. 2026, Oral Presentation).

> C. Y. Liu and Y. H. Tan, "Adversarial Robustness and Zero-day Attack Detection in Web Applications using Deep Learning Models," presented at IEEE/IEIE International Conference on Consumer Electronics-Asia (ICCE-Asia), Gangneung, South Korea, Oct. 2026.

## Overview

Signature-based WAFs can't see inside encrypted (TLS 1.3) traffic and struggle against novel exploits. This project evaluates three deep learning architectures — **LSTM**, **Transformer**, and a **GraphSAGE-based GNN** — as session-aware L7 attack detectors, and stress-tests them along four directions rather than a single benchmark score:

- **Direction A** — baseline detection performance (full feature set)
- **Direction B** — ablation under progressively stricter decision-time observability (simulating a CDN/reverse proxy that withholds header content)
- **Direction C** — white-box robustness under PGD + HotFlip adversarial attack, with and without adversarial training
- **Direction D** — zero-day detection: can an attack type never seen during training still be flagged as "attack" rather than "normal"?

## Key Results

| Model | Clean Attack F1 | Header-stripped | White-box (post-defense) | Black-box | Zero-day AUROC |
|---|---|---|---|---|---|
| LSTM | 0.950 | 0.971 | 0.949 | 0.895 | **0.987** |
| Transformer | 0.967 | 0.970 | 0.937 | 0.873 | 0.810 |
| GNN | 0.957 | 0.956 | 0.921 | 0.897 | 0.933 |
| Random Forest (baseline) | 0.881 | 0.841 | N/A | 0.569 | 0.920 |

All three neural architectures detect known attacks well and clearly beat a Random Forest baseline. They separate sharply on **zero-day detection**: LSTM generalizes best to attack types it never trained on (AUROC 0.987), which — combined with the smallest black-box degradation and lowest latency — makes it the recommended engine under this feature set, despite Transformer's marginally higher closed-set score.

A key methodological point: the response status code is deliberately excluded from the feature set, since it correlates with the attack label almost tautologically (a classifier trained on it alone reaches Attack F1 0.98+ — a shortcut, not genuine behavioral signal). Kaggle "normal" traffic matching known bot user-agent signatures is relabeled `Bot` rather than discarded, reducing a cross-corpus distribution-mismatch confound between the two independently-collected datasets.

## Data Sources

- **Normal traffic**: [Kaggle — Web Server Access Logs from E-Commerce Platforms](https://www.kaggle.com/datasets/eliasdabbas/web-server-access-logs)
- **Attack traffic**: OWASP ModSecurity Core Rule Set (CRS) production attack logs, 2025 (Lucz & Forstner, *Data*, 2025)

Raw datasets are not included in this repo (see links above). `data/*.py` handles parsing and preprocessing into the session-windowed format used for training.

## Repo Structure

```
models/              # LSTM, Transformer, GNN architecture definitions
data/                # Dataset parsing & preprocessing (Kaggle, OWASP)
train.py             # Training entry point (Direction A)
evaluate.py           # Evaluation across directions
adversarial.py        # PGD + HotFlip attack & adversarial training (Direction C)
temperature_scaling.py # Post-hoc confidence calibration (Section V)
baselines.py          # Random Forest / rule-based WAF comparison
run_*.py              # Per-direction / per-ablation experiment scripts
docs/                 # Experiment architecture notes, reproducibility appendix
```

## Environment

PyTorch 2.11, CUDA 12.8, PyTorch Geometric 2.8, trained on an NVIDIA RTX 5060 GPU (fixed seed 42).

## Limitations

See the paper's Discussion section for a full treatment, including: a six-year collection gap between the benign and attack corpora, SQLi class instability under extreme sample scarcity, and a leave-one-campaign-out check used to rule out traffic-campaign memorization as a confound for the higher-count attack classes.
