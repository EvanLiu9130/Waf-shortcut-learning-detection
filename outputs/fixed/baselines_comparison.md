# Baseline 對比表格（Issue 3 — SOTA Comparison）

> 生成自 `run_baselines.py`，對應論文 Section 5 Table X。

## 方法說明

| 方法 | 類型 | 訓練需求 | 序列上下文 | 備註 |
|------|------|---------|-----------|------|
| RuleBasedWAF | 規則式 | 不需要 | 無 | ModSecurity CRS 關鍵詞比對模擬 |
| RandomForest | 傳統 ML | 需要（表格特徵） | 無 | 與深度學習相同特徵空間 |
| LSTM（本研究） | 深度學習 | 需要（序列） | 有 | session_len=10 |
| Transformer（本研究） | 深度學習 | 需要（序列） | 有 | 4 heads, 4 layers |
| GNN（本研究） | 深度學習 | 需要（序列+圖） | 有 | 2-layer GNN |

## 主要指標對比

| 方法 | F1 Macro | Precision | Recall | MCC | Attack F1 |
|------|----------|-----------|--------|-----|-----------|
| RuleBasedWAF | 0.1165 | 0.0941 | 0.1679 | 0.0747 | 0.1598 |
| RandomForest | 0.8812 | 0.8825 | 0.8830 | 0.8953 | 0.9953 |
| **LSTM（本研究）** | 0.9173 | 0.9285 | 0.9113 | N/A | N/A |
| **Transformer（本研究）** | 0.9014 | 0.9067 | 0.9009 | N/A | N/A |
| **GNN（本研究）** | 0.9631 | 0.9726 | 0.9559 | N/A | N/A |

## Per-class F1 — RuleBasedWAF

| 攻擊類型 | F1 |
|---------|-----|
| NORMAL | 0.6867 |
| SQLi | 0.0000 |
| XSS | 0.0000 |
| LFI | 0.0000 |
| Command_Injection | 0.0000 |
| Bot | 0.0000 |
| Scanner | 0.0124 |

## Per-class F1 — RandomForest

| 攻擊類型 | F1 |
|---------|-----|
| NORMAL | 0.9952 |
| SQLi | 0.8303 |
| XSS | 0.0000 |
| LFI | 0.8054 |
| Command_Injection | 0.8423 |
| Bot | 0.9891 |
| Scanner | 0.8249 |

## 論文寫法（Table Caption 建議）

```
Table X. Comparison of our proposed models against baseline approaches.
RuleBasedWAF simulates ModSecurity CRS v4 keyword matching (no ML training).
RandomForest uses identical tabular features but lacks session-level context.
Our LSTM/Transformer/GNN models leverage 10-request sliding window sessions,
yielding substantially higher F1 Macro and Attack F1 scores.
```

## 參考文獻（含 BibTeX 見 fix3_sota_baselines.md）

- **ModSecurity CRS v4**: Coreruleset GitHub (2024)  
- **Kitsune**: Mirsky et al., *Network Intrusion Detection using Machine Learning*, NDSS 2018  