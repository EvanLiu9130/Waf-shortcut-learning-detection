# 文件索引

## 待辦事項（唯一最新版本）

`../TODO_v5審稿問題_2026-08-28.md`（專案根目錄）彙整所有尚未解決的審稿意見與待決策
事項，取代原本分散在 `fix1~5_*.md`、`review_issues_overview.md`、
`page_reduction_proposal_20260822.md`、`等待決策的部分.md` 的內容（這些檔案因內容
已完成或已合併而刪除，2026-08-28）。要找「還有什麼沒做完」請直接看那份檔案，不要看
本索引下方的歷史文件。

## 實驗架構

| 文件 | 說明 |
|------|------|
| [experiment_architecture.md](experiment_architecture.md) | 主實驗設計：四個研究方向（A/B/C/D）的架構與流程 |
| [experiment_architecture_csic.md](experiment_architecture_csic.md) | CSIC 2010 對照實驗架構說明 |
| [appendix_reproducibility.md](appendix_reproducibility.md) | 重現性參考：超參數/訓練協定完整表格、委員 Q&A（歷史參考，v5 附錄已改為併入正文，見 TODO 檔 A3） |
| [ablation_studies_index_20260828.md](ablation_studies_index_20260828.md) | **消融實驗總覽**：合併資料的共同結構、9 個 source-leakage/校準/邊緣延遲相關消融各自動了什麼、腳本與結果位置對照表、「拿掉欄位」vs「中和欄位」兩種消融方法論的差異說明 |
| [四方向成果總覽_20260828.md](四方向成果總覽_20260828.md) | **Direction A/B/C/D 完整成果**：每個方向的數字、來源檔案、配圖，含今日修正前後敘事差異對照表 |

## IEEE ICCE 模擬審查回應（2026-08-12 ~ 08-13）

模擬 IEEE ICCE 評審委員角度審查論文 docx，提出 6 點缺失，逐項核實後全部修正完成。
詳細紀錄見 `進度.md` 對應日期區塊；修改前備份：`*.backup_20260812_before_review_fixes.docx`。

| # | 問題 | 修正方式 | 是否需重跑實驗 |
|---|------|---------|--------------|
| 1 | Discussion 開頭「Temperature Scaling」段落斷句遺失 | 補完整段落（LSTM/Transformer FNR 改善數字 + GNN 校準失敗原因） | 否 |
| 2 | 「URL paths carry primary signal」與程式碼不符（實際只用 url_depth）| 修正措辭 + 補完整前處理細節 | 否 |
| 3 | 與 ICCE 消費電子領域關聯薄弱 | 新增「Implications for Consumer Edge Deployment」小節 | 否 |
| 4 | 參考文獻 [2] 來源網址錯誤（引到 coreruleset.org 首頁而非實際資料集）、[3] 網址不具體 | 修正為正確網址（[2] 改為 zenodo.org/records/17178461）+ 補存取日期 | 否 |
| 5 | K-fold 交叉驗證僅 LSTM，Transformer/GNN 為 single split | **實際補跑** Transformer/GNN 5-fold CV，Study Limitations 移除該項限制 | **是（已完成）**|
| 6（追加）| 論文正文無硬體/軟體版本/random seed，不利重現性 | Methodology 補一句 + 新增 APPENDIX 章節（架構/訓練協議/硬體） | 否 |

程式碼變更：`run_validation.py` 泛化支援 Transformer/GNN（`MODEL_REGISTRY`）；新增 `run_kfold_extra.py` 獨立補跑腳本；`outputs/appendix/hyperparams_table.md` 與 `training_protocol.md` 修正 GNN conv_type 錯誤（GCNConv → 實際的 SAGEConv）。

## 執行總覽

| 文件 | 說明 |
|------|------|
| [VALIDATION_README.md](VALIDATION_README.md) | 驗證修改版總覽：各腳本執行順序、輸出位置、與原版的差異對照 |

---

## 實驗結果速查（關鍵數字）

### 主實驗（Direction A，Fixed 版）

| 模型 | F1 Macro | PR-AUC | MCC |
|------|----------|--------|-----|
| LSTM | 0.9173 | 0.9479 | 0.9322 |
| Transformer | 0.9014 | 0.9464 | 0.9236 |
| GNN | **0.9631** | **0.9622** | **0.9443** |

### 穩定性驗證（K=5 CV，三模型皆已補齊，2026-08-13）

| 模型 | F1 Macro | Attack F1 | PR-AUC | MCC |
|------|----------|-----------|--------|-----|
| LSTM | 0.8948 ± 0.0113 | 0.9939 ± 0.0021 | 0.9428 ± 0.0082 | 0.9185 ± 0.0096 |
| Transformer | 0.8915 ± 0.0160 | 0.9887 ± 0.0046 | 0.9285 ± 0.0130 | 0.9131 ± 0.0119 |
| **GNN** | **0.9416 ± 0.0174** | **0.9955 ± 0.0044** | **0.9665 ± 0.0141** | **0.9320 ± 0.0130** |

> 5-fold CV 排名（GNN > LSTM > Transformer）與單次切分排名一致，確認原排名非幸運切分。GNN 標準差最大（fold 間波動大），但均值仍最高。

### SOTA 對比（Direction E，Baselines）

| 方法 | F1 Macro | Attack F1 |
|------|----------|-----------|
| RuleBasedWAF | 0.1165 | 0.1598 |
| RandomForest | 0.8812 | 0.9953 |
| LSTM（本研究）| 0.9173 | 0.9897 |
| Transformer（本研究）| 0.9014 | 0.9953 |
| GNN（本研究）| **0.9631** | **1.0000** |

### 不平衡測試集（95% 正常 / 5% 攻擊）

| 指標 | 值 |
|------|-----|
| FPR | **0.16%**（每萬個正常請求 16 個誤報）|
| FNR | 1.58% |
| Attack F1 | 0.9704 |

---

## 生成檔案位置

| 輸出 | 路徑 |
|------|------|
| 超參數 JSON | `outputs/appendix/hyperparams_full.json` |
| 超參數 Markdown 表格 | `outputs/appendix/hyperparams_table.md` |
| Experimental Setup 段落 | `outputs/appendix/training_protocol.md` |
| K-fold 結果（LSTM）| `outputs/validation/kfold_results.json` |
| K-fold 結果（Transformer）| `outputs/validation/kfold_results_transformer.json` |
| K-fold 結果（GNN）| `outputs/validation/kfold_results_gnn.json` |
| 不平衡測試結果 | `outputs/validation/imbalanced_test.json` |
| 驗證摘要表 | `outputs/validation/validation_summary.md` |
| Baselines 結果 | `outputs/fixed/results_Baselines.json` |
| Baselines 對比表 | `outputs/fixed/baselines_comparison.md` |
