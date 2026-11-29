# 近兩週論文修改總結（2026-08-12 ～ 2026-08-27）

> 本文件彙整過去兩週對 `Adversarial Robustness and Zero-day Attack Detection` 論文所做的所有修改，
> 依時間排列，並在最後列出「目前仍未解決、需要決策」的項目。完整逐項細節見 `進度.md`（本文件是濃縮版）。

---

## 一、實驗結構與結果是否有詳細說明？

**有，且分散在多個文件裡，彼此互補：**

| 文件 | 內容 |
|---|---|
| `docs/experiment_architecture.md` | 專案目錄結構、資料前處理十步驟、資料集切分邏輯、Direction A-D 各自的設計 |
| `docs/gnn_graph_construction.md`（本次新增） | GNN 圖結構定義：節點=一筆 HTTP request、邊=時序鏈+url_depth相同兩種規則邊，圖層級分類任務 |
| `outputs/appendix/hyperparams_table.md`、`training_protocol.md` | 完整超參數、訓練協定 |
| `outputs/validation/*.md` | 各項資料稽核結果（source-leakage check、clean-features 分析等） |
| `outputs/advisor_review_response.md` | 2026-08-19 完整稽核報告，含 Table I/II/III/IV 數字逐一核對來源、Robust F1 定義釐清、RuleBasedWAF 規則細節等 11 點審查回覆 |
| `docs/review_issues_overview.md` | 依審查輪次分組的問題總表（原本狀況 → 現在狀況 → 剩餘） |
| 論文本身 Table V（Appendix，僅 `(newest).docx` 有） | 完整可重現性設定 |

**但要注意**：`Adversarial_Robustness_ICCE_v5.docx`（目前判斷是實際投稿版本，用真實 ICCE-ASIA 2026 模板 + 真實作者資訊）**沒有** Appendix Table V，篇幅比 `(newest).docx` 短很多（87 段 vs 200+ 段），兩份文件的修正進度**沒有完全同步**——這是待辦事項，見文末。

---

## 二、兩週修改時間軸（依 `進度.md` 整理）

### 2026-08-12 — IEEE ICCE 模擬審查（第一輪，6 點）
- 補完 Temperature Scaling 段落（Discussion 開頭原本斷句缺段）
- 修正「URL paths carry primary signal」與程式碼不符的措辭（改為 URL depth/structure）
- 新增「Implications for Consumer Edge Deployment」小節，強化與 ICCE 消費電子領域的關聯
- 修正參考文獻 [2][3] 的來源網址錯誤

### 2026-08-13 — 高強度修正日（多輪）
- **Transformer/GNN 補跑 5-fold CV**，解決原本只有 LSTM 做交叉驗證的不對稱問題
- **第二輪模擬審查（22 點）**，核實分級為 P0（純文字，已修）/ P1（需新實驗，部分待決）/ P2（不採納）
- **P1-1 Dataset Source-Leakage Sanity Check 完成**（重要，見下方「未解決事項」）——但論文從未實際修改
- 推論延遲數字修正（GNN 從錯誤的「0.02ms」改為「<0.01ms」，三處引用一併修正）
- 補完整個「II. RELATED WORK」章節，含真實文獻搜尋與引用
- P1-1 追加驗證：排除 user_agent/referrer 後實際重訓三模型

### 2026-08-17 — 引用編號排序修正
- 修正參考文獻編號未依內文首次出現順序排列的問題

### 2026-08-19～08-20 — 資料稽核 + 教授審查意見回覆
- 完整稽核 Table I-IV 所有數字來源（`outputs/advisor_review_response.md`）
- 釐清 A-C（closed-set）與 D（open-set）之間有機率性 row 重疊（Scanner 3.3%、Bot 13.3% 等），但確認不污染 Direction D 結論（D 用獨立模型、只認 4 類）
- 澄清 Robust F1 的兩種定義（pre-defense binary attack-F1 vs post-defense 7-class macro-F1）
- 澄清 RuleBasedWAF 具體規則（6 類、約 58 條 pattern）
- 11 點審查意見逐項回覆

### 2026-08-22 — 遺留待辦清理 + 頁數壓縮
- 處理 8/19-20 遺留的 13 處中文待辦註記
- Related Work 精簡、頁數從 8 頁壓到 7 頁（目標 6 頁，Table V 精簡提案待核准）

### 2026-08-27（今天）— 第三輪模擬審查 4 點 + 兩個意外發現
詳見下一節。

---

## 三、今天（2026-08-27）的完整進度

### 3.1 第三輪模擬審查 4 點意見核實

| # | 問題 | 結論 | 狀態 |
|---|------|------|------|
| 1 | Table I「Scanner/Cmd Inj 既是訓練類別又是開放集未知類別」矛盾 | 非 bug：Direction D 用獨立、重新初始化的模型，只在 `NORMAL/SQLi/Bot/LFI` 四類訓練，Scanner/Cmd Inj/XSS 從未進過 D 模型訓練；矛盾根源是 Table I 單一 Role 欄無法同時表達兩個模型的角色 | `ICCE_v5.docx` 已修（Role 欄拆成兩欄）；`(newest).docx` 尚未修 |
| 2 | "six remaining attack classes" 應為 five | 確認為錯字 | ✅ 兩份文件都已修正 |
| 3 | FPR "1–5% commonly reported in the literature" 缺引用、跨操作點比較站不住腳 | 確認無引用；改為引用自己 Table II 的 RuleBasedWAF（FPR=0.00%/FNR=91.3%）與 RandomForest（FPR=0.88%/FNR=0.07%），並明講這組數字與正文 95/5 不平衡壓力測試不是同一操作點，避免重蹈同樣的錯誤 | ✅ 兩份文件都已修正 |
| 4 | "13,700 = 1,370/class × 6 classes" 數學錯誤 | docx 現況已是正確版本（5 攻擊類 × 1,370=6,850，平衡 NORMAL 6,850，合計 13,700） | ✅ 本來就是對的 |
| （額外）| §III-A 類別特徵嵌入描述缺具體數字 | 補上 embedding dim（User-Agent 32、Referrer 16）與 vocab cap（511/255+UNK） | ✅ 兩份文件都已修正 |

### 3.2 意外發現一：session_id 跨 train/val/test 洩漏

用真實資料重跑 `prepare_data()` 邏輯發現：`train_test_split` 是逐 row 隨機切、非按 `session_id`（來源 IP）分組，導致同一來源的請求跨 split（test 集裡 24.9% 的 session_id 同時也出現在 train）。

**嚴重度評估（雙重驗證）**：
1. Balanced pool 裡 86% 的 session_id 只有 1 筆請求（median=1），序列模型能記住的「行為模式」本來就很少
2. 用 entity-agnostic 的 RandomForest 對照測試：「session_id 同時在 train 出現」的 test rows 準確率反而**更低**（87.28% vs 97.55%），不支持「洩漏灌水」假設

**處理方式**：嘗試過 group-aware split 修法（獨立資料夾 `ne_testw/`，重疊可以歸零，但代價是資料量砍到剩 24%，判斷不划算），最終改為**在論文 Study Limitations 誠實揭露**（已寫入兩份文件，引用上述兩組證據）。

### 3.3 意外發現二：P1-1 dataset source-leakage 舊結果被重新挖出，仍未寫入論文

使用者問「Kaggle 跟 OWASP 是不是分開對比」，確認實際是 `pd.concat` 合併成單一資料池、單一切分（不是分開驗證）。查證後發現 **P1-1 這項檢查其實 08-13 就做完了**，結論相當明確，但論文從未修改。今天用新角度（格式類欄位 vs payload 類欄位分開測）補充驗證，結果**強化**了 08-13 的結論：

| 特徵子集 | Accuracy |
|---|---|
| 全特徵 | 99.49% |
| 只用「格式/來源慣例」欄位（content_type, referrer, user_agent, request_method, status_code） | **99.23%**（幾乎等於全特徵！） |
| 只用「payload 相關」連續欄位（url_depth, query_string_len, post_body_len, inter_request_time） | 91.24% |

Feature importance：`status_code`(44%) + `referrer`(34%) 合計佔 78%。這代表模型不需要看任何攻擊 payload 相關特徵，光憑「這筆 log 長得像哪個系統格式」就能幾乎完美分辨來源／攻擊與否——這是**目前全專案裡證據最紮實、但完全沒有寫進論文的效度風險**，比 session_id 洩漏問題更嚴重（RF 對照方向相反：這裡是支持「確實有洩漏」，不是「沒有灌水」）。

---

## 四之一、今天（2026-08-27）第四輪：第三輪審查的圖表/矛盾問題

在 3.1-3.3 之後，使用者又拿到同一個模擬審查的後續 3 點意見（Fig.2 數字對不上、PGD/FGSM 全名缺失、頁數超標）+ 3 個「v5 改出來的新矛盾」（Fig.1 XSS 解釋數學不成立、Direction C「7-class」用詞不一致、Conclusion 跟已降溫的 Discussion V-A 自相矛盾）。逐項查證結果：

| # | 問題 | 查證方式 | 結論 | 狀態 |
|---|---|---|---|---|
| 1 | Fig.2 的 ΔF1 跟 Table II 反推對不上（差 0.01–0.02） | 抓出 v5 的 Fig.2 圖片直接看數字（+0.503/+0.537/+0.548），核對 `outputs/fixed_v2/results_B.json` 的 Full F1（0.9251/0.9189/0.9466）——完全對上圖上數字 | **根本原因確認**：Table II 引用的是 `results_A.json`（Direction A 自己訓練的結果），Fig.2 卻是拿 `results_B.json` 自己獨立重訓的「Full」當基準——同一個設定被獨立訓練了兩次，run-to-run 誤差造成落差。圖表本身沒有算錯，是兩個方向的「Full」沒有對齊 | ✅ 已修：改用 Table II（`results_A.json`）的 Full F1 重畫 Fig.2，新 ΔF1：LSTM +0.128/+0.495、Transformer +0.117/+0.519、GNN +0.162/+0.565，已換入 docx |
| 2 | PGD/FGSM 全名沒拼出來 | 全文搜尋 "Fast Gradient Sign Method"／"Projected Gradient Descent"，0 筆 | 確認缺失；References [16][17] 其實已經是對的文獻（Goodfellow 2015 FGSM、Madry 2018 PGD） | ✅ 已修：內文改成 "the Fast Gradient Sign Method (FGSM) [16] and Projected Gradient Descent (PGD) [17]" |
| 3 | 頁數 7 頁超過 6 頁，附錄整段被刪掉而非簡化成表格 | 使用者指示排除此項，本輪未查證 | — | 未處理（使用者要求排除） |
| 4 | Fig.1 圖說「XSS 的 zero F1 拉低 Macro F1」邏輯/數學矛盾 | 讀 `evaluate.py:25`：`f1_score(y, preds, average="macro", zero_division=0)` **沒有指定 `labels=`**，sklearn 預設只對「實際出現在 y_true/y_pred 的類別」取平均；Direction A 測試集裡 XSS 是 0 筆，根本不會被算進這個 headline Macro F1（`f1_per_class` 才有用 `labels=all_ids` 強制列出 XSS=0，但那是另一個獨立計算，不是拿去畫圖/寫 Table II 的數字） | **確認原本解釋在程式碼層級不成立**：真正的 Binary vs Macro 落差原因只能是「攻擊子類別互相混淆」，XSS 完全沒被算進這個平均 | ✅ 已修：圖說改寫為「...driven primarily by inter-attack-class confusion among the six classes present...XSS is entirely absent from both the training and test partitions...and therefore does not contribute to this Macro F1 average.」 |
| 5 | Direction C 寫「7-class macro-F1」，但 closed-set 只有 6 類 | 同上機制確認 | 確認不一致 | ✅ 已修：改成「the 6-class macro-F1 (XSS absent from both training and test)」 |
| 6 | Conclusion「both architectures are directly deployable」跟 Discussion V-A 已降溫的保留用詞矛盾 | 對照兩段原文 | 確認直接矛盾，V-A 有「we have not validated this on actual consumer hardware」「exploratory」等語，Conclusion 完全沒有 | ✅ 已修：改成「show favorable indicators for deployment...though this remains to be validated on target devices before informing product decisions; if confirmed, this framework could serve as...」 |

**注意**：以上第四之一節的六項修正，目前**只套用在 `Adversarial_Robustness_ICCE_v5.docx`**，`(newest).docx` 尚未同步（呼應第四節第 3 點「兩份文件未完整比對」的既有待辦）。

### 四之二、Related Work 引用精確度修正（Soltani/DOC++ 段落）

使用者提供 Soltani et al. 論文的正式期刊發表資訊（原本引用的是 2021 arXiv 預印本），並提醒兩個內文措辭風險：DOC++ 沒說明是 Shu et al. DOC 的延伸、"evaluate a single architecture" 可能讓人誤會沒讀完 Soltani 論文的 adaptation 階段。

- **Reference [10]**：確認已改為正式期刊版——M. Soltani, B. Ousat, M. Jafari Siavoshani, and A. H. Jahangir, "An Adaptable Deep Learning-Based Intrusion Detection System to Zero-Day Attacks," *Journal of Information Security and Applications*, vol. 76, Art. no. 103516, 2023, doi: 10.1016/j.jisa.2023.103516（原本是 arXiv:2108.09199, 2021）。✅ 已修
- **DOC++ 出處說明 + "single architecture" 措辭收窄**：一開始有套用，但使用者反問「為甚麼不直接把 10 的 ref 部分更改就好」，判斷這兩項屬於過度延伸使用者的提醒、非明確指示，已 revert 回原文。
- **後續追加**：使用者另外指出「a calibration procedure (here, Temperature Scaling)」這個括號寫法不準確——用 WebSearch 查證確認 OpenMax 實際用 Weibull-based extreme-value calibration、DOC/DOC++ 用 sigmoid + Gaussian 門檻，兩者都不是 Temperature Scaling，原句容易被誤讀成兩篇論文也用 Temperature Scaling。這次先問過使用者再套用。✅ 已修：改成「each evaluate a single architecture using their own confidence-calibration mechanism (Weibull-based extreme-value calibration for OpenMax; a sigmoid-and-Gaussian-threshold rejection boundary for DOC++); neither tests whether open-set calibration in general — Temperature Scaling [11] in this study's case — transfers across sequence and graph model families...」

**備份**：`*.backup_20260827_before_soltani_fix.docx`（reference 修正前）、`*.backup_20260827_before_calibration_wording_fix.docx`（校準機制措辭修正前）

**流程教訓**：使用者提出的「提醒」跟「明確指示」要分清楚——本節第一次修正時把兩個提醒都當成同意執行，後來被要求 revert 其中一個；第二次同性質的問題（Temperature Scaling 措辭）改成先確認、再動手。

---

**補充：XSS 在全論文的實際使用範圍**（釐清使用者提問）——XSS 完全排除在 Direction A/B/C 之外（train/val/test 都是 0 筆，Table I、Fig.1 圖說現在都已正確反映這件事），**只在 Direction D 的 open-set/zero-day 測試中被使用**，作為三個「模型從未訓練過的未知類別」之一（`dir_d_open_types = [XSS, Command_Injection, Scanner]`），且只出現在測試階段、從未進入任何訓練梯度更新。

---

## 四之三、老師（指導教授）明確提出的問題 — 逐項核對狀態

跟「模擬審查」（另一個 LLM 產生的意見）分開列，這裡只放專案歷史裡真的來自指導教授的要求（依 `進度.md` 全文搜尋「老師」「教授」整理，非本次臨時判斷）。

### 已解決

| 老師的要求 | 提出時間 | 狀態 |
|---|---|---|
| ROC-AUC 降為輔助指標，不當方向 A/B/C 的主指標（MCC 才是主指標） | 05-31 | ✅ |
| Table II 排版跑掉，改成標準 IEEE 三線表 | 08-22 | ✅ |
| Threat Model 小節搬到 Methodology | 08-22 | ✅ |
| Fig.1 加 FNR 說明 | 08-22 | ✅ |
| Discussion「Implications for Consumer Edge Deployment」寫保守一點 | 08-22 | ✅ 08-22 先改了小節本身；**今天（08-27）才發現 Conclusion 沒跟著改、直接打臉 V-A 的保留用詞**，已於今天修正（見四之一第 6 點），現在兩處一致 |

### 真正還在等老師回覆的，只有 2 件（`docs/progress_report_for_advisor.md` 明文列出的）

1. **P1-1 dataset source-leakage 怎麼寫進論文**——08-13 已有初步發現+建議用詞，今天（08-27）補了更直接的證據（格式類欄位單獨就能 99.23% 分辨資料來源），但論文本身仍未修改，因為這件事的決定權在教授，不是本次任務能自行拍板的範圍
2. **"Zero-day" 是否全篇改為 "Open-Set"（P1-2）**——使用者先前指示暫緩

### 有落差、需要使用者決定怎麼收尾

**附錄「簡化成表格」的指示沒有被完整執行**：08-22 的提案是「Table V 從 12 列縮成 8 列」（刪除 4 列重複資訊，保留 8 列正文沒講的獨有資訊），但這個提案**從未實際套用**到任何一份文件；而 `Adversarial_Robustness_ICCE_v5.docx` 現況是**整張附錄都不存在**，比「簡化」更激進。今天驗證發現：v5 正文其實已經涵蓋了原附錄 8 成以上的內容（session window、訓練超參數、embedding 維度、推論延遲、黑箱攻擊參數、硬體版本都在正文裡），只缺 FGSM/PGD 攻擊強度數值與開放集門檻搜尋機制兩小塊，**已於今天補進正文對應段落**（Direction C 段落、Direction D 段落）。所以實質內容已補齊，只是形式上不是「一張附錄表格」——這算不算符合老師原意，需要使用者判斷（老師在意的是「有沒有一張速查表」還是「資訊有沒有齊全」）。

---

## 四、目前尚未解決、需要決策的事項

1. **【最高優先】P1-1 source-artifact 洩漏**：08-13 已寫好的 Limitations 建議英文用詞、加上今天的補充證據，是否要正式寫入論文？這是唯一被兩次獨立驗證都支持「存在真實問題」的項目。（使用者已表示要先看過本文件再決定，狀態：待使用者回覆）
2. **Table I Role 欄拆分**：`ICCE_v5.docx` 已修，`(newest).docx` 尚未同步。
3. ~~兩份文件比對~~ **已由使用者拍板結案**：往後所有進度只以 `Adversarial_Robustness_ICCE_v5.docx` 為準，不需要跟 `(newest).docx` 比對或同步，`(newest).docx` 視為淘汰。
4. **7 頁超過 6 頁**：確認附錄內容已靠正文補齊（見四之三），格式層面的低風險修正（合併 2 筆被誤拆的參考文獻）已嘗試但**幾乎沒有效果，量測後仍是 7 頁**，證實純格式調整不夠，需要真的砍內容（正文或參考文獻本身）才能壓到 6 頁。已備妥候選砍法但尚未套用，等使用者選定要砍哪裡。
5. P1-2（Zero-day → Open-Set 全篇改名）：使用者先前指示暫緩，狀態未變。
6. 教授對 P1-1 是否要寫入 Limitations 的回覆：狀態未變（但今天的補充證據可能會改變這個決策的急迫性）。
