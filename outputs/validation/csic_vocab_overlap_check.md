# CSIC vs. Kaggle+OWASP — 類別特徵重疊度對照（2026-08-28）

> 生成自 `run_csic_vocab_overlap_check.py`。比較 CSIC 2010（同源，NORMAL/ATTACK
> 來自同一 web app）與 Kaggle+OWASP（異源，`source_leakage_check.md`，P1-1）
> 在同一組類別特徵上的 NORMAL/ATTACK 兩側詞彙重疊度（Jaccard）。
> 目的：檢驗 CSIC 是否真的是「乾淨」的同源對照組，而非同樣帶有 artifact 洩漏。

| 特徵 | CSIC Jaccard | Kaggle+OWASP Jaccard | 解讀 |
|------|--------------|------------------------|------|
| request_method | 0.6667 | 0.4286 | CSIC 重疊度明顯較高 → 該欄位在 CSIC 上較不構成 source-artifact 捷徑 |
| status_code | 1.0000 | 0.3846 | CSIC 重疊度明顯較高 → 該欄位在 CSIC 上較不構成 source-artifact 捷徑 |
| content_type | 1.0000 | 0.0526 | CSIC 重疊度明顯較高 → 該欄位在 CSIC 上較不構成 source-artifact 捷徑 |
| user_agent | 1.0000 | 0.0266 | CSIC 重疊度明顯較高 → 該欄位在 CSIC 上較不構成 source-artifact 捷徑 |
| referrer | 1.0000 | 0.0010 | CSIC 重疊度明顯較高 → 該欄位在 CSIC 上較不構成 source-artifact 捷徑 |

## 各特徵唯一值數與重疊值數

| 特徵 | CSIC NORMAL 唯一值 | CSIC ATTACK 唯一值 | CSIC 共同值 | K+O Kaggle 唯一值 | K+O OWASP 唯一值 | K+O 共同值 |
|------|---------------------|---------------------|-------------|---------------------|---------------------|-------------|
| request_method | 2 | 3 | 2 | 4 | 6 | 3 |
| status_code | 1 | 1 | 1 | 7 | 11 | 5 |
| content_type | 2 | 2 | 2 | 1 | 19 | 1 |
| user_agent | 1 | 1 | 1 | 1388 | 815 | 57 |
| referrer | 1 | 1 | 1 | 2781 | 173 | 3 |

（註：`vocab_overlap_analysis()` 欄位命名沿用 Kaggle/OWASP 情境的
`n_unique_kaggle`/`n_unique_owasp`，套用在 CSIC 時分別對應 CSIC 的
NORMAL 側／ATTACK 側，並非真的來自 Kaggle 或 OWASP。)

## 解讀（依實際數字填寫，先看數字再判斷方向）

- 若 CSIC 的 `user_agent`／`referrer` Jaccard 明顯高於 Kaggle+OWASP，代表 CSIC
  的 NORMAL/ATTACK 兩側确實共用同一套來源慣例（同一 web app 產生），是比
  Kaggle+OWASP 更乾淨的同源基準，今天 `run_csic_style_neutralized_eval.py`
  的中和實驗結果（F1 Macro 掉幅小於拿掉 UA/referrer 的 Clean 消融）更值得信任。
- 若 CSIC 的 Jaccard 同樣偏低，代表 CSIC 本身也可能有其他形式的 artifact
  洩漏（例如攻擊流量是自動化工具產生、UA 字串本身就與正常瀏覽器不同），
  此時 CSIC 對照組的說服力需要更保守地看待，不能簡單視為「同源=乾淨」。

## 實際結果與重要警訊（2026-08-28 執行後補充）

表面上 CSIC 四個欄位（status_code/content_type/user_agent/referrer）的 Jaccard 都是
1.0000，遠高於 Kaggle+OWASP，乍看支持「CSIC 是乾淨同源基準」。但看「各特徵唯一值數」
表就會發現這個 1.0000 大多是**退化案例**，不是「兩側各自多樣但剛好重疊」：

- `user_agent`：CSIC 全資料集（NORMAL 24,811 + ATTACK 24,811 筆）**只有 1 個獨一值**
  ——不是兩側各自多樣然後剛好完全重疊，而是整個資料集所有請求共用同一條 User-Agent
  字串。這代表 CSIC 的流量（不論正常或攻擊）很可能是同一套自動化工具產生，
  不是真實多樣的瀏覽器流量。
- `referrer`：同樣只有 1 個值（已知：`parse_csic.py` 本來就把它設成固定空字串）。
- `content_type`：只有 2 個值，且兩側完全共用。
- `status_code`：已知固定為 200（`parse_csic.py` 對 request-only 資料集的設計）。
- 唯一不是退化案例的是 `request_method`（CSIC 兩側各有 2/3 個值，重疊 2 個，
  Jaccard=0.667，仍高於 Kaggle+OWASP 的 0.429，這個對比才比較站得住腳）。

**結論**：CSIC 的高 Jaccard 主要不是「同源資料本身乾淨」造成的，而是因為 CSIC
在這幾個類別欄位上**幾乎沒有任何變異**（該資料集本身流量產生方式單一、非真實多樣
瀏覽器流量）。這意味著：

1. `run_csic_style_neutralized_eval.py`（中和 Kaggle+OWASP 的 status_code/referrer）
   跟真正的 CSIC 資料**不是同一種「乾淨」**——中和實驗保留的 `user_agent` 仍然是
   Kaggle+OWASP 真實多樣但低重疊的版本（1,388/815 個獨一值），而 CSIC 的
   `user_agent` 是完全不具資訊量的常數。兩者不能視為同一件事的兩種驗證方式，
   中和實驗反而是比 CSIC 更貼近「真實同源」情境的對照組（因為它至少保留了
   Kaggle+OWASP 真實的 UA 多樣性，只是拿掉了已知洩漏最大的兩個欄位）。
2. CSIC 分數偏低（F1 Macro 0.65–0.75）的原因，除了本來就懷疑的「同源、無格式差異
   可利用」之外，現在多了一個更直接的解釋：**CSIC 本身可用的類別特徵資訊量就是
   偏少**（多數欄位是常數），模型天生能利用的信號比 Kaggle+OWASP 少很多，這跟
   「異源設計是否虛增分數」這個問題其實是兩件不完全相同的事，混在一起解讀會
   高估 CSIC 對照組的證據力。

**對已插入 v5 docx 的 CSIC 段落的影響**：目前 Section IV 那段文字已經有寫
「because CSIC 2010 also differs from the primary corpus in era, scale, and web
application, this gap cannot be attributed to dataset-pairing artifacts alone」
——這個保留說法在有了這個新發現後更站得住腳，不需要修改；但如果之後想把這個
更具體的「CSIC 類別特徵幾乎無變異」原因寫得更精確，可以考慮補一句話說明。

本檔案不含最終結論判斷——請先核對實際數字再寫入論文或待決策文件。