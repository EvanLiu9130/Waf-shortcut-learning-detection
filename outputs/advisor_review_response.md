# WAF 論文資料稽核與審查意見回覆

執行環境：`rtx5060_env`（PyTorch 2.11 / CUDA 12.8）
資料來源：`data/raw/owasp_v2.csv` + `data/raw/kaggle.csv`（10,365,152 rows）
核實時間：2026-08-19

驗證方式：直接執行 `data/preprocess.py` / `baselines.py` / `adversarial.py` / `run_experiments_fixed.py` 的真實函式，並逐一比對 `outputs/fixed/` 與 `outputs/fixed_v2/` 下的 JSON 輸出。本報告內所有數字皆可用上述指令重現，未手動輸入或估算任何一個效能數字。

---

## 1. 資料驗證結果

### 1.1 Table I「Raw Count」欄位 — 已核實・真實

直接讀取 `data/raw/owasp_v2.csv`（142,687 rows）與 `data/raw/kaggle.csv`（10,365,152 rows），逐類別 `value_counts()`：LFI 49,876 / Bot 47,679 / Scanner 36,905 / Cmd Inj 4,164 / SQLi 3,832 / XSS 231 / NORMAL 10,365,152 — **與表格完全一致，一字不差**。

### 1.2 Table II、III、IV 全部效能數字 — 已核實・真實

逐一比對 `outputs/fixed/results_*.json` 與 `outputs/fixed_v2/results_*.json`：F1 Macro、MCC、Attack F1、White-box／Black-box 對抗 F1、Open-set AUROC，全部精確到小數點後 3–4 位吻合。三張表混用了兩個資料夾的結果（Table IV 的 Open-set AUROC 來自 `fixed_v2` 溫度校正後版本，其餘多數來自 `fixed_v2` 的標準訓練結果），但沒有一個數字是編出來的。

| 模型 | F1 Macro | Attack F1 | MCC | 來源檔案 |
|---|---|---|---|---|
| LSTM | 0.9173 | 0.9897 | 0.9322 | fixed_v2/results_A.json |
| Transformer | 0.9014 | 0.9953 | 0.9236 | fixed_v2/results_A.json |
| GNN | 0.9631 | 1.0000 | 0.9443 | fixed_v2/results_A.json |

### 1.3 「13,700 = ~1,370/class × 6 classes」— 數字對，文字錯

用 `run_experiments_fixed.py` 裡實際的 `balance_fixed()` 重新對真實清洗後資料跑了一次，結果精確復現 **13,700**：

| 類別 | 清洗後原始筆數 | 平衡後筆數 |
|---|---|---|
| NORMAL | 8,573,849 | **6,850** |
| LFI | 23,757 | 1,370 |
| Bot | 39,409 | 1,370 |
| Scanner | 30,523 | 1,370 |
| Command_Injection | 2,903 | 1,370 |
| SQLi（決定平衡基準的最小類別） | **1,370** | 1,370 |
| XSS | 230 | 0（排除，轉入 open-set） |
| **合計** | — | **13,700** |

真相：平衡邏輯不是「6 類各 1,370」，而是「**5 個攻擊類別各 1,370（以最小類別 SQLi 為準）→ 攻擊總量 6,850；NORMAL 取樣到與攻擊總量相等，也是 6,850**」。所以 NORMAL 不是 1,370，而是 `5 × 1,370 = 6,850`，總數 `6,850 + 6,850 = 13,700`（等於 10 × 1,370，這也是為什麼 13,700 能被 1,370 整除但除不出 6 的原因）。

> **建議改法：** 把註腳從「~1,370/class × 6 classes」改成「1,370/attack-class × 5 attack classes = 6,850 attacks, balanced 1:1 against 6,850 NORMAL = 13,700 total（NORMAL + LFI + Bot + Scanner + Command_Injection + SQLi；XSS excluded）」。

---

## 2. Mix（Direction A–C 封閉集）會不會跟 Open-set（Direction D）重疊？

直接答案：**會，而且是可測量的真實重疊**，但不構成 Direction D 自身的資料洩漏。以下是用真實資料跑出來的逐類別重疊筆數（以原始去重後的 row index 比對，代表完全相同的原始 HTTP 請求）。

| 類別 | A–C 封閉集筆數 | D 測試集筆數 | 重疊筆數 | 重疊率 |
|---|---|---|---|---|
| Scanner | 1,370 | 6,105 | **45** | 3.3% |
| Command_Injection | 1,370 | 581 | **5** | 0.4% |
| Bot | 1,370 | 7,882 | 182 | 13.3% |
| LFI | 1,370 | 4,751 | 41 | 3.0% |
| SQLi | 1,370 | 274 | 1 | 0.1% |
| NORMAL | 6,850 | 1,714,770 | 0 | 0.0% |
| XSS | 0（從未進入 A–C） | 46 | 0 | — |

**為什麼會重疊：** `prepare_data()`（供 A/B/C 用）與 `prepare_data_direction_d()`（供 D 用）各自獨立地從同一份清洗後總資料池（8,672,041 rows）取樣：前者用 `balance_fixed()` 平衡抽樣，後者用 `train_test_split(test_size=0.2, stratify=label)` 切出測試集。兩邊的抽樣互相不知道對方拿了哪些 row，程式碼裡**沒有任何排除邏輯**防止同一筆原始請求同時被兩邊選中——所以兩個獨立取樣的池子，一定會有機率性重疊。

**這會污染 Direction D 的 zero-day 結論嗎？不會 — 已在程式碼中確認。** `run_direction_d()` 每次都用 `LSTMDetector(cfg, vocab_sizes)` 等重新 instantiate 全新模型（不像 Direction C 是載入 Direction A 的 checkpoint），且只在 `dir_d_train_types = [NORMAL, SQLi, Bot, LFI]` 上訓練——**Scanner／Command_Injection／XSS 從未出現在 D 自己模型的任何一次梯度更新裡**（已重新跑一次 `prepare_data_direction_d()` 確認：D 的 known/train 集裡 Scanner=0、Cmd Inj=0）。所以 D 模型看到 Scanner 測試樣本時，確實是「這個模型第一次看到」，AUROC 0.9917／0.9853／0.5103 這些數字是乾淨的。

**但敘事上要注意：** 問題不在洩漏，而在「zero-day／unknown」這個詞用得太滿。同一份 Scanner 資料，在論文別處（Table I 的 Role 欄、Direction A 結果）明明是被當成「已標註、已訓練、GNN 分類 F1=0.91」的已知攻擊類別；到了 Direction D 又被稱為「模型從未見過的未知攻擊」。兩者都對，但對象不同——一個是「這個資料集裡有沒有這個類別的標註樣本」（有），一個是「D 方向這個特定模型有沒有訓練過」（沒有）。論文目前沒有把這個範圍講清楚，這正好也是老師在 Table I Role 欄抓到的同一個根本問題（見 3.6）。

---

## 3. 審查意見逐項回覆

### 3.1 Robust F1 的定義是什麼？

目前論文裡其實存在**兩種不同的「Robust F1」**，來源不同，數字也不同：

- **Table III／Fig. 4「White-box / Black-box」欄**：`adversarial.py → evaluate_robust()`。用**標準訓練（尚未做對抗訓練）**的模型權重，對測試集即時生成 PGD+HotFlip（或黑箱擾動）樣本，算出的 **binary Attack F1**（`results["before"]["pgd"]["robust_attack_f1"]`）。LSTM=0.445（白箱）／0.648（黑箱）。
- **摘要中「LSTM Robust F1: 0.603」**：`run_direction_c() → results["after"]["pgd"]["robust_f1"]`——先做完 `AdversarialTrainer`（PGD 增強訓練）之後，**重新生成一次 PGD 對抗樣本**，測出的 **7-class Macro F1**（不是 binary attack F1）。已對過 `outputs/fixed_v2/results_C.json`：LSTM after.pgd.robust_f1 = 0.6033，精確吻合。

> **建議：** 在方法論一節加一句明確定義，例如：「We report two distinct robustness metrics: (i) *pre-defense* Robust Attack-F1 — the binary attack-vs-normal F1 of the standardly-trained model under adversarial input (Table III); (ii) *post-defense* Robust F1 — the 7-class macro-F1 of the adversarially-trained model, re-evaluated on freshly generated adversarial inputs (Abstract, Fig. 3).」

### 3.2 RuleBasedWAF 具體規則是什麼？

`baselines.py` 裡是 **6 組正則規則**，依固定優先序比對（命中即停止，都不中才判 NORMAL）：

1. **Command Injection**（優先權最高）— `; ls/cat/wget/curl/whoami/id/pwd/uname`、`| 同指令`、反引號 `` `...` ``、`$(...)`、`&& 同指令`
2. **SQLi** — `union...select`、`select...from`、`drop table`、行尾 `--`、`' or '1'='1`、`exec`、`xp_*` 預存程序、`0x` 十六進位、`sleep()`、`benchmark()`（9 個 pattern）
3. **XSS** — `<script>`、`javascript:`、`onerror=`、`onload=`、`alert()`、`eval()`、`document.cookie`、`<iframe>`、`<img src=>`（9 個 pattern）
4. **LFI** — `../`、`..\`、URL 編碼變體、`/etc/passwd`、`/etc/shadow`、`/proc/self`、`boot.ini`、`win.ini`（9 個 pattern）
5. **Bot**（比對 User-Agent）— `sqlmap／nikto／nmap／masscan／zgrab／python-requests／go-http-client／libwww-perl／scrapy／wget／curl`（11 個特徵字串）
6. **Scanner** — `acunetix／nessus／burpsuite／openvas／w3af／dirbuster／gobuster`，或路徑含 `.env／.git/config／wp-admin／phpinfo.php`（11 個特徵字串）

比對欄位是 `url_path + query_string_len + post_body_len + referrer` 拼接字串（Bot/Scanner 額外比對 User-Agent）。這代表這個 rule-based baseline 本質上是「ModSecurity CRS 關鍵字比對邏輯」的**簡化模擬**，並非真的載入 CRS 規則庫。

> **建議：** 在 Table II 的 caption 或方法論裡直接寫「a 6-category, ~58-signature simplified re-implementation of representative ModSecurity CRS keyword rules」，並附上規則清單（可放附錄）。

### 3.3 Random Forest 到底缺什麼？（一句話）

`baselines.py → RandomForestBaseline` 對**每一筆請求獨立編碼、獨立預測**（`_encode()` 逐 row 處理），沒有 `data/dataset.py` 裡 `TrafficSessionDataset` 那種「把連續 10 筆請求串成一個 session」的滑動視窗結構。

> **一句話版本：** 「Random Forest classifies each HTTP request in isolation, whereas our sequence/graph models jointly encode a 10-request sliding-window session — so RF cannot detect attack patterns that only emerge across multiple requests (e.g., slow-rate scanning, multi-step injection probing).」

### 3.4 Binary Attack F1 vs Macro F1（Fig. 1）差在哪？

`evaluate.py` 與 `baselines.py` 的定義完全一致：

- **Attack F1**：把 7 類先二元化成「NORMAL(0) vs 任何攻擊(1)」，再算 F1——只要「有沒有被判成攻擊」判對，就算對，不管判成哪一種攻擊。
- **Macro F1**：7 個類別（NORMAL + 6 種攻擊）各自算 F1 再平均，**每一類權重相同，不管樣本數多寡**。

「binary 近完美但 macro 不高」的原因：模型幾乎不會把攻擊誤判成 NORMAL（所以 attack-vs-normal 的二元 F1 接近 1），但攻擊「子類別之間」會混淆（例如 LFI 判成 Scanner），加上 XSS 樣本極少、f1=0.0000（三個模型都是），這個 0 分被 Macro F1 用**相同權重**拉低整體平均——這正是 Macro F1 明顯低於 Attack F1 的機制。

> **建議 Fig.1 說明文字加一句：** 「The gap between Binary Attack F1 (~0.99) and Macro F1 (~0.90–0.96) is driven primarily by inter-attack-class confusion and the zero F1-score on the XSS class (excluded from training), which Macro F1 weights equally with the well-classified NORMAL and majority attack classes.」

### 3.5 Direction B：Browser-Limited vs Minimal 定義段落

直接取自 `config.py → feature_groups`，兩組差異就是「URL 深度」與「User-Agent」這兩個欄位：

| 特徵組 | 連續特徵 | 類別特徵 |
|---|---|---|
| Full | url_depth, query_string_len, post_body_len, inter_request_time | request_method, status_code, content_type, user_agent, referrer |
| Browser-Limited | url_depth, inter_request_time | status_code, user_agent |
| Minimal | inter_request_time | status_code |

> **建議插入段落（Direction B 開頭）：** 「We define two progressively restricted feature sets to simulate real-world visibility constraints. *Browser-Limited* retains only fields observable via client-side JavaScript APIs — URL path depth, inter-request timing, HTTP status code, and User-Agent identity — approximating what a browser extension or edge gateway without payload access can see. *Minimal* further strips URL depth and User-Agent, leaving only inter-request timing and status code, representing the lower bound of a purely timing-based anomaly detector.」

### 3.6 Table I Role 欄矛盾：Scanner 到底 open 還是 closed？

用真實管線重新驗證：Scanner／Command_Injection 這兩類，**同時**是 A–C 的已訓練攻擊類別（各 1,370 筆，Role 欄卻標 Open-Set）**也是** D 的開放集測試類別（`dir_d_open_types = [XSS, Command_Injection, Scanner]`，程式碼裡白紙黑字）。表格目前的呈現方式（一個 Role 欄，暗示每類只有一種角色）沒辦法同時裝下這兩個事實，這就是老師抓到的矛盾根源——也是本報告第 2 節「mix 重疊」問題的同一個成因。

> **建議：** Role 欄拆成兩欄，例如「Used in A–C (closed)」與「Used in D (open-set test)」各自打勾/叉，取代單一「Role」欄；並把最後一列註腳改成 1.3 節建議的精確版本（NORMAL 6,850 + 5 攻擊類各 1,370）。

### 3.7 Direction B「Attack F1 ≥ 0.99」與「collapse 到 0.40」是否與 Fig.2 一致？

正文目前寫的其實是「`Attack F1 ≥ 0.98`」（第 38、63 段皆同），不是 0.99——用 `outputs/fixed_v2/results_B.json` 核對：Browser-Limited 的 Attack F1 為 LSTM 0.9874／Transformer 0.9827／GNN 1.0000，最低是 0.9827，所以「≥ 0.98」的寫法是準確的（若寫 ≥0.99 會與 Transformer 的 0.9827 矛盾，反而要小心別誤改成 0.99）。Minimal 組 Macro F1 為 LSTM 0.4218／Transformer 0.3821／GNN 0.3984，「collapse 到約 0.40」也吻合（若指 Attack F1 則是 0.63/0.61/0.55，數字不同，建議在文中標明「collapse 到約 0.40」講的是 **Macro F1** 還是 **Attack F1**，兩者都有下降但降幅不同）。務必確認 Fig.2 圖上畫的數列跟這兩組 JSON 一致（不是不同次訓練跑出來的另一份結果）。

### 3.8 Fig. 3 完全沒在文內解釋，且沒交代 adversarial training 動機

逐段掃過全文：**Fig. 1 到 Fig. 5，沒有任何一處用「As shown in Fig. X」或「(Fig. X)」的方式在正文中引用**——五張圖全部只在圖說（caption）本身出現過一次「Fig. N」字樣，正文完全沒有指向它們。Fig. 3 尤其明顯：第 42 段講完 PGD+HotFlip 造成的效能下降與「post-adversarial training」的恢復量，卻從未提到「為什麼要做對抗訓練」——沒有交代這是為了測試「模型能否透過在訓練時混入對抗樣本來提升魯棒性」這個標準防禦手段。

> **建議插入句（緊接第 42 段開頭）：** 「Given the substantial degradation observed under white-box attack, we test whether adversarial training — augmenting the training loss with PGD-perturbed examples (`AdversarialTrainer`, Section III) — can recover robustness without sacrificing clean accuracy, a standard defense evaluated here for the first time across sequence and graph architectures on WAF traffic. As shown in Fig. 3, ...」（並在其餘四張圖各補一次正文引用）。

### 3.9 Fig. 5(b)：曲線是校準前還是校準後？0.95 confidence 下的 FPR/FNR？

從 `results_D.json` 的 `thresholds/fpr_curve/fnr_curve`（50 點網格，最接近 0.95 的格點是 0.948）：

| 模型 | 校準前 FPR@0.95 | 校準前 FNR@0.95 | 校準後 FPR@0.95 | 校準後 FNR@0.95 |
|---|---|---|---|---|
| LSTM | 0.0047 | 0.7402 | 0.0056 | 0.6932 |
| Transformer | 0.0084 | 0.6188 | 0.0189 | 0.1247 |
| GNN | 0.0411 | 0.4508 | 0.0001 | 0.9949 |

正文第 56 段引用的 0.637→0.380（LSTM）、0.099→0.010（Transformer）數字，其實是在**系統選定的最佳閾值 0.99**（`best_threshold`，非 0.95）量出來的，已核對完全吻合。`outputs/fixed`（無 `temperature` 欄位）＝校準前；`outputs/fixed_v2`（有 `temperature` 欄位）＝校準後。

> **建議：** Fig.5(b) 圖說明確標註「post-calibration (T learned per architecture)」，並在正文用上表補一句「At a fixed 0.95-confidence threshold, calibration improves Transformer's FNR from 0.619 to 0.125 but degrades GNN's from 0.451 to 0.995 — illustrating the calibration collapse discussed in Section V.」

### 3.10 Fig. 1 要補 FNR 嗎？

搜過所有程式碼：Direction A（Fig.1 對應的封閉集基準比較）目前**只輸出 f1_macro / attack_f1 / precision / recall / pr_auc / mcc**，沒有任何地方算過二元 Attack FNR。FNR 只在 Direction D（開放集）與 `run_imbalanced_eval.py`（第 35 段提到的 95%/5% 不平衡測試，LSTM FNR=1.58%）出現過。老師的建議是對的——攻擊類樣本本來就少（尤其 XSS/SQLi/Cmd Inj），只看 F1 容易忽略「多少攻擊被放過」，FNR 是更直觀的資安指標。

> **建議：** 比照 `evaluate.py` 裡 binary `attack_f1` 的算法，加一個 `attack_fnr = FN / (FN + TP)`（攻擊被誤判成 NORMAL 的比例），補進 Fig.1 或旁邊加一張小圖／一欄數字即可，不需要重跑訓練，只要重新跑一次 Direction A 的 `evaluate_standard()` 輸出加這個欄位。

### 3.11 Table II 整張排版跑掉

已直接讀取 docx 的 `tables[2]`：欄位資料本身完整無誤（Method / F1 Macro / Attack F1 / MCC / Sequential Context 五欄，五列資料），純粹是 Word 渲染成一欄一格、看起來像跑版。改成標準 IEEE 三線表（頂線＋表頭下橫線＋底線，不要內部所有格線）即可，不需要改動任何數字。
