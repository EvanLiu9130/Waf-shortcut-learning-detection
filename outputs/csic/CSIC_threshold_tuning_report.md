# CSIC 2010 — Validation-Split Threshold 選擇與 F1 重報

**日期**：2026-09-04
**背景**：老師建議在 CSIC validation split 上選最佳 threshold 再報一次 F1，或直接報 PR curve，理由是這個做法「方法上完全正當」，且可能讓 F1 上升到 0.78–0.85 區間。
**腳本**：`run_csic_threshold_eval.py`（不重新訓練，沿用既有 checkpoint `outputs/csic/csic_{LSTM,Transformer,GNN}_best.pt`）

---

## 1. 方法

之前所有 CSIC 指標（`results_A.json`、`results_A_full_metrics.json`）都是用 `argmax`（等同於固定 threshold = 0.5）算出來的。但 `results_A_full_metrics.json` 顯示 PR-AUC 已經有 0.85～0.89，代表模型本身鑑別力不差，F1 偏低比較像是「門檻沒選對」，不是模型能力不足。

做法（完全在 validation split 上完成，不碰 test set，沒有資料洩漏）：

1. 用已訓練好的 checkpoint 對 **validation split** 做推論，取得攻擊類別的預測機率。
2. 用 `sklearn.metrics.precision_recall_curve` 在 validation 機率上掃描所有候選門檻，挑出使 **attack-class F1 最大** 的門檻。
3. 把選出的門檻套用到 **test split**，重新計算一次 F1（`f1_macro` 與 binary `attack_f1`），並與原本 threshold=0.5 的結果並列比較。
4. 另外畫出 test split 的 PR curve，並標出調校後門檻對應的操作點。

---

## 2. 結果總表（Test Split）

| 模型 | Val 選出門檻 | F1_macro @0.5 | F1_macro @tuned | ΔF1_macro | Attack F1 @0.5 | Attack F1 @tuned | ΔAttack F1 | PR-AUC（不受門檻影響）|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LSTM | 0.0400 | 0.6535 | **0.7319** | +0.0785 | 0.5157 | **0.7480** | +0.2323 | 0.8505 |
| Transformer | 0.0026 | 0.6670 | **0.7571** | +0.0900 | 0.5399 | **0.7678** | +0.2279 | 0.8639 |
| GNN | 0.6583 | 0.7480 | **0.7789** | +0.0309 | 0.7956 | **0.8098** | +0.0142 | 0.8943 |

> 完整數值（含 val_precision/val_recall、attack_fnr、mcc）見 `outputs/csic/results_A_threshold_tuned.json`；純文字摘要見 `outputs/csic/threshold_tuning_summary.txt`。

**觀察**：
- Attack F1（binary，正類=攻擊）調校後落在 **0.748–0.810**，其中 Transformer、GNN 已進入老師預估的 0.78–0.85 區間，LSTM 略低但也大幅提升 +0.23。
- LSTM、Transformer 選出的門檻極低（0.04、0.0026）。這代表這兩個模型在 CSIC 上**校準不佳**——真正的攻擊樣本，模型給出的「攻擊機率」往往遠低於 0.5，argmax 因此把大量攻擊誤判成 NORMAL（對照調校前 FNR 高達 0.62～0.65）。門檻調校修正的是「決策邊界」，不是重新訓練模型，因此提升幅度大但誠實：PR-AUC（門檻無關的排序能力指標）完全沒變，只有 F1 這種「門檻相依」的指標改善。
- GNN 本身在 0.5 門檻下就已校準得不錯（FNR 僅 0.067），所以調校後的提升幅度最小（+0.03 f1_macro），符合預期。

---

## 3. 為什麼 0.5 → 0.04 差這麼多也合理：機率分佈診斷

門檻從 0.5 掉到 0.04 乍看誇張，容易讓人懷疑是不是在小驗證集上湊出來的假訊號。實際把 validation split 上的預測機率抓出來看分佈（`diagnose_threshold.py`，僅診斷用，未寫入正式產出），可以確認這是**模型信心被系統性壓縮**造成的，不是門檻選擇的偽影。

### 3.1 驗證集上 P(attack) 的分佈（LSTM）

| | 真實 ATTACK（n=1646） | 真實 NORMAL（n=1822） |
|---|---:|---:|
| P(attack) 中位數 | **0.0553** | 0.0306 |
| P(attack) 平均 | 0.2315 | 0.0434 |
| P(attack) > 0.5 的比例 | 只有 **17.0%** | 0.3% |
| P(attack) > 0.04 的比例 | 82.5% | 37.6% |

連真正的攻擊樣本，模型給的機率中位數也只有 0.055，離 0.5 差了 10 倍——模型幾乎從不給出「有把握」的高分，argmax（=門檻 0.5）因此要求模型「非常有把握」才判定攻擊，導致 83% 的真攻擊被誤判成 NORMAL（對應原本 FNR 0.65）。但真攻擊的中位數（0.055）仍比真正常（0.031）高將近一倍，且真攻擊裡有 10～25% 的樣本機率衝到 0.98～1.0（分位數可見），代表**排序能力（PR-AUC）沒問題，壞掉的只是機率的絕對刻度**。Transformer 的模式相同（真攻擊中位數 0.045 vs 真正常中位數 0.001）；GNN 沒有這個現象，這也是 GNN 調校後提升幅度最小的原因。

### 3.2 誠實的但書：F1-vs-threshold 曲線在該點附近偏尖銳

```
LSTM:  thr=0.02  F1=0.723
       thr=0.04  F1=0.736  ← 選到這裡
       thr=0.06  F1=0.579  ← 差一點門檻就大幅下滑
```

這代表 validation 選出的確切數值（0.04）本身帶一點敏感性，換一批 validation 資料未必剛好落在同一點。但關鍵驗證是：**這個門檻套到完全沒看過的 test set 後，F1 從 0.516 跳到 0.748，與 validation 上量到的 0.736 相近、沒有崩掉**——證明這不是驗證集湊出來的假訊號，而是真的修正了「模型信心被壓縮」這個系統性問題。

### 3.3 一句話總結

模型能力沒有變（PR-AUC 不動），變的是「多低的信心才算數」這個決策標準。原本用 0.5 等於要求模型講「我 90% 確定」才算攻擊，但這個模型講話本來就很小聲，即使判斷正確時也只會說「我有 5.5% 傾向覺得是攻擊」——調低門檻就是把「聽懂它的小聲講話」這件事做對。

### 3.4 附註：為什麼 validation 上 ATTACK / NORMAL 的樣本數（n）差了 100 多

`balance()` 只在**請求列（row）層級**把 NORMAL/ATTACK 調成 1:1（val split：2481 : 2481，完全對等）。但模型實際看到的樣本不是一列請求，是 `TrafficSessionDataset` 依 `session_id`（CSIC 的 `JSESSIONID` cookie 值）分組後切出的 session。CSIC 的天然 session 很短（中位數 1 筆請求、最多 5 筆，遠小於 `session_len=10`），所以**每個 `session_id` 分組幾乎都只會產生 1 個 session 樣本**，不會被切成多個滑動視窗。

結果：val 的 3468 個 `session_id` 分組中，ATTACK 平均每組 ≈1.51 列、NORMAL 平均每組 ≈1.36 列——同樣 2481 筆請求，ATTACK 被壓進較少、稍長的分組（多數決標籤後得到 1647 個 ATTACK session），NORMAL 分散進較多、較短的分組（1821 個 NORMAL session）。差距（約 174）來自 **balance() 的 1:1 是列層級，session 化之後的計數單位變了，兩者對不齊**，不是資料流程的錯誤，是 CSIC 的 cookie/session 結構本身如此（3468 組裡只有 1 組同時混到兩種標籤，代表分組本身是乾淨的，純粹是分組大小分佈不對稱）。

---

## 4. PR Curve（Test Split）

三個模型疊在同一張圖，★ 標出用 validation 選出的門檻在 test set 上對應的操作點：

![CSIC PR Curve — 三模型疊圖](pr_curve_combined.png)

分開檢視（含各自 AP 分數）：

![CSIC PR Curve — 個別模型](pr_curve_each.png)

---

## 5. 對論文寫作的建議

1. **可以直接用 attack F1（調校後）取代原本 argmax 的 F1** 放進 CSIC 對照表，但務必在文中/註腳說明「門檻在 validation split 上選定、未使用 test set」，維持方法論正當性（老師原話：「方法上完全正當」）。
2. 建議同時保留 **PR-AUC**（門檻無關）與 **調校後 F1**（門檻相依）兩個數字並陳——PR-AUC 說明「模型本身鑑別力好」，調校後 F1 說明「選對操作點後的實際偵測表現」，兩者合起來的敘事比單一 F1 更完整、也更能說服偵測門檻的選擇不是湊數字。
3. LSTM/Transformer 選出的門檻遠低於 0.5，本身就是一個值得寫進 Discussion/Limitation 的觀察：這兩個序列模型在同源 CSIC 資料上對攻擊類別存在**系統性低估（under-confidence）**，GNN 則相對校準良好——呼應論文既有的「Temperature Scaling」校準討論脈絡（[[project_icce_paper_v5_primary]] 中 B1 溫度縮放段落）。
4. PR curve 圖（`pr_curve_combined.png` 或 `pr_curve_each.png`）可以直接當作論文附圖或口試備用投影片，比純文字更直觀地呈現「老師建議的做法」。

---

## 6. 以後訓練／評估時，threshold 應該怎麼抓

這次的操作可以當成往後選門檻的標準流程，由簡單到嚴謹：

1. **鐵律：threshold 只能在 validation split 上選，test set 只用來報最終數字**——這次已經照這個做，以後每次都要守住，不能反過來用 test 挑門檻。
2. **不要只信單一尖峰點**：選門檻前印出 F1-vs-threshold 曲線（本次 LSTM 在 0.02→0.04→0.06 從 0.72 掉到 0.58，是個尖峰而非平緩高原）。峰值附近很尖代表這個數字對 validation 集大小敏感，可以改取「峰值附近一段平緩區間的中點」而非絕對最大值那一點，穩健度更高。
3. **更嚴謹可用 K-fold**：對 val 做多次重抽樣或搭配既有的 5-fold CV 設定分別選門檻，取平均/中位數，並報信賴區間，比單點估計更能取信審稿人。
4. **考慮先校準、再定門檻**：本次 LSTM/Transformer 選出的門檻（0.04、0.003）跟 GNN（0.66）差非常多，本身就是「這幾個模型的機率沒有可比刻度」的證據。可以先在 val 上做 Temperature Scaling（論文 Direction D 已用的技術）校準機率，再選門檻，校準後的門檻理論上會比較接近 0.5，也更容易跨模型/跨資料集比較。
5. **依應用情境選標準，不一定要 max F1**：WAF 場景漏掉攻擊（FN）通常比誤報（FP）代價高，可以考慮「先固定 recall ≥ 某個值（例如 0.9），在此限制下選 precision 最高的門檻」，比單純 F1 最大化更容易對審稿人解釋操作點的選擇依據。
6. **把選出的門檻存下來**：訓練完直接把 val 選出的門檻存進 checkpoint 旁的 metadata（例如 `{model}_threshold.json`），後續 eval 腳本才不用每次重新掃、也不會不小心又退回預設 argmax/0.5。

---

## 7. 檔案清單

| 檔案 | 內容 |
|---|---|
| `outputs/csic/results_A_threshold_tuned.json` | 完整數值結果（含門檻選擇過程、調校前後全部指標）|
| `outputs/csic/threshold_tuning_summary.txt` | 純文字對照表 |
| `outputs/csic/pr_curve_combined.png` | 三模型 PR curve 疊圖 |
| `outputs/csic/pr_curve_each.png` | 三模型 PR curve 分開圖 |
| `run_csic_threshold_eval.py` | 產生以上所有輸出的腳本（不重新訓練，沿用既有 checkpoint）|
| `evaluate.py` | 新增 `select_best_threshold()`；`compute_metrics()` 新增可選 `threshold` 參數 |
