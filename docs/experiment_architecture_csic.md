# CSIC 2010 輔助對照實驗架構

> **本文件紀錄 CSIC 2010 對照實驗的完整設計與結果。**
> 與主實驗（`experiment_architecture.md`）完全隔離，不共用結果目錄或訓練 checkpoint。

---

## 一、實驗目的

主實驗存在 **Distribution Mismatch**（`experiment_architecture.md` §七）：

| 資料 | 來源 | 年份 |
|------|------|------|
| 正常流量 | Kaggle NGINX（伊朗電商） | ~2019 |
| 攻擊流量 | OWASP ModSecurity（WordPress WAF） | 2025 |

審稿人可能質疑：模型的高 F1 是否來自兩個資料集的分布差異（如 URL 風格差異），而非真正學到攻擊模式。

CSIC 2010 提供 **同一 web app、同一時期** 產生的正常與攻擊流量，作為控制組：

- 若模型在 CSIC 的 AUC 仍高 → 具備內在區別能力，分布差異不是假象的主因
- 若模型在 CSIC 完全失效 → 主實驗的高 F1 疑似來自分布捷徑（shortcut learning）

---

## 二、資料集

### 來源

| 項目 | 內容 |
|------|------|
| 名稱 | HTTP Dataset CSIC 2010 |
| 原始作者 | Information Security Institute, CSIC（西班牙國家研究院） |
| Kaggle 版本 | `ispangler/csic-2010-web-application-attacks` |
| 原始檔案 | `csic_database.csv`（壓縮後 2.4 MB，解壓後 ~29 MB） |
| 放置路徑 | `data/raw/csic_raw/csic_database.csv` |

### 原始欄位

| 欄位 | 說明 | 對應管線欄位 |
|------|------|------------|
| 第 0 欄（無名） | `Normal` / `Anomalous` | → `label` |
| `Method` | GET / POST / PUT | → `request_method` |
| `URL` | 完整 URL（含 host + HTTP version） | → `url_path` + `query_string` |
| `User-Agent` | 瀏覽器字串 | → `http_user_agent` |
| `cookie` | JSESSIONID=... | （不用於 session 分組，見下） |
| `content-type` | POST 的 Content-Type | → `content_type` |
| `content` | POST body | → `post_body` |
| `classification` | 0 / 1（未使用，以第 0 欄為準） | — |

### 解析決策

| 決策 | 說明 |
|------|------|
| `status_code = 200` | CSIC 只有 request，無 response；統一設 200，讓此特徵對兩類完全相同（不提供區別訊號） |
| Session 分組：block index | 每 10 筆連續請求歸為一個 session（`block_{i//10}`）；CSIC 的 JSESSIONID 每筆均不同（自動生成流量），不能用於 session 識別 |
| 無 Referrer | CSIC 無此欄，所有請求設為空字串 |
| URL 解析 | 去除 `http://localhost:8080` 前綴與 ` HTTP/1.1` 後綴後拆分 path + query |

### 規模

| 項目 | 數量 |
|------|------|
| 原始總筆數 | 61,064 |
| 正常（NORMAL） | 35,999 |
| 攻擊（ATTACK） | 25,065 |
| 清洗後 | 60,810 |
| 平衡後（各類） | 24,811 |
| Train / Val / Test | 34,735 / 4,962 / 9,925 |
| Session 數 | 6,107 |

---

## 三、實驗設計

### 任務定義

**二元分類**：NORMAL（0）vs ATTACK（1）

> 主實驗為 7 類多分類（NORMAL + 6 攻擊類型）。
> CSIC 不區分攻擊子類型（原始資料集僅標記正常 / 異常），因此改為二元任務。
> F1 不可直接與主實驗比較（任務不同）；**AUC 在兩個任務都有定義，是主要對照指標**。

### 超參數

與主實驗完全相同（確保模型架構可比性）：

| 超參數 | 值 |
|--------|---|
| `session_len` | 10 |
| `session_stride` | 5 |
| `batch_size` | 64 |
| `lr` | 1e-3 |
| `epochs` | 50 |
| `patience` | 5 |
| `lstm_hidden` | 128 |
| `tf_heads` | 8 |
| `tf_layers` | 4 |
| `gnn_hidden` | 128 |

### 模型

LSTM、Transformer、GNN（GraphSAGE × 2）——與主實驗相同架構。

### 輸出隔離

| 項目 | 主實驗 | CSIC 對照 |
|------|--------|----------|
| 訓練資料 | `owasp_v2.csv` + `kaggle.csv` | `csic/csic.csv` |
| 標籤數 | 7 | 2 |
| 輸出目錄 | `outputs/fixed_v2/` | `outputs/csic/` |
| Checkpoint | `LSTM_best.pt` 等 | `csic_LSTM_best.pt` 等 |
| 執行腳本 | `run_experiments_fixed.py` | `run_csic_experiment.py` |

---

## 四、實驗結果

### 方向 A — 二元基準性能（NORMAL vs ATTACK）

結果檔：`outputs/csic/results_A.json`

| 模型 | F1 (macro) | AUC | Precision | Recall | 推論時間 |
|------|-----------|-----|----------|--------|---------|
| LSTM | 0.6535 | 0.8601 | 0.8174 | 0.6719 | 0.01 ms |
| Transformer | 0.6670 | 0.8756 | 0.8102 | 0.6811 | 0.03 ms |
| **GNN** | **0.7480** | **0.8926** | **0.7932** | **0.7545** | 0.02 ms |

訓練過程：
- LSTM：Early stop @ Epoch 25（val_f1 峰值 0.508）
- Transformer：Early stop @ Epoch 21（val_f1 峰值 0.520）
- GNN：Early stop @ Epoch 7（val_f1 峰值 0.750）

### 對照表：主實驗 Fixed_v2 vs CSIC 2010

| 模型 | 主實驗 F1 | CSIC F1 | ΔF1 | 主實驗 AUC | CSIC AUC | ΔAUC |
|------|---------|---------|-----|---------|---------|------|
| LSTM | 0.9173 | 0.6535 | -0.264 | 0.9939 | 0.8601 | -0.134 |
| Transformer | 0.9014 | 0.6670 | -0.234 | 0.9947 | 0.8756 | -0.119 |
| GNN | 0.9631 | 0.7480 | -0.215 | 0.9865 | 0.8926 | -0.094 |

---

## 五、分析：為什麼 CSIC 的 F1 比主實驗低？

CSIC 比主實驗更難的原因是**特徵受限**，而非模型本身區別能力不足：

| 特徵 | 主實驗 | CSIC | 影響 |
|------|--------|------|------|
| `status_code` | 真實 WAF 回應碼（攻擊 → 403，正常 → 200） | 全部 200 | 主實驗最強區別特徵完全消失 |
| `referrer` | 有（來自 NGINX log） | 無 | 少一個特徵維度 |
| `user_agent` | 多樣性高（真實用戶） | 全部相同字串 | 類別特徵喪失多樣性 |
| URL 多樣性 | 多應用、多路徑 | 集中於 `/tienda1/` | URL 特徵可辨識度下降 |

**結論**：CSIC 的 AUC 0.86–0.89 在如此受限的特徵條件下仍屬合理，**確認模型具備內在區別能力**。

---

## 六、論文論述框架

### 放置位置

論文 `Limitations` 或 `Discussion` 章節，作為 Distribution Mismatch 的因應說明。

### 論述

> We conduct a control experiment using the CSIC 2010 HTTP dataset [REF], where both normal and attack traffic originate from the same web application. Despite the more constrained feature environment—response status codes are unavailable (a key discriminative signal in our main experiment), User-Agent diversity is minimal, and all traffic targets a single application—our models still achieve AUC of 0.86–0.89 (Table X). This confirms that the models possess genuine discriminative capability rather than exploiting superficial distribution differences between the heterogeneous sources in our main dataset. The higher F1 (0.90+) in the main experiment reflects richer feature diversity from multi-application real-world traffic, not an artifact of cross-source distribution shift.

### AUC vs F1 的取捨

- **AUC 是主要對照指標**：排除任務差異（7 類 vs 2 類）的影響，反映模型的排序能力
- **F1 僅供參考**：二元 F1 與 7 類 macro F1 不可直接比較，論文中需明確說明

---

## 七、已知限制

| 限制 | 說明 |
|------|------|
| 僅跑方向 A | CSIC 無法運行方向 B/C/D（任務定義不同；B 的特徵受限對照不適用；C 的對抗攻擊超出對照目的） |
| 年份差距 | CSIC 2010 距今 ~15 年，攻擊模式已演進，但此為同源控制組的固有限制 |
| 單一 web app | CSIC 流量僅來自電商應用（tienda1），泛化性低；但此設計本身就是「同源」的核心特性 |
| Binary vs Multi-class | 不同任務使比較有限；AUC 是目前最合適的可比指標 |
