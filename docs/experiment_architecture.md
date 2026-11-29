# 實驗架構與流程

## 零、專案目錄結構

```
論文實驗_Kaggle/
│
├── config.py                   # 所有超參數、特徵定義、方向 B/D 設定
├── run_experiments.py          # 主入口：A → B → C → D
├── train.py                    # Trainer + EarlyStopping
├── evaluate.py                 # F1 / AUC / 推論時間 / ΔF1
├── adversarial.py              # FGSM / PGD / AdversarialTrainer / run_direction_c
│
├── data/
│   ├── __init__.py
│   ├── preprocess.py           # 載入 / 特徵擷取 / 清洗 / 平衡 / 編碼
│   ├── dataset.py              # TrafficSessionDataset（LSTM/TF）+ GNNSessionDataset
│   ├── parse_owasp.py          # ModSecurity Audit Log → owasp.csv
│   ├── parse_kaggle.py         # Kaggle NGINX Combined Log → kaggle.csv
│   └── raw/
│       ├── owasp.zip           # OWASP ModSecurity 原始壓縮檔（28.2 MB）
│       ├── owasp_tmp/          # 解壓後的 30 個日期資料夾（modsec_audit.anon.log）
│       ├── owasp.csv           # 解析完成的攻擊流量 CSV（142,687 筆）
│       ├── kaggle_raw/         # ← 放入 Kaggle 下載的 .log 檔（執行 parse_kaggle.py 前）
│       └── kaggle.csv          # ← parse_kaggle.py 執行後自動生成（正常流量）
│
├── models/
│   ├── __init__.py
│   ├── lstm_model.py           # LSTMDetector（hidden=128, layers=2）
│   ├── transformer_model.py    # TransformerDetector（CLS token, heads=8, layers=4）
│   └── gnn_model.py            # GNNDetector（GraphSAGE × 2）
│
├── outputs/                    # 訓練輸出（自動建立）
│   ├── results.json            # 四個方向的完整評估結果
│   └── *_best.pt               # 各模型最佳 checkpoint
│
├── experiment_architecture.md  # 本文件
└── 進度.md                     # 實驗進度記錄
```

---

## 資料集配對

| 角色 | 資料集 | 來源 | 特性 |
|---|---|---|---|
| 惡意流量 | OWASP ModSecurity（2025） | `zenodo.org/records/17178461` | 147,205 筆、真實生產伺服器、含完整 HTTP 特徵與 OWASP 規則標籤 |
| 正常流量 | Kaggle Web Server Access Logs（~2019） | `kaggle.com/datasets/eliasdabbas/web-server-access-logs` | 真實 NGINX access log、Combined Log Format、立即可下載；年份較舊，Limitations 需說明時間差 |

> **本資料夾說明**：使用 Kaggle 作為正常流量（替代等待審核中的 Harvard NGINX）。原始日誌放於 `data/raw/kaggle_raw/`，執行 `python data/parse_kaggle.py` 後生成 `data/raw/kaggle.csv`。

---

## 一、資料前處理流程

### 1.1 特徵擷取（瀏覽器可觀測欄位）

從兩個資料集中統一擷取以下欄位，模擬瀏覽器端可觀測的 HTTP 特徵：

```
request_method     # GET / POST / PUT ...
url_path           # /login, /api/user ...
url_depth          # URL 路徑層數
query_string_len   # query string 長度
post_body_len      # POST body 長度（若有）
status_code        # 200 / 404 / 500 ...
user_agent         # 瀏覽器或工具識別字串
referrer           # 來源頁面
content_type       # application/json, text/html ...
inter_request_time # 同 session 請求間隔時間（秒）
```

> **說明：** 以上欄位均為瀏覽器 API（如 `performance`, `XMLHttpRequest`, `fetch`）可直接觀測的資訊，不依賴封包層資料。

### 1.2 標籤定義

| 來源 | 標籤 | 細分類別 |
|---|---|---|
| OWASP ModSecurity | `ATTACK` | SQLi / XSS / LFI / Command Injection / Bot / Scanner |
| Harvard NGINX | `NORMAL` | — |

### 1.3 資料清洗

- 移除缺失關鍵欄位（url_path、status_code）的記錄
- 移除重複請求（exact duplicate rows）
- User-Agent 標準化：空值填入 `unknown`
- inter_request_time 異常值（負值、> 3600s）設為 NaN 後以中位數填補

### 1.4 類別平衡

OWASP 資料集攻擊分布不均（bot 流量佔比過高），採用以下策略：

```
正常：攻擊 = 1：1（隨機欠採樣正常流量或過採樣少數攻擊類型）
攻擊類別內部：依 OWASP 規則 ID 分層取樣，確保各攻擊類型均有代表
```

### 1.5 Distribution Mismatch 處理

由於正常流量（電商 NGINX）與攻擊流量（WordPress WAF）來源不同，採取以下措施降低風險：

1. 比較兩資料集的 URL 路徑分布、status_code 分布，記錄差異
2. 在論文 Limitations 章節明確揭露此限制
3. 以 CSIC 2010（同源正常+攻擊）進行輔助實驗作為對照基準

---

## 二、資料集切分

```
全資料集（合併後）
│
├── 訓練集  70%
├── 驗證集  10%   ← 用於超參數調整與 early stopping
└── 測試集  20%   ← 最終評估，絕不用於訓練
```

**方向 D（零時差攻擊）專用切分：**

```
訓練集：僅含 SQLi、Bot、LFI + 全部 NORMAL
測試集：
  ├── Closed-set：SQLi、Bot、LFI（已知）
  └── Open-set：XSS、Command_Injection、Scanner（未見）
```

> 調整原因：XSS 僅 231 筆，無法作為訓練類別；Scanner、Command_Injection 作為未見攻擊類別。

---

## 三、模型架構

### 3.1 三種比較架構

#### LSTM（序列模型）
```
輸入序列：同 session 連續請求（長度 N）
→ Embedding Layer（類別特徵）
→ LSTM（hidden_size=128, layers=2）
→ Dropout（0.3）
→ Fully Connected
→ Softmax / Sigmoid 輸出
```

#### GNN（圖神經網路）
```
圖結構定義：
  節點 = 每筆 HTTP 請求
  邊   = 同 session 內的時序關係 + 相似 URL 路徑關係

→ Node Feature Embedding
→ GraphSAGE / GAT（2 層）
→ Global Mean Pooling
→ Fully Connected
→ Softmax / Sigmoid 輸出
```

#### Transformer
```
輸入：同 session 請求序列（Token 化特徵）
→ Positional Encoding
→ Multi-Head Self-Attention（heads=8, layers=4）
→ Feed Forward Network
→ [CLS] token → Fully Connected
→ Softmax / Sigmoid 輸出
```

### 3.2 共用超參數設定

| 參數 | 預設值 |
|---|---|
| Batch size | 64 |
| Learning rate | 1e-3（AdamW） |
| Epochs | 50（early stopping, patience=5） |
| Loss function | CrossEntropyLoss（多分類）/ BCELoss（二元） |
| 隨機種子 | 42（確保可重現） |

---

## 四、實驗方向與評估指標

### 方向 A：基準性能比較

**目的：** 在完整特徵下比較三種架構的基本偵測能力。

**評估指標：**
- F1-score（macro）
- Precision / Recall（各攻擊類別）
- ROC-AUC
- 推論時間（ms/request）

---

### 方向 B：瀏覽器受限特徵實驗

**目的：** 模擬僅能使用瀏覽器可觀測欄位時的性能衰退。

**特徵組定義：**

| 組別 | 可用特徵 | 說明 |
|---|---|---|
| Full | 所有擷取欄位 | 基準 |
| Browser-Limited | url_path、status_code、user_agent、inter_request_time | 瀏覽器 API 可直接取得 |
| Minimal | status_code、inter_request_time 僅 2 欄 | 極端受限情境 |

**評估：** 各架構在三組特徵下的 F1 衰退量（Δ F1）

---

### 方向 C：對抗樣本魯棒性

**目的：** 測試模型能否抵抗偽裝過的攻擊請求。

**流程：**

```
Step 1  訓練基準模型（方向 A 結果）
        ↓
Step 2  雙軌擾動生成對抗樣本：
        (a) 連續特徵：FGSM / PGD 梯度攻擊
            ε = 0.1；PGD 迭代步數 = 20，α = 0.01
            擾動欄位：url_depth、query_string_len、inter_request_time
        (b) 類別特徵：HotFlip 一階近似攻擊
            r* = argmax_r  W[r] · (∂L/∂e_t)
            對每個 token 找使 loss 最大化的詞彙替換
            模擬攻擊者精心挑選最能規避偵測的 User-Agent / Referrer 字串
        ↓
Step 3  計算 Robust-F1（對抗樣本測試集）vs 標準 F1
        記錄衰退量 = Standard F1 - Robust F1
        ↓
Step 4  對抗訓練：將對抗樣本（含雙軌擾動）加入訓練集，重新訓練
        ↓
Step 5  重新評估 Robust-F1，計算恢復量
```

**評估指標：** Standard F1、Robust F1、衰退量 Δ、訓練後恢復量

---

### 方向 D：零時差攻擊偵測

**目的：** 測試模型能否偵測訓練時從未見過的新型攻擊。

**流程：**

```
Step 1  使用「封閉訓練集」訓練（SQLi + XSS + DDoS + NORMAL）
        ↓
Step 2  在完整測試集評估：
        ├── Closed-set F1（已知攻擊類型）
        └── Open-set Detection Rate（未知攻擊類型）
        ↓
Step 3  加入 Anomaly Scoring 機制
        （如：softmax 最大值信心閾值 / 能量分數）
        ↓
Step 4  繪製 FPR / FNR 取捨曲線（各架構）
        找出最佳閾值點
```

**評估指標：** Closed-set F1、Open-set Recall、FPR、FNR、AUROC（open-set）

---

## 五、實驗比較總覽

| 實驗方向 | LSTM | GNN | Transformer | 核心問題 |
|---|---|---|---|---|
| A 基準 | ✓ | ✓ | ✓ | 哪種架構基本性能最佳？ |
| B 受限特徵 | ✓ | ✓ | ✓ | 特徵受限時誰衰退最少？ |
| C 對抗魯棒性 | ✓ | ✓ | ✓ | 誰天生最難被偽裝欺騙？ |
| D 零時差偵測 | ✓ | ✓ | ✓ | 誰對未知攻擊泛化能力最強？ |

---

## 六、實作環境

```
語言：Python 3.10
深度學習框架：PyTorch 2.x
圖神經網路：PyTorch Geometric（PyG）
對抗攻擊：Torchattacks
實驗追蹤：MLflow 或 Weights & Biases
硬體：NVIDIA GPU（CUDA 11.8+）建議 ≥ 8GB VRAM
```

---

## 七、已知限制與因應說明

| 限制 | 說明 | 因應方式 |
|---|---|---|
| Distribution Mismatch | 正常流量與攻擊流量來源不同應用 | 輔助實驗使用 CSIC 2010（同源資料）對照 |
| 類別特徵攻擊為隨機替換 | 離散特徵無法套用梯度攻擊，採隨機 token 替換模擬攻擊者偽造行為 | 論文中說明此為現實可行的攻擊向量（User-Agent spoofing 等） |
| 開放集辨識複雜度 | 標準分類器無「未知」輸出類別 | 採用信心閾值法，並說明其局限性 |
| 資料集年代差異 | Harvard NGINX log 年份與 OWASP 2025 不同 | 以特徵分布分析確認可比性後說明 |

---

## 八、正常流量資料集備用方案

> 適用情境：Harvard NGINX Log（`DVN/3QBYB5`）審核未通過或取得延遲時，依優先順序擇一替換。

| 優先順序 | 資料集 | 來源 | 年份 | HTTP 欄位相容性 | 說明 |
|---|---|---|---|---|---|
| 1（首選） | Harvard NGINX Log | [Harvard Dataverse DVN/3QBYB5](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/3QBYB5) | 不明 | ✅ 完整 | 原定資料集，審核中 |
| 2 | Kaggle Web Server Access Logs | [Kaggle - eliasdabbas](https://www.kaggle.com/datasets/eliasdabbas/web-server-access-logs) | ~2019 | ✅ 完整 | 真實 NGINX access log、3.5 GB、立即可下載、`preprocess.py` 幾乎不需修改；年份較舊需在 Limitations 說明 |
| 3 | WEB-IDS23 | [GitHub - sys-uos/web-ids23](https://github.com/sys-uos/web-ids23) | 2023 | ❌ 不相容 | Flow-level 特徵（Zeek FlowMeter），無 url_path / user_agent / referrer 等 HTTP 欄位，需大幅改寫特徵擷取流程 |
| 4 | LSNM2024 | [Mendeley Data](https://data.mendeley.com/datasets/7pzyfvv9jn/1) | 2024 | ❌ 不相容 | 同為 network flow level，HTTP application layer 欄位不完整 |

### 備用方案選用原則

- **優先使用 Kaggle（方案 2）**：格式與 Harvard 最接近，切換成本最低，僅需在 `config.py` 修改 `nginx_path` 並確認 `_COL_ALIASES` 對齊。
- **WEB-IDS23 / LSNM2024 不建議直接替換**：需重新定義特徵集，會影響方向 B（瀏覽器受限特徵）的實驗設計一致性。
- 若改用 Kaggle，需在論文 Limitations 補充：「正常流量資料集年份（約 2019）與攻擊流量（OWASP 2025）存在時間差，可能導致 user-agent 及 URL pattern 分布偏移。」
