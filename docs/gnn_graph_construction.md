# GNN 圖結構定義 — 給攻擊面/inverse mapping 判斷用

來源：`data/dataset.py::GNNSessionDataset` + `models/gnn_model.py::GNNDetector`（直接讀程式碼核對，非推測）。

## 一句話結論

**節點 = 一筆完整的 HTTP request（不是 token，不是 AST/parse tree，也不是「單一欄位」）。**
邊是「時序鏈」+「url_depth 相同」兩種規則邊的聯集，不是學出來的、也不是共現統計。
整個模型做的是 **graph-level classification**（一個 session 一張圖 → 一個標籤），不是 node classification、不是 link prediction。

---

## 1. 節點怎麼來的

`GNNSessionDataset._build_graphs()`：

```python
for _, grp in df.groupby("session_id", sort=False):
    grp = grp.head(S)          # S = config.session_len = 10，只取前 10 筆，不做滑窗（跟 LSTM/Transformer 不同）
    n = len(grp)
    if n < 2:
        continue                # 少於 2 筆的 session 整個跳過，不補零
```

- **一個 session_id 底下的請求 = 一張圖**；一張圖裡的節點就是這個 session 裡的每一筆 HTTP request（最多前 10 筆）。
- 沒有拆到 URL 字串、Header 字串、payload 內容裡面去建節點——**request 本身就是最小單位（node granularity = 1 request）**，欄位本身不是獨立節點，是被「壓進」單一節點的特徵向量裡。
- 少於 2 筆請求的 session 直接丟棄（不像 LSTM/Transformer 那邊會 zero-pad 湊到長度 10）。前面已經核實過：balanced pool 裡 86% 的 session_id 只有 1 筆請求 → **這些 session 根本沒有機會被丟進 GNN**，GNN 訓練/測試用到的圖，天生就是「多筆請求」的那 14%。

## 2. 節點特徵是什麼

每個節點（= 每筆 request）的特徵向量，來源跟 LSTM/Transformer 完全共用同一組欄位：

| 類型 | 欄位 | 處理方式 |
|---|---|---|
| 連續（4 維） | `url_depth`, `query_string_len`, `post_body_len`, `inter_request_time` | 標準化（zero-mean, unit-variance），直接當數值特徵 |
| 類別（5 維，各自查表） | `request_method`(dim 8), `status_code`(dim 16), `content_type`(dim 8), `user_agent`(dim 32, vocab 511+UNK), `referrer`(dim 16, vocab 255+UNK) | 各自一張學習的 embedding table，查出向量後 concat |

`GNNDetector.forward()`：

```python
x = torch.cat([x_cont, x_emb], dim=-1)      # (N, 4 + 8+16+8+32+16=80) = (N, 84)
x = relu(self.input_proj(x))                # 線性投影到 hidden=128
x = relu(self.conv1(x, edge_index))         # SAGEConv 第一層
x = relu(self.conv2(x, edge_index))         # SAGEConv 第二層
x = global_mean_pool(x, batch)              # 整張圖的節點向量做 mean pooling → 一個圖向量
return self.classifier(x)                   # MLP: 128→64→7 類 logits
```

**沒有 URL 原始字串、沒有 payload 內容、沒有 token 序列進到節點特徵裡**——`url_path` 本身在全部三個模型（LSTM/Transformer/GNN）都只留下 `url_depth`（路徑深度的整數），原始字串從頭到尾沒有進過模型（這點跟論文 Methodology 段落的措辭一致，之前 08-12 那輪審查已經核實過這件事）。

## 3. 邊怎麼來的（兩條規則，聯集，非學習）

```python
# 邊 1：時序邊（有向鏈狀圖）
src = list(range(n - 1))
dst = list(range(1, n))
# 例如 n=5 時：0→1, 1→2, 2→3, 3→4

# 邊 2：url_depth 相同 → 兩兩互連（有向，但 i,j 兩個方向都會各自被加一次）
if "url_depth" in grp.columns:
    depths = grp["url_depth"].values
    for i in range(n):
        for j in range(n):
            if i != j and depths[i] == depths[j]:
                src.append(i)
                dst.append(j)
```

- **邊 1**：一條路徑圖（path graph），把 session 內的請求依照出現順序串起來，i→i+1，純粹編碼「先後順序」。
- **邊 2**：把 session 內「url_depth 數值相同」的所有節點兩兩連起來（雙向，因為 i,j 都各跑一次），形成一個或多個 clique（完全圖子結構）。**這不是語意上的「同一個 API」或「同一個攻擊步驟」，只是路徑深度這一個整數剛好相等**——例如 `/login`（depth=1）跟 `/api`（depth=1）會被連邊，即使語意完全無關。
- 兩種邊的 `(src, dst)` 直接 concat 成同一個 `edge_index`，SAGEConv 對這兩種邊**一視同仁**，沒有 edge type / edge feature 區分異質邊。
- 沒有基於「相似 embedding」「相同 attack_type」「相同 IP」的邊（session 本身就是靠 IP 分組出來的，圖內部不會再用 IP 建邊）。

## 4. 圖層級任務，不是節點/邊層級

`global_mean_pool` 把整張圖的所有節點向量平均成一個向量，再丟進 MLP 分類頭——輸出是**整個 session 一個 7 類 logits**，不是「哪個節點是攻擊」，也沒有做 edge/link 任務。標籤是 session 內請求的多數決（`grp["label_id"].mode()`）。

---

## 5. 這對「攻擊面」跟「inverse mapping」意味著什麼（給你判斷用的原始事實，不是我幫你下結論）

- **可攻擊的輸入自由度只有兩塊**：(a) 節點特徵向量（透過偽造 4 個連續欄位數值 + 5 個類別欄位的 token id，這正是 `adversarial.py` 的 PGD(連續)+HotFlip(類別) 已經在做的事）；(b) **图結構本身**——因為邊 2 完全由 `url_depth` 這個整數決定，攻擊者只要控制自己請求的 URL 路徑深度，就能**直接、確定性地操縱圖的連通結構**（不需要梯度、不需要知道模型參數），這是一個結構化、規則已知、沒有隨機性的邊生成函數，門檻遠低於「攻擊學出來的邊權重/GNN attention」這種情境。
- **沒有 token 級或 AST 級的攻擊面**——因為節點granularity 是整筆 request、不是 token，所以「token 替換」「AST 子樹替換」這類針對圖神經網路做程式碼/文本分析的攻擊(例如 GNN-based 惡意程式碼偵測常見的 code-transformation 攻擊)在這裡的類比物件，比較接近「插入/刪除/重排 session 裡的 request」以及「偽造 url_depth 讓兩個不相關 request 被連邊或斷開」，而不是子樹層級的操作。
- **inverse mapping（從擾動後的圖特徵還原成合法 HTTP request）的難度集中在類別欄位**：連續特徵（url_depth 整數、時間差）本身就是可以直接指定的合法值，偽造後還原成真實請求沒有語意障礙；但 `user_agent`/`referrer` 是先查表(vocab)才變成 embedding，PGD 對 embedding 空間算出的「最優擾動方向」不保證落在任何一個真實 vocab token 上，這也是 `perturb_cat_hotflip`（HotFlip）存在的原因——用離散的 nearest-token 搜尋取代連續梯度下降，這件事本身就是這篇論文「白箱攻擊為什麼要 PGD+HotFlip 兩者並用」的技術動機，之前 08-13 那輪也核實過這個矛盾點。

以上是結構的完整事實描述，接下來要套哪一種攻擊、可比性怎麼寫,交給你判斷。
