# Training Protocol（Experimental Setup 小節範本）

## 訓練環境

- **Optimizer**: AdamW (lr=0.001, weight_decay=0.0001)
- **Loss Function**: CrossEntropyLoss (multi-class, 7-way)
- **Batch Size**: 64
- **Max Epochs**: 50 with early stopping (patience=5)
- **Gradient Clipping**: max_norm=1.0
- **Device**: CUDA (if available), else CPU

## 模型架構參數

| 架構 | 關鍵超參數 |
|------|-----------|
| LSTM | 2-layer, hidden=128, dropout=0.3 |
| Transformer | 4-layer, d_model=128, heads=8, ffn=512, dropout=0.3 |
| GNN | 2-layer SAGEConv (GraphSAGE), hidden=128, dropout=0.3, pooling=global_mean |

## 特徵設定

- **Session 視窗**: 10 個請求，stride=5
- **連續特徵**: url_depth, query_string_len, post_body_len, inter_request_time（StandardScaler 正規化）
- **類別特徵**: request_method, status_code, content_type, user_agent, referrer（Embedding 映射）

## 重現性保障

- 所有實驗使用固定隨機種子（seed=42）
- 模型權重保存至 `outputs/fixed/` 供後續載入
- K-fold 交叉驗證（K=5）見附錄 B，驗證效能穩定性
