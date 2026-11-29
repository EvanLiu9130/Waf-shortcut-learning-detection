"""
超參數完整報告生成器（Issue 5 — 重現性）

【問題根源】
  「LSTM 配置兩層、128 個隱藏單元」的描述過於簡略，
  不足以讓讀者重現實驗（IEEE / ACM 期刊的標準要求）。

【本腳本輸出】
  outputs/appendix/hyperparams_full.json — 所有超參數的機器可讀版本
  outputs/appendix/hyperparams_table.md  — 可直接貼入論文附錄的 Markdown 表格
  outputs/appendix/training_protocol.md  — 訓練協議說明（可貼入 Experimental Setup 小節）

【策略建議】
  超參數細節不需要全部塞入主文，建議：
  (a) 主文只呈現核心架構（層數、隱藏單元）
  (b) 完整細節放附錄（Appendix A: Hyperparameters）
  (c) 口試備用：準備收斂曲線投影片 + 消融實驗結果
      當委員詢問「為何選 128 units」時，展示 ablation 結果（64/128/256 的比較）

執行方式：
  python hyperparams_report.py
"""
import json
import inspect
import logging
from pathlib import Path

from config import Config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

OUT_DIR = Path("outputs/appendix")


def collect_hyperparams(cfg: Config) -> dict:
    """從 Config 與 train.py 常數收集所有超參數。"""
    return {
        "dataset": {
            "train_sources": ["OWASP ModSecurity Logs (2025)", "Kaggle NGINX Access Logs (2019)"],
            "train_val_test_split": f"{int((1-cfg.val_ratio-cfg.test_ratio)*100)}/"
                                    f"{int(cfg.val_ratio*100)}/{int(cfg.test_ratio*100)}",
            "balance_strategy": "Stratified under-sampling (min class per attack type, exclude XSS)",
            "session_window": cfg.session_len,
            "session_stride": cfg.session_stride,
            "random_seed": cfg.seed,
        },
        "features": {
            "continuous": cfg.continuous_features,
            "continuous_normalization": "StandardScaler (zero-mean, unit-variance)",
            "categorical": cfg.categorical_features,
            "embedding_dims": dict(zip(cfg.categorical_features, cfg.embed_dims)),
            "user_agent_vocab_size": 512,
            "referrer_vocab_size": 256,
        },
        "training": {
            "optimizer": "AdamW",
            "learning_rate": cfg.lr,
            "weight_decay": cfg.weight_decay,
            "loss_function": "CrossEntropyLoss",
            "batch_size": cfg.batch_size,
            "max_epochs": cfg.epochs,
            "early_stopping_patience": cfg.patience,
            "gradient_clipping": "max_norm=1.0",
            "device": "CUDA (if available), else CPU",
        },
        "lstm": {
            "hidden_units": cfg.lstm_hidden,
            "num_layers": cfg.lstm_layers,
            "dropout": cfg.dropout,
            "bidirectional": False,
            "input_dim": f"{cfg.n_cont} (continuous) + {cfg.embed_total_dim} (embeddings)",
            "output_dim": cfg.num_classes,
        },
        "transformer": {
            "model_dim": cfg.tf_dim,
            "num_heads": cfg.tf_heads,
            "num_encoder_layers": cfg.tf_layers,
            "feedforward_dim": cfg.tf_ff_dim,
            "dropout": cfg.dropout,
            "positional_encoding": "Learned",
            "input_dim": f"{cfg.n_cont} (continuous) + {cfg.embed_total_dim} (embeddings)",
            "output_dim": cfg.num_classes,
        },
        "gnn": {
            "hidden_channels": cfg.gnn_hidden,
            "num_layers": cfg.gnn_layers,
            "conv_type": "GCNConv",
            "pooling": "global_mean_pool",
            "dropout": cfg.dropout,
            "edge_types": ["sequential (i→i+1)", "url_depth similarity"],
            "output_dim": cfg.num_classes,
        },
        "adversarial": {
            "whitebox_fgsm_epsilon": cfg.fgsm_eps,
            "whitebox_pgd_epsilon": cfg.pgd_eps,
            "whitebox_pgd_alpha": cfg.pgd_alpha,
            "whitebox_pgd_steps": cfg.pgd_steps,
            "blackbox_perturb_rate": 0.3,
            "blackbox_noise_std": 0.3,
            "perturb_allowed_features": [cfg.continuous_features[i] for i in cfg.perturb_indices],
            "adversarial_training_loss": "0.5 * CE_clean + 0.5 * CE_adversarial",
        },
        "direction_d": {
            "known_attack_types": cfg.dir_d_train_types,
            "zero_day_types": cfg.dir_d_open_types,
            "threshold_search": "linspace(0.3, 0.99, 50)",
            "threshold_criterion": "argmin(FPR + FNR)",
            "confidence_calibration": "Temperature Scaling (post-hoc)",
        },
    }


def render_markdown_table(params: dict) -> str:
    lines = [
        "# Appendix A: Complete Hyperparameter Table",
        "",
        "> 本附錄列出所有實驗超參數，供審查委員驗證重現性。",
        "> 程式碼與設定檔位於 `config.py` 及 `train.py`。",
        "",
    ]

    section_titles = {
        "dataset":       "A.1 資料集與分割設定",
        "features":      "A.2 特徵工程",
        "training":      "A.3 訓練協議",
        "lstm":          "A.4 LSTM 架構",
        "transformer":   "A.5 Transformer 架構",
        "gnn":           "A.6 GNN 架構",
        "adversarial":   "A.7 對抗攻擊設定",
        "direction_d":   "A.8 零時差偵測（方向 D）設定",
    }

    for section, title in section_titles.items():
        lines += [
            f"## {title}",
            "",
            "| 參數 | 值 |",
            "|------|-----|",
        ]
        for key, val in params.get(section, {}).items():
            if isinstance(val, list):
                val_str = ", ".join(str(v) for v in val)
            elif isinstance(val, dict):
                val_str = "; ".join(f"{k}={v}" for k, v in val.items())
            else:
                val_str = str(val)
            lines.append(f"| `{key}` | {val_str} |")
        lines.append("")

    return "\n".join(lines)


def render_training_protocol(params: dict) -> str:
    tr = params["training"]
    lstm = params["lstm"]
    tf   = params["transformer"]
    gnn  = params["gnn"]
    return f"""# Training Protocol（Experimental Setup 小節範本）

## 訓練環境

- **Optimizer**: {tr['optimizer']} (lr={tr['learning_rate']}, weight_decay={tr['weight_decay']})
- **Loss Function**: {tr['loss_function']} (multi-class, 7-way)
- **Batch Size**: {tr['batch_size']}
- **Max Epochs**: {tr['max_epochs']} with early stopping (patience={tr['early_stopping_patience']})
- **Gradient Clipping**: {tr['gradient_clipping']}
- **Device**: {tr['device']}

## 模型架構參數

| 架構 | 關鍵超參數 |
|------|-----------|
| LSTM | 2-layer, hidden={lstm['hidden_units']}, dropout={lstm['dropout']} |
| Transformer | {tf['num_encoder_layers']}-layer, d_model={tf['model_dim']}, heads={tf['num_heads']}, ffn={tf['feedforward_dim']}, dropout={tf['dropout']} |
| GNN | {gnn['num_layers']}-layer GCNConv, hidden={gnn['hidden_channels']}, dropout={gnn['dropout']}, pooling=global_mean |

## 特徵設定

- **Session 視窗**: {params['dataset']['session_window']} 個請求，stride={params['dataset']['session_stride']}
- **連續特徵**: {', '.join(params['features']['continuous'])}（StandardScaler 正規化）
- **類別特徵**: {', '.join(params['features']['categorical'])}（Embedding 映射）

## 重現性保障

- 所有實驗使用固定隨機種子（seed={params['dataset']['random_seed']}）
- 模型權重保存至 `outputs/fixed/` 供後續載入
- K-fold 交叉驗證（K=5）見附錄 B，驗證效能穩定性
"""


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = Config()

    params = collect_hyperparams(cfg)

    # JSON 版本
    json_path = OUT_DIR / "hyperparams_full.json"
    json_path.write_text(json.dumps(params, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"JSON → {json_path}")

    # Markdown 表格版本
    md_table = render_markdown_table(params)
    table_path = OUT_DIR / "hyperparams_table.md"
    table_path.write_text(md_table, encoding="utf-8")
    logger.info(f"Markdown table → {table_path}")

    # 訓練協議版本
    protocol_md = render_training_protocol(params)
    protocol_path = OUT_DIR / "training_protocol.md"
    protocol_path.write_text(protocol_md, encoding="utf-8")
    logger.info(f"Training protocol → {protocol_path}")

    logger.info("\n" + "="*60)
    logger.info("超參數報告生成完成。")
    logger.info(f"所有檔案位於 {OUT_DIR}/")
    logger.info("="*60)


if __name__ == "__main__":
    main()
