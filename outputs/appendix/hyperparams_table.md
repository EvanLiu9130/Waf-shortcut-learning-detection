# Appendix A: Complete Hyperparameter Table

> 本附錄列出所有實驗超參數，供審查委員驗證重現性。
> 程式碼與設定檔位於 `config.py` 及 `train.py`。

## A.1 資料集與分割設定

| 參數 | 值 |
|------|-----|
| `train_sources` | OWASP ModSecurity Logs (2025), Kaggle NGINX Access Logs (2019) |
| `train_val_test_split` | 70/10/20 |
| `balance_strategy` | Stratified under-sampling (min class per attack type, exclude XSS) |
| `session_window` | 10 |
| `session_stride` | 5 |
| `random_seed` | 42 |

## A.2 特徵工程

| 參數 | 值 |
|------|-----|
| `continuous` | url_depth, query_string_len, post_body_len, inter_request_time |
| `continuous_normalization` | StandardScaler (zero-mean, unit-variance) |
| `categorical` | request_method, status_code, content_type, user_agent, referrer |
| `embedding_dims` | request_method=8; status_code=16; content_type=8; user_agent=32; referrer=16 |
| `user_agent_vocab_size` | 512 |
| `referrer_vocab_size` | 256 |

## A.3 訓練協議

| 參數 | 值 |
|------|-----|
| `optimizer` | AdamW |
| `learning_rate` | 0.001 |
| `weight_decay` | 0.0001 |
| `loss_function` | CrossEntropyLoss |
| `batch_size` | 64 |
| `max_epochs` | 50 |
| `early_stopping_patience` | 5 |
| `gradient_clipping` | max_norm=1.0 |
| `device` | CUDA (if available), else CPU |

## A.4 LSTM 架構

| 參數 | 值 |
|------|-----|
| `hidden_units` | 128 |
| `num_layers` | 2 |
| `dropout` | 0.3 |
| `bidirectional` | False |
| `input_dim` | 4 (continuous) + 80 (embeddings) |
| `output_dim` | 7 |

## A.5 Transformer 架構

| 參數 | 值 |
|------|-----|
| `model_dim` | 128 |
| `num_heads` | 8 |
| `num_encoder_layers` | 4 |
| `feedforward_dim` | 512 |
| `dropout` | 0.3 |
| `positional_encoding` | Learned |
| `input_dim` | 4 (continuous) + 80 (embeddings) |
| `output_dim` | 7 |

## A.6 GNN 架構

| 參數 | 值 |
|------|-----|
| `hidden_channels` | 128 |
| `num_layers` | 2 |
| `conv_type` | SAGEConv (GraphSAGE, mean aggregator) |
| `pooling` | global_mean_pool |
| `dropout` | 0.3 |
| `edge_types` | sequential (i→i+1), url_depth similarity |
| `output_dim` | 7 |

## A.7 對抗攻擊設定

| 參數 | 值 |
|------|-----|
| `whitebox_fgsm_epsilon` | 0.1 |
| `whitebox_pgd_epsilon` | 0.1 |
| `whitebox_pgd_alpha` | 0.01 |
| `whitebox_pgd_steps` | 20 |
| `blackbox_perturb_rate` | 0.3 |
| `blackbox_noise_std` | 0.3 |
| `perturb_allowed_features` | url_depth, query_string_len, inter_request_time |
| `adversarial_training_loss` | 0.5 * CE_clean + 0.5 * CE_adversarial |

## A.8 零時差偵測（方向 D）設定

| 參數 | 值 |
|------|-----|
| `known_attack_types` | NORMAL, SQLi, Bot, LFI |
| `zero_day_types` | XSS, Command_Injection, Scanner |
| `threshold_search` | linspace(0.3, 0.99, 50) |
| `threshold_criterion` | argmin(FPR + FNR) |
| `confidence_calibration` | Temperature Scaling (post-hoc) |
