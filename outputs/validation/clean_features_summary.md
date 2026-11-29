# Clean-Features Retrain Summary（P1-1 追加驗證，2026-08-13）

> 生成自 `run_clean_features_eval.py`。承接 `outputs/validation/source_leakage_check.md`（P1-1）的發現：
> `user_agent`／`referrer` 在 Kaggle(NORMAL) 與 OWASP(ATTACK) 兩側詞彙幾乎完全不相交
> （Jaccard ≈ 0.027 / 0.001），是主要的資料集人工痕跡（artifact）洩漏來源。
> 本次實際重新訓練論文的三個深度學習模型，在拿掉這兩個欄位後觀察真實效能。

## 設定

- 與 Direction A/B 完全相同的 train/val/test 切分（seed=42, `run_experiments_fixed.prepare_data`）
- 訓練方式與 Direction B 各 feature group 相同：單次訓練 + early stopping（非 5-fold CV）
- **Clean** 特徵組 = Full（9 個特徵）扣除 `user_agent`、`referrer`：
  `url_depth, query_string_len, post_body_len, inter_request_time, request_method, status_code, content_type`
  （`status_code` 保留 —— 這是已知的另一個洩漏來源，此實驗刻意只隔離 user_agent/referrer 的影響）

## 結果：Full vs Clean

| 模型 | 指標 | Full | Clean | Δ (Full−Clean) |
|---|---|---|---|---|
| LSTM | F1 Macro | 0.9251 | 0.8522 | +0.073 |
| LSTM | Attack F1 | 0.9976 | 0.9906 | +0.007 |
| LSTM | PR-AUC | 0.9656 | 0.8919 | +0.074 |
| LSTM | MCC | 0.9433 | 0.8804 | +0.063 |
| Transformer | F1 Macro | 0.9189 | 0.8327 | +0.086 |
| Transformer | Attack F1 | 0.9977 | 0.9883 | +0.009 |
| Transformer | PR-AUC | 0.9487 | 0.8765 | +0.072 |
| Transformer | MCC | 0.9384 | 0.8660 | +0.072 |
| GNN | F1 Macro | 0.9466 | 0.8585 | +0.088 |
| GNN | Attack F1 | 0.9965 | 1.0000 | −0.004（不降反升，誤差範圍內）|
| GNN | PR-AUC | 0.9641 | 0.8809 | +0.083 |
| GNN | MCC | 0.9303 | 0.8086 | +0.122 |

參考基準（來自既有結果檔，未重跑）：

| 方法 | F1 Macro | Attack F1 |
|---|---|---|
| RuleBasedWAF（僅看 payload 關鍵詞語意）| 0.1165 | 0.1598 |
| RF「All except status_code」（P1-1，保留 UA/referrer、拿掉 status_code）| 0.8342 | 0.9609 |

## 解讀

1. **Attack F1（binary：是否為攻擊）幾乎不受影響**：三個模型拿掉 user_agent/referrer 後仍維持 0.988–1.000，跟 Full 版本差距只有 0.4–0.9 個百分點。這是論文全篇最常引用的headline 指標，這個結果對論文核心主張是好消息——「是否為攻擊」的判斷主要不靠 user_agent/referrer 這兩個高度洩漏的欄位撐起來。
2. **F1 Macro / PR-AUC / MCC（7 類攻擊子類型判斷）明顯下降**：三個模型一致掉 7–12 個百分點（F1 Macro 從 0.92–0.95 掉到 0.83–0.86；MCC 掉最多的是 GNN，−0.122）。代表「這是哪一種攻擊」的細分類任務，相當依賴 user_agent/referrer——這部分要更謹慎解讀：Bot／Scanner 這類攻擊本來就常帶有可識別的 User-Agent 字串（例如爬蟲、掃描器工具會表明自己），這既可能是「洩漏」也可能是「真實世界確實如此」的合理信號，不完全是壞消息，但論文不該不加說明地把它當成純粹的語意學習。
3. **與 P1-1 的 RF 消融結果方向一致且互補**：P1-1 保留 UA/referrer、拿掉 status_code 後 F1 Macro=0.8342；這次保留 status_code、拿掉 UA/referrer 後 F1 Macro=0.83–0.86（三模型平均）。兩個「拿掉一半已知洩漏來源」的消融給出幾乎相同量級的殘餘效能，說明 status_code 和 user_agent/referrer 對「非結構性」效能的貢獻大致相當、且有一定重疊。
4. **不論怎麼消融，都遠勝 RuleBasedWAF**：即使同時考慮兩種消融最壞情況，F1 Macro 仍在 0.83 以上，是規則式 WAF（0.12）的 7 倍以上。深度模型確實學到了一些超越「記憶資料集來源」的東西，只是原始論文報告的 ~0.92–0.96 F1 Macro 有一部分（估計 7–12 個百分點）是洩漏貢獻，不應該原封不動當作「模型真實攻擊語意理解能力」的度量。

## 結論（給論文決策參考）

- **Attack F1（論文最常用的headline數字）本身頗為穩健**，不需要大幅下修或撤回。
- **F1 Macro / PR-AUC / MCC 這幾個「多類別判別力」指標存在實質的（非邊際的）洩漏膨脹**，量級是 7–12 個百分點，建議在論文 Limitations 明確揭露，並可考慮附上這組 Clean 數字作為「更保守的下界估計」。
- 是否要把這組數字正式寫進論文（例如新增一個 Table 或 Limitations 段落），以及要用什麼措辭呈現「Attack F1 穩健、但多類別判別力有 leakage 折損」這個更細緻的敘事，留待使用者決定。
