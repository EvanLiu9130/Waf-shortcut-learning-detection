# CSIC-Style Neutralization Retrain Summary（2026-08-28）

> 生成自 `run_csic_style_neutralized_eval.py`。
> 回應審稿意見 #2（`TODO_v5審稿問題_2026-08-28.md`）：把 Kaggle+OWASP 這組真正要投稿的
> 資料，中和 `status_code`（→常數 200）與 `referrer`（→常數空字串）這兩個已知洩漏最大
> 的欄位（source-leakage 分析中合計佔 78% feature importance），模擬 CSIC 資料本身在
> 這兩個欄位上天生沒有區分力的狀態，藉此用同一批投稿資料而非外部 CSIC 資料集，直接檢驗
> 「異源設計是否讓分數虛高」這個疑慮。

## 設定

- 與 Direction A 完全相同的資料前處理與切分（seed=42, owasp_v2.csv + kaggle.csv,
  `balance_fixed`, val_ratio/test_ratio 相同）
- 特徵集維持 Full（9 個特徵、embedding 維度全部不變），只中和 `status_code`／`referrer`
  的『值』，不刪除欄位
- 訓練方式與 Direction A 相同：單次訓練 + early stopping（非 5-fold CV）

## 結果：Full（異源，未中和） vs CSIC-Style（異源，已中和）

| 模型 | 指標 | Full | CSIC-Style Neutralized | Δ (Full − Neutralized) |
|---|---|---|---|---|
| LSTM | F1 Macro | 0.9173 | 0.8781 | +0.0392 |
| Transformer | F1 Macro | 0.9014 | 0.9037 | -0.0022 |
| GNN | F1 Macro | 0.9631 | 0.9102 | +0.0529 |

## 解讀（依實際數字填寫，先看數字再判斷方向）

- 若 Neutralized 版本 F1 Macro／MCC 明顯低於 Full（類似 P1-1 拿掉 user_agent/referrer
  欄位、或拿掉 status_code 的消融結果），代表這兩個欄位對「異源」資料集的高分有實質貢獻，
  支持「部分高分來自資料集格式痕跡」的疑慮，可作為比外部 CSIC 對照更有力的證據放進
  Section IV 或 Limitations。
- 若 Neutralized 版本分數幾乎不變，代表模型主要依賴其餘欄位（如 user_agent、
  request_method）學習，`status_code`／`referrer` 本身不是主要洩漏來源——但這與先前
  `outputs/validation/source_leakage_check.md` 的 RF feature importance（status_code
  44% + referrer 34% = 78%）矛盾，若出現這種結果需要進一步排查（例如深度模型的
  embedding 是否仍能從其他欄位重建等價資訊）。

本檔案不含最終結論判斷——結果數字由本次執行的 log 與
`results_csic_style_neutralized.json` 決定，撰寫論文段落前請先核對實際數字。