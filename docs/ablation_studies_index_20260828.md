# 消融實驗總覽（Source-Leakage 與相關診斷，更新至 2026-08-28）

> 彙整所有跟「Kaggle+OWASP 異源設計是否讓分數虛高」這個問題相關的消融/診斷實驗。
> 每個實驗的「怎麼做」都只寫在各自的 script 與 summary.md 裡，本文件只負責串起
> 全貌，不重複貼數字——數字請看對應輸出檔案。主結果的撰寫決策見
> `../TODO_v5審稿問題_2026-08-28.md` §A1。

---

## 一、合併資料的基礎結構（所有消融的共同起點）

所有消融都是在**同一份合併資料**上做的，只是各自改動不同欄位/切分方式。合併邏輯
定義在 `run_experiments_fixed.py::prepare_data()`（多數消融腳本直接 import 它，
或複製同一套步驟）：

```
data/raw/kaggle.csv (NORMAL, ~1000萬列)  ─┐
                                          ├─ extract_features() → clean() → balance_fixed()
data/raw/owasp_v2.csv (6類攻擊, 142,687列) ─┘   → 70/10/20 train/val/test 切分（seed=42, stratified）
```

- **欄位**（`config.py` `continuous_features` + `categorical_features`）：
  連續 4 個（url_depth, query_string_len, post_body_len, inter_request_time）+
  類別 5 個（request_method, status_code, content_type, user_agent, referrer）
- **平衡後池**：13,700 筆（5 攻擊類 × 1,370 + NORMAL 6,850，XSS 排除進 Direction D）
- 完整欄位定義/前處理十步驟見 `experiment_architecture.md`

---

## 二、消融實驗清單

| # | 名稱 | 日期 | 動了什麼 | 腳本 | 結果位置 |
|---|------|------|---------|------|---------|
| 1 | RF 特徵子集消融 | 08-13 | 用 RandomForest，限制特徵子集為 Full／Artifact-only（僅 request_method+content_type）／All-except-status_code | `run_source_leakage_check.py` | `outputs/validation/source_leakage_check.{md,json}` |
| 2 | 詞彙重疊分析（Kaggle vs OWASP）| 08-13 | 不訓練模型，純統計比較 NORMAL/ATTACK 兩側各類別特徵的唯一值重疊度（Jaccard）| `run_source_leakage_check.py`（同上，Part A）| 同上 |
| 3 | Clean 消融 | 08-13 | **拿掉**（不是中和）user_agent、referrer 兩個欄位，重新訓練 LSTM/Transformer/GNN 三個深度模型 | `run_clean_features_eval.py` | `outputs/validation/clean_features_summary.md` |
| 4 | CSIC 2010 同源對照 | 05-26 | 換成外部同源資料集（CSIC，NORMAL/ATTACK 來自同一 web app），二元分類重新訓練三模型 | `run_csic_experiment.py` | `outputs/csic/comparison_summary.txt`、`results_A.json` |
| 5 | **Neutralized 消融** | 08-28 | 保留 Kaggle+OWASP 全部欄位（含 user_agent），只把 **status_code、referrer 中和成常數**（比照 CSIC 天生沒有這兩欄資訊的結構），重新訓練三模型 | `run_csic_style_neutralized_eval.py` | `outputs/validation/csic_style_neutralized/csic_style_neutralized_summary.md` |
| 6 | CSIC 特徵重疊度比對 | 08-28 | 把實驗 2 的詞彙重疊分析方法套用在 CSIC 自己的 NORMAL/ATTACK 兩側，跟 Kaggle/OWASP 並列比較 | `run_csic_vocab_overlap_check.py` | `outputs/validation/csic_vocab_overlap_check.md` |
| 7 | T 下界重新校準 | 08-28 | 不動資料/特徵，改校準參數：Temperature Scaling 的 T 下界從 0.01 提高到 0.5，驗證 GNN 開放集 AUROC 崩潰是否為數值極端造成（跟 source-leakage 無直接關係，屬於 B1 溫度縮放矛盾的驗證，附帶列在此供對照）| `run_direction_d_temp_lowerbound.py` | `outputs/validation/temp_lowerbound_05/temp_lowerbound_summary.md` |
| 8 | GNN 對抗訓練崩潰診斷 | 08-28 | 不動資料，載入 `GNN_adv_best.pt`，跑 PGD 攻擊下的完整 classification report，確認 Robust F1=0.0194 是預測坍縮還是數值發散（屬於 B3，附帶列在此）| `diagnose_gnn_adv_collapse.py` | 僅印出到 log，未存檔（診斷用，一次性） |
| 9 | CPU 單執行緒邊緣延遲基準 | 08-28 | 不動資料/訓練，載入既有三個 Direction A checkpoint，合成單一 session 輸入，量測單執行緒 CPU 延遲（屬於 B7，附帶列在此）| `run_cpu_edge_benchmark.py` | `outputs/validation/cpu_edge_benchmark.{md,json}` |

## 三、怎麼分辨「拿掉欄位」vs「中和欄位」

這是最容易搞混的地方，兩種消融方法論不同、目的也不同：

- **拿掉欄位**（實驗 1 的 Artifact-only/No-status_code、實驗 3 Clean）：直接把該欄位
  從特徵集移除，模型輸入維度變小。回答的問題是「不靠這個欄位，模型還剩多少能力」。
- **中和欄位**（實驗 5 Neutralized）：欄位還在、模型輸入維度不變，但把該欄位的**值**
  全部設成同一個常數，讓它在數學上不可能提供任何區分資訊。回答的問題更精確：
  「模擬這個欄位天生就沒有變異性（像 CSIC 那樣）時，模型還剩多少能力」，跟拿掉
  欄位（維度都變了）比起來，是更乾淨的對照組。

兩者用在 status_code/referrer 上得到不同結論（Neutralized 讓 Attack F1 掉更多、
F1 Macro 掉較少；Clean 相反），交叉比對後的解讀見 §A1（`TODO_v5審稿問題_2026-08-28.md`）
和 `outputs/validation/csic_style_neutralized/csic_style_neutralized_summary.md`。

---

## 四、與主線結果的隔離原則

以上所有消融腳本都遵循專案既有慣例（`run_csic_experiment.py` 最早定下的規則）：
不修改 `config.py`／`data/preprocess.py`／`run_experiments_fixed.py` 等主線檔案，
輸出一律寫到獨立目錄（`outputs/validation/` 底下的子資料夾），checkpoint 也存到
獨立路徑，不覆蓋 `outputs/fixed/`、`outputs/fixed_v2/`、`outputs/csic/` 任何既有結果。
