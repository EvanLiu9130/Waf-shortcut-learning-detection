# 論文實驗_Kaggle_驗證修改 — 修改總覽

本資料夾為 `論文實驗_Kaggle` 的驗證修改版本，針對 5 個致命缺陷進行修正。

---

## 修改清單

| # | 問題 | 嚴重程度 | 修改的檔案 | 說明文件 |
|---|------|---------|-----------|---------|
| 1 | CSIC 2010 年代與邏輯衝突 | 🔴 高 | `run_csic_experiment.py` | `fix1_csic_framing.md` |
| 2 | 威脅模型不切實際（白箱 HotFlip）| 🔴 高 | `adversarial.py` | `fix2_threat_model.md` |
| 3 | 缺乏 SOTA 基準比較 | 🔴 高 | `baselines.py`（新增）| `fix3_sota_baselines.md` |
| 4 | 過高指標與過擬合疑慮 | 🟡 中 | `run_validation.py`（新增）| `fix4_kfold_imbalanced.md` |
| 5 | 實驗重現性不足 | 🟡 中 | `hyperparams_report.py`（新增）| `fix5_reproducibility.md` |

---

## 快速執行指南

### 步驟 1：執行主實驗（與原版相同）
```bash
python run_experiments_fixed.py
```
輸出於 `outputs/fixed/`

### 步驟 2：執行基準比較（Issue 3 新增）
在 `run_experiments_fixed.py` 的 `main()` 末尾加入：
```python
from baselines import run_baselines
baseline_results = run_baselines(df_train, df_test)
_save({"Baselines": baseline_results}, cfg, "Baselines")
```
或獨立測試：
```python
from baselines import run_baselines
# 需要已載入的 df_train, df_test
```

### 步驟 3：執行 K-fold 驗證（Issue 4 新增）
```bash
python run_validation.py
```
輸出於 `outputs/validation/`

### 步驟 4：生成超參數報告（Issue 5 新增）
```bash
python hyperparams_report.py
```
輸出於 `outputs/appendix/`

### 步驟 5：執行 CSIC 對照（Issue 1 已修正定位）
```bash
python run_csic_experiment.py
```
輸出於 `outputs/csic/`（含修正後的限制聲明）

---

## 各修改的程式碼影響範圍

### Issue 1（CSIC）
- **影響範圍**：僅 `run_csic_experiment.py` 的說明文字，不影響任何計算邏輯
- **相容性**：完全向後相容，原有輸出格式不變

### Issue 2（威脅模型）
- **影響範圍**：`adversarial.py` 新增 3 個函式，`run_direction_c()` 回傳值新增 `"blackbox"` 鍵
- **相容性**：`results_C.json` 結構有所擴充，原有鍵值不受影響

### Issue 3（SOTA 基準）
- **影響範圍**：全新獨立模組 `baselines.py`，不修改任何現有檔案
- **相容性**：完全獨立，不影響現有實驗

### Issue 4（K-fold + 不平衡測試）
- **影響範圍**：全新獨立腳本 `run_validation.py`
- **相容性**：完全獨立，輸出到新目錄 `outputs/validation/`

### Issue 5（重現性）
- **影響範圍**：全新獨立腳本 `hyperparams_report.py`
- **相容性**：完全獨立，僅讀取 `config.py`，輸出到 `outputs/appendix/`

---

## 與原資料夾的差異

```
論文實驗_Kaggle_驗證修改/
├── run_csic_experiment.py     ← 已修改（定位說明）
├── adversarial.py             ← 已修改（黑箱攻擊 + 威脅模型）
├── baselines.py               ← 新增（Issue 3）
├── run_validation.py          ← 新增（Issue 4）
├── hyperparams_report.py      ← 新增（Issue 5）
├── fix1_csic_framing.md       ← 新增（說明文件）
├── fix2_threat_model.md       ← 新增（說明文件）
├── fix3_sota_baselines.md     ← 新增（說明文件）
├── fix4_kfold_imbalanced.md   ← 新增（說明文件）
├── fix5_reproducibility.md    ← 新增（說明文件）
└── VALIDATION_README.md       ← 新增（本文件）
```

其他所有檔案與原資料夾完全相同。
