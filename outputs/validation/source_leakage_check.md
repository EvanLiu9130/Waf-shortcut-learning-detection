# Dataset Source-Leakage Sanity Check（P1-1，2026-08-13 第二輪模擬審查）

> 生成自 `run_source_leakage_check.py`。

## 背景與方法說明

NORMAL 流量 100% 來自 Kaggle e-commerce access-log，ATTACK 流量 100% 來自 OWASP ModSecurity WAF log，因此「資料集來源」與「攻擊 label」在此資料集中數學上完全等價。直接訓練「來源分類器」只會重現既有 Attack F1≈0.99，沒有新資訊。本檢查改採兩段式診斷：

- **Part A**：類別特徵在 Kaggle(NORMAL) vs OWASP(ATTACK) 兩側的詞彙重疊度（純統計，不訓練模型）
- **Part B**：限制特徵集的 RandomForest 消融（label 欄位仍是真實 7 類攻擊 label，因為與 source label 等價，沒有另造欄位的必要）

## Part A — 類別特徵詞彙重疊分析

| 特徵 | Kaggle 唯一值數 | OWASP 唯一值數 | 共同值數 | Jaccard | OWASP 值也在 Kaggle 的比例 | Kaggle 值也在 OWASP 的比例 |
|------|-----------------|-----------------|----------|---------|------------------------------|------------------------------|
| request_method | 4 | 6 | 3 | 0.4286 | 0.5000 | 0.7500 |
| status_code | 7 | 11 | 5 | 0.3846 | 0.4545 | 0.7143 |
| content_type | 1 | 19 | 1 | 0.0526 | 0.0526 | 1.0000 |
| user_agent | 1,388 | 815 | 57 | 0.0266 | 0.0699 | 0.0411 |
| referrer | 2,781 | 173 | 3 | 0.0010 | 0.0173 | 0.0011 |

### Top-5 最常見值（每個來源）

**request_method**

| 來源 | Top-5（值:次數） |
|------|-------------------|
| Kaggle(NORMAL) | `GET`:6784, `POST`:51, `HEAD`:14, `OPTIONS`:1 |
| OWASP(ATTACK) | `GET`:5124, `POST`:1706, `HEAD`:16, `PROPFIND`:2, `CONNECT`:1 |

**status_code**

| 來源 | Top-5（值:次數） |
|------|-------------------|
| Kaggle(NORMAL) | `200`:6622, `302`:110, `404`:37, `304`:34, `499`:26 |
| OWASP(ATTACK) | `404`:2796, `403`:2015, `301`:1093, `503`:536, `302`:147 |

**content_type**

| 來源 | Top-5（值:次數） |
|------|-------------------|
| Kaggle(NORMAL) | `unknown`:6850 |
| OWASP(ATTACK) | `unknown`:5348, `application/x-www-form-urlencoded`:992, `multipart/form-data`:277, `application/json`:74, `text/html`:68 |

**user_agent**

| 來源 | Top-5（值:次數） |
|------|-------------------|
| Kaggle(NORMAL) | `Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KH`:593, `Mozilla/5.0 (Windows NT 6.1; Win64; x64) AppleWebKit/537.36 (KHT`:557, `Mozilla/5.0 (Windows NT 6.1) AppleWebKit/537.36 (KHTML, like Gec`:542, `Mozilla/5.0 (Windows NT 6.1; rv:64.0) Gecko/20100101 Firefox/64.`:292, `Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:64.0) Gecko/2010010`:259 |
| OWASP(ATTACK) | `Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KH`:1668, `Mozilla/5.0 (compatible; BLEXBot/1.0; +https://help.seranking.co`:820, `unknown`:437, `Mozilla/5.0 (iPhone; CPU iPhone OS 13_2_3 like Mac OS X) AppleWe`:302, `Mozilla/5.0 (Linux; Android 7.0; SM-G892A Bulid/NRD90M; wv) Appl`:268 |

**referrer**

| 來源 | Top-5（值:次數） |
|------|-------------------|
| Kaggle(NORMAL) | ``:688, `https://www.zanbil.ir/`:293, `https://znbl.ir/static/bundle-bundle_site_head.css`:239, `https://www.zanbil.ir/browse/home-appliances/%D9%84%D9%88%D8%A7%`:169, `https://www.zanbil.ir/m`:92 |
| OWASP(ATTACK) | ``:5791, `https://d_aac61dd9c6.hu/`:352, `www.google.com`:272, `https://d_797a80905e.hu/wp-login.php`:56, `https://d_efdff18849.hu/2015/03/12/gyogyithato-lehet-a-sugarbete`:13 |

## Part B — 限制特徵集 RandomForest 消融

使用與 `run_baselines.py`（`load_raw_splits`）完全相同的 train/test 分割（seed=42）。label 為真實 7 類攻擊 label（NORMAL 排除，XSS 依 `balance_fixed` 排除）。

| 變體 | 特徵 | 特徵數 | F1 Macro | Attack F1 | MCC | Precision | Recall |
|------|------|--------|----------|-----------|-----|-----------|--------|
| 1. Full features（對照組） | 全部 4 連續 + 5 類別特徵 | 9 | 0.8812 | 0.9953 | 0.8953 | 0.8825 | 0.8830 |
| 2. Artifact-only | 僅 request_method + content_type | 2 | 0.2265 | 0.6659 | 0.2281 | 0.4577 | 0.3238 |
| 3. All except status_code | 4 連續 + 4 類別（排除 status_code） | 8 | 0.8342 | 0.9609 | 0.8323 | 0.8278 | 0.8487 |

### Per-class F1

| 攻擊類型 | Full | Artifact-only | No-status_code |
|---------|------|----------------|-----------------|
| NORMAL | 0.9952 | 0.0029 | 0.9580 |
| SQLi | 0.8303 | 0.6260 | 0.7644 |
| XSS | 0.0000 | 0.0000 | 0.0000 |
| LFI | 0.8054 | 0.0000 | 0.6928 |
| Command_Injection | 0.8423 | 0.0893 | 0.8225 |
| Bot | 0.9891 | 0.2073 | 0.9872 |
| Scanner | 0.8249 | 0.4332 | 0.7805 |

## 解讀（依實際數字得出的結論）

- **Sanity check 通過**：本腳本的 Full-features RF 數字（F1=0.8812 / AttackF1=0.9953 / MCC=0.8953）與 `outputs/fixed/results_Baselines.json` 中既有的 RandomForest 數字逐位吻合，確認本腳本管線與主線 `run_baselines.py` 一致，後續消融數字可直接比較。
- **Artifact-only（request_method + content_type）F1 只有 0.2265**，遠低於 Full-features 的 0.8812，也低於 RuleBasedWAF 基準（F1=0.1165 的參考點，見 `results_Baselines.json`）不遠。代表這兩個欄位單獨並不足以重現主要效能，不是主要洩漏來源。
- **但 All-except-status_code 仍有 F1=0.8342 / AttackF1=0.9609 / MCC=0.8323**，只比 Full-features（0.8812 / 0.9953 / 0.8953）略低，且遠高於 RuleBasedWAF（0.1165 / 0.1598 / 0.0747——後者是真正只看 URL/payload 關鍵詞語意的基準）。也就是說，**即使拿掉已知會洩漏的 status_code，模型仍能在不看任何攻擊 payload 語意規則的情況下達到接近滿分的效能**，而這個殘餘效能主要只能來自 `user_agent` 與 `referrer` 兩個欄位（因為 `request_method`／`content_type` 已被 B2 證明貢獻很小）。
- Part A 的詞彙重疊分析支持這個推論：`user_agent` 的 Jaccard 僅 0.027、`referrer` 僅 0.001（兩個資料集的 referrer 幾乎完全不相交，例如 Kaggle 側集中在 `zanbil.ir` 電商網域，OWASP 側是隨機化的 `d_xxxxxxxx.hu` 測試網域），`content_type` 在 Kaggle 側甚至只有單一唯一值（`unknown`，因為該資料集根本沒有記錄這個欄位）。這些都是**資料蒐集/格式差異造成的人工痕跡（artifact）**，而非攻擊語意特徵。
- **綜合結論**：Attack F1≈0.99（以及本消融中 Full-features 的 0.9953）中，有相當一部分效能可歸因於 `status_code`、`user_agent`、`referrer` 這些與資料集蒐集方式綁定、彼此詞彙近乎不重疊的非語意特徵，而非模型學到了可泛化的攻擊語意。這與規則式 WAF（僅看 URL/payload 關鍵詞，F1=0.12）的巨大落差進一步佐證：deep learning 與 RandomForest 的高分很可能包含顯著的 dataset-source artifact 成分。這個結果**不支持**「近乎完美的 Attack F1 主要反映真正攻擊語意學習」的樂觀解讀，應在論文中明確承認此限制。