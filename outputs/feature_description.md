# 資料集特徵說明

## 連續型特徵 (Continuous Features)

| 特徵名稱 | 說明 | 範例值 |
|---|---|---|
| `url_depth` | URL 路徑的深度層數（以 `/` 分隔的段數） | `/a/b/c.php` → 3 |
| `query_string_len` | URL 中 query string 的字元數，無參數時為 0 | `?id=1&name=foo` → 14 |
| `post_body_len` | HTTP POST body 的位元組數，GET 請求通常為 0 | 0、124、1574 |
| `inter_request_time` | 同 session 中與前一筆請求的時間間隔（秒） | 0.0、1.5、30.2 |

---

## 類別型特徵 (Categorical Features)

| 特徵名稱 | 說明 | 可能值 |
|---|---|---|
| `request_method` | HTTP 請求方法 | `GET`、`POST` |
| `status_code` | 伺服器回應的 HTTP 狀態碼 | `200`、`301`、`403`、`404`、`500` 等 |
| `content_type` | 請求的 Content-Type 標頭，描述傳送資料的格式 | `application/x-www-form-urlencoded`、`unknown` |
| `user_agent` | 發送請求的客戶端識別字串（瀏覽器 / 爬蟲 / 工具） | `Mozilla/5.0 ...`、`sqlmap/1.6`、`unknown` |
| `referrer` | 請求來源頁面的 URL（`Referer` 標頭），直接訪問時為空 | `https://example.com/`、`""` |

---

## 標籤 (Label)

| 欄位名稱 | 說明 | 類別 |
|---|---|---|
| `label` | 該筆請求的攻擊類型 | `NORMAL`、`SQLi`、`XSS`、`LFI`、`Command_Injection`、`Bot`、`Scanner` |

---

## Direction B 特徵群組說明

Direction B 模擬**不同部署環境下日誌可觀測性受限**的情境，測試模型在資訊不完整時的偵測能力衰退程度。

| 群組名稱 | 保留特徵 | 刪除特徵 | 情境說明 |
|---|---|---|---|
| `Full` | 全部 9 個特徵 | — | 理想情境：伺服器端完整日誌可用 |
| `Browser-Limited` | `url_depth`、`inter_request_time`、`status_code`、`user_agent` | `query_string_len`、`post_body_len`、`request_method`、`content_type`、`referrer` | 邊緣節點（CDN / 反向代理）或瀏覽器端輕量監控，僅能取得基本請求元資料 |
| `Minimal` | `inter_request_time`、`status_code` | 其餘 7 個特徵 | 極度受限情境，例如僅有網路層計時器與伺服器回應碼的日誌環境 |

### `Browser-Limited` 各刪除特徵的理由

| 刪除的特徵 | 刪除理由 |
|---|---|
| `post_body_len` | POST body 需要**伺服器端讀取或深度封包檢測（DPI）**才能取得；邊緣代理或客戶端腳本無法在不攔截請求的情況下量測 body 大小 |
| `content_type` | 為請求標頭，在 GET 請求中通常不存在；輕量日誌配置（如 CDN access log）多半不記錄請求標頭 |
| `referrer` | 現代瀏覽器的隱私政策（`Referrer-Policy: no-referrer`）及隱私工具普遍會移除此標頭，導致實際部署時資料**大量缺失、不可靠** |
| `query_string_len` | 在 HTTPS 下，query string 在封包層級已加密，**網路側被動監聽**無法取得；若無伺服器端日誌或 TLS 解密則不可用 |
| `request_method` | 邊緣代理或負載均衡器常將請求統一轉發，部分日誌格式不記錄方法欄位；在某些**純被動旁路監聽**場景下亦無法取得 |

### `Minimal` 的設計邏輯

僅保留 `inter_request_time`（時序）與 `status_code`（回應碼），因為這兩個特徵是**任何日誌格式中幾乎必然存在**的最小公分母——前者由時間戳記衍生，後者由伺服器永遠回傳，不需要讀取請求內容或標頭。此組別作為模型效能的下界（lower bound）參照。
