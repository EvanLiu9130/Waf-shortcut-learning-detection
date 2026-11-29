"""
方向 E — SOTA 基準比較（Baseline Comparison）

【為何需要此模組】
  國際期刊要求與領域當前最先進技術（SOTA）對比，
  而非僅在自身架構（LSTM / Transformer / GNN）之間比較。
  本模組提供兩類基準：

  1. RuleBasedWAF（規則式 WAF 基準）
     - 模擬 ModSecurity CRS（Core Rule Set）的關鍵詞比對邏輯
     - 完全不需要訓練，純啟發式規則
     - 代表業界最廣泛部署的非機器學習 WAF 基準
     - 參考：Trustwave ModSecurity CRS v3/v4（2020–2024）

  2. RandomForestBaseline（ML 基準）
     - 使用與深度學習模型完全相同的表格特徵（無 session 序列）
     - 代表傳統機器學習在相同特徵空間的效能上界
     - 參考文獻對標：Kitsune（Mirsky et al., NDSS 2018）等基於 ML 的 NIDS

  使用方式：
    from baselines import RuleBasedWAF, RandomForestBaseline
    waf = RuleBasedWAF()
    rf  = RandomForestBaseline()
    rf.fit(df_train)
    waf_metrics = waf.evaluate(df_test, label_col="label")
    rf_metrics  = rf.evaluate(df_test, label_col="label")
"""
import re
import logging
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    average_precision_score, matthews_corrcoef,
    classification_report,
)
from sklearn.preprocessing import label_binarize

logger = logging.getLogger(__name__)

# ─── 攻擊類型對應 ─────────────────────────────────────────────────────────────

ATTACK_TYPES = ["NORMAL", "SQLi", "XSS", "LFI", "Command_Injection", "Bot", "Scanner"]

# ─── 規則式 WAF 關鍵詞模式 ────────────────────────────────────────────────────

_SQLI_PATTERNS = re.compile(
    r"(\bunion\b.*\bselect\b|\bselect\b.*\bfrom\b|\bdrop\s+table\b"
    r"|--\s*$|'\s*or\s*'?1'?\s*=\s*'?1|\bexec\b|\bxp_\w+|"
    r"0x[0-9a-f]{4,}|sleep\s*\(|benchmark\s*\()",
    re.IGNORECASE,
)
_XSS_PATTERNS = re.compile(
    r"(<script[\s>]|javascript\s*:|onerror\s*=|onload\s*=|alert\s*\("
    r"|eval\s*\(|document\.cookie|<iframe[\s>]|<img[^>]+src\s*=)",
    re.IGNORECASE,
)
_LFI_PATTERNS = re.compile(
    r"(\.\./|\.\.\\|%2e%2e%2f|%252e%252e|/etc/passwd|/etc/shadow"
    r"|/proc/self|boot\.ini|win\.ini)",
    re.IGNORECASE,
)
_CMDI_PATTERNS = re.compile(
    r"(;\s*(ls|cat|wget|curl|whoami|id|pwd|uname)"
    r"|\|\s*(ls|cat|wget|curl|whoami|id|pwd|uname)"
    r"|`[^`]+`|\$\(.*\)|&&\s*(ls|cat|wget|curl))",
    re.IGNORECASE,
)
_BOT_UA_PATTERNS = re.compile(
    r"(sqlmap|nikto|nmap|masscan|zgrab|python-requests/|go-http-client"
    r"|libwww-perl|scrapy|wget/|curl/[0-9])",
    re.IGNORECASE,
)
_SCANNER_PATTERNS = re.compile(
    r"(acunetix|nessus|burpsuite|openvas|w3af|dirbuster|gobuster"
    r"|\.env$|\.git/config|wp-admin|phpinfo\.php)",
    re.IGNORECASE,
)


def _classify_request(row: pd.Series) -> str:
    """對單筆 HTTP 請求套用規則，回傳預測的攻擊類型。"""
    url   = str(row.get("url_path", ""))
    qs    = str(row.get("query_string_len", ""))
    body  = str(row.get("post_body_len", ""))
    ua    = str(row.get("user_agent", ""))
    ref   = str(row.get("referrer", ""))
    combined = f"{url} {qs} {body} {ref}"

    if _CMDI_PATTERNS.search(combined):
        return "Command_Injection"
    if _SQLI_PATTERNS.search(combined):
        return "SQLi"
    if _XSS_PATTERNS.search(combined):
        return "XSS"
    if _LFI_PATTERNS.search(combined):
        return "LFI"
    if _BOT_UA_PATTERNS.search(ua):
        return "Bot"
    if _SCANNER_PATTERNS.search(combined) or _SCANNER_PATTERNS.search(ua):
        return "Scanner"
    return "NORMAL"


class RuleBasedWAF:
    """
    規則式 WAF 基準（ModSecurity CRS 模擬）。
    不需要訓練，純啟發式規則，代表無 ML 的業界現役基準。
    """

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.array([_classify_request(row) for _, row in df.iterrows()])

    def evaluate(self, df: pd.DataFrame, label_col: str = "label",
                 attack_types: list[str] = None) -> dict:
        if attack_types is None:
            attack_types = ATTACK_TYPES
        label2id = {lbl: i for i, lbl in enumerate(attack_types)}

        y_true_str = df[label_col].values
        y_pred_str = self.predict(df)

        y_true = np.array([label2id.get(l, 0) for l in y_true_str])
        y_pred = np.array([label2id.get(l, 0) for l in y_pred_str])

        return _compute_baseline_metrics(y_true, y_pred, attack_types)


# ─── RandomForest 基準 ────────────────────────────────────────────────────────

_RF_CONT_FEATURES = [
    "url_depth", "query_string_len", "post_body_len", "inter_request_time",
]
_RF_CAT_FEATURES = [
    "request_method", "status_code", "content_type", "user_agent", "referrer",
]


class RandomForestBaseline:
    """
    RandomForest ML 基準（無序列上下文）。
    在與深度學習完全相同的表格特徵上訓練，
    代表傳統 ML 在此特徵空間的效能上界。
    """

    def __init__(self, n_estimators: int = 200, max_depth: int = 20,
                 n_jobs: int = -1, seed: int = 42):
        self.rf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            n_jobs=n_jobs,
            random_state=seed,
            class_weight="balanced",
        )
        self._label_encoders: dict[str, LabelEncoder] = {}
        self._label2id: dict[str, int] = {}
        self._fitted = False

    def _encode(self, df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        parts = []
        # 連續特徵
        cont = df[[c for c in _RF_CONT_FEATURES if c in df.columns]].fillna(0).values
        parts.append(cont.astype(np.float32))
        # 類別特徵
        for col in _RF_CAT_FEATURES:
            if col not in df.columns:
                parts.append(np.zeros((len(df), 1), dtype=np.float32))
                continue
            col_str = df[col].astype(str).fillna("unknown")
            if fit:
                le = LabelEncoder()
                le.fit(col_str)
                self._label_encoders[col] = le
            else:
                le = self._label_encoders.get(col)
                if le is None:
                    parts.append(np.zeros((len(df), 1), dtype=np.float32))
                    continue
                known = set(le.classes_)
                col_str = col_str.apply(lambda v: v if v in known else le.classes_[0])
            encoded = le.transform(col_str).reshape(-1, 1).astype(np.float32)
            parts.append(encoded)
        return np.hstack(parts)

    def fit(self, df_train: pd.DataFrame, label_col: str = "label",
            attack_types: list[str] = None) -> "RandomForestBaseline":
        if attack_types is None:
            attack_types = ATTACK_TYPES
        self._label2id = {lbl: i for i, lbl in enumerate(attack_types)}
        X = self._encode(df_train, fit=True)
        y = df_train[label_col].map(self._label2id).fillna(0).astype(int).values
        self.rf.fit(X, y)
        self._fitted = True
        n_params = sum(e.tree_.node_count for e in self.rf.estimators_)
        logger.info(
            f"[RF] Fitted on {len(df_train):,} samples | "
            f"features={X.shape[1]} | total_nodes≈{n_params:,}"
        )
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        assert self._fitted, "Call fit() first"
        return self.rf.predict(self._encode(df, fit=False))

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        assert self._fitted, "Call fit() first"
        return self.rf.predict_proba(self._encode(df, fit=False))

    def evaluate(self, df: pd.DataFrame, label_col: str = "label",
                 attack_types: list[str] = None) -> dict:
        if attack_types is None:
            attack_types = ATTACK_TYPES
        n_classes = len(attack_types)
        y_true = df[label_col].map(self._label2id).fillna(0).astype(int).values
        y_pred = self.predict(df)
        raw_proba = self.rf.predict_proba(self._encode(df, fit=False))
        # RF 只對訓練時見過的類別輸出機率欄位（XSS 不在訓練集所以缺欄）
        # 展開成 n_classes 欄的完整矩陣，缺少的類別填 0
        proba = np.zeros((len(df), n_classes), dtype=np.float32)
        for col_idx, cls_id in enumerate(self.rf.classes_):
            cid = int(cls_id)
            if cid < n_classes:
                proba[:, cid] = raw_proba[:, col_idx]
        return _compute_baseline_metrics(y_true, y_pred, attack_types, proba=proba)


# ─── 共用指標計算 ─────────────────────────────────────────────────────────────

def _compute_baseline_metrics(
    y_true: np.ndarray, y_pred: np.ndarray,
    attack_types: list[str], proba: np.ndarray | None = None,
) -> dict:
    n_classes = len(attack_types)

    f1        = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    precision = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    recall    = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    mcc       = float(matthews_corrcoef(y_true, y_pred))

    y_bin_atk    = (y_true != 0).astype(int)
    pred_bin_atk = (y_pred != 0).astype(int)
    attack_f1    = float(f1_score(y_bin_atk, pred_bin_atk, pos_label=1, zero_division=0))

    pr_auc = 0.0
    if proba is not None:
        present = sorted(np.unique(y_true).tolist())
        try:
            if len(present) == 2:
                pr_auc = float(average_precision_score(y_true, proba[:, present[1]]))
            elif len(present) > 2:
                y_bin  = label_binarize(y_true, classes=present)
                pr_sub = proba[:, present]
                pr_auc = float(average_precision_score(y_bin, pr_sub, average="macro"))
        except ValueError:
            pr_auc = 0.0

    all_ids = list(range(n_classes))
    report_dict = classification_report(
        y_true, y_pred, labels=all_ids, target_names=attack_types,
        zero_division=0, output_dict=True,
    )
    f1_per_class = {
        name: round(report_dict.get(name, {}).get("f1-score", 0.0), 4)
        for name in attack_types
    }

    return {
        "f1_macro":    f1,
        "attack_f1":   attack_f1,
        "precision":   precision,
        "recall":      recall,
        "pr_auc":      pr_auc,
        "mcc":         mcc,
        "f1_per_class": f1_per_class,
    }


# ─── 便利函式：一次跑完兩個基準並輸出摘要 ────────────────────────────────────

def run_baselines(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    label_col: str = "label",
    attack_types: list[str] = None,
) -> dict:
    """
    在 df_train 上訓練 RF，在 df_test 上評估兩個基準。
    回傳 dict：{"RuleBasedWAF": {...}, "RandomForest": {...}}
    """
    if attack_types is None:
        attack_types = ATTACK_TYPES

    logger.info("\n" + "="*60 + "\nBaseline Comparison (Issue 3 — SOTA)\n" + "="*60)

    waf = RuleBasedWAF()
    waf_metrics = waf.evaluate(df_test, label_col=label_col, attack_types=attack_types)
    logger.info(
        f"[RuleBasedWAF]  F1={waf_metrics['f1_macro']:.4f}  "
        f"Attack-F1={waf_metrics['attack_f1']:.4f}  MCC={waf_metrics['mcc']:.4f}"
    )

    rf = RandomForestBaseline()
    rf.fit(df_train, label_col=label_col, attack_types=attack_types)
    rf_metrics = rf.evaluate(df_test, label_col=label_col, attack_types=attack_types)
    logger.info(
        f"[RandomForest]  F1={rf_metrics['f1_macro']:.4f}  "
        f"Attack-F1={rf_metrics['attack_f1']:.4f}  MCC={rf_metrics['mcc']:.4f}"
    )

    return {
        "RuleBasedWAF":  waf_metrics,
        "RandomForest":  rf_metrics,
        "note": (
            "RuleBasedWAF = ModSecurity CRS simulation (no training, heuristic rules). "
            "RandomForest = tabular ML baseline on same features, no session context. "
            "Compare these against LSTM/Transformer/GNN results to demonstrate SOTA improvement."
        ),
    }
