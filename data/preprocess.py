"""
資料前處理 — 對應 md 1.1~1.5 節。
支援 OWASP ModSecurity 與 Kaggle Web Server Access Logs 兩個資料集。
"""
import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

logger = logging.getLogger(__name__)

# 可能的欄位別名（各資料集命名不統一）
_COL_ALIASES = {
    "request_method": ["method", "request_method", "verb", "http_method"],
    "url_path":       ["uri", "url", "request_uri", "url_path", "path"],
    "status_code":    ["status", "status_code", "response_code", "http_status"],
    "user_agent":     ["http_user_agent", "user_agent", "agent"],
    "referrer":       ["http_referer", "referrer", "referer"],
    "content_type":   ["content_type", "http_content_type", "mime_type"],
    "post_body":      ["post_body", "body", "request_body", "payload"],
    "query_string":   ["query_string", "args", "query"],
    "session_id":     ["session_id", "remote_addr", "ip", "client_ip"],
    "timestamp":      ["timestamp", "time", "datetime", "@timestamp"],
    "attack_type":    ["attack_type", "label", "category", "class", "tag"],
}


def _pick(df: pd.DataFrame, key: str):
    for alias in _COL_ALIASES[key]:
        if alias in df.columns:
            return df[alias]
    return None


# ─── 載入 ────────────────────────────────────────────────────────────────────

def load_owasp(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    attack_map = {
        "sqli": "SQLi", "sql_injection": "SQLi",
        "xss": "XSS",  "cross_site_scripting": "XSS",
        "lfi": "LFI",  "local_file_inclusion": "LFI",
        "cmdi": "Command_Injection", "command_injection": "Command_Injection",
        "bot": "Bot",
        "scanner": "Scanner",
    }
    raw_type = _pick(df, "attack_type")
    if raw_type is not None:
        df["label"] = raw_type.str.lower().map(attack_map).fillna("SQLi")
    else:
        df["label"] = "SQLi"
    logger.info(f"OWASP loaded: {len(df):,} rows\n{df['label'].value_counts()}")
    return df


def load_nginx(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    df["label"] = "NORMAL"
    logger.info(f"NGINX loaded: {len(df):,} rows")
    return df


def load_kaggle(path: str) -> pd.DataFrame:
    """載入 Kaggle Web Server Access Logs（由 parse_kaggle.py 預先解析成 CSV）。"""
    df = pd.read_csv(path, low_memory=False)
    df["label"] = "NORMAL"
    logger.info(f"Kaggle loaded: {len(df):,} rows, columns: {list(df.columns)}")
    return df


# ─── 特徵擷取 1.1 ────────────────────────────────────────────────────────────

def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    out["label"] = df["label"]

    col = _pick(df, "request_method")
    out["request_method"] = col.fillna("GET") if col is not None else "GET"

    col = _pick(df, "url_path")
    out["url_path"] = col.fillna("/") if col is not None else "/"
    out["url_depth"] = out["url_path"].apply(lambda x: max(0, len(str(x).split("/")) - 1))

    col = _pick(df, "query_string")
    out["query_string_len"] = col.fillna("").apply(len) if col is not None else 0

    col = _pick(df, "post_body")
    out["post_body_len"] = col.fillna("").apply(len) if col is not None else 0

    col = _pick(df, "status_code")
    out["status_code"] = (
        pd.to_numeric(col, errors="coerce").fillna(200).astype(int)
        if col is not None else 200
    )

    col = _pick(df, "user_agent")
    out["user_agent"] = col.fillna("unknown").str[:64] if col is not None else "unknown"

    col = _pick(df, "referrer")
    out["referrer"] = col.fillna("").str[:64] if col is not None else ""

    col = _pick(df, "content_type")
    out["content_type"] = (
        col.fillna("unknown").str.split(";").str[0] if col is not None else "unknown"
    )

    # inter_request_time — 需要時序資訊
    ts_col = _pick(df, "timestamp")
    if ts_col is not None:
        ts = pd.to_datetime(ts_col, errors="coerce")
        out["inter_request_time"] = ts.diff().dt.total_seconds().fillna(0.0)
    else:
        out["inter_request_time"] = 0.0

    col = _pick(df, "session_id")
    fallback = pd.Series(range(len(df)), index=df.index).astype(str)
    out["session_id"] = col.fillna(fallback) if col is not None else fallback

    return out


# ─── 清洗 1.3 ────────────────────────────────────────────────────────────────

def clean(df: pd.DataFrame) -> pd.DataFrame:
    n_before = len(df)
    df = df.dropna(subset=["url_path", "status_code"])
    df = df.drop_duplicates()
    df["user_agent"] = df["user_agent"].fillna("unknown")

    irt = df["inter_request_time"]
    bad = (irt < 0) | (irt > 3600)
    df.loc[bad, "inter_request_time"] = np.nan
    df["inter_request_time"] = df["inter_request_time"].fillna(df["inter_request_time"].median())

    logger.info(f"Clean: {n_before:,} → {len(df):,} rows")
    return df.reset_index(drop=True)


# ─── 類別平衡 1.4 ────────────────────────────────────────────────────────────

def balance(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    normal = df[df["label"] == "NORMAL"]
    attack = df[df["label"] != "NORMAL"]

    min_per_type = int(attack["label"].value_counts().min())
    attack_bal = pd.concat([
        g.sample(n=min(min_per_type, len(g)), random_state=seed)
        for _, g in attack.groupby("label")
    ])
    n_attack = len(attack_bal)
    normal_bal = normal.sample(n=min(n_attack, len(normal)), random_state=seed)

    result = pd.concat([normal_bal, attack_bal]).sample(frac=1, random_state=seed)
    logger.info(f"Balanced:\n{result['label'].value_counts()}")
    return result.reset_index(drop=True)


# ─── 編碼器 ──────────────────────────────────────────────────────────────────

class DataPreprocessor:
    """fit_transform → transform pipeline，保存編碼器供推論期重用。"""

    def __init__(self, config):
        self.cfg = config
        self.label_encoders: dict[str, LabelEncoder] = {}
        self.scaler = StandardScaler()
        self._ua_vocab: dict = {}
        self._ref_vocab: dict = {}
        self._fitted = False

    # ── vocab ─────────────────────────────────────────────────────────────────

    @staticmethod
    def _build_vocab(series: pd.Series, max_size: int) -> dict:
        counts = series.value_counts()
        vocab = {v: i + 1 for i, v in enumerate(counts.index[: max_size - 1])}
        vocab["__UNK__"] = 0
        return vocab

    @staticmethod
    def _apply_vocab(series: pd.Series, vocab: dict) -> pd.Series:
        return series.map(vocab).fillna(0).astype(int)

    # ── fit ───────────────────────────────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> "DataPreprocessor":
        for col in ["request_method", "status_code", "content_type"]:
            le = LabelEncoder()
            le.fit(df[col].astype(str))
            self.label_encoders[col] = le

        self._ua_vocab  = self._build_vocab(df["user_agent"], max_size=512)
        self._ref_vocab = self._build_vocab(df["referrer"],   max_size=256)

        self.scaler.fit(df[self.cfg.continuous_features])
        self._fitted = True
        return self

    # ── transform ─────────────────────────────────────────────────────────────

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        assert self._fitted, "Call fit() first"
        df = df.copy()

        for col in ["request_method", "status_code", "content_type"]:
            le = self.label_encoders[col]
            known = set(le.classes_)
            df[f"{col}_enc"] = [
                le.transform([v])[0] if v in known else 0
                for v in df[col].astype(str)
            ]

        df["user_agent_enc"] = self._apply_vocab(df["user_agent"], self._ua_vocab)
        df["referrer_enc"]   = self._apply_vocab(df["referrer"],   self._ref_vocab)

        df[self.cfg.continuous_features] = self.scaler.transform(df[self.cfg.continuous_features])
        df["label_id"] = df["label"].map(self.cfg.label2id).fillna(0).astype(int)
        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def vocab_sizes(self) -> list[int]:
        """Returns vocab size per categorical feature (for embedding layers)."""
        return [
            len(self.label_encoders["request_method"].classes_),
            len(self.label_encoders["status_code"].classes_),
            len(self.label_encoders["content_type"].classes_),
            len(self._ua_vocab),
            len(self._ref_vocab),
        ]
