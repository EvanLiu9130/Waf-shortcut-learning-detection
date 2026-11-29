"""
PyTorch Dataset 類別。
- TrafficSessionDataset：供 LSTM / Transformer 使用（sequence of requests）
- GNNSessionDataset：供 GNN 使用（每個 session 建成一張圖）
"""
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from torch_geometric.data import Data

# Encoded column names（preprocess.py transform 後的名稱）
_CAT_ENC_COLS = [
    "request_method_enc", "status_code_enc", "content_type_enc",
    "user_agent_enc", "referrer_enc",
]


# ─── Sequence Dataset（LSTM / Transformer） ───────────────────────────────────

class TrafficSessionDataset(Dataset):
    """
    將 DataFrame 切成固定長度 session 視窗（sliding window）。
    x_cont : (session_len, n_cont)
    x_cat  : (session_len, n_cat)   — long tensor
    label  : scalar（session 內多數決）
    """

    def __init__(self, df: pd.DataFrame, config, cont_cols: list[str] | None = None):
        self.cfg = config
        self.cont_cols = cont_cols if cont_cols is not None else config.continuous_features
        self.cat_cols  = self._resolve_cat_cols(df)
        self.df = df.reset_index(drop=True)
        self.sessions = self._build_sessions()

    def _resolve_cat_cols(self, df: pd.DataFrame) -> list[str]:
        """Fallback：若 _enc 欄不存在則用原始欄名（for Direction B 子集）。"""
        available = set(df.columns)
        cols = []
        for enc, raw in zip(_CAT_ENC_COLS, self.cfg.categorical_features):
            if enc in available:
                cols.append(enc)
            elif raw in available:
                cols.append(raw)
        return cols

    def _build_sessions(self) -> list[list[int]]:
        S, stride = self.cfg.session_len, self.cfg.session_stride
        sessions = []
        for _, grp in self.df.groupby("session_id", sort=False):
            idxs = grp.index.tolist()
            for start in range(0, max(1, len(idxs) - S + 1), stride):
                sessions.append(idxs[start : start + S])
            # 尾端補足（避免遺漏）
            if len(idxs) >= S and idxs[-S:] != sessions[-1]:
                sessions.append(idxs[-S:])
        # 若無 session 分組，直接 sliding window
        if not sessions:
            idxs = self.df.index.tolist()
            for start in range(0, max(1, len(idxs) - S + 1), stride):
                sessions.append(idxs[start : start + S])
        return sessions

    def __len__(self) -> int:
        return len(self.sessions)

    def __getitem__(self, idx: int):
        row_ids = self.sessions[idx]
        rows = self.df.loc[row_ids]
        S = self.cfg.session_len
        n_cont = len(self.cont_cols)
        n_cat  = len(self.cat_cols)

        x_cont = torch.zeros(S, n_cont, dtype=torch.float32)
        x_cat  = torch.zeros(S, n_cat,  dtype=torch.long)

        actual = min(len(rows), S)
        cont_vals = rows[self.cont_cols].values[:actual].astype(np.float32)
        cat_vals  = rows[self.cat_cols].values[:actual].astype(np.int64)

        x_cont[:actual] = torch.from_numpy(cont_vals)
        x_cat[:actual]  = torch.from_numpy(cat_vals)

        label = int(rows["label_id"].mode().iloc[0])
        return x_cont, x_cat, torch.tensor(label, dtype=torch.long)


# ─── Graph Dataset（GNN） ─────────────────────────────────────────────────────

class GNNSessionDataset(Dataset):
    """
    每個 session 被轉成一張圖：
      節點 = 每筆 HTTP 請求
      邊   = 時序邊（i→i+1） ∪ 相同 url_depth 的相似性邊
    """

    def __init__(self, df: pd.DataFrame, config, cont_cols: list[str] | None = None):
        self.cfg = config
        self.cont_cols = cont_cols if cont_cols is not None else config.continuous_features
        self.cat_cols  = [c for c in _CAT_ENC_COLS if c in df.columns]
        df = df.reset_index(drop=True)
        self.graphs = self._build_graphs(df)

    def _build_graphs(self, df: pd.DataFrame) -> list[Data]:
        S = self.cfg.session_len
        graphs = []

        for _, grp in df.groupby("session_id", sort=False):
            grp = grp.head(S)
            n = len(grp)
            if n < 2:
                continue

            x_cont = torch.tensor(grp[self.cont_cols].values, dtype=torch.float32)
            x_cat  = torch.tensor(grp[self.cat_cols].values,  dtype=torch.long)

            # 時序邊
            src = list(range(n - 1))
            dst = list(range(1, n))

            # URL 深度相似性邊
            if "url_depth" in grp.columns:
                depths = grp["url_depth"].values
                for i in range(n):
                    for j in range(n):
                        if i != j and depths[i] == depths[j]:
                            src.append(i)
                            dst.append(j)

            edge_index = torch.tensor([src, dst], dtype=torch.long)
            label = int(grp["label_id"].mode().iloc[0])

            graphs.append(Data(
                x_cont=x_cont,
                x_cat=x_cat,
                edge_index=edge_index,
                y=torch.tensor(label, dtype=torch.long),
                num_nodes=n,
            ))

        return graphs

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, idx: int) -> Data:
        return self.graphs[idx]
