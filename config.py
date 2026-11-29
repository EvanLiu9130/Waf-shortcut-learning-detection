from dataclasses import dataclass, field
from pathlib import Path
import torch


@dataclass
class Config:
    # ── Paths ─────────────────────────────────────────────────────────────────
    owasp_path: str = "data/raw/owasp.csv"
    nginx_path: str = "data/raw/kaggle.csv"   # Kaggle NGINX access logs（正常流量）
    kaggle_raw_dir: str = "data/raw/archive"  # Kaggle 解壓後的目錄
    output_dir: str = "outputs"

    # ── Labels ───────────────────────────────────────────────────────────────
    attack_types: list = field(default_factory=lambda: [
        "NORMAL", "SQLi", "XSS", "LFI", "Command_Injection", "Bot", "Scanner"
    ])

    # ── Feature definitions ───────────────────────────────────────────────────
    continuous_features: list = field(default_factory=lambda: [
        "url_depth", "query_string_len", "post_body_len", "inter_request_time"
    ])
    # Indices within continuous_features that are allowed to be perturbed (Direction C)
    # url_depth=0, query_string_len=1, inter_request_time=3  (post_body_len excluded)
    perturb_indices: list = field(default_factory=lambda: [0, 1, 3])

    categorical_features: list = field(default_factory=lambda: [
        "request_method", "status_code", "content_type", "user_agent", "referrer"
    ])
    # Embedding dim per categorical feature
    embed_dims: list = field(default_factory=lambda: [8, 16, 8, 32, 16])

    # ── Direction B feature groups ────────────────────────────────────────────
    # Maps group name → list of column names to keep (continuous + categorical)
    feature_groups: dict = field(default_factory=lambda: {
        "Full": [
            "url_depth", "query_string_len", "post_body_len", "inter_request_time",
            "request_method", "status_code", "content_type", "user_agent", "referrer",
        ],
        "Browser-Limited": [
            "url_depth", "inter_request_time",
            "status_code", "user_agent",
        ],
        "Minimal": [
            "inter_request_time",
            "status_code",
        ],
    })

    # ── Session settings ──────────────────────────────────────────────────────
    session_len: int = 10
    session_stride: int = 5

    # ── Training ──────────────────────────────────────────────────────────────
    seed: int = 42
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 50
    patience: int = 5
    val_ratio: float = 0.1
    test_ratio: float = 0.2

    # ── LSTM ──────────────────────────────────────────────────────────────────
    lstm_hidden: int = 128
    lstm_layers: int = 2
    dropout: float = 0.3

    # ── Transformer ───────────────────────────────────────────────────────────
    tf_heads: int = 8
    tf_layers: int = 4
    tf_dim: int = 128
    tf_ff_dim: int = 512

    # ── GNN ───────────────────────────────────────────────────────────────────
    gnn_hidden: int = 128
    gnn_layers: int = 2

    # ── Direction D – Zero-day split ─────────────────────────────────────────
    dir_d_train_types: list = field(default_factory=lambda: [
        "NORMAL", "SQLi", "Bot", "LFI"
    ])
    dir_d_open_types: list = field(default_factory=lambda: [
        "XSS", "Command_Injection", "Scanner"
    ])

    # ── Direction C – Adversarial ─────────────────────────────────────────────
    fgsm_eps: float = 0.1          # continuous feature perturbation magnitude
    pgd_eps: float = 0.1
    pgd_alpha: float = 0.01
    pgd_steps: int = 20
    vocab_sizes: list = field(default_factory=list)  # set at runtime from DataPreprocessor

    # ── Runtime ───────────────────────────────────────────────────────────────
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers: int = 0

    # ── Derived properties ────────────────────────────────────────────────────
    @property
    def n_cont(self) -> int:
        return len(self.continuous_features)

    @property
    def n_cat(self) -> int:
        return len(self.categorical_features)

    @property
    def embed_total_dim(self) -> int:
        return sum(self.embed_dims)

    @property
    def num_classes(self) -> int:
        return len(self.attack_types)

    @property
    def label2id(self) -> dict:
        return {lbl: i for i, lbl in enumerate(self.attack_types)}
