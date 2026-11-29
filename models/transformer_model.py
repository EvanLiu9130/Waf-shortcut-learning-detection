import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class TransformerDetector(nn.Module):
    """
    輸入：連續特徵 (B, S, n_cont) + 類別特徵索引 (B, S, n_cat)
    輸出：logits (B, num_classes)
    使用 [CLS] token 做分類。
    """

    def __init__(self, config, vocab_sizes: list[int]):
        super().__init__()
        self.cfg = config
        d = config.tf_dim

        self.embeddings = nn.ModuleList([
            nn.Embedding(vocab_size + 1, embed_dim, padding_idx=0)
            for vocab_size, embed_dim in zip(vocab_sizes, config.embed_dims)
        ])

        input_dim = config.n_cont + config.embed_total_dim
        self.input_proj = nn.Linear(input_dim, d)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        self.pos_enc = PositionalEncoding(d, max_len=config.session_len + 1, dropout=config.dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=config.tf_heads,
            dim_feedforward=config.tf_ff_dim,
            dropout=config.dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=config.tf_layers)
        self.norm = nn.LayerNorm(d)
        self.classifier = nn.Linear(d, config.num_classes)

    def _embed_cat(self, x_cat: torch.Tensor) -> torch.Tensor:
        n_cat = min(x_cat.shape[-1], len(self.embeddings))
        parts = [self.embeddings[i](x_cat[..., i]) for i in range(n_cat)]
        return torch.cat(parts, dim=-1)

    def forward(self, x_cont: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        B = x_cont.size(0)
        x_emb = self._embed_cat(x_cat)

        expected = self.cfg.embed_total_dim
        if x_emb.shape[-1] < expected:
            pad = torch.zeros(*x_emb.shape[:-1], expected - x_emb.shape[-1], device=x_emb.device)
            x_emb = torch.cat([x_emb, pad], dim=-1)

        x = torch.cat([x_cont, x_emb], dim=-1)         # (B, S, input_dim)
        x = self.input_proj(x)                          # (B, S, d)

        cls = self.cls_token.expand(B, -1, -1)          # (B, 1, d)
        x = torch.cat([cls, x], dim=1)                  # (B, S+1, d)
        x = self.pos_enc(x)
        x = self.transformer(x)
        x = self.norm(x[:, 0])                          # [CLS] token
        return self.classifier(x)


class TransformerDetectorMasked(TransformerDetector):
    """
    診斷用變體（不影響 TransformerDetector 本身，也不影響任何既有 checkpoint）。

    差異：加上 src_key_padding_mask，讓 CLS token 與真實 timestep 的
    self-attention 不會被純零 padding position 污染。padding 判斷方式與
    LSTMDetectorMasked 相同（x_cont 該 timestep 是否全為 0）。
    """

    def forward(self, x_cont: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        B = x_cont.size(0)
        x_emb = self._embed_cat(x_cat)

        expected = self.cfg.embed_total_dim
        if x_emb.shape[-1] < expected:
            pad = torch.zeros(*x_emb.shape[:-1], expected - x_emb.shape[-1], device=x_emb.device)
            x_emb = torch.cat([x_emb, pad], dim=-1)

        x = torch.cat([x_cont, x_emb], dim=-1)          # (B, S, input_dim)
        x = self.input_proj(x)                           # (B, S, d)

        cls = self.cls_token.expand(B, -1, -1)           # (B, 1, d)
        x = torch.cat([cls, x], dim=1)                   # (B, S+1, d)
        x = self.pos_enc(x)

        is_pad = x_cont.abs().sum(dim=-1) <= 1e-6         # (B, S) True = padding
        cls_pad = torch.zeros(B, 1, dtype=torch.bool, device=x_cont.device)
        key_padding_mask = torch.cat([cls_pad, is_pad], dim=1)  # (B, S+1)

        x = self.transformer(x, src_key_padding_mask=key_padding_mask)
        x = self.norm(x[:, 0])                           # [CLS] token
        return self.classifier(x)
