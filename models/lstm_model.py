import torch
import torch.nn as nn


class LSTMDetector(nn.Module):
    """
    輸入：連續特徵 (B, S, n_cont) + 類別特徵索引 (B, S, n_cat)
    輸出：logits (B, num_classes)
    """

    def __init__(self, config, vocab_sizes: list[int]):
        super().__init__()
        self.cfg = config

        self.embeddings = nn.ModuleList([
            nn.Embedding(vocab_size + 1, embed_dim, padding_idx=0)
            for vocab_size, embed_dim in zip(vocab_sizes, config.embed_dims)
        ])

        input_dim = config.n_cont + config.embed_total_dim
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=config.lstm_hidden,
            num_layers=config.lstm_layers,
            batch_first=True,
            dropout=config.dropout if config.lstm_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Linear(config.lstm_hidden, config.num_classes)

    def _embed_cat(self, x_cat: torch.Tensor) -> torch.Tensor:
        # x_cat: (B, S, n_cat) → (B, S, embed_total_dim)
        n_cat = min(x_cat.shape[-1], len(self.embeddings))
        parts = [self.embeddings[i](x_cat[..., i]) for i in range(n_cat)]
        return torch.cat(parts, dim=-1)

    def forward(self, x_cont: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        x_emb = self._embed_cat(x_cat)
        # Trim embedding dim if feature group is a subset
        expected = self.cfg.embed_total_dim
        if x_emb.shape[-1] < expected:
            pad = torch.zeros(*x_emb.shape[:-1], expected - x_emb.shape[-1], device=x_emb.device)
            x_emb = torch.cat([x_emb, pad], dim=-1)

        x = torch.cat([x_cont, x_emb], dim=-1)         # (B, S, input_dim)
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])               # last timestep
        return self.classifier(out)


class LSTMDetectorMasked(LSTMDetector):
    """
    診斷用變體（不影響 LSTMDetector 本身，也不影響任何既有 checkpoint）。

    差異：不假設分類用的一定是固定第 S 個 timestep，而是依「真實（非
    padding）長度」取對應位置的 hidden state。padding 位置的判斷方式是
    x_cont 該 timestep 是否全為 0 —— 因為 TrafficSessionDataset 對 padding
    timestep 的 x_cont 固定填 0，且 StandardScaler 轉換後真實資料同時 4 個
    連續特徵剛好全為 0 的機率可忽略不計，不需要額外改動 Dataset 的回傳格式。
    """

    def forward(self, x_cont: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        x_emb = self._embed_cat(x_cat)
        expected = self.cfg.embed_total_dim
        if x_emb.shape[-1] < expected:
            pad = torch.zeros(*x_emb.shape[:-1], expected - x_emb.shape[-1], device=x_emb.device)
            x_emb = torch.cat([x_emb, pad], dim=-1)

        x = torch.cat([x_cont, x_emb], dim=-1)          # (B, S, input_dim)
        out, _ = self.lstm(x)                            # (B, S, hidden)

        is_real = x_cont.abs().sum(dim=-1) > 1e-6         # (B, S) True = 真實 timestep
        lengths = is_real.sum(dim=1).clamp(min=1)         # (B,)
        last_idx = (lengths - 1).clamp(min=0)              # (B,)
        gathered = out[torch.arange(out.size(0), device=out.device), last_idx]  # (B, hidden)

        gathered = self.dropout(gathered)
        return self.classifier(gathered)
