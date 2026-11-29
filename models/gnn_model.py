import torch
import torch.nn as nn
from torch_geometric.nn import SAGEConv, global_mean_pool


class GNNDetector(nn.Module):
    """
    GraphSAGE-based detector。
    輸入：節點連續特徵 (N, n_cont) + 節點類別特徵索引 (N, n_cat)
           邊索引 (2, E) + batch 向量 (N,)
    輸出：logits (num_graphs, num_classes)
    """

    def __init__(self, config, vocab_sizes: list[int]):
        super().__init__()
        self.cfg = config
        h = config.gnn_hidden

        self.embeddings = nn.ModuleList([
            nn.Embedding(vocab_size + 1, embed_dim, padding_idx=0)
            for vocab_size, embed_dim in zip(vocab_sizes, config.embed_dims)
        ])

        node_feat_dim = config.n_cont + config.embed_total_dim
        self.input_proj = nn.Linear(node_feat_dim, h)
        self.conv1 = SAGEConv(h, h)
        self.conv2 = SAGEConv(h, h)
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Sequential(
            nn.Linear(h, h // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(h // 2, config.num_classes),
        )

    def _embed_cat(self, x_cat: torch.Tensor) -> torch.Tensor:
        # x_cat: (N, n_cat) → (N, embed_total_dim)
        n_cat = min(x_cat.shape[-1], len(self.embeddings))
        parts = [self.embeddings[i](x_cat[:, i]) for i in range(n_cat)]
        return torch.cat(parts, dim=-1)

    def forward(
        self,
        x_cont: torch.Tensor,
        x_cat: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        x_emb = self._embed_cat(x_cat)

        expected = self.cfg.embed_total_dim
        if x_emb.shape[-1] < expected:
            pad = torch.zeros(x_emb.shape[0], expected - x_emb.shape[-1], device=x_emb.device)
            x_emb = torch.cat([x_emb, pad], dim=-1)

        x = torch.cat([x_cont, x_emb], dim=-1)         # (N, node_feat_dim)
        x = torch.relu(self.input_proj(x))
        x = torch.relu(self.conv1(x, edge_index))
        x = self.dropout(x)
        x = torch.relu(self.conv2(x, edge_index))
        x = global_mean_pool(x, batch)                  # (num_graphs, h)
        return self.classifier(x)
