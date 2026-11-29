"""
通用 Trainer：方向 A 訓練迴圈 + Early Stopping。
AdversarialTrainer（方向 C）繼承此類別。
"""
import logging
from pathlib import Path

import torch
import torch.nn as nn

from evaluate import compute_metrics

logger = logging.getLogger(__name__)


class EarlyStopping:
    def __init__(self, patience: int, ckpt_path: str):
        self.patience = patience
        self.path = ckpt_path
        self.best = None
        self.counter = 0

    def step(self, score: float, model: nn.Module) -> bool:
        """Returns True if training should stop."""
        if self.best is None or score > self.best:
            self.best = score
            torch.save(model.state_dict(), self.path)
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience

    def load_best(self, model: nn.Module) -> None:
        model.load_state_dict(torch.load(self.path, map_location="cpu"))


class Trainer:
    def __init__(self, model: nn.Module, config, model_name: str, is_gnn: bool = False):
        self.model = model.to(config.device)
        self.cfg = config
        self.model_name = model_name
        self.is_gnn = is_gnn
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        self.ckpt_path = str(Path(config.output_dir) / f"{model_name}_best.pt")

    # ── batch helpers ─────────────────────────────────────────────────────────

    def _forward(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        if self.is_gnn:
            data = batch.to(self.cfg.device)
            logits = self.model(data.x_cont, data.x_cat, data.edge_index, data.batch)
            return logits, data.y
        x_cont, x_cat, labels = [t.to(self.cfg.device) for t in batch]
        return self.model(x_cont, x_cat), labels

    # ── train / eval ──────────────────────────────────────────────────────────

    def train_epoch(self, loader) -> float:
        self.model.train()
        total = 0.0
        for batch in loader:
            self.optimizer.zero_grad()
            logits, labels = self._forward(batch)
            loss = self.criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            total += loss.item()
        return total / len(loader)

    @torch.no_grad()
    def eval_epoch(self, loader) -> dict:
        self.model.eval()
        all_logits, all_labels = [], []
        for batch in loader:
            logits, labels = self._forward(batch)
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())
        return compute_metrics(
            torch.cat(all_logits), torch.cat(all_labels), self.cfg.num_classes
        )

    # ── fit ───────────────────────────────────────────────────────────────────

    def fit(self, train_loader, val_loader) -> list[dict]:
        stopper = EarlyStopping(self.cfg.patience, self.ckpt_path)
        history = []

        for epoch in range(1, self.cfg.epochs + 1):
            loss = self.train_epoch(train_loader)
            val  = self.eval_epoch(val_loader)
            row  = {"epoch": epoch, "loss": loss, **val}
            history.append(row)
            logger.info(
                f"[{self.model_name}] Ep {epoch:03d} | loss={loss:.4f}"
                f" | val_f1={val['f1_macro']:.4f}"
            )
            if stopper.step(val["f1_macro"], self.model):
                logger.info(f"Early stop at epoch {epoch}")
                break

        stopper.load_best(self.model)
        return history
