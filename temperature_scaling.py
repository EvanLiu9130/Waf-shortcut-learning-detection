"""
Temperature Scaling — 事後機率校準。

用法：
    scaler = TemperatureScaler()
    scaler.fit(val_logits, val_labels)      # 在 val set 上最佳化 T
    cal_logits = scaler.scale(test_logits)  # 套用到 test set
    probs = torch.softmax(cal_logits, dim=-1)

原理：
    logits_cal = logits / T
    最佳化 T 使 val set 的 NLL 最小（等效於最大似然校準）。
    T > 1  → softmax 變軟（降低過度自信）
    T < 1  → softmax 變硬（較少用）

對 Direction D open-set detection 的作用：
    模型對 known/unknown 樣本都給出極高信心（0.99+）
    T scaling 將信心拉回 0.7-0.9 區間，讓兩者差距重新浮現，
    使 confidence threshold 可在更合理的位置區分 open-set。
"""
import logging
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class TemperatureScaler(nn.Module):

    def __init__(self, init_T: float = 1.5):
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor([init_T]))

    def scale(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature.clamp(min=0.01)

    def fit(self, val_logits: torch.Tensor, val_labels: torch.Tensor) -> "TemperatureScaler":
        """在驗證集上優化 T，最小化 NLL（Cross-Entropy）。"""
        self.cpu()
        val_logits = val_logits.cpu()
        val_labels = val_labels.cpu()

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.temperature], lr=0.01, max_iter=200)

        def step():
            optimizer.zero_grad()
            loss = criterion(self.scale(val_logits), val_labels)
            loss.backward()
            return loss

        optimizer.step(step)
        T = float(self.temperature.clamp(min=0.01).item())
        logger.info(f"Temperature Scaling: T = {T:.4f}")
        return self

    @torch.no_grad()
    def collect_val_logits(self, model, val_loader, cfg, is_gnn: bool = False):
        """從 val_loader 收集 logits 和 labels（用於 fit）。"""
        model.eval()
        all_logits, all_labels = [], []
        for batch in val_loader:
            if is_gnn:
                d = batch.to(cfg.device)
                logits = model(d.x_cont, d.x_cat, d.edge_index, d.batch)
                labels = d.y
            else:
                x_cont, x_cat, labels = [t.to(cfg.device) for t in batch]
                logits = model(x_cont, x_cat)
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())
        return torch.cat(all_logits), torch.cat(all_labels)
