"""
方向 C — 對抗樣本魯棒性

【威脅模型定義（Threat Model）】

  本實驗覆蓋兩類攻擊者能力邊界：

  (A) 白箱攻擊（White-box Attack）—— 學術完整性
      假設：攻擊者完整取得模型架構、權重、梯度（不切實際，僅為學術最壞情況）
      可修改欄位：連續特徵（url_depth, query_string_len, inter_request_time）
                  類別特徵（user_agent, referrer）
      攻擊手法：FGSM（一步梯度符號）、PGD（多步投影梯度下降）、HotFlip（embedding 梯度替換）
      限制說明：HotFlip 源自 NLP 領域字符替換攻擊（Ebrahimi et al., 2018）。
                在 L7 加密流量場景，攻擊者無法取得邊緣節點的模型梯度，
                因此白箱攻擊僅代表理論上界，不反映真實 WAF 繞過難度。

  (B) 黑箱攻擊（Black-box Attack）—— 實戰相關性
      假設：攻擊者僅知道 HTTP 協定規範，不知道模型內部結構
      可修改欄位：user_agent（隨機選取合法 UA 字串）、referrer（加入偽造來源）
                  query_string_len（URL 編碼填充）、inter_request_time（請求時序擾動）
      攻擊手法：隨機 token 替換（black-box categorical）、連續特徵高斯雜訊
      優點：此類攻擊對應真實 WAF 繞過場景，如大小寫混淆、URL 編碼變體、
            偽造 User-Agent、Referrer 竄改。是資安實務中更具參考價值的評估指標。

Step 1  使用方向 A 訓練好的模型（由 run_experiments.py 傳入）
Step 2  白箱攻擊（FGSM / PGD + HotFlip）
Step 3  黑箱攻擊（隨機 token 替換 + 高斯雜訊）
Step 4  記錄 Standard F1 vs Robust F1，計算 ΔF1（分白箱/黑箱）
Step 5  對抗訓練（使用 PGD 增強），重新評估 Robust F1
Step 6  記錄恢復量
"""
import logging

import torch
import torch.nn as nn

from evaluate import compute_metrics, compare_standard_robust
from train import EarlyStopping, Trainer

logger = logging.getLogger(__name__)


# ─── 連續特徵擾動遮罩 ─────────────────────────────────────────────────────────

def _perturb_mask(config, device: torch.device) -> torch.Tensor:
    """shape (n_cont,)：允許擾動的維度為 1，其餘為 0。"""
    mask = torch.zeros(config.n_cont, device=device)
    for i in config.perturb_indices:
        mask[i] = 1.0
    return mask


# ─── 類別特徵 HotFlip 攻擊 ────────────────────────────────────────────────────

def _hotflip_from_grads(embeddings: nn.ModuleList, x_cat: torch.Tensor) -> torch.Tensor:
    """
    共用邏輯：利用 embedding weight 梯度計算 HotFlip 替換 token。
    一階近似：r* = argmax_r  W[r] · grad_w[current_token]
    x_cat: (..., n_cat) — LSTM/TF 為 (B, S, n_cat)，GNN 為 (N, n_cat)
    """
    x_cat_adv = x_cat.clone()
    with torch.no_grad():
        for i, emb in enumerate(embeddings):
            grad_w = emb.weight.grad   # (V+1, D)
            if grad_w is None:
                continue
            W = emb.weight             # (V+1, D)
            current_idx = x_cat[..., i]           # (...,)
            g_t = grad_w[current_idx]             # (..., D) — 當前 token 的梯度近似
            scores = torch.matmul(g_t, W.T)       # (..., V+1)
            scores[..., 0] = -float('inf')        # 排除 padding idx=0
            x_cat_adv[..., i] = scores.argmax(dim=-1)
    return x_cat_adv


def perturb_cat_hotflip(
    model: nn.Module,
    x_cont: torch.Tensor,
    x_cat: torch.Tensor,
    labels: torch.Tensor,
    config,
) -> torch.Tensor:
    """
    HotFlip 類別攻擊（LSTM / Transformer）。
    對每個類別 token 找使 loss 最大化的詞彙替換。
    回傳 x_cat_adv，形狀與 x_cat 相同。
    """
    for emb in model.embeddings:
        if emb.weight.grad is not None:
            emb.weight.grad.zero_()
        emb.weight.requires_grad_(True)

    was_training = model.training
    model.train()
    loss = nn.CrossEntropyLoss()(model(x_cont.detach(), x_cat), labels)
    loss.backward()
    model.train(was_training)

    x_cat_adv = _hotflip_from_grads(model.embeddings, x_cat)

    for emb in model.embeddings:
        emb.weight.grad = None
        emb.weight.requires_grad_(False)

    return x_cat_adv


def perturb_cat_hotflip_gnn(model: nn.Module, data, config) -> torch.Tensor:
    """HotFlip 類別攻擊（GNN）。回傳 x_cat_adv。"""
    for emb in model.embeddings:
        if emb.weight.grad is not None:
            emb.weight.grad.zero_()
        emb.weight.requires_grad_(True)

    was_training = model.training
    model.train()
    loss = nn.CrossEntropyLoss()(
        model(data.x_cont.detach(), data.x_cat, data.edge_index, data.batch), data.y
    )
    loss.backward()
    model.train(was_training)

    x_cat_adv = _hotflip_from_grads(model.embeddings, data.x_cat)

    for emb in model.embeddings:
        emb.weight.grad = None
        emb.weight.requires_grad_(False)

    return x_cat_adv


# ─── FGSM ────────────────────────────────────────────────────────────────────

def fgsm(
    model: nn.Module,
    x_cont: torch.Tensor,
    x_cat: torch.Tensor,
    labels: torch.Tensor,
    config,
) -> tuple:
    """
    FGSM 攻擊（LSTM / Transformer）。
    類別特徵：HotFlip；連續特徵：FGSM 梯度符號。
    回傳 (x_cont_adv, x_cat_adv)。
    """
    # Step A：HotFlip 決定最佳類別替換
    x_cat_adv = perturb_cat_hotflip(model, x_cont, x_cat, labels, config)

    # Step B：FGSM 連續擾動（固定 x_cat_adv）
    mask = _perturb_mask(config, x_cont.device).view(1, 1, -1)
    x_adv = x_cont.clone().detach().requires_grad_(True)

    was_training = model.training
    model.train()
    loss = nn.CrossEntropyLoss()(model(x_adv, x_cat_adv), labels)
    loss.backward()
    model.train(was_training)

    with torch.no_grad():
        x_cont_adv = x_cont + config.fgsm_eps * x_adv.grad.sign() * mask
    return x_cont_adv.detach(), x_cat_adv


def fgsm_gnn(model: nn.Module, data, config) -> tuple:
    """FGSM 攻擊（GNN）。回傳 (x_cont_adv, x_cat_adv)。"""
    x_cat_adv = perturb_cat_hotflip_gnn(model, data, config)

    mask = _perturb_mask(config, data.x_cont.device).view(1, -1)
    x_adv = data.x_cont.clone().detach().requires_grad_(True)

    was_training = model.training
    model.train()
    loss = nn.CrossEntropyLoss()(
        model(x_adv, x_cat_adv, data.edge_index, data.batch), data.y
    )
    loss.backward()
    model.train(was_training)

    with torch.no_grad():
        x_cont_adv = data.x_cont + config.fgsm_eps * x_adv.grad.sign() * mask
    return x_cont_adv.detach(), x_cat_adv


# ─── PGD ─────────────────────────────────────────────────────────────────────

def pgd(
    model: nn.Module,
    x_cont: torch.Tensor,
    x_cat: torch.Tensor,
    labels: torch.Tensor,
    config,
) -> tuple:
    """
    PGD 攻擊（LSTM / Transformer）。
    類別特徵：HotFlip（攻擊開始前計算一次，固定於 PGD 迭代中）。
    回傳 (x_cont_adv, x_cat_adv)。
    """
    # Step A：HotFlip 決定最佳類別替換（固定，不隨 PGD 迭代更新）
    x_cat_adv = perturb_cat_hotflip(model, x_cont, x_cat, labels, config)

    # Step B：PGD 連續擾動
    eps, alpha = config.pgd_eps, config.pgd_alpha
    mask = _perturb_mask(config, x_cont.device).view(1, 1, -1)

    delta = (torch.rand_like(x_cont) * 2 * eps - eps) * mask
    delta = delta.detach().requires_grad_(True)

    was_training = model.training
    model.train()
    for _ in range(config.pgd_steps):
        loss = nn.CrossEntropyLoss()(model(x_cont + delta, x_cat_adv), labels)
        loss.backward()
        with torch.no_grad():
            delta.data = (delta.data + alpha * delta.grad.sign() * mask).clamp(-eps, eps) * mask
        delta.grad.zero_()
    model.train(was_training)

    return (x_cont + delta).detach(), x_cat_adv


def pgd_gnn(model: nn.Module, data, config) -> tuple:
    """PGD 攻擊（GNN）。回傳 (x_cont_adv, x_cat_adv)。"""
    x_cat_adv = perturb_cat_hotflip_gnn(model, data, config)

    eps, alpha = config.pgd_eps, config.pgd_alpha
    mask = _perturb_mask(config, data.x_cont.device).view(1, -1)

    delta = (torch.rand_like(data.x_cont) * 2 * eps - eps) * mask
    delta = delta.detach().requires_grad_(True)

    was_training = model.training
    model.train()
    for _ in range(config.pgd_steps):
        loss = nn.CrossEntropyLoss()(
            model(data.x_cont + delta, x_cat_adv, data.edge_index, data.batch), data.y
        )
        loss.backward()
        with torch.no_grad():
            delta.data = (delta.data + alpha * delta.grad.sign() * mask).clamp(-eps, eps) * mask
        delta.grad.zero_()
    model.train(was_training)

    return (data.x_cont + delta).detach(), x_cat_adv


# ─── 評估 ────────────────────────────────────────────────────────────────────

# ─── 黑箱攻擊（Black-box） ────────────────────────────────────────────────────

def perturb_blackbox_cat(
    x_cat: torch.Tensor,
    vocab_sizes: list[int],
    perturb_rate: float = 0.3,
    seed: int | None = None,
) -> torch.Tensor:
    """
    黑箱類別特徵擾動：以 perturb_rate 機率隨機替換每個 token。
    模擬攻擊者在不知模型參數的情況下，隨機替換 User-Agent / Referrer。
    vocab_sizes: 每個類別特徵的詞彙大小（對應 config.vocab_sizes）。
    """
    rng = torch.Generator()
    if seed is not None:
        rng.manual_seed(seed)

    x_adv = x_cat.clone()
    for i, vsize in enumerate(vocab_sizes):
        if vsize <= 1:
            continue
        mask = (torch.rand(x_cat.shape[:-1], generator=rng) < perturb_rate).to(x_cat.device)
        random_tokens = torch.randint(1, vsize, x_cat.shape[:-1], generator=rng).to(x_cat.device)
        x_adv[..., i] = torch.where(mask, random_tokens, x_cat[..., i])
    return x_adv


def perturb_blackbox_cont(
    x_cont: torch.Tensor,
    perturb_indices: list[int],
    noise_std: float = 0.3,
    seed: int | None = None,
) -> torch.Tensor:
    """
    黑箱連續特徵擾動：對允許欄位加入高斯雜訊。
    模擬攻擊者透過 URL 編碼填充、請求時序抖動規避偵測。
    """
    rng = torch.Generator()
    if seed is not None:
        rng.manual_seed(seed)

    x_adv = x_cont.clone()
    for i in perturb_indices:
        noise = (torch.randn(x_cont.shape[:-1], generator=rng) * noise_std).to(x_cont.device)
        x_adv[..., i] = x_cont[..., i] + noise
    return x_adv


@torch.no_grad()
def evaluate_blackbox(
    model: nn.Module,
    loader,
    config,
    is_gnn: bool = False,
    perturb_rate: float = 0.3,
    noise_std: float = 0.3,
) -> dict:
    """黑箱擾動評估（無梯度，純推論）。"""
    model.eval()
    all_logits, all_labels = [], []

    for batch in loader:
        if is_gnn:
            d = batch.to(config.device)
            x_cat_adv = perturb_blackbox_cat(
                d.x_cat, config.vocab_sizes, perturb_rate=perturb_rate
            ).to(config.device)
            x_cont_adv = perturb_blackbox_cont(
                d.x_cont, config.perturb_indices, noise_std=noise_std
            ).to(config.device)
            logits = model(x_cont_adv, x_cat_adv, d.edge_index, d.batch)
            labels = d.y
        else:
            x_cont, x_cat, labels = [t.to(config.device) for t in batch]
            x_cat_adv  = perturb_blackbox_cat(
                x_cat, config.vocab_sizes, perturb_rate=perturb_rate
            ).to(config.device)
            x_cont_adv = perturb_blackbox_cont(
                x_cont, config.perturb_indices, noise_std=noise_std
            ).to(config.device)
            logits = model(x_cont_adv, x_cat_adv)

        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())

    return compute_metrics(
        torch.cat(all_logits), torch.cat(all_labels),
        config.num_classes, label_names=config.attack_types,
    )


_ATTACK_FN  = {"fgsm": fgsm,     "pgd": pgd}
_ATTACK_GNN = {"fgsm": fgsm_gnn, "pgd": pgd_gnn}


@torch.no_grad()
def evaluate_standard(model: nn.Module, loader, config, is_gnn: bool = False) -> dict:
    model.eval()
    all_logits, all_labels = [], []
    for batch in loader:
        if is_gnn:
            d = batch.to(config.device)
            logits = model(d.x_cont, d.x_cat, d.edge_index, d.batch)
            labels = d.y
        else:
            x_cont, x_cat, labels = [t.to(config.device) for t in batch]
            logits = model(x_cont, x_cat)
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())
    return compute_metrics(
        torch.cat(all_logits), torch.cat(all_labels),
        config.num_classes, label_names=config.attack_types,
    )


def evaluate_robust(
    model: nn.Module, loader, config, attack: str = "pgd", is_gnn: bool = False
) -> dict:
    """對 loader 中的每個 batch 即時生成對抗樣本後評估。"""
    model.eval()
    attack_fn     = _ATTACK_FN[attack]
    attack_fn_gnn = _ATTACK_GNN[attack]
    all_logits, all_labels = [], []

    for batch in loader:
        if is_gnn:
            d = batch.to(config.device)
            x_cont_adv, x_cat_adv = attack_fn_gnn(model, d, config)
            with torch.no_grad():
                logits = model(x_cont_adv, x_cat_adv, d.edge_index, d.batch)
            labels = d.y
        else:
            x_cont, x_cat, labels = [t.to(config.device) for t in batch]
            x_cont_adv, x_cat_adv = attack_fn(model, x_cont, x_cat, labels, config)
            with torch.no_grad():
                logits = model(x_cont_adv, x_cat_adv)
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())

    return compute_metrics(
        torch.cat(all_logits), torch.cat(all_labels),
        config.num_classes, label_names=config.attack_types,
    )


# ─── 對抗訓練 ─────────────────────────────────────────────────────────────────

class AdversarialTrainer(Trainer):
    """
    繼承 Trainer，將 train_epoch 替換為：
      loss = (CE_clean + CE_adversarial) / 2
    使用 PGD + HotFlip 生成訓練期對抗樣本。
    """

    def __init__(self, model: nn.Module, config, model_name: str, is_gnn: bool = False):
        super().__init__(model, config, model_name, is_gnn)
        self.ckpt_path = self.ckpt_path.replace("_best.pt", "_adv_best.pt")
        self._atk     = pgd_gnn if is_gnn else pgd

    def train_epoch(self, loader) -> float:
        self.model.train()
        total = 0.0
        for batch in loader:
            self.optimizer.zero_grad()

            if self.is_gnn:
                d = batch.to(self.cfg.device)
                x_cont_adv, x_cat_adv = self._atk(self.model, d, self.cfg)
                logits_c = self.model(d.x_cont,   d.x_cat,   d.edge_index, d.batch)
                logits_a = self.model(x_cont_adv, x_cat_adv, d.edge_index, d.batch)
                labels   = d.y
            else:
                x_cont, x_cat, labels = [t.to(self.cfg.device) for t in batch]
                x_cont_adv, x_cat_adv = self._atk(self.model, x_cont, x_cat, labels, self.cfg)
                logits_c = self.model(x_cont,     x_cat)
                logits_a = self.model(x_cont_adv, x_cat_adv)

            loss = (self.criterion(logits_c, labels) + self.criterion(logits_a, labels)) / 2
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            total += loss.item()

        return total / len(loader)


# ─── 方向 C 完整流程 ──────────────────────────────────────────────────────────

def run_direction_c(
    model: nn.Module,
    train_loader,
    val_loader,
    test_loader,
    config,
    model_name: str,
    is_gnn: bool = False,
) -> dict:
    """
    輸入已訓練好的 model（方向 A），執行完整 C 流程並回傳結果字典。
    """
    logger.info(f"\n{'='*60}\nDirection C — {model_name}\n{'='*60}")
    results = {}

    # ── Step 2-3：白箱攻擊前評估 ─────────────────────────────────────────────
    std    = evaluate_standard(model, test_loader, config, is_gnn)
    fgsm_m = evaluate_robust(model, test_loader, config, attack="fgsm", is_gnn=is_gnn)
    pgd_m  = evaluate_robust(model, test_loader, config, attack="pgd",  is_gnn=is_gnn)

    # ── Step 3b：黑箱攻擊評估（無需梯度，更貼近實戰）──────────────────────────
    bb_m = evaluate_blackbox(model, test_loader, config, is_gnn=is_gnn,
                             perturb_rate=0.3, noise_std=0.3)

    results["before"] = {
        "standard":  std,
        "fgsm":      compare_standard_robust(std, fgsm_m),
        "pgd":       compare_standard_robust(std, pgd_m),
        "blackbox":  compare_standard_robust(std, bb_m),
    }
    logger.info(
        f"[{model_name}] Standard F1={std['f1_macro']:.4f}"
        f"  FGSM ΔF1={results['before']['fgsm']['delta_f1']:.4f}"
        f"  PGD  ΔF1={results['before']['pgd']['delta_f1']:.4f}"
        f"  BlackBox ΔF1={results['before']['blackbox']['delta_f1']:.4f}"
    )

    # ── Step 4：對抗訓練 ──────────────────────────────────────────────────────
    adv_trainer = AdversarialTrainer(model, config, model_name, is_gnn=is_gnn)
    adv_trainer.fit(train_loader, val_loader)

    # ── Step 5：攻擊後重新評估 ────────────────────────────────────────────────
    std_after = evaluate_standard(model, test_loader, config, is_gnn)
    pgd_after = evaluate_robust(model, test_loader, config, attack="pgd", is_gnn=is_gnn)

    results["after"] = {
        "standard": std_after,
        "pgd":      compare_standard_robust(std_after, pgd_after),
        "recovery": pgd_after["f1_macro"] - pgd_m["f1_macro"],
    }
    logger.info(
        f"[{model_name}] After adv training | PGD Robust F1={pgd_after['f1_macro']:.4f}"
        f"  Recovery={results['after']['recovery']:+.4f}"
    )
    return results
