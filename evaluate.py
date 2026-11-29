"""
評估指標計算（方向 A / B / C 共用）。
"""
import time
import torch
import numpy as np
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    average_precision_score, matthews_corrcoef,
    classification_report, confusion_matrix,
    precision_recall_curve,
)
from sklearn.preprocessing import label_binarize


def select_best_threshold(probs_pos: np.ndarray, y_bin: np.ndarray) -> tuple[float, dict]:
    """
    在給定的（validation）機率與二元標籤上，掃描 precision_recall_curve 回傳的
    所有候選門檻，挑選讓正類（attack）F1 最大的門檻。

    回傳 (best_threshold, info)，info 內含挑選時的 precision/recall/f1，供記錄用。
    threshold=0.5 為 argmax 的隱含預設值；此函式只在 validation split 上挑選，
    不觸碰 test set，因此挑出的門檻可直接套用到 test set 評估而不算資料洩漏。
    """
    precisions, recalls, thresholds = precision_recall_curve(y_bin, probs_pos)
    # precision_recall_curve 回傳長度 len(thresholds)+1 的 precision/recall，
    # 最後一點（precision=1, recall=0）沒有對應 threshold，故只取前 len(thresholds) 個。
    p, r = precisions[:-1], recalls[:-1]
    f1s = np.where((p + r) > 0, 2 * p * r / (p + r + 1e-12), 0.0)
    best_idx = int(np.argmax(f1s))
    best_threshold = float(thresholds[best_idx])
    info = {
        "threshold": best_threshold,
        "val_f1": float(f1s[best_idx]),
        "val_precision": float(p[best_idx]),
        "val_recall": float(r[best_idx]),
    }
    return best_threshold, info


def compute_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    label_names: list[str] | None = None,
    threshold: float | None = None,
) -> dict:
    probs = torch.softmax(logits, dim=-1).numpy()
    y = labels.numpy()

    if threshold is not None:
        if num_classes != 2:
            raise ValueError("threshold 覆寫僅支援二元分類（num_classes=2）")
        preds = (probs[:, 1] >= threshold).astype(np.int64)
    else:
        preds = logits.argmax(dim=-1).numpy()

    f1        = f1_score(y, preds, average="macro", zero_division=0)
    precision = precision_score(y, preds, average="macro", zero_division=0)
    recall    = recall_score(y, preds, average="macro", zero_division=0)
    mcc       = float(matthews_corrcoef(y, preds))

    # Binary Attack F1: 0=NORMAL (negative), 1=any attack (positive)
    y_bin_atk    = (y    != 0).astype(int)
    pred_bin_atk = (preds != 0).astype(int)
    attack_f1    = float(f1_score(y_bin_atk, pred_bin_atk, pos_label=1, zero_division=0))

    # Binary Attack FNR = FN / (FN + TP)：攻擊樣本被誤判成 NORMAL 而放過的比例
    tn, fp, fn, tp = confusion_matrix(y_bin_atk, pred_bin_atk, labels=[0, 1]).ravel()
    attack_fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    # PR-AUC (OvR macro)：在類別不平衡時比 ROC-AUC 更能反映少數類表現
    present = sorted(np.unique(y).tolist())
    try:
        if len(present) == 2:
            pr_auc = float(average_precision_score(y, probs[:, present[1]]))
        elif len(present) > 2:
            y_bin = label_binarize(y, classes=present)
            probs_sub = probs[:, present]
            pr_auc = float(average_precision_score(y_bin, probs_sub, average="macro"))
        else:
            pr_auc = 0.0
    except ValueError:
        pr_auc = 0.0

    result = {
        "f1_macro":   f1,
        "attack_f1":  attack_f1,   # binary: NORMAL=neg, any attack=pos
        "attack_fnr": attack_fnr,  # binary: attacks misclassified as NORMAL
        "precision":  precision,
        "recall":     recall,
        "pr_auc":     pr_auc,
        "mcc":        mcc,
        "threshold":  threshold if threshold is not None else 0.5,
    }

    if label_names:
        all_ids = list(range(len(label_names)))
        report_dict = classification_report(
            y, preds, labels=all_ids, target_names=label_names,
            zero_division=0, output_dict=True,
        )
        result["f1_per_class"] = {
            name: round(report_dict[name]["f1-score"], 4)
            for name in label_names
            if name in report_dict
        }
        result["report"] = classification_report(
            y, preds, labels=all_ids, target_names=label_names, zero_division=0
        )

    return result


def measure_inference_time(
    model: torch.nn.Module,
    loader,
    config,
    is_gnn: bool = False,
    n_warmup: int = 5,
) -> float:
    """Returns average inference time in ms per request."""
    model.eval()
    device = config.device
    times = []
    total_samples = 0

    with torch.no_grad():
        for i, batch in enumerate(loader):
            if is_gnn:
                data = batch.to(device)
                if i < n_warmup:
                    model(data.x_cont, data.x_cat, data.edge_index, data.batch)
                    continue
                t0 = time.perf_counter()
                model(data.x_cont, data.x_cat, data.edge_index, data.batch)
                times.append(time.perf_counter() - t0)
                total_samples += data.num_graphs
            else:
                x_cont, x_cat, _ = [t.to(device) for t in batch]
                if i < n_warmup:
                    model(x_cont, x_cat)
                    continue
                t0 = time.perf_counter()
                model(x_cont, x_cat)
                times.append(time.perf_counter() - t0)
                total_samples += x_cont.size(0)

    total_time_ms = sum(times) * 1000
    return total_time_ms / max(total_samples, 1)


def compare_standard_robust(std: dict, robust: dict) -> dict:
    return {
        "standard_f1":        std["f1_macro"],
        "robust_f1":          robust["f1_macro"],
        "delta_f1":           std["f1_macro"] - robust["f1_macro"],
        "standard_attack_f1": std.get("attack_f1", 0.0),
        "robust_attack_f1":   robust.get("attack_f1", 0.0),
        "delta_attack_f1":    std.get("attack_f1", 0.0) - robust.get("attack_f1", 0.0),
        "standard_pr_auc":    std.get("pr_auc", 0.0),
        "robust_pr_auc":      robust.get("pr_auc", 0.0),
        "delta_pr_auc":       std.get("pr_auc", 0.0) - robust.get("pr_auc", 0.0),
    }
