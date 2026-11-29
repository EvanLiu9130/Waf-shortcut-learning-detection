"""
run_direction_d_temp_lowerbound.py — Temperature Scaling with T lower-bounded at 0.5
（TODO_v5審稿問題_2026-08-28.md §B1 第三項行動：校準時對 T 設下界重跑）

背景：
  Discussion（P59）目前解釋 GNN 的開放集 AUROC 從 0.9547 崩潰到 0.5103，是因為校準
  目標把 T 推到數值下界（原本 TemperatureScaler.scale() 用 clamp(min=0.01)）。在
  T→0.01 這種極端值下，softmax(z/T) 在浮點精度下會讓幾乎所有樣本的信心值都飽和到
  接近 1.0，使原本仍然「理論上單調」的變換在數值上不再保留排序資訊，AUROC 因此崩潰。

  本腳本驗證這個機制解釋：把 T 的下界從 0.01 提高到 0.5（不准校準器把 T 推得那麼
  極端），看 GNN 的開放集 AUROC 是否回穩到接近未校準的 0.9547，藉此確認「AUROC 崩潰
  是校準參數選得太極端」，而不是「GNN 架構本身在開放集偵測上無法討論」。

做法：
  完全重用 run_eval_v2.py 既有的機器（prepare_data / prepare_data_direction_d /
  make_seq_loaders / make_gnn_loaders / MODELS），載入與主結果相同的 Direction D
  checkpoint（outputs/fixed/D_{LSTM,Transformer,GNN}_best.pt）與相同資料切分
  （seed=42），只把 TemperatureScaler 換成下界 0.5 的版本（不修改 temperature_scaling.py
  本身，避免影響其他呼叫它的腳本），其餘校準/評估邏輯（best-threshold 搜尋、
  FPR/FNR、AUROC 計算）逐行比照 run_eval_v2.eval_direction_d_calibrated()。

不修改任何既有結果檔案（outputs/fixed/、outputs/fixed_v2/ 一律不觸碰）。

輸出：
  outputs/validation/temp_lowerbound_05/results_D_temp_lowerbound.json
  outputs/validation/temp_lowerbound_05/temp_lowerbound_summary.md

用法：
  "/c/Users/user/rtx5060_env/Scripts/python.exe" run_direction_d_temp_lowerbound.py
"""
import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from config import Config
from evaluate import compute_metrics
from models import LSTMDetector, GNNDetector, TransformerDetector
from temperature_scaling import TemperatureScaler
from run_eval_v2 import (
    prepare_data, prepare_data_direction_d, make_seq_loaders, make_gnn_loaders,
    set_seed, MODELS,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

OUT_DIR = Path("outputs/validation/temp_lowerbound_05")
MIN_T = 0.5

# 既有主結果（無下界，T 下界=0.01），僅供最後對照輸出，不參與計算
MAIN_RESULT_D = Path("outputs/fixed_v2/results_D.json")


class TemperatureScalerBounded(TemperatureScaler):
    """跟 TemperatureScaler 完全相同的最佳化流程，只把 clamp 下界從 0.01 改成 min_T。"""

    def __init__(self, init_T: float = 1.5, min_T: float = MIN_T):
        super().__init__(init_T=init_T)
        self.min_T = min_T

    def scale(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature.clamp(min=self.min_T)

    def fit(self, val_logits: torch.Tensor, val_labels: torch.Tensor) -> "TemperatureScalerBounded":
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
        T = float(self.temperature.clamp(min=self.min_T).item())
        logger.info(f"Temperature Scaling (T >= {self.min_T}): T = {T:.4f}")
        return self


def eval_direction_d_bounded(df_train_d, df_val_d, df_test_d, cfg, vocab_sizes) -> dict:
    known_ids = np.array([cfg.label2id[t] for t in cfg.dir_d_train_types])
    open_ids = np.array([cfg.label2id[t] for t in cfg.dir_d_open_types])
    results = {}

    for name in MODELS:
        is_gnn = (name == "GNN")
        ckpt = Path("outputs/fixed") / f"D_{name}_best.pt"
        if not ckpt.exists():
            logger.warning(f"找不到 {ckpt}，跳過")
            continue

        if name == "LSTM":
            model = LSTMDetector(cfg, vocab_sizes)
        elif name == "Transformer":
            model = TransformerDetector(cfg, vocab_sizes)
        else:
            model = GNNDetector(cfg, vocab_sizes)

        model.load_state_dict(torch.load(ckpt, map_location=cfg.device))
        model.to(cfg.device)
        model.eval()

        if is_gnn:
            _, val_l, test_l = make_gnn_loaders(df_train_d, df_val_d, df_test_d, cfg)
        else:
            _, val_l, test_l = make_seq_loaders(df_train_d, df_val_d, df_test_d, cfg)

        scaler = TemperatureScalerBounded(min_T=MIN_T)
        val_logits, val_labels = scaler.collect_val_logits(model, val_l, cfg, is_gnn=is_gnn)
        scaler.fit(val_logits, val_labels)
        T = float(scaler.temperature.clamp(min=MIN_T).item())

        all_logits, all_labels = [], []
        with torch.no_grad():
            for batch in test_l:
                if is_gnn:
                    d = batch.to(cfg.device)
                    logits = model(d.x_cont, d.x_cat, d.edge_index, d.batch)
                    labels = d.y
                else:
                    x_cont, x_cat, labels = [t.to(cfg.device) for t in batch]
                    logits = model(x_cont, x_cat)
                all_logits.append(scaler.scale(logits.cpu()))
                all_labels.append(labels.cpu())

        all_logits = torch.cat(all_logits)
        all_labels = torch.cat(all_labels).numpy()
        confidence = torch.softmax(all_logits, dim=-1).max(dim=-1).values.numpy()

        mask_known = np.isin(all_labels, known_ids)
        mask_open = np.isin(all_labels, open_ids)

        closed_f1 = compute_metrics(
            all_logits[mask_known], torch.tensor(all_labels[mask_known]), cfg.num_classes
        )["f1_macro"] if mask_known.any() else 0.0

        mask_eval = mask_known | mask_open
        try:
            binary = mask_open[mask_eval].astype(int)
            auroc = float(roc_auc_score(binary, 1.0 - confidence[mask_eval]))
        except ValueError:
            auroc = 0.0

        thresholds = np.linspace(0.3, 0.99, 50)
        fpr_list, fnr_list = [], []
        for thr in thresholds:
            rejected = confidence < thr
            fpr = float(rejected[mask_known].mean()) if mask_known.any() else 0.0
            fnr = float((~rejected[mask_open]).mean()) if mask_open.any() else 0.0
            fpr_list.append(fpr)
            fnr_list.append(fnr)

        best_idx = int(np.argmin(np.array(fpr_list) + np.array(fnr_list)))

        results[name] = {
            "temperature": T,
            "closed_set_f1": closed_f1,
            "open_set_auroc": auroc,
            "best_threshold": float(thresholds[best_idx]),
            "best_fpr": fpr_list[best_idx],
            "best_fnr": fnr_list[best_idx],
        }
        logger.info(
            f"[D-bounded/{name}] T={T:.3f}  ClosedF1={closed_f1:.4f}  AUROC={auroc:.4f}  "
            f"thr={thresholds[best_idx]:.3f}  FPR={fpr_list[best_idx]:.3f}  FNR={fnr_list[best_idx]:.3f}"
        )

    return results


def render_summary_md(bounded: dict) -> str:
    main_d = {}
    if MAIN_RESULT_D.exists():
        main_d = json.loads(MAIN_RESULT_D.read_text(encoding="utf-8")).get("D", {})

    lines = [
        "# Temperature Scaling with T >= 0.5 — Direction D Recalibration (2026-08-28)",
        "",
        "> 生成自 `run_direction_d_temp_lowerbound.py`。回應 B1（溫度縮放/AUROC 自相矛盾）",
        "> 第三項行動：把 T 的下界從 0.01 提高到 0.5，驗證 GNN 開放集 AUROC 崩潰是否是",
        "> 校準參數被推到數值極端造成，而非架構本身無法討論開放集偵測。",
        "",
        "| 模型 | T (無下界，主結果) | AUROC (無下界) | T (下界 0.5) | AUROC (下界 0.5) | 未校準 AUROC (Discussion 已知) |",
        "|---|---|---|---|---|---|",
    ]
    uncalibrated = {"LSTM": 0.9917, "Transformer": None, "GNN": 0.9547}
    for name in MODELS:
        m = main_d.get(name, {})
        b = bounded.get(name, {})
        lines.append(
            f"| {name} | {m.get('temperature', 'N/A')} | {m.get('open_set_auroc', 'N/A')} "
            f"| {b.get('temperature', 'N/A')} | {b.get('open_set_auroc', 'N/A')} "
            f"| {uncalibrated.get(name, 'N/A')} |"
        )

    lines += [
        "",
        "## 解讀（依實際數字填寫，先看數字再判斷方向）",
        "",
        "- 若 GNN 在 T>=0.5 下界下，AUROC 從 0.5103 回升到接近未校準的 0.9547，證實",
        "  Discussion 的機制解釋（T 被推到極端值 0.01 才是 AUROC 崩潰的直接原因）成立，",
        "  且可以把這個下界版本的 T/FPR/FNR 也一併寫入論文，展示「校準本身可以修正」。",
        "- 若 AUROC 仍然偏低，代表除了 T 極端化之外還有其他因素導致 GNN 信心分布本身",
        "  就難以校準，需要重新檢視 Discussion 的因果解釋是否需要更保守的措辭。",
        "- 這個下界版本犧牲了 FNR（因為 T 不能再壓到最低，校準對 FNR 的改善幅度會比",
        "  主結果小），這是預期中的 trade-off，不代表下界版本「更好」，只是用來診斷",
        "  AUROC 崩潰的真正機制。",
        "",
        "本檔案不含最終結論判斷——請先核對實際數字再寫入論文。",
    ]
    return "\n".join(lines)


def main():
    cfg = Config()
    cfg.owasp_path = "data/raw/owasp_v2.csv"
    cfg.output_dir = "outputs/validation"

    set_seed(cfg.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading data (Direction A split, to fit the shared preprocessor)...")
    _, _, _, prep = prepare_data(cfg)
    vocab_sizes = prep.vocab_sizes()
    cfg.vocab_sizes = vocab_sizes

    logger.info("Loading Direction D split...")
    df_train_d, df_val_d, df_test_d = prepare_data_direction_d(cfg, prep)

    bounded = eval_direction_d_bounded(df_train_d, df_val_d, df_test_d, cfg, vocab_sizes)

    out_json = OUT_DIR / "results_D_temp_lowerbound.json"
    out_json.write_text(json.dumps({"D_temp_lowerbound_0.5": bounded}, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"-> {out_json}")

    md = render_summary_md(bounded)
    (OUT_DIR / "temp_lowerbound_summary.md").write_text(md, encoding="utf-8")
    logger.info(f"-> {OUT_DIR / 'temp_lowerbound_summary.md'}")

    logger.info("\n" + "=" * 60)
    logger.info("Temperature lower-bound (T>=0.5) recalibration complete.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
