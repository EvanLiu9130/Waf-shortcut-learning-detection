"""
補跑 Transformer / GNN 的 5-fold Stratified CV，對稱化 Direction A 的驗證強度
（原本 run_validation.py 只跑 LSTM，理由是運算成本最低）。

每個模型跑完立刻寫檔（checkpoint），下一個模型的失敗不影響已完成的結果。

執行方式：
  python run_kfold_extra.py            # 依序跑 Transformer → GNN
  python run_kfold_extra.py Transformer # 只跑單一模型
  python run_kfold_extra.py GNN

輸出：
  outputs/validation/kfold_results_transformer.json
  outputs/validation/kfold_results_gnn.json
"""
import json
import logging
import sys
from pathlib import Path

from config import Config
from run_validation import load_raw_data, run_kfold, set_seed, OUT_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def run_one(model_name: str, df_raw) -> None:
    cfg = Config()
    cfg.owasp_path = "data/raw/owasp_v2.csv"
    cfg.attack_types = [t for t in cfg.attack_types if t != "XSS"]
    set_seed(cfg.seed)

    logger.info(f"\n{'#'*70}\n# STAGE START: {model_name} 5-fold CV\n{'#'*70}")
    result = run_kfold(df_raw, cfg, k=5, model_name=model_name)

    out_path = OUT_DIR / f"kfold_results_{model_name.lower()}.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"# STAGE DONE: {model_name} → {out_path}")
    for key in ["f1_macro", "attack_f1", "pr_auc", "mcc"]:
        m = result["metrics"][key]
        logger.info(f"#   {key}: {m['mean']:.4f} +/- {m['std']:.4f}")
    logger.info(f"{'#'*70}\n")


def main():
    models = sys.argv[1:] or ["Transformer", "GNN"]
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cfg0 = Config()
    cfg0.owasp_path = "data/raw/owasp_v2.csv"
    df_raw = load_raw_data(cfg0)

    for model_name in models:
        try:
            run_one(model_name, df_raw)
        except Exception:
            logger.exception(f"STAGE FAILED: {model_name} — 已儲存的結果不受影響，繼續下一個模型")


if __name__ == "__main__":
    main()
