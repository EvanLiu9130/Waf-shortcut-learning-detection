"""
診斷用：GNN 對抗訓練後 Robust F1=0.0194 的根因（TODO §B3 附帶問題）。
不重新訓練，載入 outputs/fixed/GNN_adv_best.pt，比照 run_eval_v2.eval_direction_c
的做法在 PGD 攻擊下評估，印出完整 classification_report 看是不是預測坍縮到單一類別。
"""
import logging
import torch

from config import Config
from models import GNNDetector
from adversarial import evaluate_standard, evaluate_robust
from run_eval_v2 import prepare_data, make_gnn_loaders, set_seed

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main():
    cfg = Config()
    cfg.owasp_path = "data/raw/owasp_v2.csv"
    cfg.output_dir = "outputs/fixed"
    set_seed(cfg.seed)

    df_train, df_val, df_test, prep = prepare_data(cfg)
    vocab_sizes = prep.vocab_sizes()
    cfg.vocab_sizes = vocab_sizes

    _, _, test_l = make_gnn_loaders(df_train, df_val, df_test, cfg)

    model = GNNDetector(cfg, vocab_sizes)
    model.load_state_dict(torch.load("outputs/fixed/GNN_adv_best.pt", map_location=cfg.device))
    model.to(cfg.device)
    model.eval()

    std = evaluate_standard(model, test_l, cfg, is_gnn=True)
    logger.info(f"Adv-trained GNN, clean test: F1_macro={std['f1_macro']:.4f}")

    pgd = evaluate_robust(model, test_l, cfg, attack="pgd", is_gnn=True)
    logger.info(f"Adv-trained GNN, PGD test:   F1_macro={pgd['f1_macro']:.4f}")
    print("\n=== Classification report (PGD-perturbed test set, adv-trained GNN) ===")
    print(pgd["report"])
    print("\nPer-class F1:", pgd["f1_per_class"])


if __name__ == "__main__":
    main()
