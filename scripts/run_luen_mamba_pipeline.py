from __future__ import annotations

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from luen_mamba.config import DataConfig, TrainConfig
from luen_mamba.data import build_dataset_from_paths
from luen_mamba.plotting import plot_loss_curve, plot_predictions
from luen_mamba.trainer import evaluate_model, train_luen_mamba


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="End-to-end Luen-Mamba pipeline")
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--data", nargs="+", required=True, help="Data path prefixes, e.g. datas/.../yk_exp_250116_19")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--save-dir", type=str, default="results/luen_mamba")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(args.save_dir, exist_ok=True)

    data_cfg = DataConfig(batch_size=args.batch_size)
    train_cfg = TrainConfig(epochs=args.epochs, lr=args.lr)

    dataset = build_dataset_from_paths(args.data, device=device, config=data_cfg)

    model, history = train_luen_mamba(
        dataset=dataset,
        device=device,
        config=train_cfg,
        checkpoint_dir=args.save_dir,
        msg="luen_mamba_pipeline",
    )

    metrics = evaluate_model(model, dataset.test_loader)
    print({k: v for k, v in metrics.items() if k != "predictions"})

    with torch.no_grad():
        y_true = dataset.y_test_tensor.detach().cpu().numpy()
        y_pred = metrics["predictions"].detach().cpu().numpy()

    mse_curve = history["mse_test"].astype(float).tolist()
    plot_loss_curve(mse_curve, save_path=os.path.join(args.save_dir, "mse_curve.png"))
    plot_predictions(y_true, y_pred, channel=0, save_path=os.path.join(args.save_dir, "prediction_ch0.png"))
    plt.close("all")


if __name__ == "__main__":
    main()
