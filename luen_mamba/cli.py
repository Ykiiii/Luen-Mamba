from __future__ import annotations

import argparse
import os

import torch

from src.utils.savers import create_unique_directory, save_result_df

from .config import DataConfig, TrainConfig
from .data import build_dataset_from_paths
from .trainer import evaluate_model, train_luen_mamba


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train/test Luen-Mamba based on module_LumbaBlock")
    parser.add_argument("--gpu", type=str, default="0")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--data", nargs="+", required=True, help="Data path prefixes, e.g. datas/.../sample")
    parser.add_argument("--save-dir", type=str, default="results")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_cfg = DataConfig(batch_size=args.batch_size)
    train_cfg = TrainConfig(epochs=args.epochs, lr=args.lr)

    dataset = build_dataset_from_paths(args.data, device=device, config=data_cfg)

    exp_dir = os.path.join(args.save_dir, "luen_mamba_experiment")
    os.makedirs(exp_dir, exist_ok=True)

    model, history = train_luen_mamba(
        dataset=dataset,
        device=device,
        config=train_cfg,
        checkpoint_dir=exp_dir,
        msg="luen_mamba_only",
    )

    metrics = evaluate_model(model, dataset.test_loader)
    save_result_df(history, exp_dir, msg=str(metrics), flie_name="luen_mamba_history")

    print("Final metrics:")
    print({k: v for k, v in metrics.items() if k != "predictions"})


if __name__ == "__main__":
    main()
