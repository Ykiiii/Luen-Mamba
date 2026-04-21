from __future__ import annotations

import argparse
import os
import sys

import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from luen_mamba.config import DataConfig
from luen_mamba.data import build_dataset_from_paths
from luen_mamba.trainer import evaluate_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick test dataloader and baseline metrics")
    parser.add_argument("--data", nargs="+", required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = build_dataset_from_paths(
        file_paths=args.data,
        device=device,
        config=DataConfig(batch_size=args.batch_size),
    )

    # Baseline zero predictor for pipeline sanity check.
    class ZeroModel(torch.nn.Module):
        def forward(self, x):
            return torch.zeros((x.size(0), dataset.out_dim), device=x.device)

    metrics = evaluate_model(ZeroModel().to(device), dataset.test_loader)
    print({k: v for k, v in metrics.items() if k != "predictions"})


if __name__ == "__main__":
    main()
