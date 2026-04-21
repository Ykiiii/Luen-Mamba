from __future__ import annotations

import random
import time
import os
from typing import Dict, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

import src.components.module_LumbaBlock as LumbaBlock
from src.components.module_LumbaBlock import CircularArray
from src.utils.evaluateFunction import model_evaluate, val_all_fun

from .config import TrainConfig
from .model import SequenceLuenModel


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_luen_mamba(dataset, device: torch.device, config: TrainConfig, checkpoint_dir: str = "results/test", msg: str = "luen_mamba"):
    _set_seed(config.seed)
    os.makedirs(checkpoint_dir, exist_ok=True)

    model = SequenceLuenModel(
        input_dim=dataset.in_dim,
        output_dim=dataset.out_dim,
        length=dataset.length,
        batch_size=dataset.batch_size,
        model_dim=config.model_dim,
        state_dim=config.state_dim,
        conv_width=config.conv_width,
        expand_factor=config.expand_factor,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    history = pd.DataFrame(
        columns=[
            "mae_test",
            "mse_test",
            "r_squ_test",
            "cc_test",
            "mae_test_list",
            "mse_test_list",
            "r_squ_test_list",
            "cc_test_list",
            "nrmse_test_list",
        ]
    )

    LumbaBlock.grad_cb = CircularArray(len(dataset.train_loader))
    start_time, epoch_time = time.time(), 0

    for epoch in range(config.epochs):
        model.train()
        loss_value = torch.tensor(0.0, device=device)
        for batch_index, (x_batch, y_batch) in enumerate(dataset.train_loader):
            y_pred = model(x_batch, LumbaBlock.grad_cb[batch_index])
            loss = criterion(y_pred, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_value = loss.detach()

        model.eval()
        history, _ = model_evaluate(
            model,
            dataset.test_loader,
            loss_value,
            epoch,
            start_time,
            epoch_time,
            config.epochs,
            history,
            checkpoint_dir,
            msg,
        )

    return model, history


def evaluate_model(model: nn.Module, data_loader) -> Dict[str, Any]:
    mae, mse, r_squ, cc, y_pred = val_all_fun(model, data_loader)
    return {
        "mae": mae,
        "mse": mse,
        "r_squared": r_squ,
        "corrcoef": cc,
        "predictions": y_pred,
    }
