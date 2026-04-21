from __future__ import annotations

import torch
import torch.nn as nn

from src.components.module_LumbaBlock import KamBlock


class SequenceLuenModel(nn.Module):
    """Minimal Luen-Mamba regressor based on module_LumbaBlock.KamBlock."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        length: int,
        batch_size: int,
        model_dim: int = 16,
        state_dim: int = 16,
        conv_width: int = 3,
        expand_factor: int = 2,
    ):
        super().__init__()
        self.fc_in = nn.Linear(input_dim, model_dim)
        self.kam = KamBlock(
            model_dim=model_dim,
            state_dim=state_dim,
            batch_size=batch_size,
            conv_width=conv_width,
            expand_factor=expand_factor,
        )
        self.norm = nn.BatchNorm1d(model_dim * length)
        self.fc_out = nn.Linear(model_dim * length, output_dim)

    def forward(self, x, loss_mem=None):
        x = self.fc_in(x)
        x = self.kam(x, loss_mem)
        x = x.reshape(x.size(0), -1)
        x = self.norm(x)
        return self.fc_out(x)
