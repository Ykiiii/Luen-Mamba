from __future__ import annotations

from typing import Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np


def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray, channel: int = 0, save_path: Optional[str] = None):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(y_true[:, channel], label="true", alpha=0.8)
    ax.plot(y_pred[:, channel], label="pred", alpha=0.8)
    ax.set_xlabel("step")
    ax.set_ylabel("value")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, ax


def plot_loss_curve(values: Iterable[float], save_path: Optional[str] = None):
    values = list(values)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(np.arange(1, len(values) + 1), values, color="tab:blue")
    ax.set_xlabel("epoch")
    ax.set_ylabel("mse")
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig, ax
