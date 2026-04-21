from __future__ import annotations

from typing import List

import torch

from .config import DataConfig
from src.utils.makeTimeDomainData import MakeTimeDatasetMultiAction


def build_dataset_from_paths(file_paths: List[str], device: torch.device, config: DataConfig):
    if not file_paths:
        raise ValueError("file_paths must not be empty")

    # For one file, use classic split to keep both train/test non-empty.
    if len(file_paths) < 2:
        cv_mode = "classic"
        target_action = None
    else:
        cv_mode = "leave_one_out"
        target_action = 0

    return MakeTimeDatasetMultiAction(
        data_files=file_paths,
        device=device,
        batch_size=config.batch_size,
        ratio=config.ratio,
        mem_his_num=config.mem_his_num,
        skip_num=config.skip_num,
        noise_rate=config.noise_rate,
        noise_type=config.noise_type,
        cross_validation_mode=cv_mode,
        target_action=target_action,
        cutoff=config.cutoff,
        emg_factor=config.emg_factor,
        side=config.side,
    )
