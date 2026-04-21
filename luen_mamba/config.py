from dataclasses import dataclass


@dataclass
class DataConfig:
    batch_size: int = 512
    ratio: float = 0.7
    mem_his_num: int = 50
    skip_num: int = 1
    cutoff: float = 1.5
    emg_factor: int = 2
    side: str = "right"
    noise_rate: float = 0.0
    noise_type: str = "white"


@dataclass
class TrainConfig:
    epochs: int = 200
    lr: float = 1e-3
    weight_decay: float = 1e-5
    model_dim: int = 16
    state_dim: int = 16
    conv_width: int = 3
    expand_factor: int = 2
    seed: int = 6
