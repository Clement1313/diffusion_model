from dataclasses import dataclass


@dataclass
class Config:
    data_dir: str = "data"
    runs_dir: str = "runs"
    img_size: int = 16
    batch_size: int = 128
    epochs: int = 20
    lr: float = 1e-3
    T: int = 1000
    seed: int = 42
    sample_every: int = 1
    overfit_steps: int = 0
