import numpy as np

from .model import FelixModel


class FelixTrainer:
    """Minimal trainer utility for the Felix model."""

    def __init__(self, model: FelixModel, lr: float = 1e-1) -> None:
        self.model = model
        self.lr = lr

    def train_step(self, x: np.ndarray, y: np.ndarray) -> float:
        return self.model.train_step(x, y, lr=self.lr)
