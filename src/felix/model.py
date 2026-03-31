from __future__ import annotations

import json
from dataclasses import asdict

import numpy as np

from .config import FelixConfig


class FelixModel:
    """A compact open-source language model (bigram neural baseline)."""

    def __init__(self, config: FelixConfig, seed: int = 42) -> None:
        self.config = config
        rng = np.random.default_rng(seed)
        self.weights = rng.normal(0, 0.02, size=(config.vocab_size, config.vocab_size)).astype(np.float32)

    def forward(self, idx: np.ndarray, targets: np.ndarray | None = None) -> tuple[np.ndarray, float | None]:
        logits = self.weights[idx]
        loss = None
        if targets is not None:
            probs = self._softmax(logits)
            pick = probs[np.arange(targets.shape[0])[:, None], np.arange(targets.shape[1])[None, :], targets]
            loss = float(-np.log(np.maximum(pick, 1e-12)).mean())
        return logits, loss

    def train_step(self, x: np.ndarray, y: np.ndarray, lr: float = 1e-1) -> float:
        logits = self.weights[x]
        probs = self._softmax(logits)

        grad = probs
        bsz, seq_len = y.shape
        grad[np.arange(bsz)[:, None], np.arange(seq_len)[None, :], y] -= 1.0
        grad /= (bsz * seq_len)

        dW = np.zeros_like(self.weights)
        flat_x = x.reshape(-1)
        flat_grad = grad.reshape(-1, self.config.vocab_size)
        np.add.at(dW, flat_x, flat_grad)

        self.weights -= lr * dW

        _, loss = self.forward(x, y)
        return float(loss or 0.0)

    def generate(self, idx: np.ndarray, max_new_tokens: int = 50, temperature: float = 1.0) -> np.ndarray:
        out = idx.copy()
        for _ in range(max_new_tokens):
            last_tokens = out[:, -1]
            logits = self.weights[last_tokens] / max(temperature, 1e-5)
            probs = self._softmax(logits)
            next_token = np.array([np.random.choice(self.config.vocab_size, p=p) for p in probs], dtype=np.int64)
            out = np.concatenate([out, next_token[:, None]], axis=1)
        return out

    def save(self, path: str) -> None:
        payload = {
            "config": asdict(self.config),
            "weights": self.weights.tolist(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: str) -> FelixModel:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        config = FelixConfig(**payload["config"])
        model = cls(config)
        model.weights = np.array(payload["weights"], dtype=np.float32)
        return model

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=-1, keepdims=True)
