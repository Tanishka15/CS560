"""Utility functions and model definitions for the ADADELTA project."""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int) -> None:
    """Set deterministic random seeds for NumPy and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)


class MLP(nn.Module):
    """Three-layer MLP scaled for sklearn digits by default.

    Paper architecture for MNIST: 784 -> 500 -> 300 -> 10
    Default here for digits:        64 -> 256 -> 128 -> 10
    """

    def __init__(
        self,
        input_dim: int = 64,
        h1: int = 256,
        h2: int = 128,
        n_classes: int = 10,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        act: nn.Module = nn.ReLU() if activation == "relu" else nn.Tanh()
        self.net = nn.Sequential(
            nn.Linear(input_dim, h1),
            act,
            nn.Linear(h1, h2),
            act,
            nn.Linear(h2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a forward pass through the MLP."""
        return self.net(x)


def get_data(batch_size: int = 100) -> Tuple[DataLoader, DataLoader]:
    """Load and preprocess sklearn digits into train/test dataloaders."""
    digits = load_digits()
    X = digits.data.astype(np.float32)
    y = digits.target

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    def _loader(Xa: np.ndarray, ya: np.ndarray, shuffle: bool) -> DataLoader:
        dataset = TensorDataset(torch.tensor(Xa), torch.tensor(ya, dtype=torch.long))
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    return _loader(X_tr, y_tr, True), _loader(X_te, y_te, False)


def train_epoch(
    model: nn.Module,
    optimizer: object,
    loader: DataLoader,
    criterion: nn.Module,
) -> Tuple[float, float]:
    """Train for one epoch and return (average loss, accuracy percent)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for X, y in loader:
        optimizer.zero_grad()
        out = model(X)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * X.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += X.size(0)

    return total_loss / total, 100.0 * correct / total


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module) -> Tuple[float, float]:
    """Evaluate model without gradients and return (average loss, accuracy percent)."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for X, y in loader:
            out = model(X)
            loss = criterion(out, y)

            total_loss += loss.item() * X.size(0)
            correct += (out.argmax(1) == y).sum().item()
            total += X.size(0)

    return total_loss / total, 100.0 * correct / total


def make_criterion() -> nn.Module:
    """Create the standard criterion used across experiments."""
    return nn.CrossEntropyLoss()


def default_config() -> Dict[str, object]:
    """Return centralized hyperparameters and experiment settings."""
    return {
        "seed": 42,
        "batch_size": 100,
        "adadelta": {"rho": 0.95, "epsilon": 1e-6},
        "main": {
            "epochs": 50,
            "sgd_lr": 0.1,
            "momentum_lr": 0.05,
            "momentum": 0.9,
            "adagrad_lr": 0.1,
            "adagrad_epsilon": 1e-6,
        },
        "ablation": {
            "epochs": 20,
            "rhos": [0.90, 0.95, 0.99],
            "epsilons": [1e-2, 1e-4, 1e-6],
        },
        "builtin": {
            "epochs": 50,
            "pytorch_lrs": [0.01, 1.0, 2.0],
        },
        "sensitivity": {
            "epochs": 6,
            "lrs": [1e0, 1e-1, 1e-2, 1e-3, 1e-4],
        },
        "effective_lr": {
            "epochs": 25,
            "log_every": 60,
            "activation": "tanh",
        },
        "plot": {
            "enabled": True,
            "path": "adadelta_results.png",
        },
    }
