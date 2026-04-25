"""Custom optimizer implementations used in the ADADELTA project.

This module intentionally keeps the update rules explicit and close to the
paper notation for readability and research reproducibility.
"""

from __future__ import annotations

from typing import Iterable, List

import torch


class AdadeltaScratch:
    """ADADELTA optimizer implemented from scratch.

    Algorithm (Zeiler, 2012):
        E[g^2]_t  = rho * E[g^2]_{t-1}  + (1-rho) * g_t^2
        delta_x_t = -(RMS[delta_x]_{t-1} / RMS[g]_t) * g_t
        E[dx^2]_t = rho * E[dx^2]_{t-1} + (1-rho) * delta_x_t^2
        x_{t+1}   = x_t + delta_x_t

    where RMS[z]_t = sqrt(E[z^2]_t + epsilon).
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        rho: float = 0.95,
        epsilon: float = 1e-6,
    ) -> None:
        self.params: List[torch.nn.Parameter] = list(params)
        self.rho = rho
        self.epsilon = epsilon
        self.E_g2 = [torch.zeros_like(p.data) for p in self.params]
        self.E_dx2 = [torch.zeros_like(p.data) for p in self.params]

    def zero_grad(self) -> None:
        """Clear gradients for all parameters."""
        for p in self.params:
            if p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()

    def step(self) -> None:
        """Apply one ADADELTA update step."""
        rho = self.rho
        eps = self.epsilon

        for i, p in enumerate(self.params):
            if p.grad is None:
                continue

            g = p.grad.data
            self.E_g2[i] = rho * self.E_g2[i] + (1.0 - rho) * g.pow(2)
            rms_g = (self.E_g2[i] + eps).sqrt()
            rms_dx = (self.E_dx2[i] + eps).sqrt()
            delta_x = -(rms_dx / rms_g) * g
            self.E_dx2[i] = rho * self.E_dx2[i] + (1.0 - rho) * delta_x.pow(2)
            p.data.add_(delta_x)


class SGDScratch:
    """Vanilla SGD: delta_x_t = -lr * g_t."""

    def __init__(self, params: Iterable[torch.nn.Parameter], lr: float = 0.01) -> None:
        self.params: List[torch.nn.Parameter] = list(params)
        self.lr = lr

    def zero_grad(self) -> None:
        """Clear gradients for all parameters."""
        for p in self.params:
            if p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()

    def step(self) -> None:
        """Apply one SGD step."""
        for p in self.params:
            if p.grad is not None:
                p.data.add_(-self.lr * p.grad.data)


class MomentumScratch:
    """Momentum SGD: delta_x_t = m * delta_x_{t-1} - lr * g_t."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.01,
        momentum: float = 0.9,
    ) -> None:
        self.params: List[torch.nn.Parameter] = list(params)
        self.lr = lr
        self.momentum = momentum
        self.velocity = [torch.zeros_like(p.data) for p in self.params]

    def zero_grad(self) -> None:
        """Clear gradients for all parameters."""
        for p in self.params:
            if p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()

    def step(self) -> None:
        """Apply one momentum-SGD step."""
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            self.velocity[i] = self.momentum * self.velocity[i] - self.lr * p.grad.data
            p.data.add_(self.velocity[i])


class AdagradScratch:
    """ADAGRAD with cumulative squared-gradient denominator."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.01,
        epsilon: float = 1e-6,
    ) -> None:
        self.params: List[torch.nn.Parameter] = list(params)
        self.lr = lr
        self.epsilon = epsilon
        self.G = [torch.zeros_like(p.data) for p in self.params]

    def zero_grad(self) -> None:
        """Clear gradients for all parameters."""
        for p in self.params:
            if p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()

    def step(self) -> None:
        """Apply one ADAGRAD step."""
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            self.G[i] = self.G[i] + p.grad.data.pow(2)
            p.data.add_(-self.lr / (self.G[i] + self.epsilon).sqrt() * p.grad.data)
