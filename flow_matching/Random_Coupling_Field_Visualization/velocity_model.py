"""Small velocity MLP for random-coupling flow-matching supervision."""

from __future__ import annotations

import torch
import torch.nn as nn


def resolve_torch_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class RandomCouplingVelocityMLP(nn.Module):
    def __init__(self, hidden: int = 128, depth: int = 3):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1.")

        layers: list[nn.Module] = [nn.Linear(3, hidden), nn.SiLU()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden, hidden), nn.SiLU()])
        layers.append(nn.Linear(hidden, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 1:
            t = t[:, None]
        return self.net(torch.cat([x, t], dim=1))
