"""2D flow-matching: bimodal target, velocity MLP, training, and Euler integration."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def resolve_torch_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sample_target_bimodal(n: int, device: torch.device) -> torch.Tensor:
    w_small = 0.25
    choose_small = torch.rand(n, device=device) < w_small

    means = torch.tensor([[-3.0, 3.0], [3.0, -3.0]], device=device)
    std_small = torch.tensor([0.70, 0.70], device=device)
    std_large = torch.tensor([0.95, 0.95], device=device)

    x_small = means[0] + torch.randn(n, 2, device=device) * std_small
    x_large = means[1] + torch.randn(n, 2, device=device) * std_large
    return torch.where(choose_small[:, None], x_small, x_large)


class VelocityMLP(nn.Module):
    def __init__(self, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 1:
            t = t[:, None]
        xt = torch.cat([x, t], dim=1)
        return self.net(xt)


def train_flow_matching(
    model: nn.Module,
    device: torch.device,
    *,
    steps: int = 1500,
    batch_size: int = 2048,
    lr: float = 1e-3,
    print_every: int = 250,
) -> list[float]:
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses: list[float] = []

    for step in range(1, steps + 1):
        x0 = torch.randn(batch_size, 2, device=device)
        x1 = sample_target_bimodal(batch_size, device)
        t = torch.rand(batch_size, 1, device=device)

        x_t = (1.0 - t) * x0 + t * x1
        u_t = x1 - x0

        pred = model(x_t, t)
        loss = ((pred - u_t) ** 2).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        losses.append(float(loss.item()))
        if step % print_every == 0 or step == 1:
            print(f"step {step:4d} | loss {losses[-1]:.6f}")

    return losses


@torch.no_grad()
def integrate_euler(
    model: nn.Module,
    x_init: torch.Tensor,
    t_eval,
    n_substeps: int = 8,
) -> torch.Tensor:
    model.eval()
    t_eval = np.asarray(t_eval, dtype=np.float32)

    x = x_init.clone()
    states = [x.clone()]
    t_prev = float(t_eval[0])

    for t_next in t_eval[1:]:
        t_next = float(t_next)
        dt = (t_next - t_prev) / n_substeps
        for k in range(n_substeps):
            t_mid = t_prev + (k + 0.5) * dt
            t_tensor = torch.full((x.shape[0], 1), t_mid, device=x.device)
            v = model(x, t_tensor)
            x = x + dt * v

        states.append(x.clone())
        t_prev = t_next

    return torch.stack(states, dim=0)
