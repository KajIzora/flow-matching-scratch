"""Training loop for the learned random-coupling velocity field."""

from __future__ import annotations

import torch
import torch.nn as nn


def train_random_coupling_velocity_model(
    model: nn.Module,
    xt: torch.Tensor,
    t: torch.Tensor,
    ut: torch.Tensor,
    *,
    steps: int = 1200,
    batch_size: int = 512,
    lr: float = 1e-3,
    print_every: int = 200,
    loss_label: str = "random-coupling field",
) -> list[float]:
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses: list[float] = []
    n = xt.shape[0]

    for step in range(1, steps + 1):
        idx = torch.randint(0, n, (min(batch_size, n),), device=xt.device)
        pred = model(xt[idx], t[idx])
        loss = ((pred - ut[idx]) ** 2).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        losses.append(float(loss.detach().cpu().item()))
        if print_every and (step == 1 or step % print_every == 0):
            print(f"step {step:4d} | {loss_label} loss {losses[-1]:.6f}")

    return losses
