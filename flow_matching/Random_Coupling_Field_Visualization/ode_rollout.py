"""ODE rollout utilities for learned velocity fields."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


@torch.no_grad()
def integrate_euler_numpy(
    model: nn.Module,
    x_init: np.ndarray,
    t_eval: np.ndarray,
    *,
    device: torch.device | str | None = None,
    n_substeps: int = 8,
) -> np.ndarray:
    """Integrate dx/dt = v_theta(x,t) from numpy initial points with Euler steps."""
    if n_substeps < 1:
        raise ValueError("n_substeps must be at least 1.")

    model.eval()
    if device is None:
        device = next(model.parameters()).device

    t_eval = np.asarray(t_eval, dtype=np.float32)
    x = torch.as_tensor(x_init, dtype=torch.float32, device=device).clone()
    states = [x.detach().cpu().numpy()]
    t_prev = float(t_eval[0])

    for t_next_np in t_eval[1:]:
        t_next = float(t_next_np)
        dt = (t_next - t_prev) / n_substeps
        for k in range(n_substeps):
            t_mid = t_prev + (k + 0.5) * dt
            t_tensor = torch.full((x.shape[0], 1), t_mid, dtype=x.dtype, device=x.device)
            x = x + dt * model(x, t_tensor)
        states.append(x.detach().cpu().numpy())
        t_prev = t_next

    return np.stack(states, axis=0)
