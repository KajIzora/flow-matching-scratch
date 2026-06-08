"""Build supervised velocity data from fixed random endpoint couplings."""

from __future__ import annotations

import numpy as np
import torch


def make_random_coupling_velocity_dataset(
    x0: np.ndarray,
    x1: np.ndarray,
    *,
    n_time_samples: int = 6,
    rng: np.random.Generator | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return tensors for x_t, t, and u_t = x_1 - x_0 from fixed endpoint pairs."""
    if x0.shape != x1.shape:
        raise ValueError(f"x0 and x1 must have the same shape, got {x0.shape} and {x1.shape}.")
    if x0.ndim != 2 or x0.shape[1] != 2:
        raise ValueError(f"Expected arrays with shape (n, 2), got {x0.shape}.")
    if n_time_samples < 1:
        raise ValueError("n_time_samples must be at least 1.")

    if rng is None:
        rng = np.random.default_rng()

    x0_rep = np.repeat(np.asarray(x0, dtype=np.float32), n_time_samples, axis=0)
    x1_rep = np.repeat(np.asarray(x1, dtype=np.float32), n_time_samples, axis=0)
    t_np = rng.random((len(x0_rep), 1), dtype=np.float32)

    xt_np = (1.0 - t_np) * x0_rep + t_np * x1_rep
    ut_np = x1_rep - x0_rep

    xt = torch.as_tensor(xt_np, dtype=dtype, device=device)
    t = torch.as_tensor(t_np, dtype=dtype, device=device)
    ut = torch.as_tensor(ut_np, dtype=dtype, device=device)
    return xt, t, ut
