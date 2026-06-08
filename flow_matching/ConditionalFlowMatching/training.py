"""Training loop for the conditional Flow Matching model.

Each step draws a fresh simulator batch on the fly (the simulator is cheap), so training
is effectively iid-in-step rather than iterating a fixed dataset. This matches the
"simulation-free" FM training picture and avoids any train/val leakage concerns.
"""

from __future__ import annotations

import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from .training_data import make_fm_training_batch


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _batch_to_torch(batch: dict, device: torch.device) -> dict:
    return {
        "image":   torch.from_numpy(batch["image"]).to(device, non_blocking=True),
        "theta_0": torch.from_numpy(batch["theta_0"]).to(device, non_blocking=True),
        "theta_1": torch.from_numpy(batch["theta_1"]).to(device, non_blocking=True),
        "t":       torch.from_numpy(batch["t"]).to(device, non_blocking=True),
        "theta_t": torch.from_numpy(batch["theta_t"]).to(device, non_blocking=True),
        "u_t":     torch.from_numpy(batch["u_t"]).to(device, non_blocking=True),
    }


def train_flow_matcher(
    model: torch.nn.Module,
    *,
    n_steps: int = 5000,
    batch_size: int = 512,
    lr: float = 1e-3,
    device: torch.device | None = None,
    seed: int = 0,
    log_every: int = 200,
    apply_augmentations: bool = True,
    grad_accum_steps: int = 1,
    matching_method: str = "random",
    sinkhorn_block_size: int = 256,
    sinkhorn_block_batch_size: int = 8,
    sinkhorn_epsilon: float = 0.25,
    sinkhorn_iters: int = 160,
    sinkhorn_device: str | None = None,
    sinkhorn_verbose: bool = False,
) -> dict:
    """Train a ConditionalVelocityModel with the FM MSE loss.

    ``grad_accum_steps`` > 1 averages gradients over that many simulator draws per
    optimizer step (effective larger batch without increasing peak memory).

    Returns a dict with 'loss' (list[float]), 'device', 'n_steps', 'batch_size', 'wall_time'.
    """
    if grad_accum_steps < 1:
        raise ValueError("grad_accum_steps must be >= 1")

    device = device or get_device()
    model.to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    loss_history: list[float] = []
    ema: float | None = None
    t_start = time.time()

    for step in range(n_steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for m in range(grad_accum_steps):
            batch = make_fm_training_batch(
                batch_size,
                seed=seed + step * grad_accum_steps + m,
                apply_augmentations=apply_augmentations,
                matching_method=matching_method,
                sinkhorn_block_size=sinkhorn_block_size,
                sinkhorn_block_batch_size=sinkhorn_block_batch_size,
                sinkhorn_epsilon=sinkhorn_epsilon,
                sinkhorn_iters=sinkhorn_iters,
                sinkhorn_device=sinkhorn_device,
                sinkhorn_verbose=sinkhorn_verbose,
            )
            b = _batch_to_torch(batch, device)

            pred = model(b["theta_t"], b["t"], b["image"])
            loss = ((pred - b["u_t"]) ** 2).mean() / float(grad_accum_steps)
            loss.backward()
            step_loss += float(loss.detach().cpu()) * grad_accum_steps

        opt.step()

        loss_val = step_loss / float(grad_accum_steps)
        loss_history.append(loss_val)
        ema = loss_val if ema is None else 0.95 * ema + 0.05 * loss_val

        if log_every and ((step + 1) % log_every == 0 or step == 0):
            print(f"step {step+1:5d}/{n_steps}  loss={loss_val:.4f}  ema={ema:.4f}")

    return {
        "loss": loss_history,
        "device": str(device),
        "n_steps": n_steps,
        "batch_size": batch_size,
        "wall_time": time.time() - t_start,
        "grad_accum_steps": grad_accum_steps,
    }


def sample_minibatch_from_pairs(
    theta_0: np.ndarray,
    theta_1: np.ndarray,
    image: np.ndarray,
    batch_size: int,
    device: torch.device,
    *,
    seed: int | None = None,
) -> dict[str, torch.Tensor]:
    """Sample one minibatch from fixed matched pairs and random times."""
    x0 = np.asarray(theta_0, dtype=np.float32)
    x1 = np.asarray(theta_1, dtype=np.float32)
    img = np.asarray(image, dtype=np.float32)
    if x0.shape != x1.shape or x0.ndim != 2 or x0.shape[1] != 2:
        raise ValueError("theta_0 and theta_1 must have shape (n, 2) and match")
    if img.ndim != 4 or img.shape[0] != x0.shape[0]:
        raise ValueError("image must have shape (n, 1, H, W) and match theta arrays")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x0.shape[0], size=batch_size)
    x0_b = torch.from_numpy(x0[idx]).to(device, non_blocking=True)
    x1_b = torch.from_numpy(x1[idx]).to(device, non_blocking=True)
    img_b = torch.from_numpy(img[idx]).to(device, non_blocking=True)
    t = torch.rand(batch_size, device=device, dtype=x0_b.dtype)
    theta_t = (1.0 - t[:, None]) * x0_b + t[:, None] * x1_b
    u_t = x1_b - x0_b
    return {
        "image": img_b,
        "theta_0": x0_b,
        "theta_1": x1_b,
        "t": t,
        "theta_t": theta_t,
        "u_t": u_t,
    }


def train_flow_matcher_from_pairs(
    model: torch.nn.Module,
    theta_0: np.ndarray,
    theta_1: np.ndarray,
    image: np.ndarray,
    *,
    n_steps: int = 5000,
    batch_size: int = 512,
    lr: float = 1e-3,
    device: torch.device | None = None,
    seed: int = 0,
    log_every: int = 200,
    grad_accum_steps: int = 1,
) -> dict[str, Any]:
    """Train using precomputed fixed matched pairs (dataset creation separated from training)."""
    if grad_accum_steps < 1:
        raise ValueError("grad_accum_steps must be >= 1")

    device = device or get_device()
    model.to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    loss_history: list[float] = []
    ema: float | None = None
    t_start = time.time()

    for step in range(n_steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for m in range(grad_accum_steps):
            batch = sample_minibatch_from_pairs(
                theta_0,
                theta_1,
                image,
                batch_size,
                device,
                seed=seed + step * grad_accum_steps + m,
            )
            pred = model(batch["theta_t"], batch["t"], batch["image"])
            loss = ((pred - batch["u_t"]) ** 2).mean() / float(grad_accum_steps)
            loss.backward()
            step_loss += float(loss.detach().cpu()) * grad_accum_steps

        opt.step()

        loss_val = step_loss / float(grad_accum_steps)
        loss_history.append(loss_val)
        ema = loss_val if ema is None else 0.95 * ema + 0.05 * loss_val

        if log_every and ((step + 1) % log_every == 0 or step == 0):
            print(f"step {step+1:5d}/{n_steps}  loss={loss_val:.4f}  ema={ema:.4f}")

    return {
        "loss": loss_history,
        "device": str(device),
        "n_steps": n_steps,
        "batch_size": batch_size,
        "wall_time": time.time() - t_start,
        "grad_accum_steps": grad_accum_steps,
    }


def plot_loss_curve(
    loss_history: list[float],
    window: int = 100,
    log_y: bool = True,
) -> plt.Figure:
    arr = np.asarray(loss_history, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.plot(arr, lw=0.5, alpha=0.4, label="per-step")
    if window > 1 and len(arr) > window:
        smoothed = np.convolve(arr, np.ones(window) / window, mode="valid")
        ax.plot(range(window - 1, len(arr)), smoothed, lw=2, label=f"moving avg ({window})")
    ax.set_xlabel("training step")
    ax.set_ylabel("MSE loss")
    if log_y:
        ax.set_yscale("log")
    ax.set_title("Conditional Flow Matching training loss")
    ax.legend()
    return fig
