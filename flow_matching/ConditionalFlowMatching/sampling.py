"""Posterior sampling via ODE integration for conditional flow matching (FMPE).

Integrates $d\\theta/dt = v_\\theta(\\theta, t, I)$ from $t=0$ to $t=1$ with fixed
conditioning image $I$. Initial $\\theta_0 \\sim \\mathcal{N}(0, I_2)$ matches the
training prior used in ``make_fm_training_batch``.
"""

from __future__ import annotations

from typing import Literal

import time

import numpy as np
import torch
import torch.nn as nn

from .training_data import make_fm_training_batch


@torch.no_grad()
def integrate_euler_conditional(
    model: nn.Module,
    theta_init: torch.Tensor,
    image: torch.Tensor,
    t_eval: np.ndarray,
    *,
    n_substeps: int = 4,
) -> torch.Tensor:
    """Integrate $d\\theta/dt = v(\\theta, t, I)$ along ``t_eval`` (Euler + substeps)."""
    model.eval()
    t_eval = np.asarray(t_eval, dtype=np.float64)
    x = theta_init.clone()
    states = [x.clone()]
    t_prev = float(t_eval[0])

    for t_next in t_eval[1:]:
        t_next = float(t_next)
        dt = (t_next - t_prev) / n_substeps
        for k in range(n_substeps):
            t_mid = t_prev + (k + 0.5) * dt
            t_tensor = torch.full((x.shape[0],), t_mid, device=x.device, dtype=x.dtype)
            v = model(x, t_tensor, image)
            x = x + dt * v
        states.append(x.clone())
        t_prev = t_next

    return torch.stack(states, dim=0)


@torch.no_grad()
def integrate_rk4_conditional(
    model: nn.Module,
    theta_init: torch.Tensor,
    image: torch.Tensor,
    t_eval: np.ndarray,
    *,
    n_substeps: int = 4,
) -> torch.Tensor:
    """RK4 integration of $d\\theta/dt = v(\\theta, t, I)$."""
    model.eval()
    t_eval = np.asarray(t_eval, dtype=np.float64)
    x = theta_init.clone()
    states = [x.clone()]
    t_prev = float(t_eval[0])

    for t_next in t_eval[1:]:
        t_next = float(t_next)
        dt = (t_next - t_prev) / n_substeps
        for k in range(n_substeps):
            t0 = t_prev + k * dt
            t1 = t0 + 0.5 * dt
            t2 = t0 + dt
            t0_tensor = torch.full((x.shape[0],), t0, device=x.device, dtype=x.dtype)
            t1_tensor = torch.full((x.shape[0],), t1, device=x.device, dtype=x.dtype)
            t2_tensor = torch.full((x.shape[0],), t2, device=x.device, dtype=x.dtype)

            k1 = model(x, t0_tensor, image)
            k2 = model(x + 0.5 * dt * k1, t1_tensor, image)
            k3 = model(x + 0.5 * dt * k2, t1_tensor, image)
            k4 = model(x + dt * k3, t2_tensor, image)
            x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        states.append(x.clone())
        t_prev = t_next

    return torch.stack(states, dim=0)


def _integrator(method: Literal["euler", "rk4"]):
    method_norm = method.strip().lower()
    if method_norm == "rk4":
        return integrate_rk4_conditional
    if method_norm == "euler":
        return integrate_euler_conditional
    raise ValueError("method must be 'euler' or 'rk4'")


@torch.no_grad()
def sample_posterior_endpoints(
    model: nn.Module,
    image: np.ndarray | torch.Tensor,
    device: torch.device,
    *,
    n_samples: int = 256,
    seed: int = 0,
    t_start: float = 0.0,
    t_end: float = 1.0,
    n_time_steps: int = 33,
    n_substeps: int = 4,
    batch_size: int = 512,
    method: Literal["euler", "rk4"] = "rk4",
    return_trajectories: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Sample posterior endpoints $\\theta_1$ for a single conditioning image.

    ``image`` is normalized ``(1, 1, H, W)`` float32 in ``[0, 1]``, same as training.
    Returns ``(n_samples, 2)`` in normalized coordinates. If ``return_trajectories``,
    also returns ``(n_time_steps, n_samples, 2)`` stacked trajectories.
    """
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if n_time_steps < 2:
        raise ValueError("n_time_steps must be at least 2")

    rng = np.random.default_rng(seed)
    theta0 = rng.standard_normal(size=(n_samples, 2)).astype(np.float32)

    if isinstance(image, torch.Tensor):
        img_t = image.to(device=device, dtype=torch.float32)
    else:
        img_np = np.asarray(image, dtype=np.float32)
        if img_np.ndim == 3:
            img_np = img_np[None, ...]
        img_t = torch.from_numpy(img_np).to(device=device, dtype=torch.float32)

    if img_t.shape[0] != 1:
        raise ValueError("image batch must have shape (1, 1, H, W) for single-posterior mode")
    t_eval = np.linspace(float(t_start), float(t_end), int(n_time_steps), dtype=np.float64)
    integrate = _integrator(method)

    traj_chunks: list[torch.Tensor] = []
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        x_init = torch.from_numpy(theta0[start:end]).to(device)
        img_b = img_t.expand(end - start, -1, -1, -1)
        traj = integrate(model, x_init, img_b, t_eval, n_substeps=n_substeps)
        traj_chunks.append(traj)

    traj_full = torch.cat(traj_chunks, dim=1)
    endpoints = traj_full[-1].detach().cpu().numpy().astype(np.float32)
    if return_trajectories:
        tr_np = traj_full.detach().cpu().numpy().astype(np.float32)
        return endpoints, tr_np
    return endpoints


@torch.no_grad()
def sample_posterior_endpoints_batched_images(
    model: nn.Module,
    images: np.ndarray,
    device: torch.device,
    *,
    n_samples_per_image: int = 128,
    seed: int = 0,
    n_time_steps: int = 33,
    n_substeps: int = 4,
    batch_size: int = 512,
    method: Literal["euler", "rk4"] = "rk4",
    verbose: bool = False,
    progress_every: int = 1,
) -> np.ndarray:
    """For each of ``B`` images, draw ``n_samples_per_image`` posterior samples.

    ``images`` is ``(B, 1, H, W)`` float32 normalized. Returns ``(B, n_samples_per_image, 2)``.

    If ``verbose`` is True, prints progress every ``progress_every`` completed images
    (and always after the last image). Set ``progress_every`` to a larger value to
    reduce log spam when ``B`` is large.
    """
    images = np.asarray(images, dtype=np.float32)
    if images.ndim != 4:
        raise ValueError("images must have shape (B, 1, H, W)")
    if progress_every < 1:
        raise ValueError("progress_every must be >= 1")
    b = images.shape[0]
    out = np.empty((b, n_samples_per_image, 2), dtype=np.float32)
    t0 = time.perf_counter()
    if verbose and b > 0:
        print(
            f"posterior ODE: {b} images × {n_samples_per_image} samples  "
            f"(steps={n_time_steps}, substeps={n_substeps}, method={method}, device={device})",
            flush=True,
        )
    for i in range(b):
        end = sample_posterior_endpoints(
            model,
            images[i : i + 1],
            device,
            n_samples=n_samples_per_image,
            seed=seed + i * 100_003,
            n_time_steps=n_time_steps,
            n_substeps=n_substeps,
            batch_size=batch_size,
            method=method,
            return_trajectories=False,
        )
        assert isinstance(end, np.ndarray)
        out[i] = end
        done = i + 1
        if verbose and (done % progress_every == 0 or done == b):
            elapsed = time.perf_counter() - t0
            rate = done / elapsed if elapsed > 0 else 0.0
            print(
                f"  [{done}/{b}] images  {elapsed:.1f}s elapsed  (~{rate:.2f} img/s)",
                flush=True,
            )
    if verbose and b > 0:
        print(f"posterior ODE done in {time.perf_counter() - t0:.1f}s total", flush=True)
    return out


@torch.no_grad()
def evaluate_conditional_mse_over_time(
    model: nn.Module,
    device: torch.device,
    t_grid: np.ndarray,
    *,
    max_pairs: int = 2048,
    batch_size: int = 512,
    seed: int = 42,
    apply_augmentations: bool = True,
) -> dict[str, np.ndarray]:
    """$\\mathbb{E}[\\|v(\\theta_t,t,I) - (\\theta_1-\\theta_0)\\|^2]$ at each ``t`` in ``t_grid``."""
    batch = make_fm_training_batch(max_pairs, seed=seed, apply_augmentations=apply_augmentations)
    theta_0 = batch["theta_0"]
    theta_1 = batch["theta_1"]
    image = batch["image"]
    u = theta_1 - theta_0
    n = theta_0.shape[0]
    cats = batch.get("category", None)

    model.eval()
    mses: list[float] = []
    t_grid = np.asarray(t_grid, dtype=np.float64)

    for t_val in t_grid:
        se_sum = 0.0
        count = 0
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            x0_b = torch.from_numpy(theta_0[start:end]).to(device)
            x1_b = torch.from_numpy(theta_1[start:end]).to(device)
            u_b = torch.from_numpy(u[start:end]).to(device)
            img_b = torch.from_numpy(image[start:end]).to(device)
            t_b = torch.full((end - start,), float(t_val), device=device, dtype=x0_b.dtype)
            x_t = (1.0 - t_b[:, None]) * x0_b + t_b[:, None] * x1_b
            pred = model(x_t, t_b, img_b)
            se_sum += float(((pred - u_b) ** 2).sum().item())
            count += (end - start) * 2
        mses.append(se_sum / max(count, 1))

    out: dict[str, np.ndarray | list] = {
        "t_values": t_grid.astype(np.float64),
        "mse": np.array(mses, dtype=np.float64),
    }
    if cats is not None:
        out["category"] = cats
    return out


@torch.no_grad()
def evaluate_conditional_mse_by_category(
    model: nn.Module,
    device: torch.device,
    *,
    max_pairs: int = 4096,
    batch_size: int = 512,
    seed: int = 42,
    apply_augmentations: bool = True,
) -> dict[str, float]:
    """Mean FM MSE $\\|\\hat u - u_t\\|^2$ averaged within each simulator category label."""
    batch = make_fm_training_batch(max_pairs, seed=seed, apply_augmentations=apply_augmentations)
    theta_t = torch.from_numpy(batch["theta_t"]).to(device)
    t = torch.from_numpy(batch["t"]).to(device)
    u_t = torch.from_numpy(batch["u_t"]).to(device)
    img = torch.from_numpy(batch["image"]).to(device)
    cats = batch["category"]
    model.eval()
    pred = model(theta_t, t, img)
    se = ((pred - u_t) ** 2).sum(dim=-1).detach().cpu().numpy()
    cat_arr = np.array(cats, dtype=object)
    out: dict[str, float] = {}
    for c in sorted(set(cats)):
        mask = cat_arr == c
        if mask.any():
            out[str(c)] = float(se[mask].mean())
    return out


@torch.no_grad()
def evaluate_conditional_mse_by_time_bin(
    model: nn.Module,
    device: torch.device,
    *,
    n_bins: int = 10,
    max_pairs: int = 4096,
    batch_size: int = 512,
    seed: int = 42,
    apply_augmentations: bool = True,
) -> dict[str, np.ndarray]:
    """Average FM MSE grouped by uniform bins of $t \\in [0,1]$."""
    batch = make_fm_training_batch(max_pairs, seed=seed, apply_augmentations=apply_augmentations)
    theta_0 = torch.from_numpy(batch["theta_0"]).to(device)
    theta_1 = torch.from_numpy(batch["theta_1"]).to(device)
    t_all = torch.from_numpy(batch["t"]).to(device)
    theta_t = torch.from_numpy(batch["theta_t"]).to(device)
    u_t = torch.from_numpy(batch["u_t"]).to(device)
    img = torch.from_numpy(batch["image"]).to(device)

    model.eval()
    pred = model(theta_t, t_all, img)
    se = ((pred - u_t) ** 2).sum(dim=-1).detach().cpu().numpy()
    t_np = t_all.detach().cpu().numpy()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_mse = np.zeros(n_bins, dtype=np.float64)
    bin_counts = np.zeros(n_bins, dtype=np.int64)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (t_np >= lo) & (t_np < hi if i < n_bins - 1 else t_np <= hi)
        if mask.any():
            bin_mse[i] = float(se[mask].mean())
            bin_counts[i] = int(mask.sum())
    return {"t_bin_edges": edges, "bin_mse": bin_mse, "bin_counts": bin_counts}


def load_conditional_velocity_from_checkpoint(
    path: str,
    device: torch.device | None = None,
) -> tuple[torch.nn.Module, dict]:
    """Load ``ConditionalVelocityModel`` from ``torch.save`` dict with ``model_state_dict``."""
    from pathlib import Path

    import torch

    from .model import ConditionalVelocityModel
    from .training import get_device

    device = device or get_device()
    p = Path(path)
    try:
        ckpt = torch.load(p, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(p, map_location=device)
    cfg = ckpt.get("config", {})
    model = ConditionalVelocityModel(
        theta_dim=int(cfg.get("theta_dim", 2)),
        image_embed_dim=int(cfg.get("image_embed_dim", 128)),
        time_embed_dim=int(cfg.get("time_embed_dim", 64)),
        hidden_dim=int(cfg.get("hidden_dim", 256)),
        n_hidden=int(cfg.get("n_hidden", 3)),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt
