"""3D flow matching: tuples, velocity MLP, training, evaluation, and Plotly animations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
import torch
import torch.nn as nn


def resolve_torch_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class VelocityMLP3D(nn.Module):
    """MLP predicting velocity v(x, t) in R^3 from (x, t) in R^4."""

    def __init__(self, hidden_dim: int = 128, depth: int = 3):
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be at least 2")
        layers: list[nn.Module] = [nn.Linear(4, hidden_dim), nn.SiLU()]
        for _ in range(depth - 2):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
        layers.append(nn.Linear(hidden_dim, 3))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 1:
            t = t[:, None]
        xt = torch.cat([x, t], dim=1)
        return self.net(xt)


def build_velocity_mlp(*, hidden_dim: int = 128, depth: int = 3) -> VelocityMLP3D:
    return VelocityMLP3D(hidden_dim=hidden_dim, depth=depth)


class NormalizedVelocityModel3D(nn.Module):
    """
    Velocity model trained in normalized coordinates and normalized velocities.

    The public forward pass still accepts physical coordinates and returns physical
    velocities, so ODE integration and visualization code can use it directly.
    """

    def __init__(
        self,
        base_model: VelocityMLP3D,
        *,
        x_mean: np.ndarray,
        x_std: np.ndarray,
        u_mean: np.ndarray,
        u_std: np.ndarray,
    ):
        super().__init__()
        self.base_model = base_model
        self.register_buffer("x_mean", torch.as_tensor(x_mean, dtype=torch.float32).reshape(1, 3))
        self.register_buffer("x_std", torch.as_tensor(x_std, dtype=torch.float32).reshape(1, 3))
        self.register_buffer("u_mean", torch.as_tensor(u_mean, dtype=torch.float32).reshape(1, 3))
        self.register_buffer("u_std", torch.as_tensor(u_std, dtype=torch.float32).reshape(1, 3))

    def normalize_x(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.x_mean) / self.x_std

    def normalize_u(self, u: torch.Tensor) -> torch.Tensor:
        return (u - self.u_mean) / self.u_std

    def denormalize_u(self, u_norm: torch.Tensor) -> torch.Tensor:
        return u_norm * self.u_std + self.u_mean

    def forward_normalized(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.base_model(self.normalize_x(x), t)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.denormalize_u(self.forward_normalized(x, t))


def build_normalized_velocity_mlp(
    x0: np.ndarray,
    x1: np.ndarray,
    *,
    hidden_dim: int = 256,
    depth: int = 4,
    eps: float = 1e-6,
) -> NormalizedVelocityModel3D:
    """Build a velocity MLP with fixed coordinate and velocity normalization."""
    x0 = np.asarray(x0, dtype=np.float32)
    x1 = np.asarray(x1, dtype=np.float32)
    if x0.shape != x1.shape or x0.ndim != 2 or x0.shape[1] != 3:
        raise ValueError("x0 and x1 must have shape (n, 3) and match")

    x_ref = np.vstack([x0, x1]).astype(np.float32)
    u_ref = (x1 - x0).astype(np.float32)
    x_std = np.maximum(x_ref.std(axis=0), eps)
    u_std = np.maximum(u_ref.std(axis=0), eps)
    return NormalizedVelocityModel3D(
        build_velocity_mlp(hidden_dim=hidden_dim, depth=depth),
        x_mean=x_ref.mean(axis=0),
        x_std=x_std,
        u_mean=u_ref.mean(axis=0),
        u_std=u_std,
    )


def build_fm_training_tuples(
    x0: np.ndarray,
    x1: np.ndarray,
    *,
    n_time_samples: int = 10_000,
    noise_std: float = 0.0,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """
    Build straight-line conditional flow tuples: x_t = (1-t)x0 + t x1, u = x1 - x0.

    Optional Gaussian noise on x_t (for regularization); default 0 for OT pairs.
    """
    x0 = np.asarray(x0, dtype=np.float64)
    x1 = np.asarray(x1, dtype=np.float64)
    if x0.shape != x1.shape or x0.ndim != 2 or x0.shape[1] != 3:
        raise ValueError("x0 and x1 must have shape (n, 3) and match")

    rng = np.random.default_rng(seed)
    n = x0.shape[0]
    idx = rng.integers(0, n, size=n_time_samples)
    t = rng.random(n_time_samples).astype(np.float64)
    x0s = x0[idx]
    x1s = x1[idx]
    t_col = t[:, None]
    x_t = (1.0 - t_col) * x0s + t_col * x1s
    if noise_std > 0:
        x_t = x_t + rng.normal(0.0, noise_std, size=x_t.shape)
    u = x1s - x0s
    return {
        "x0": x0s.astype(np.float32),
        "x1": x1s.astype(np.float32),
        "t": t.astype(np.float32),
        "x_t": x_t.astype(np.float32),
        "u": u.astype(np.float32),
    }


def sample_minibatch_fm(
    x0: np.ndarray,
    x1: np.ndarray,
    batch_size: int,
    device: torch.device,
    *,
    seed: int | None = None,
) -> dict[str, torch.Tensor]:
    """One minibatch of FM regression targets on paired (x0, x1)."""
    x0 = np.asarray(x0, dtype=np.float32)
    x1 = np.asarray(x1, dtype=np.float32)
    n = x0.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=batch_size)
    x0_b = torch.from_numpy(x0[idx]).to(device)
    x1_b = torch.from_numpy(x1[idx]).to(device)
    t = torch.rand(batch_size, 1, device=device)
    x_t = (1.0 - t) * x0_b + t * x1_b
    u = x1_b - x0_b
    return {"x_t": x_t, "t": t, "u": u}


def train_flow_matching_model(
    model: nn.Module,
    x0: np.ndarray,
    x1: np.ndarray,
    device: torch.device,
    *,
    steps: int = 800,
    batch_size: int = 128,
    lr: float = 1e-3,
    seed: int = 42,
    print_every: int = 100,
) -> dict[str, Any]:
    """Train v_theta(x_t, t) to match u = x1 - x0 for straight-line paths."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    x0 = np.asarray(x0, dtype=np.float32)
    x1 = np.asarray(x1, dtype=np.float32)
    model = model.to(device)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses: list[float] = []

    for step in range(1, steps + 1):
        batch = sample_minibatch_fm(x0, x1, batch_size, device, seed=seed + step)
        if hasattr(model, "forward_normalized") and hasattr(model, "normalize_u"):
            pred = model.forward_normalized(batch["x_t"], batch["t"])
            target = model.normalize_u(batch["u"])
        else:
            pred = model(batch["x_t"], batch["t"])
            target = batch["u"]
        loss = ((pred - target) ** 2).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        losses.append(float(loss.item()))
        if print_every > 0 and (step % print_every == 0 or step == 1):
            print(f"step {step:4d} | loss {losses[-1]:.6f}")

    return {"losses": losses, "model": model}


@torch.no_grad()
def integrate_euler_3d(
    model: nn.Module,
    x_init: torch.Tensor,
    t_eval: np.ndarray,
    *,
    n_substeps: int = 4,
) -> torch.Tensor:
    """Integrate dx/dt = v(x,t) from t_eval[0] to t_eval[-1]."""
    model.eval()
    t_eval = np.asarray(t_eval, dtype=np.float64)
    x = x_init.clone()
    states = [x.clone()]
    t_prev = float(t_eval[0])

    for t_next in t_eval[1:]:
        t_next = float(t_next)
        dt = (t_next - t_prev) / n_substeps
        for k in range(n_substeps):
            t_mid = t_prev + (k + 0.5) * dt
            t_tensor = torch.full((x.shape[0], 1), t_mid, device=x.device, dtype=x.dtype)
            v = model(x, t_tensor)
            x = x + dt * v
        states.append(x.clone())
        t_prev = t_next

    return torch.stack(states, dim=0)


@torch.no_grad()
def integrate_rk4_3d(
    model: nn.Module,
    x_init: torch.Tensor,
    t_eval: np.ndarray,
    *,
    n_substeps: int = 4,
) -> torch.Tensor:
    """Integrate dx/dt = v(x,t) with fourth-order Runge-Kutta."""
    model.eval()
    t_eval = np.asarray(t_eval, dtype=np.float64)
    x = x_init.clone()
    states = [x.clone()]
    t_prev = float(t_eval[0])

    for t_next in t_eval[1:]:
        t_next = float(t_next)
        dt = (t_next - t_prev) / n_substeps
        for k in range(n_substeps):
            t0 = t_prev + k * dt
            t1 = t0 + 0.5 * dt
            t2 = t0 + dt
            t0_tensor = torch.full((x.shape[0], 1), t0, device=x.device, dtype=x.dtype)
            t1_tensor = torch.full((x.shape[0], 1), t1, device=x.device, dtype=x.dtype)
            t2_tensor = torch.full((x.shape[0], 1), t2, device=x.device, dtype=x.dtype)

            k1 = model(x, t0_tensor)
            k2 = model(x + 0.5 * dt * k1, t1_tensor)
            k3 = model(x + 0.5 * dt * k2, t1_tensor)
            k4 = model(x + dt * k3, t2_tensor)
            x = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        states.append(x.clone())
        t_prev = t_next

    return torch.stack(states, dim=0)


@torch.no_grad()
def evaluate_mse_over_time(
    model: nn.Module,
    x0: np.ndarray,
    x1: np.ndarray,
    t_grid: np.ndarray,
    device: torch.device,
    *,
    max_pairs: int = 2048,
    batch_size: int = 512,
) -> dict[str, np.ndarray]:
    """Mean squared error E[||v(x_t,t) - (x1-x0)||^2] at each t in t_grid."""
    x0 = np.asarray(x0, dtype=np.float32)
    x1 = np.asarray(x1, dtype=np.float32)
    n = min(x0.shape[0], max_pairs)
    x0 = x0[:n]
    x1 = x1[:n]
    u = x1 - x0

    model.eval()
    mses: list[float] = []
    t_grid = np.asarray(t_grid, dtype=np.float64)

    for t_val in t_grid:
        se_sum = 0.0
        count = 0
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            x0_b = torch.from_numpy(x0[start:end]).to(device)
            x1_b = torch.from_numpy(x1[start:end]).to(device)
            u_b = torch.from_numpy(u[start:end]).to(device)
            t_b = torch.full((end - start, 1), float(t_val), device=device, dtype=x0_b.dtype)
            x_t = (1.0 - t_b) * x0_b + t_b * x1_b
            pred = model(x_t, t_b)
            se_sum += float(((pred - u_b) ** 2).sum().item())
            count += (end - start) * 3
        mses.append(se_sum / max(count, 1))

    return {"t_values": t_grid.astype(np.float64), "mse": np.array(mses, dtype=np.float64)}


@torch.no_grad()
def sample_flow_endpoints(
    model: nn.Module,
    x0_samples: np.ndarray,
    device: torch.device,
    *,
    t_start: float = 0.0,
    t_end: float = 1.0,
    n_time_steps: int = 41,
    n_substeps: int = 4,
    batch_size: int = 512,
    method: str = "rk4",
) -> np.ndarray:
    """Integrate flow trajectories and return only endpoint samples."""
    x0_samples = np.asarray(x0_samples, dtype=np.float32)
    if x0_samples.ndim != 2 or x0_samples.shape[1] != 3:
        raise ValueError("x0_samples must have shape (n_samples, 3)")
    if n_time_steps < 2:
        raise ValueError("n_time_steps must be at least 2")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    method_norm = method.strip().lower()
    if method_norm not in {"euler", "rk4"}:
        raise ValueError("method must be either 'euler' or 'rk4'")

    t_eval = np.linspace(float(t_start), float(t_end), int(n_time_steps), dtype=np.float64)
    integrator = integrate_rk4_3d if method_norm == "rk4" else integrate_euler_3d
    model.eval()
    endpoints: list[np.ndarray] = []

    for start in range(0, x0_samples.shape[0], batch_size):
        end = min(start + batch_size, x0_samples.shape[0])
        x_init = torch.from_numpy(x0_samples[start:end]).to(device)
        traj = integrator(model, x_init, t_eval, n_substeps=n_substeps)
        endpoints.append(traj[-1].detach().cpu().numpy().astype(np.float32))
    return np.concatenate(endpoints, axis=0)


def _pairwise_sq_dists(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    diff = a[:, None, :] - b[None, :, :]
    return np.sum(diff * diff, axis=2)


def sliced_wasserstein_distance(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    *,
    n_projections: int = 256,
    max_samples: int = 4096,
    seed: int = 0,
) -> float:
    """Approximate sliced Wasserstein-1 distance for point clouds in R^d."""
    x = np.asarray(samples_a, dtype=np.float64)
    y = np.asarray(samples_b, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError("samples_a and samples_b must have shape (n, d) and share d")
    if n_projections <= 0:
        raise ValueError("n_projections must be positive")
    if max_samples <= 0:
        raise ValueError("max_samples must be positive")

    rng = np.random.default_rng(seed)
    m = min(x.shape[0], y.shape[0], max_samples)
    if m <= 0:
        raise ValueError("Need at least one sample in each set")

    idx_x = rng.choice(x.shape[0], size=m, replace=False)
    idx_y = rng.choice(y.shape[0], size=m, replace=False)
    x_m = x[idx_x]
    y_m = y[idx_y]

    dirs = rng.normal(size=(n_projections, x.shape[1]))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-12

    proj_x = np.sort(x_m @ dirs.T, axis=0)
    proj_y = np.sort(y_m @ dirs.T, axis=0)
    w1_per_proj = np.mean(np.abs(proj_x - proj_y), axis=0)
    return float(np.mean(w1_per_proj))


def rbf_mmd(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    *,
    gamma: float | None = None,
    max_samples: int = 2000,
    seed: int = 0,
) -> float:
    """Unbiased MMD^2 with an RBF kernel."""
    x = np.asarray(samples_a, dtype=np.float64)
    y = np.asarray(samples_b, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError("samples_a and samples_b must have shape (n, d) and share d")
    if max_samples <= 1:
        raise ValueError("max_samples must be at least 2")

    rng = np.random.default_rng(seed)
    m = min(x.shape[0], y.shape[0], max_samples)
    if m < 2:
        raise ValueError("Need at least two samples in each set")

    x_m = x[rng.choice(x.shape[0], size=m, replace=False)]
    y_m = y[rng.choice(y.shape[0], size=m, replace=False)]

    if gamma is None:
        z = np.vstack([x_m, y_m])
        z_sub = z[rng.choice(z.shape[0], size=min(512, z.shape[0]), replace=False)]
        d2 = _pairwise_sq_dists(z_sub, z_sub)
        tri = d2[np.triu_indices_from(d2, k=1)]
        sigma2 = float(np.median(tri)) if tri.size > 0 else 1.0
        sigma2 = max(sigma2, 1e-8)
        gamma = 1.0 / (2.0 * sigma2)
    elif gamma <= 0:
        raise ValueError("gamma must be positive")

    d_xx = _pairwise_sq_dists(x_m, x_m)
    d_yy = _pairwise_sq_dists(y_m, y_m)
    d_xy = _pairwise_sq_dists(x_m, y_m)

    k_xx = np.exp(-gamma * d_xx)
    k_yy = np.exp(-gamma * d_yy)
    k_xy = np.exp(-gamma * d_xy)

    np.fill_diagonal(k_xx, 0.0)
    np.fill_diagonal(k_yy, 0.0)

    m_float = float(m)
    term_xx = k_xx.sum() / (m_float * (m_float - 1.0))
    term_yy = k_yy.sum() / (m_float * (m_float - 1.0))
    term_xy = k_xy.mean()
    return float(term_xx + term_yy - 2.0 * term_xy)


def gmm_logpdf(
    samples: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    covariances: np.ndarray,
) -> np.ndarray:
    """Log-density of a Gaussian mixture evaluated at samples."""
    x = np.asarray(samples, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    mu = np.asarray(means, dtype=np.float64)
    cov = np.asarray(covariances, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("samples must have shape (n, d)")
    if mu.ndim != 2 or cov.ndim != 3:
        raise ValueError("means must be (k, d) and covariances must be (k, d, d)")
    k, d = mu.shape
    if cov.shape != (k, d, d):
        raise ValueError("covariances must have shape (k, d, d)")
    if w.shape != (k,):
        raise ValueError("weights must have shape (k,)")
    if np.any(w <= 0):
        raise ValueError("weights must be strictly positive")
    w = w / w.sum()

    comp_log = np.empty((x.shape[0], k), dtype=np.float64)
    log2pi = np.log(2.0 * np.pi)
    for j in range(k):
        sign, logdet = np.linalg.slogdet(cov[j])
        if sign <= 0:
            raise ValueError("Each covariance must be positive definite")
        inv_cov = np.linalg.inv(cov[j])
        diff = x - mu[j]
        mahal = np.einsum("ni,ij,nj->n", diff, inv_cov, diff)
        comp_log[:, j] = np.log(w[j]) - 0.5 * (d * log2pi + logdet + mahal)

    m = np.max(comp_log, axis=1, keepdims=True)
    return m[:, 0] + np.log(np.sum(np.exp(comp_log - m), axis=1))


def gmm_average_log_likelihood(
    samples: np.ndarray,
    weights: np.ndarray,
    means: np.ndarray,
    covariances: np.ndarray,
) -> float:
    """Average log-likelihood of samples under a target GMM."""
    return float(np.mean(gmm_logpdf(samples, weights, means, covariances)))


def estimate_mode_weights(samples: np.ndarray, means: np.ndarray) -> np.ndarray:
    """Estimate mixture weights by nearest-mean assignments."""
    x = np.asarray(samples, dtype=np.float64)
    mu = np.asarray(means, dtype=np.float64)
    if x.ndim != 2 or mu.ndim != 2 or x.shape[1] != mu.shape[1]:
        raise ValueError("samples and means must have shape (n, d) and (k, d)")
    d2 = _pairwise_sq_dists(x, mu)
    assignments = np.argmin(d2, axis=1)
    counts = np.bincount(assignments, minlength=mu.shape[0]).astype(np.float64)
    return counts / max(float(x.shape[0]), 1.0)


def evaluate_distribution_match_metrics(
    generated_samples: np.ndarray,
    target_samples: np.ndarray,
    *,
    target_weights: np.ndarray,
    target_means: np.ndarray,
    target_covariances: np.ndarray,
    n_swd_projections: int = 256,
    max_swd_samples: int = 4096,
    max_mmd_samples: int = 2000,
    seed: int = 0,
) -> dict[str, np.ndarray | float]:
    """Compute endpoint distribution metrics for generated vs target samples."""
    swd = sliced_wasserstein_distance(
        generated_samples,
        target_samples,
        n_projections=n_swd_projections,
        max_samples=max_swd_samples,
        seed=seed,
    )
    mmd2 = rbf_mmd(
        generated_samples,
        target_samples,
        max_samples=max_mmd_samples,
        seed=seed + 1,
    )
    gen_ll = gmm_average_log_likelihood(
        generated_samples,
        target_weights,
        target_means,
        target_covariances,
    )
    tgt_ll = gmm_average_log_likelihood(
        target_samples,
        target_weights,
        target_means,
        target_covariances,
    )
    gen_mode_w = estimate_mode_weights(generated_samples, target_means)
    tgt_mode_w = estimate_mode_weights(target_samples, target_means)
    mode_l1 = float(np.sum(np.abs(gen_mode_w - tgt_mode_w)))

    return {
        "swd": float(swd),
        "mmd2": float(mmd2),
        "avg_loglik_generated": float(gen_ll),
        "avg_loglik_target": float(tgt_ll),
        "mode_weight_l1": mode_l1,
        "generated_mode_weights": gen_mode_w.astype(np.float64),
        "target_mode_weights": tgt_mode_w.astype(np.float64),
    }


def save_fm_training_bundle(
    output_path: str | Path,
    *,
    x0: np.ndarray,
    x1: np.ndarray,
    extra: dict[str, np.ndarray] | None = None,
) -> Path:
    target = Path(output_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "x0": np.asarray(x0, dtype=np.float32),
        "x1": np.asarray(x1, dtype=np.float32),
    }
    if extra:
        for k, v in extra.items():
            payload[k] = np.asarray(v)
    np.savez_compressed(target, **payload)
    return target


def save_velocity_model(
    output_path: str | Path,
    *,
    model: nn.Module,
    config: dict[str, Any],
) -> Path:
    target = Path(output_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": config}, target)
    return target


def save_final_velocity_model(
    output_path: str | Path,
    *,
    model: nn.Module,
) -> Path:
    """Save the final trained model object without checkpoint metadata."""
    target = Path(output_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model, target)
    return target


def load_velocity_model(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[VelocityMLP3D, dict[str, Any]]:
    path = Path(checkpoint_path).expanduser()
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    cfg = ckpt.get("config", {})
    hidden = int(cfg.get("hidden_dim", 128))
    depth = int(cfg.get("depth", 3))
    model = build_velocity_mlp(hidden_dim=hidden, depth=depth)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    return model, cfg


def _slider_layout(*, frame_duration_ms: int = 80) -> dict[str, Any]:
    return dict(
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "y": 0,
                "x": 1.05,
                "xanchor": "left",
                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": frame_duration_ms, "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                    {
                        "label": "Pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                ],
            }
        ]
    )


def make_3d_trajectory_slider_figure(
    model: nn.Module,
    x0_subset: np.ndarray,
    t_frames: np.ndarray,
    device: torch.device,
    *,
    n_substeps: int = 4,
    marker_size: float = 4.0,
) -> go.Figure:
    """Plotly 3D scatter with time slider: particle positions along learned flow."""
    x0_subset = np.asarray(x0_subset, dtype=np.float32)
    t_frames = np.asarray(t_frames, dtype=np.float64)
    x_init = torch.from_numpy(x0_subset).to(device)
    traj = integrate_euler_3d(model, x_init, t_frames, n_substeps=n_substeps)
    traj_np = traj.detach().cpu().numpy()

    def trace_at(i: int) -> go.Scatter3d:
        pts = traj_np[i]
        return go.Scatter3d(
            x=pts[:, 0],
            y=pts[:, 1],
            z=pts[:, 2],
            mode="markers",
            marker=dict(size=marker_size, color="royalblue", opacity=0.85),
            name="particles",
        )

    frames = [
        go.Frame(
            data=[trace_at(i)],
            name=str(i),
            layout=dict(title_text=f"t = {t_frames[i]:.3f}"),
        )
        for i in range(len(t_frames))
    ]

    fig = go.Figure(data=[trace_at(0)], frames=frames)
    fig.update_layout(
        title=f"t = {t_frames[0]:.3f}",
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"),
        template="plotly_white",
        margin=dict(l=0, r=0, b=0, t=40),
        sliders=[
            {
                "active": 0,
                "steps": [
                    {
                        "args": [
                            [str(i)],
                            {
                                "frame": {"duration": 0, "redraw": True},
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                        "label": f"{t_frames[i]:.2f}",
                        "method": "animate",
                    }
                    for i in range(len(t_frames))
                ],
            }
        ],
        **_slider_layout(),
    )
    return fig


def make_3d_vector_field_slider_figure(
    model: nn.Module,
    bounds: tuple[float, float, float, float, float, float],
    grid_n: int,
    t_frames: np.ndarray,
    device: torch.device,
    *,
    scale: float = 0.35,
    render_mode: str = "arrows",
) -> go.Figure:
    """Plotly 3D vector field over a grid with a time slider.

    The default ``render_mode="arrows"`` uses Scatter3d line segments plus
    colored arrow tips. This is more reliable than animated Cone traces in
    notebook renderers such as VS Code/JupyterLab.
    """
    if grid_n < 2:
        raise ValueError("grid_n must be at least 2")
    if render_mode not in {"arrows", "cones"}:
        raise ValueError("render_mode must be either 'arrows' or 'cones'")

    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    xs = np.linspace(xmin, xmax, grid_n, dtype=np.float32)
    ys = np.linspace(ymin, ymax, grid_n, dtype=np.float32)
    zs = np.linspace(zmin, zmax, grid_n, dtype=np.float32)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    flat = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
    pos_t = torch.from_numpy(flat).to(device)
    spacing = float(np.median([xs[1] - xs[0], ys[1] - ys[0], zs[1] - zs[0]]))

    t_frames = np.asarray(t_frames, dtype=np.float64)
    if t_frames.size == 0:
        raise ValueError("t_frames must contain at least one time value")
    model.eval()

    field_cache: list[tuple[float, np.ndarray, np.ndarray]] = []
    for t_val in t_frames:
        t_b = torch.full((pos_t.shape[0], 1), float(t_val), device=device, dtype=pos_t.dtype)
        with torch.no_grad():
            vel = model(pos_t, t_b).cpu().numpy()
        speed = np.linalg.norm(vel, axis=1)
        field_cache.append((float(t_val), vel, speed))

    positive_speeds = np.concatenate([speed[speed > 0] for _, _, speed in field_cache])
    typical_speed = float(np.median(positive_speeds)) if positive_speeds.size else 1.0
    max_speed = float(np.max(positive_speeds)) if positive_speeds.size else 1.0

    def cones_at(i: int) -> list[go.Cone]:
        _, vel, _ = field_cache[i]
        return [
            go.Cone(
                x=flat[:, 0],
                y=flat[:, 1],
                z=flat[:, 2],
                u=vel[:, 0],
                v=vel[:, 1],
                w=vel[:, 2],
                colorscale="Viridis",
                sizemode="absolute",
                sizeref=scale,
                cmin=0.0,
                cmax=max_speed,
                opacity=0.8,
                showscale=True,
            )
        ]

    def arrows_at(i: int) -> list[go.Scatter3d]:
        _, vel, speed = field_cache[i]
        direction = np.zeros_like(vel)
        nonzero = speed > 1e-12
        direction[nonzero] = vel[nonzero] / speed[nonzero, None]

        relative_speed = np.clip(speed / typical_speed, 0.18, 1.8)
        length = scale * spacing * relative_speed
        tips = flat + direction * length[:, None]

        line_x: list[float | None] = []
        line_y: list[float | None] = []
        line_z: list[float | None] = []
        for start, end in zip(flat, tips):
            line_x.extend([float(start[0]), float(end[0]), None])
            line_y.extend([float(start[1]), float(end[1]), None])
            line_z.extend([float(start[2]), float(end[2]), None])

        shafts = go.Scatter3d(
            x=line_x,
            y=line_y,
            z=line_z,
            mode="lines",
            line=dict(color="rgba(37, 99, 235, 0.62)", width=4),
            hoverinfo="skip",
            name="velocity direction",
            showlegend=False,
        )
        tips_trace = go.Scatter3d(
            x=tips[:, 0],
            y=tips[:, 1],
            z=tips[:, 2],
            mode="markers",
            marker=dict(
                size=4.0,
                symbol="diamond",
                color=speed,
                colorscale="Viridis",
                cmin=0.0,
                cmax=max_speed,
                opacity=0.95,
                colorbar=dict(title="speed"),
            ),
            customdata=np.column_stack([flat, vel, speed]),
            hovertemplate=(
                "x=(%{customdata[0]:.2f}, %{customdata[1]:.2f}, %{customdata[2]:.2f})"
                "<br>v=(%{customdata[3]:.2f}, %{customdata[4]:.2f}, %{customdata[5]:.2f})"
                "<br>|v|=%{customdata[6]:.2f}<extra></extra>"
            ),
            name="speed",
            showlegend=False,
        )
        return [shafts, tips_trace]

    trace_at = cones_at if render_mode == "cones" else arrows_at

    frames = [
        go.Frame(
            data=trace_at(i),
            name=str(i),
            layout=dict(title_text=f"Vector field at t = {t:.3f}"),
        )
        for i, t in enumerate(t_frames)
    ]

    fig = go.Figure(data=trace_at(0), frames=frames)
    fig.update_layout(
        title=f"Vector field at t = {t_frames[0]:.3f}",
        scene=dict(
            xaxis=dict(title="x", range=[xmin, xmax]),
            yaxis=dict(title="y", range=[ymin, ymax]),
            zaxis=dict(title="z", range=[zmin, zmax]),
            aspectmode="data",
        ),
        template="plotly_white",
        margin=dict(l=0, r=0, b=0, t=40),
        sliders=[
            {
                "active": 0,
                "steps": [
                    {
                        "args": [
                            [str(i)],
                            {
                                "frame": {"duration": 0, "redraw": True},
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                        "label": f"{t_frames[i]:.2f}",
                        "method": "animate",
                    }
                    for i in range(len(t_frames))
                ],
            }
        ],
        **_slider_layout(),
    )
    return fig


def make_3d_density_mesh_slider_figure(
    model: nn.Module,
    x0_subset: np.ndarray,
    t_frames: np.ndarray,
    device: torch.device,
    *,
    grid_bins: int = 24,
    iso_quantile: float = 0.88,
    n_substeps: int = 4,
    xrange: tuple[float, float] | None = None,
    yrange: tuple[float, float] | None = None,
    zrange: tuple[float, float] | None = None,
) -> go.Figure:
    """
    Isosurface of binned point density along the flow (coarse voxel grid for speed).
    """
    x0_subset = np.asarray(x0_subset, dtype=np.float32)
    t_frames = np.asarray(t_frames, dtype=np.float64)
    x_init = torch.from_numpy(x0_subset).to(device)
    traj = integrate_euler_3d(model, x_init, t_frames, n_substeps=n_substeps)
    traj_np = traj.detach().cpu().numpy()

    all_pts = traj_np.reshape(-1, 3)
    if xrange is None:
        pad = 0.5
        xrange = (float(all_pts[:, 0].min()) - pad, float(all_pts[:, 0].max()) + pad)
    if yrange is None:
        pad = 0.5
        yrange = (float(all_pts[:, 1].min()) - pad, float(all_pts[:, 1].max()) + pad)
    if zrange is None:
        pad = 0.5
        zrange = (float(all_pts[:, 2].min()) - pad, float(all_pts[:, 2].max()) + pad)

    x_edges = np.linspace(xrange[0], xrange[1], grid_bins + 1)
    y_edges = np.linspace(yrange[0], yrange[1], grid_bins + 1)
    z_edges = np.linspace(zrange[0], zrange[1], grid_bins + 1)
    xc = 0.5 * (x_edges[:-1] + x_edges[1:])
    yc = 0.5 * (y_edges[:-1] + y_edges[1:])
    zc = 0.5 * (z_edges[:-1] + z_edges[1:])
    Xg, Yg, Zg = np.meshgrid(xc, yc, zc, indexing="ij")

    def isosurface_at(i: int) -> go.Isosurface:
        pts = traj_np[i]
        hist, _ = np.histogramdd(
            pts,
            bins=[x_edges, y_edges, z_edges],
        )
        hist = hist.astype(np.float64)
        if hist.max() <= 0:
            iso = 0.0
        else:
            iso = float(np.quantile(hist[hist > 0], iso_quantile))
        return go.Isosurface(
            x=Xg.ravel(),
            y=Yg.ravel(),
            z=Zg.ravel(),
            value=hist.ravel(),
            isomin=iso,
            isomax=iso,
            surface_count=1,
            caps=dict(x_show=False, y_show=False, z_show=False),
            opacity=0.55,
            colorscale="Blues",
            showscale=False,
        )

    frames = [
        go.Frame(
            data=[isosurface_at(i)],
            name=str(i),
            layout=dict(title_text=f"Density isosurface at t = {t_frames[i]:.3f}"),
        )
        for i in range(len(t_frames))
    ]

    fig = go.Figure(data=[isosurface_at(0)], frames=frames)
    fig.update_layout(
        title=f"Density isosurface at t = {t_frames[0]:.3f}",
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z", aspectmode="data"),
        template="plotly_white",
        margin=dict(l=0, r=0, b=0, t=40),
        sliders=[
            {
                "active": 0,
                "steps": [
                    {
                        "args": [
                            [str(i)],
                            {
                                "frame": {"duration": 0, "redraw": True},
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                        "label": f"{t_frames[i]:.2f}",
                        "method": "animate",
                    }
                    for i in range(len(t_frames))
                ],
            }
        ],
        **_slider_layout(),
    )
    return fig


def plot_mse_over_time(
    t_values: np.ndarray,
    mse: np.ndarray,
    *,
    use_plotly: bool = True,
):
    """Plot MSE vs time (Plotly line or matplotlib fallback)."""
    t_values = np.asarray(t_values)
    mse = np.asarray(mse)
    if use_plotly:
        fig = go.Figure(
            data=[
                go.Scatter(
                    x=t_values,
                    y=mse,
                    mode="lines+markers",
                    name="MSE",
                )
            ]
        )
        fig.update_layout(
            title="Flow-matching MSE vs time t",
            xaxis_title="t",
            yaxis_title=r"$\mathbb{E}\|v_\theta(x_t,t) - (x_1-x_0)\|^2$",
            template="plotly_white",
        )
        fig.show()
        return fig
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(t_values, mse, marker="o", ms=3)
    ax.set_xlabel("t")
    ax.set_ylabel("MSE")
    ax.set_title("Flow-matching MSE vs time t")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
    return fig
