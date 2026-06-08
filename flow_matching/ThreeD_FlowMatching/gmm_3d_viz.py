"""Sampling and Plotly visualization for a 3D Gaussian-mixture target."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

try:
    import torch
except ImportError:  # pragma: no cover - torch is expected but keep optional for docs/tests.
    torch = None


def sample_3d_gaussian(
    *,
    mean: np.ndarray | None = None,
    covariance: np.ndarray | None = None,
    n_samples: int = 4000,
    seed: int = 7,
) -> np.ndarray:
    """Draw samples from a single 3D Gaussian."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")

    mu = np.zeros(3, dtype=float) if mean is None else np.asarray(mean, dtype=float)
    sigma = (
        np.array(
            [
                [1.4, 0.5, 0.1],
                [0.5, 1.0, -0.2],
                [0.1, -0.2, 0.8],
            ],
            dtype=float,
        )
        if covariance is None
        else np.asarray(covariance, dtype=float)
    )
    if mu.shape != (3,):
        raise ValueError("mean must have shape (3,)")
    if sigma.shape != (3, 3):
        raise ValueError("covariance must have shape (3, 3)")

    rng = np.random.default_rng(seed)
    return rng.multivariate_normal(mean=mu, cov=sigma, size=n_samples, check_valid="warn")


def make_3d_gaussian_figure(
    samples: np.ndarray,
    *,
    marker_size: float = 3.5,
    marker_color: str = "mediumpurple",
) -> go.Figure:
    """Build an interactive Plotly 3D scatter plot for single-Gaussian samples."""
    if samples.ndim != 2 or samples.shape[1] != 3:
        raise ValueError("samples must have shape (n_samples, 3)")

    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=samples[:, 0],
                y=samples[:, 1],
                z=samples[:, 2],
                mode="markers",
                marker=dict(size=marker_size, color=marker_color, opacity=0.72),
                name="Gaussian samples",
            )
        ]
    )
    fig.update_layout(
        title="Samples from a 3D Gaussian",
        scene=dict(
            xaxis_title="x",
            yaxis_title="y",
            zaxis_title="z",
        ),
        template="plotly_white",
        margin=dict(l=0, r=0, b=0, t=40),
    )
    return fig


def _default_mixture_parameters() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return weights, means, and covariances for the notebook's target distribution."""
    weights = np.array([0.55, 0.30, 0.15], dtype=float)
    means = np.array(
        [
            [0.0, 6.0, 0.0],
            [6.0, 12.0, -1.0],
            [-10.0, 5.0, 3.0],
        ],
        dtype=float,
    )
    covariances = np.array(
        [
            [
                [1.2, 0.2, 0.0],
                [0.2, 0.8, 0.1],
                [0.0, 0.1, 0.6],
            ],
            [
                [0.5, 0.0, 0.0],
                [0.0, 1.5, 0.3],
                [0.0, 0.3, 0.9],
            ],
            [
                [2.0, -0.4, 0.0],
                [-0.4, 0.7, 0.0],
                [0.0, 0.0, 0.4],
            ],
        ],
        dtype=float,
    )
    return weights, means, covariances


def get_3d_gmm_target_parameters() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return copies of the fixed 3-component 3D GMM parameters."""
    weights, means, covariances = _default_mixture_parameters()
    return weights.copy(), means.copy(), covariances.copy()


def sample_3d_gaussian_mixture(
    *,
    n_samples: int = 4000,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw samples from the fixed 3-component 3D Gaussian mixture."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")

    weights, means, covariances = _default_mixture_parameters()
    rng = np.random.default_rng(seed)

    labels = rng.choice(len(weights), size=n_samples, p=weights)
    samples = np.zeros((n_samples, 3), dtype=float)

    for component in range(len(weights)):
        mask = labels == component
        n_component = int(mask.sum())
        if n_component == 0:
            continue
        samples[mask] = rng.multivariate_normal(
            mean=means[component],
            cov=covariances[component],
            size=n_component,
            check_valid="warn",
        )

    return samples, labels


def make_3d_gmm_figure(
    samples: np.ndarray,
    labels: np.ndarray,
    *,
    marker_size: float = 3.5,
) -> go.Figure:
    """Build an interactive Plotly 3D scatter plot for sampled points."""
    if samples.ndim != 2 or samples.shape[1] != 3:
        raise ValueError("samples must have shape (n_samples, 3)")
    if labels.ndim != 1 or labels.shape[0] != samples.shape[0]:
        raise ValueError("labels must have shape (n_samples,)")

    palette = ["royalblue", "darkorange", "seagreen"]
    names = ["Component 1", "Component 2", "Component 3"]

    fig = go.Figure()
    for k in range(3):
        mask = labels == k
        if not np.any(mask):
            continue
        points = samples[mask]
        fig.add_trace(
            go.Scatter3d(
                x=points[:, 0],
                y=points[:, 1],
                z=points[:, 2],
                mode="markers",
                marker=dict(size=marker_size, color=palette[k], opacity=0.75),
                name=names[k],
            )
        )

    fig.update_layout(
        title="Samples from a 3D Gaussian Mixture",
        scene=dict(
            xaxis_title="x",
            yaxis_title="y",
            zaxis_title="z",
        ),
        template="plotly_white",
        legend_title="Mixture Component",
        margin=dict(l=0, r=0, b=0, t=40),
    )
    return fig


def compute_ot_matching(
    base_samples: np.ndarray,
    data_samples: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute one-to-one OT matching using squared-Euclidean assignment cost."""
    if base_samples.ndim != 2 or base_samples.shape[1] != 3:
        raise ValueError("base_samples must have shape (n_samples, 3)")
    if data_samples.ndim != 2 or data_samples.shape[1] != 3:
        raise ValueError("data_samples must have shape (n_samples, 3)")
    if base_samples.shape[0] != data_samples.shape[0]:
        raise ValueError("base_samples and data_samples must have the same length")

    cost = cdist(base_samples, data_samples, metric="sqeuclidean")
    row_ind, col_ind = linear_sum_assignment(cost)

    # Enforce row order so perm[i] is matched data index for base i.
    order = np.argsort(row_ind)
    perm = col_ind[order]
    total_cost = float(cost[row_ind, col_ind].sum())
    return perm, total_cost


def compute_exact_ot_subset(
    base_samples: np.ndarray,
    data_samples: np.ndarray,
    *,
    subset_size: int = 3_000,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Compute exact OT matching on a random subset of pairs.

    Returns `(subset_indices, subset_perm, subset_cost)`, where `subset_perm` indexes only
    the subset arrays. This is mainly useful for visualization when full exact OT is too slow.
    """
    if base_samples.ndim != 2 or base_samples.shape[1] != 3:
        raise ValueError("base_samples must have shape (n_samples, 3)")
    if data_samples.ndim != 2 or data_samples.shape[1] != 3:
        raise ValueError("data_samples must have shape (n_samples, 3)")
    if base_samples.shape[0] != data_samples.shape[0]:
        raise ValueError("base_samples and data_samples must have the same length")
    if subset_size <= 0:
        raise ValueError("subset_size must be positive")

    n = base_samples.shape[0]
    m = min(subset_size, n)
    rng = np.random.default_rng(seed)
    subset_idx = rng.choice(n, size=m, replace=False)

    subset_perm, subset_cost = compute_ot_matching(
        base_samples[subset_idx],
        data_samples[subset_idx],
    )
    return subset_idx, subset_perm, subset_cost


def compute_random_matching(
    base_samples: np.ndarray,
    data_samples: np.ndarray,
    *,
    seed: int = 7,
) -> tuple[np.ndarray, float]:
    """Fast one-to-one random coupling for large-scale flow-matching training."""
    if base_samples.ndim != 2 or base_samples.shape[1] != 3:
        raise ValueError("base_samples must have shape (n_samples, 3)")
    if data_samples.ndim != 2 or data_samples.shape[1] != 3:
        raise ValueError("data_samples must have shape (n_samples, 3)")
    if base_samples.shape[0] != data_samples.shape[0]:
        raise ValueError("base_samples and data_samples must have the same length")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(base_samples.shape[0])
    diff = base_samples - data_samples[perm]
    total_cost = float(np.sum(diff * diff))
    return perm.astype(np.int64), total_cost


def _resolve_torch_device(device: str | None = None) -> "torch.device":
    if torch is None:
        raise ImportError("PyTorch is required for sinkhorn matching.")
    if device is not None:
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _sinkhorn_plan_batched(
    cost: "torch.Tensor",
    *,
    epsilon: float,
    n_iters: int,
) -> "torch.Tensor":
    """Batched Sinkhorn in log domain with uniform marginals."""
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    if n_iters <= 0:
        raise ValueError("n_iters must be positive")

    nb, b, _ = cost.shape
    log_k = -cost / epsilon
    log_u = torch.full((nb, b), -np.log(b), device=cost.device, dtype=cost.dtype)
    log_v = torch.full((nb, b), -np.log(b), device=cost.device, dtype=cost.dtype)
    f = torch.zeros_like(log_u)
    g = torch.zeros_like(log_v)

    for _ in range(n_iters):
        f = log_u - torch.logsumexp(log_k + g[:, None, :], dim=2)
        g = log_v - torch.logsumexp(log_k + f[:, :, None], dim=1)

    log_p = log_k + f[:, :, None] + g[:, None, :]
    return torch.exp(log_p)


def compute_sinkhorn_block_matching(
    base_samples: np.ndarray,
    data_samples: np.ndarray,
    *,
    block_size: int = 512,
    block_batch_size: int = 8,
    epsilon: float = 0.5,
    n_iters: int = 80,
    seed: int = 7,
    device: str | None = None,
) -> tuple[np.ndarray, float]:
    """
    Approximate one-to-one matching via blockwise batched Sinkhorn + local assignment.

    We first shuffle indices, split into blocks, solve each block with a batched Sinkhorn
    transport plan (GPU/CPU parallel), then extract a permutation in each block using
    Hungarian on `-plan` (maximizes transport mass).
    """
    if base_samples.ndim != 2 or base_samples.shape[1] != 3:
        raise ValueError("base_samples must have shape (n_samples, 3)")
    if data_samples.ndim != 2 or data_samples.shape[1] != 3:
        raise ValueError("data_samples must have shape (n_samples, 3)")
    if base_samples.shape[0] != data_samples.shape[0]:
        raise ValueError("base_samples and data_samples must have the same length")
    if block_size <= 1:
        raise ValueError("block_size must be at least 2")
    if block_batch_size <= 0:
        raise ValueError("block_batch_size must be positive")

    torch_device = _resolve_torch_device(device)
    x0 = np.asarray(base_samples, dtype=np.float32)
    x1 = np.asarray(data_samples, dtype=np.float32)
    n = x0.shape[0]
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(n)

    perm = np.empty(n, dtype=np.int64)

    n_full = n // block_size
    tail_start = n_full * block_size
    if n_full > 0:
        block_index_matrix = shuffled[:tail_start].reshape(n_full, block_size)
        for start in range(0, n_full, block_batch_size):
            end = min(start + block_batch_size, n_full)
            ids_batch = block_index_matrix[start:end]

            x0_batch = torch.from_numpy(x0[ids_batch]).to(torch_device)
            x1_batch = torch.from_numpy(x1[ids_batch]).to(torch_device)

            cost_batch = ((x0_batch[:, :, None, :] - x1_batch[:, None, :, :]) ** 2).sum(dim=3)
            plan_batch = _sinkhorn_plan_batched(cost_batch, epsilon=epsilon, n_iters=n_iters)
            plan_np = plan_batch.detach().cpu().numpy()

            for k in range(ids_batch.shape[0]):
                ids = ids_batch[k]
                row_ind, col_ind = linear_sum_assignment(-plan_np[k])
                order = np.argsort(row_ind)
                perm[ids] = ids[col_ind[order]]

    if tail_start < n:
        tail_ids = shuffled[tail_start:]
        tail_perm, _ = compute_ot_matching(x0[tail_ids], x1[tail_ids])
        perm[tail_ids] = tail_ids[tail_perm]

    diff = x0 - x1[perm]
    total_cost = float(np.sum(diff * diff))
    return perm, total_cost


def compute_training_matching(
    base_samples: np.ndarray,
    data_samples: np.ndarray,
    *,
    method: str = "random",
    seed: int = 7,
    block_size: int = 512,
    block_batch_size: int = 8,
    sinkhorn_epsilon: float = 0.5,
    sinkhorn_iters: int = 80,
    device: str | None = None,
) -> tuple[np.ndarray, float]:
    """
    Build one-to-one pairings for training with scalable methods.

    - `method="random"`: random coupling (fastest).
    - `method="sinkhorn"`: blockwise batched Sinkhorn approximation.
    - `method="exact"`: full exact OT (slow, memory-heavy for large n).
    """
    method_norm = method.strip().lower()
    if method_norm == "random":
        return compute_random_matching(base_samples, data_samples, seed=seed)
    if method_norm == "sinkhorn":
        return compute_sinkhorn_block_matching(
            base_samples,
            data_samples,
            block_size=block_size,
            block_batch_size=block_batch_size,
            epsilon=sinkhorn_epsilon,
            n_iters=sinkhorn_iters,
            seed=seed,
            device=device,
        )
    if method_norm == "exact":
        return compute_ot_matching(base_samples, data_samples)
    raise ValueError("method must be one of: 'random', 'sinkhorn', 'exact'")


def make_3d_ot_paths_figure(
    base_samples: np.ndarray,
    data_samples: np.ndarray,
    ot_perm: np.ndarray,
    *,
    subset_size: int = 80,
    seed: int = 7,
) -> go.Figure:
    """Visualize OT pairings with connecting line segments for a random subset."""
    if ot_perm.ndim != 1 or ot_perm.shape[0] != base_samples.shape[0]:
        raise ValueError("ot_perm must have shape (n_samples,)")
    n = base_samples.shape[0]
    if subset_size <= 0:
        raise ValueError("subset_size must be positive")
    subset = min(subset_size, n)

    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=subset, replace=False)

    x0 = base_samples[idx]
    x1 = data_samples[ot_perm[idx]]

    line_x: list[float | None] = []
    line_y: list[float | None] = []
    line_z: list[float | None] = []
    for a, b in zip(x0, x1):
        line_x.extend([float(a[0]), float(b[0]), None])
        line_y.extend([float(a[1]), float(b[1]), None])
        line_z.extend([float(a[2]), float(b[2]), None])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=x0[:, 0],
            y=x0[:, 1],
            z=x0[:, 2],
            mode="markers",
            marker=dict(size=4.2, color="royalblue", opacity=0.9),
            name="Base subset",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=x1[:, 0],
            y=x1[:, 1],
            z=x1[:, 2],
            mode="markers",
            marker=dict(size=4.2, color="darkorange", opacity=0.9),
            name="Matched data subset",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=line_x,
            y=line_y,
            z=line_z,
            mode="lines",
            line=dict(color="rgba(70,70,70,0.45)", width=3),
            name="OT paths",
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        title=f"3D OT pairings (showing {subset} matched paths)",
        scene=dict(xaxis_title="x", yaxis_title="y", zaxis_title="z"),
        template="plotly_white",
        margin=dict(l=0, r=0, b=0, t=40),
    )
    return fig


def save_ot_flow_matching_data(
    output_path: str | Path,
    *,
    base_samples: np.ndarray,
    data_samples: np.ndarray,
    ot_perm: np.ndarray,
) -> Path:
    """Save OT-paired samples for later flow-matching training."""
    target = Path(output_path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)

    matched_data = data_samples[ot_perm]
    np.savez_compressed(
        target,
        x0=base_samples.astype(np.float32),
        x1=matched_data.astype(np.float32),
        data_samples=data_samples.astype(np.float32),
        ot_perm=ot_perm.astype(np.int64),
    )
    return target
