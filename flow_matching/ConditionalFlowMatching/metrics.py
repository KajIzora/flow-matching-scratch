"""Distribution and point-estimate metrics for conditional posterior samples."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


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
    """Approximate sliced Wasserstein-1 distance between two point clouds in $\\mathbb{R}^d$."""
    x = np.asarray(samples_a, dtype=np.float64)
    y = np.asarray(samples_b, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError("samples_a and samples_b must have shape (n, d) and share d")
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


def rbf_mmd_squared(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    *,
    gamma: float | None = None,
    max_samples: int = 2000,
    seed: int = 0,
) -> float:
    """Unbiased MMD$^2$ with an RBF kernel between empirical measures."""
    x = np.asarray(samples_a, dtype=np.float64)
    y = np.asarray(samples_b, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1]:
        raise ValueError("samples_a and samples_b must have shape (n, d) and share d")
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


def posterior_mean_l2_errors(
    theta_ref: np.ndarray,
    samples: np.ndarray,
) -> np.ndarray:
    """Per-image $\\|\\mathbb{E}[\\hat\\theta] - \\theta^{\\mathrm{ref}}\\|_2$ in same units as inputs.

    ``theta_ref`` is ``(B, 2)``, ``samples`` is ``(B, K, 2)``.
    """
    ref = np.asarray(theta_ref, dtype=np.float64)
    s = np.asarray(samples, dtype=np.float64)
    if ref.shape[0] != s.shape[0]:
        raise ValueError("batch dimension must match")
    mean_s = s.mean(axis=1)
    return np.linalg.norm(mean_s - ref, axis=1)


def pooled_distribution_metrics(
    theta_ref: np.ndarray,
    samples_flat: np.ndarray,
    *,
    n_projections: int = 256,
    max_samples: int = 4096,
    mmd_max_samples: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Compare reference centers (one per image) to pooled posterior samples (many per image)."""
    a = np.asarray(theta_ref, dtype=np.float64)
    b = np.asarray(samples_flat, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError("expected (N,2) arrays")
    sw = sliced_wasserstein_distance(
        a, b, n_projections=n_projections, max_samples=max_samples, seed=seed
    )
    mmd2 = rbf_mmd_squared(a, b, max_samples=mmd_max_samples, seed=seed + 1)
    return {"sliced_wasserstein_1": sw, "rbf_mmd_squared": mmd2}


def per_category_pooled_metrics(
    theta_ref: np.ndarray,
    samples: np.ndarray,
    categories: list[str],
    *,
    n_projections: int = 128,
    max_samples: int = 2048,
    mmd_max_samples: int = 1500,
    seed: int = 0,
    min_count: int = 4,
) -> dict[str, dict[str, float | int]]:
    """Pool $\\theta^{\\mathrm{ref}}$ and all posterior samples within each category string."""
    ref = np.asarray(theta_ref, dtype=np.float64)
    samp = np.asarray(samples, dtype=np.float64)
    if ref.shape[0] != len(categories) or samp.shape[0] != len(categories):
        raise ValueError("length mismatch")

    unique_cats = sorted(set(categories))
    out: dict[str, dict[str, float | int]] = {}
    for ci, cat in enumerate(unique_cats):
        mask = np.array([c == cat for c in categories], dtype=bool)
        n = int(mask.sum())
        if n < min_count:
            out[cat] = {"n_images": n, "skipped": 1}
            continue
        a = ref[mask]
        b = samp[mask].reshape(-1, samp.shape[-1])
        try:
            sw = sliced_wasserstein_distance(
                a, b, n_projections=n_projections, max_samples=max_samples, seed=seed + ci
            )
            mmd2 = rbf_mmd_squared(a, b, max_samples=mmd_max_samples, seed=seed + ci + 17)
        except ValueError:
            out[cat] = {"n_images": n, "skipped": 1}
            continue
        out[cat] = {
            "n_images": n,
            "sliced_wasserstein_1": sw,
            "rbf_mmd_squared": mmd2,
            "skipped": 0,
        }
    return out


def save_posterior_metrics_npz(path: str | Path, **arrays: Any) -> None:
    """Save keyword arrays to a compressed ``.npz`` file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(path), **arrays)


def load_posterior_metrics_bundle(path: str | Path) -> dict[str, Any]:
    """Load a bundle written by ``save_posterior_metrics_npz`` for plotting / inspection.

    Expects at least ``theta_ref``, ``samples``, and ``categories``. Optional keys
    include ``imgs`` (normalized ``(N,1,H,W)``), ``pooled_sliced_w1``, ``pooled_rbf_mmd2``,
    error scalars, and ``by_cat_json`` (UTF-8 JSON string for per-category metrics).
    """
    import json

    p = Path(path)
    with np.load(p, allow_pickle=True) as z:
        keys = list(z.files)
        raw = {k: z[k] for k in keys}

    def _fscalar(name: str) -> float | None:
        if name not in raw:
            return None
        return float(np.asarray(raw[name]).reshape(()))

    cats = raw["categories"]
    if hasattr(cats, "tolist"):
        cats = cats.tolist()

    by_cat: dict[str, Any] | None = None
    if "by_cat_json" in raw:
        j = raw["by_cat_json"]
        s = str(j.item()) if j.ndim == 0 else str(j[0])
        by_cat = json.loads(s)

    out: dict[str, Any] = {
        "path": p,
        "theta_ref": np.asarray(raw["theta_ref"], dtype=np.float32),
        "samples": np.asarray(raw["samples"], dtype=np.float32),
        "categories": cats,
        "pooled_sliced_w1": _fscalar("pooled_sliced_w1"),
        "pooled_rbf_mmd2": _fscalar("pooled_rbf_mmd2"),
        "err_mean_l2": _fscalar("err_mean_l2"),
        "err_median_l2": _fscalar("err_median_l2"),
        "err_p90_l2": _fscalar("err_p90_l2"),
        "by_cat": by_cat,
    }
    if "imgs" in raw:
        out["imgs"] = np.asarray(raw["imgs"], dtype=np.float32)
    return out


def summarize_posterior_errors(
    theta_ref: np.ndarray,
    samples: np.ndarray,
) -> dict[str, float]:
    """Mean / median / p90 of per-image posterior-mean L2 error."""
    err = posterior_mean_l2_errors(theta_ref, samples)
    return {
        "mean_l2": float(np.mean(err)),
        "median_l2": float(np.median(err)),
        "p90_l2": float(np.percentile(err, 90)),
    }
