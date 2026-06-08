"""Quick visualizations for the bag-world simulator used in ConditionalFlowMatching."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .data_gen import (
    BAG_H,
    BAG_W,
    CATEGORIES,
    IMG_SIZE,
    render_observation,
    sample_center,
)


def plot_category_grid(
    seed: int = 0,
    per_category: int = 4,
    *,
    apply_augmentations: bool = True,
    figsize_per_tile: float = 1.6,
) -> plt.Figure:
    """One row per category, `per_category` sample observations across each row."""
    rng = np.random.default_rng(seed)
    n_cats = len(CATEGORIES)
    fig, axes = plt.subplots(
        n_cats,
        per_category,
        figsize=(figsize_per_tile * per_category, figsize_per_tile * n_cats),
        constrained_layout=True,
    )

    for r, cat in enumerate(CATEGORIES):
        for c in range(per_category):
            cx, cy = sample_center(rng, cat)
            img = render_observation(cx, cy, rng=rng, apply_augmentations=apply_augmentations)
            ax = axes[r, c]
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(cat, fontsize=10)
            ax.set_title(f"(cx={cx:.1f}, cy={cy:.1f})", fontsize=8)

    hw, hh = BAG_W / 2.0, BAG_H / 2.0
    fig.suptitle(
        f"Bag-world observations  (image {IMG_SIZE}x{IMG_SIZE}, bag {BAG_W}x{BAG_H} -> hw={hw}, hh={hh})",
        fontsize=11,
    )
    return fig


def plot_prior_scatter(
    n: int = 2000,
    seed: int = 0,
    category_weights: dict[str, float] | None = None,
) -> plt.Figure:
    """Scatter of sampled centers (c_x, c_y) colored by category, with the image frame drawn."""
    from .data_gen import default_category_weights

    rng = np.random.default_rng(seed)
    cw = category_weights or default_category_weights()
    cats = list(cw.keys())
    weights = np.array([cw[c] for c in cats], dtype=np.float64)
    weights /= weights.sum()
    choices = rng.choice(cats, size=n, p=weights)

    centers = np.empty((n, 2), dtype=np.float32)
    for i in range(n):
        cx, cy = sample_center(rng, choices[i])
        centers[i] = (cx, cy)

    fig, ax = plt.subplots(figsize=(6, 6), constrained_layout=True)
    for cat in cats:
        mask = np.array([c == cat for c in choices])
        ax.scatter(centers[mask, 0], centers[mask, 1], s=6, alpha=0.4, label=cat)

    ax.add_patch(
        plt.Rectangle((0, 0), IMG_SIZE, IMG_SIZE, fill=False, edgecolor="black", lw=1.5, label="frame"),
    )
    ax.set_xlabel(r"$c_x$")
    ax.set_ylabel(r"$c_y$  (down = +y)")
    ax.set_title("Prior over bag centers  $p(x)$")
    ax.set_aspect("equal")
    ax.set_xlim(-IMG_SIZE, 2 * IMG_SIZE)
    ax.set_ylim(2 * IMG_SIZE, -IMG_SIZE)
    ax.legend(loc="upper right", fontsize=8)
    return fig


def plot_conditional_mse_over_time(
    t_values: np.ndarray,
    mse: np.ndarray,
    *,
    log_y: bool = True,
    title: str | None = None,
) -> plt.Figure:
    """Matplotlib line plot of conditional FM MSE vs $t$ (from ``evaluate_conditional_mse_over_time``)."""
    t_values = np.asarray(t_values, dtype=np.float64)
    mse = np.asarray(mse, dtype=np.float64)
    fig, ax = plt.subplots(figsize=(7, 3.8), constrained_layout=True)
    ax.plot(t_values, mse, marker="o", ms=4, lw=1.5)
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"MSE  $\mathbb{E}\|v_\theta - u_t\|^2$")
    ax.set_title(title or "Conditional flow-matching MSE vs time")
    ax.grid(alpha=0.3)
    if log_y:
        ax.set_yscale("log")
    return fig


def plot_conditional_mse_by_time_bin(
    t_bin_edges: np.ndarray,
    bin_mse: np.ndarray,
    *,
    log_y: bool = True,
) -> plt.Figure:
    """Bar / step plot of average MSE in each uniform $t$-bin."""
    centers = 0.5 * (t_bin_edges[:-1] + t_bin_edges[1:])
    fig, ax = plt.subplots(figsize=(7, 3.8), constrained_layout=True)
    ax.bar(centers, bin_mse, width=0.85 / len(centers), align="center", alpha=0.85)
    ax.set_xlabel(r"$t$ (bin center)")
    ax.set_ylabel("mean MSE in bin")
    ax.set_title("Conditional FM MSE by $t$ bin")
    ax.grid(alpha=0.3, axis="y")
    if log_y:
        ax.set_yscale("log")
    return fig


def plot_posterior_point_cloud_2d(
    samples: np.ndarray,
    theta_ref: np.ndarray | None = None,
    *,
    denormalize: bool = False,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    figsize: tuple[float, float] = (5.2, 5.2),
) -> plt.Figure:
    """Scatter of posterior samples in $\\theta$-space; optional reference point."""
    from .training_data import denormalize_center

    s = np.asarray(samples, dtype=np.float64)
    if s.ndim != 2 or s.shape[1] != 2:
        raise ValueError("samples must have shape (K, 2)")
    if denormalize:
        s = denormalize_center(s.astype(np.float32))
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    ax.scatter(s[:, 0], s[:, 1], s=12, alpha=0.35, label="posterior samples")
    if theta_ref is not None:
        r = np.asarray(theta_ref, dtype=np.float64).reshape(2)
        if denormalize:
            r = denormalize_center(r.astype(np.float32))
        ax.scatter(r[0], r[1], c="red", s=80, marker="*", zorder=5, label=r"$\theta_1$ (sim)")
    ax.set_aspect("equal")
    ax.set_xlabel(xlabel or (r"$c_x$" if denormalize else r"$\theta_x$ (norm.)"))
    ax.set_ylabel(ylabel or (r"$c_y$" if denormalize else r"$\theta_y$ (norm.)"))
    ax.set_title(title or "Posterior samples")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)
    return fig


def plot_posterior_marginal_histograms(
    samples: np.ndarray,
    theta_ref: np.ndarray | None = None,
    *,
    denormalize: bool = False,
    bins: int = 40,
    figsize: tuple[float, float] = (7.0, 3.2),
) -> plt.Figure:
    """1D histograms of $x$ and $y$ coordinates vs optional reference vertical lines."""
    from .training_data import denormalize_center

    s = np.asarray(samples, dtype=np.float64)
    if denormalize:
        s = denormalize_center(s.astype(np.float32))
    fig, axes = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)
    axes[0].hist(s[:, 0], bins=bins, density=True, alpha=0.75, color="C0")
    axes[1].hist(s[:, 1], bins=bins, density=True, alpha=0.75, color="C1")
    if theta_ref is not None:
        r = np.asarray(theta_ref, dtype=np.float64).reshape(2)
        if denormalize:
            r = denormalize_center(r.astype(np.float32))
        for ax, val, lab in zip(axes, r, ("x", "y")):
            ax.axvline(val, color="red", lw=2, ls="--", label=rf"sim $\theta_{lab}$")
            ax.legend(fontsize=7)
    axes[0].set_title("Marginal (first coord.)")
    axes[1].set_title("Marginal (second coord.)")
    axes[0].set_xlabel(r"$x$" if denormalize else r"$\theta_0$")
    axes[1].set_xlabel(r"$y$" if denormalize else r"$\theta_1$")
    for ax in axes:
        ax.set_ylabel("density")
        ax.grid(alpha=0.25)
    return fig


def plot_posterior_panel_for_image(
    image_chw: np.ndarray,
    samples: np.ndarray,
    theta_ref: np.ndarray | None = None,
    *,
    denormalize: bool = False,
    category: str | None = None,
    figsize: tuple[float, float] = (9.0, 4.2),
    show_full_frame: bool = True,
    pad_frac: float = 0.25,
) -> plt.Figure:
    """One row: observation image | 2D cloud | marginal histograms.

    If ``show_full_frame`` is True, the scatter axis uses the usual padded domain
    around the image frame (pixel $[0, H]^2$ when ``denormalize`` is True, or
    about $[-1,1]^2$ in normalized coordinates). If any posterior sample or
    ``theta_ref`` lies outside that box, the limits grow to include those points
    with the same style of padding; otherwise the default padded box is used.
    """
    from matplotlib.patches import Rectangle

    from .data_gen import IMG_SIZE
    from .training_data import denormalize_image

    img = np.asarray(image_chw, dtype=np.float32)
    if img.ndim == 3 and img.shape[0] == 1:
        img_hw = img[0]
    elif img.ndim == 2:
        img_hw = img
    else:
        raise ValueError("image_chw must be (1,H,W) or (H,W)")
    disp = denormalize_image(img_hw) if img_hw.max() <= 1.5 else img_hw

    fig = plt.figure(figsize=figsize, constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.15, 1.35])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    ax0.imshow(disp, cmap="gray", vmin=0, vmax=255)
    ax0.set_title(category or "observation")
    ax0.axis("off")

    s = np.asarray(samples, dtype=np.float64)
    r: np.ndarray | None = None
    if denormalize:
        from .training_data import denormalize_center

        s = denormalize_center(s.astype(np.float32))
        if theta_ref is not None:
            r = denormalize_center(np.asarray(theta_ref, dtype=np.float32).reshape(2))
    elif theta_ref is not None:
        r = np.asarray(theta_ref, dtype=np.float64).reshape(2)
    ax1.scatter(s[:, 0], s[:, 1], s=10, alpha=0.35)
    if r is not None:
        ax1.scatter(r[0], r[1], c="red", s=90, marker="*", zorder=5, label="sim")
        ax1.legend(fontsize=7)
    ax1.set_aspect("equal")
    ax1.set_xlabel(r"$c_x$" if denormalize else r"$\theta_x$")
    ax1.set_ylabel(r"$c_y$" if denormalize else r"$\theta_y$")
    ax1.set_title("Posterior samples")
    ax1.grid(alpha=0.25)

    if show_full_frame:
        sx_min = float(np.min(s[:, 0]))
        sx_max = float(np.max(s[:, 0]))
        sy_min = float(np.min(s[:, 1]))
        sy_max = float(np.max(s[:, 1]))
        if r is not None:
            sx_min = min(sx_min, float(r[0]))
            sx_max = max(sx_max, float(r[0]))
            sy_min = min(sy_min, float(r[1]))
            sy_max = max(sy_max, float(r[1]))

        if denormalize:
            pad = float(pad_frac) * float(IMG_SIZE)
            cx_lo_def, cx_hi_def = -pad, float(IMG_SIZE) + pad
            cy_lo_def, cy_hi_def = -pad, float(IMG_SIZE) + pad
            cx_lo = cx_lo_def if sx_min >= cx_lo_def else sx_min - pad
            cx_hi = cx_hi_def if sx_max <= cx_hi_def else sx_max + pad
            cy_lo = cy_lo_def if sy_min >= cy_lo_def else sy_min - pad
            cy_hi = cy_hi_def if sy_max <= cy_hi_def else sy_max + pad
            ax1.set_xlim(cx_lo, cx_hi)
            # Image coordinates: $y$ increases downward (match ``imshow`` / prior plots).
            ax1.set_ylim(cy_hi, cy_lo)
            ax1.add_patch(
                Rectangle((0, 0), float(IMG_SIZE), float(IMG_SIZE), fill=False, edgecolor="0.3", lw=1.0),
            )
        else:
            lim = 1.0 + float(pad_frac) * 4.0
            pad = float(pad_frac) * max(1.0, lim)
            lo_def, hi_def = -lim, lim
            x_lo = lo_def if sx_min >= lo_def else sx_min - pad
            x_hi = hi_def if sx_max <= hi_def else sx_max + pad
            y_lo = lo_def if sy_min >= lo_def else sy_min - pad
            y_hi = hi_def if sy_max <= hi_def else sy_max + pad
            ax1.set_xlim(x_lo, x_hi)
            ax1.set_ylim(y_lo, y_hi)
            ax1.axhline(0.0, color="0.85", lw=0.8, zorder=0)
            ax1.axvline(0.0, color="0.85", lw=0.8, zorder=0)

    ax2.hist(s[:, 0], bins=35, density=True, alpha=0.55, label="coord 0")
    ax2.hist(s[:, 1], bins=35, density=True, alpha=0.55, label="coord 1")
    if r is not None:
        ax2.axvline(r[0], color="C0", ls="--", lw=1.5)
        ax2.axvline(r[1], color="C1", ls="--", lw=1.5)
    ax2.set_title("Overlaid marginals (shared x-axis)")
    ax2.set_xlabel("value")
    ax2.set_ylabel("density")
    ax2.legend(fontsize=7)
    ax2.grid(alpha=0.25)

    return fig


def plot_posterior_trajectories_2d(
    trajectories: np.ndarray,
    *,
    max_paths: int = 40,
    alpha: float = 0.25,
    figsize: tuple[float, float] = (5.2, 5.2),
) -> plt.Figure:
    """Plot a subset of $(\\theta_x, \\theta_y)$ trajectories over time (first index is $t$).

    ``trajectories`` has shape ``(n_time, n_paths, 2)``.
    """
    tr = np.asarray(trajectories, dtype=np.float64)
    if tr.ndim != 3 or tr.shape[2] != 2:
        raise ValueError("trajectories must be (n_time, n_paths, 2)")
    n_paths = min(max_paths, tr.shape[1])
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    for j in range(n_paths):
        p = tr[:, j, :]
        ax.plot(p[:, 0], p[:, 1], lw=0.8, alpha=alpha)
        ax.scatter(p[0, 0], p[0, 1], s=8, c="C0", alpha=0.5)
        ax.scatter(p[-1, 0], p[-1, 1], s=8, c="C1", alpha=0.5)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\theta_x$")
    ax.set_ylabel(r"$\theta_y$")
    ax.set_title(f"Posterior paths (showing {n_paths})")
    ax.grid(alpha=0.25)
    return fig


def plot_posterior_trajectory_snapshot_2d(
    trajectories: np.ndarray,
    t_values: np.ndarray,
    t_index: int,
    *,
    max_paths: int = 160,
    show_history: bool = True,
    figsize: tuple[float, float] = (5.6, 5.6),
    pad_frac: float = 0.10,
) -> plt.Figure:
    """Snapshot of posterior trajectories at one time index in normalized coordinates."""
    tr = np.asarray(trajectories, dtype=np.float64)
    ts = np.asarray(t_values, dtype=np.float64).reshape(-1)
    if tr.ndim != 3 or tr.shape[2] != 2:
        raise ValueError("trajectories must be (n_time, n_paths, 2)")
    if ts.shape[0] != tr.shape[0]:
        raise ValueError("t_values length must match trajectories first dimension")
    idx = int(np.clip(int(t_index), 0, tr.shape[0] - 1))
    n_paths = min(int(max_paths), tr.shape[1])
    view = tr[:, :n_paths, :]

    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    if show_history:
        for j in range(n_paths):
            ax.plot(view[: idx + 1, j, 0], view[: idx + 1, j, 1], lw=0.7, alpha=0.18, color="0.45")

    now = view[idx]
    start = view[0]
    end = view[-1]
    ax.scatter(start[:, 0], start[:, 1], s=9, alpha=0.35, label=r"$t_0$ (Gaussian)", color="C0")
    ax.scatter(now[:, 0], now[:, 1], s=12, alpha=0.55, label=rf"$t={ts[idx]:.3f}$", color="black")
    ax.scatter(end[:, 0], end[:, 1], s=9, alpha=0.35, label=r"$t_1$ (posterior)", color="C3")

    lim = max(1.5, float(np.max(np.abs(view))))
    lim *= 1.0 + float(pad_frac)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\theta_x$ (normalized)")
    ax.set_ylabel(r"$\theta_y$ (normalized)")
    ax.set_title(f"Trajectory snapshot (n={n_paths})")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    return fig


def evaluate_conditional_velocity_field_grid(
    model,
    image_chw: np.ndarray,
    device,
    t_value: float,
    *,
    theta_lim: float = 3.0,
    grid_n: int = 21,
    batch_size: int = 1024,
) -> dict[str, np.ndarray]:
    """Evaluate $v_\\theta(\\theta_t, t, I)$ over a 2D normalized coordinate grid."""
    import torch

    img = np.asarray(image_chw, dtype=np.float32)
    if img.ndim == 2:
        img = img[None, None, ...]
    elif img.ndim == 3:
        if img.shape[0] == 1:
            img = img[None, ...]
        else:
            raise ValueError("image_chw with ndim=3 must be (1, H, W)")
    elif img.ndim != 4:
        raise ValueError("image_chw must be (H,W), (1,H,W), or (1,1,H,W)")
    if img.shape[0] != 1:
        raise ValueError("image batch must have size 1")

    gx = np.linspace(-float(theta_lim), float(theta_lim), int(grid_n), dtype=np.float32)
    gy = np.linspace(-float(theta_lim), float(theta_lim), int(grid_n), dtype=np.float32)
    xx, yy = np.meshgrid(gx, gy)
    pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).astype(np.float32)

    model.eval()
    img_t = torch.from_numpy(img).to(device=device, dtype=torch.float32)
    vel_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, pts.shape[0], batch_size):
            end = min(start + batch_size, pts.shape[0])
            p = torch.from_numpy(pts[start:end]).to(device=device, dtype=torch.float32)
            t = torch.full((end - start,), float(t_value), device=device, dtype=torch.float32)
            ib = img_t.expand(end - start, -1, -1, -1)
            v = model(p, t, ib).detach().cpu().numpy().astype(np.float32)
            vel_chunks.append(v)
    vel = np.concatenate(vel_chunks, axis=0).reshape(int(grid_n), int(grid_n), 2)
    speed = np.linalg.norm(vel, axis=-1)
    return {
        "x_grid": xx.astype(np.float32),
        "y_grid": yy.astype(np.float32),
        "vx": vel[..., 0],
        "vy": vel[..., 1],
        "speed": speed.astype(np.float32),
        "t_value": np.array(float(t_value), dtype=np.float32),
    }


def plot_velocity_field_quiver(
    field: dict[str, np.ndarray],
    *,
    figsize: tuple[float, float] = (6.0, 6.0),
    normalize_vectors: bool = False,
) -> plt.Figure:
    """Plot a normalized-coordinate quiver for ``evaluate_conditional_velocity_field_grid`` output."""
    x = np.asarray(field["x_grid"], dtype=np.float64)
    y = np.asarray(field["y_grid"], dtype=np.float64)
    vx = np.asarray(field["vx"], dtype=np.float64)
    vy = np.asarray(field["vy"], dtype=np.float64)
    sp = np.asarray(field["speed"], dtype=np.float64)
    t_val = float(np.asarray(field["t_value"]).reshape(()))

    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    if normalize_vectors:
        denom = np.maximum(sp, 1e-8)
        u = vx / denom
        v = vy / denom
    else:
        u = vx
        v = vy
    ax.quiver(x, y, u, v, sp, angles="xy", scale_units="xy", scale=1.0, cmap="viridis", alpha=0.9)
    lim = max(float(np.max(np.abs(x))), float(np.max(np.abs(y))))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\theta_x$ (normalized)")
    ax.set_ylabel(r"$\theta_y$ (normalized)")
    mode = "direction-only" if normalize_vectors else "raw magnitude"
    ax.set_title(rf"Velocity field at $t={t_val:.3f}$ ({mode})")
    ax.grid(alpha=0.25)
    return fig


def plot_category_mse_bars(category_mse: dict[str, float]) -> plt.Figure:
    """Bar chart of mean MSE by simulator category."""
    names = list(category_mse.keys())
    vals = [category_mse[k] for k in names]
    fig, ax = plt.subplots(figsize=(7, 3.5), constrained_layout=True)
    ax.bar(names, vals, color="steelblue", alpha=0.85)
    ax.set_ylabel("mean MSE")
    ax.set_title("Conditional FM MSE by category (single eval batch)")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(alpha=0.25, axis="y")
    return fig
