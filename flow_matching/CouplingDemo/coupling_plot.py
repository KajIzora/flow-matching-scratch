"""Sampling and matplotlib plots for the Gaussian coupling demo."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    pass


def _clip_vertical_segment(
    x: float,
    y0: float,
    y1: float,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> np.ndarray | None:
    """Return shape (2, 2) segment [[x, y_lo], [x, y_hi]] clipped to the view box, or None."""
    if x < xmin or x > xmax:
        return None
    lo, hi = (y0, y1) if y0 <= y1 else (y1, y0)
    lo_c = max(lo, ymin)
    hi_c = min(hi, ymax)
    if lo_c > hi_c:
        return None
    return np.array([[x, lo_c], [x, hi_c]], dtype=float)


def _clip_horizontal_segment(
    y: float,
    x0: float,
    x1: float,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> np.ndarray | None:
    """Return shape (2, 2) segment clipped to the view box, or None."""
    if y < ymin or y > ymax:
        return None
    lo, hi = (x0, x1) if x0 <= x1 else (x1, x0)
    lo_c = max(lo, xmin)
    hi_c = min(hi, xmax)
    if lo_c > hi_c:
        return None
    return np.array([[lo_c, y], [hi_c, y]], dtype=float)


def _l_shape_segments_clipped(
    a: float,
    b: float,
    xmin: float,
    xmax: float,
    ymin: float,
    ymax: float,
) -> list[np.ndarray]:
    """Vertical (a,0)-(a,b) and horizontal (a,b)-(0,b), each clipped to the current view."""
    out: list[np.ndarray] = []
    v = _clip_vertical_segment(a, 0.0, b, xmin, xmax, ymin, ymax)
    if v is not None:
        out.append(v)
    h = _clip_horizontal_segment(b, a, 0.0, xmin, xmax, ymin, ymax)
    if h is not None:
        out.append(h)
    return out


def sample_coupled(rho: float, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Bivariate Gaussian with N(0,1) marginals and correlation rho."""
    rng = np.random.default_rng(seed)
    rho = float(np.clip(rho, -0.999, 0.999))
    mean = np.zeros(2)
    cov = np.array([[1.0, rho], [rho, 1.0]])
    xy = rng.multivariate_normal(mean, cov, size=n)
    return xy[:, 0], xy[:, 1]


def plot_coupling(rho: float, n: int, show_lines: bool, seed: int) -> None:
    x0, x1 = sample_coupled(rho, n, seed)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(x0, x1, alpha=0.45, s=22, c="#2c7bb6", edgecolors="none", zorder=3)

    projection_lc: LineCollection | None = None

    if show_lines:
        k = min(n, 80)
        projection_lc = LineCollection(
            [],
            alpha=0.25,
            linewidths=0.8,
            capstyle="round",
            joinstyle="round",
            zorder=1,
        )
        ax.add_collection(projection_lc)

        def _refresh_projections(*args: object) -> None:
            if projection_lc is None:
                return
            event_ax = args[0] if args else None
            if event_ax is not None and event_ax is not ax:
                return
            xmin, xmax = sorted(ax.get_xlim())
            ymin, ymax = sorted(ax.get_ylim())
            segs: list[np.ndarray] = []
            colors: list[str] = []
            for a, b in zip(x0[:k], x1[:k]):
                for seg in _l_shape_segments_clipped(a, b, xmin, xmax, ymin, ymax):
                    dx = float(seg[1, 0] - seg[0, 0])
                    dy = float(seg[1, 1] - seg[0, 1])
                    if dx * dx + dy * dy < 1e-18:
                        continue
                    segs.append(seg)
                    # Same ordering as before: vertical leg orange, horizontal red.
                    colors.append("#fdae61" if np.isclose(dx, 0.0) else "#d7191c")
            projection_lc.set_segments(segs)
            projection_lc.set_color(colors)

        ax.callbacks.connect("xlim_changed", _refresh_projections)
        ax.callbacks.connect("ylim_changed", _refresh_projections)

    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="gray", linewidth=0.8, zorder=2)
    ax.axvline(0, color="gray", linewidth=0.8, zorder=2)
    ax.set_xlabel(r"$x_0$ (source draw)")
    ax.set_ylabel(r"$x_1$ (target draw)")
    ax.set_title(
        rf"Coupling: same marginals $N(0,1)$, joint correlation $\rho={rho:.2f}$"
    )
    ax.set_aspect("equal", adjustable="box")

    ax.text(
        0.02,
        0.98,
        rf"sample mean($x_0$)={np.mean(x0):.2f}, mean($x_1$)={np.mean(x1):.2f}"
        "\n"
        rf"sample std($x_0$)={np.std(x0, ddof=1):.2f}, std($x_1$)={np.std(x1, ddof=1):.2f}",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        family="monospace",
    )

    plt.tight_layout()
    if show_lines and projection_lc is not None:
        _refresh_projections()

    plt.show()

    plt.close(fig)
