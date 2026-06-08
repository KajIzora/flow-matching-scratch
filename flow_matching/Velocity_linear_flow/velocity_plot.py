"""Matplotlib figure for the linear-flow position and constant velocity vector."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from .velocity_math import constant_velocity, position_at_t

try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    pass


def _pad_limits(
    points: np.ndarray,
    *,
    frac: float = 0.12,
    min_span: float = 1.0,
) -> tuple[float, float, float, float]:
    """Return xmin, xmax, ymin, ymax with padding around `points` shape (n, 2)."""
    xs = points[:, 0]
    ys = points[:, 1]
    xmin, xmax = float(xs.min()), float(xs.max())
    ymin, ymax = float(ys.min()), float(ys.max())
    xspan = max(xmax - xmin, min_span)
    yspan = max(ymax - ymin, min_span)
    pad_x = frac * xspan
    pad_y = frac * yspan
    return xmin - pad_x, xmax + pad_x, ymin - pad_y, ymax + pad_y


def make_linear_flow_velocity_figure(
    x0: np.ndarray,
    x1: np.ndarray,
    t: float,
    *,
    n_path: int = 101,
    figsize: tuple[float, float] = (7.0, 6.5),
) -> tuple[Figure, Axes]:
    """
    Plot $x_0$, $x_1$, the straight path, current $x_t$, and velocity arrow from $x_t$.

    The arrow shows $u = x_1 - x_0$ anchored at $x_t$ (constant along the trajectory).
    """
    x0 = np.asarray(x0, dtype=float).reshape(2)
    x1 = np.asarray(x1, dtype=float).reshape(2)
    t = float(np.clip(t, 0.0, 1.0))

    ts = np.linspace(0.0, 1.0, int(n_path))
    path = (1.0 - ts[:, None]) * x0 + ts[:, None] * x1
    xt = position_at_t(x0, x1, t)
    u = constant_velocity(x0, x1)

    all_pts = np.vstack([path, x0.reshape(1, 2), x1.reshape(1, 2), (xt + u).reshape(1, 2)])
    xmin, xmax, ymin, ymax = _pad_limits(all_pts)

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_aspect("equal", adjustable="box")

    ax.plot(path[:, 0], path[:, 1], color="#4C72B0", linewidth=2.0, alpha=0.85, label=r"Path $x_t$")
    ax.scatter([x0[0]], [x0[1]], s=90, c="#55A868", edgecolors="white", linewidths=1.0, zorder=5, label=r"$x_0$")
    ax.scatter([x1[0]], [x1[1]], s=90, c="#C44E52", edgecolors="white", linewidths=1.0, zorder=5, label=r"$x_1$")
    ax.scatter([xt[0]], [xt[1]], s=110, c="#8172B3", edgecolors="white", linewidths=1.0, zorder=6, label=r"$x_t$")

    tip = xt + u
    ax.annotate(
        "",
        xy=(tip[0], tip[1]),
        xytext=(xt[0], xt[1]),
        arrowprops=dict(arrowstyle="->", color="#DD8452", lw=2.2, shrinkA=0, shrinkB=0),
        zorder=4,
    )
    ax.text(
        0.02,
        0.98,
        r"$u = x_1 - x_0$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        color="#333333",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#DDDDDD", alpha=0.92),
    )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.set_title("Linear flow: position vs constant target velocity")
    ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    return fig, ax
