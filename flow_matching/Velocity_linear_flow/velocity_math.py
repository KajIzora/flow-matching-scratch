"""Linear flow path and constant target velocity for the Velocity explanation."""

from __future__ import annotations

import numpy as np

# Default numerical example from `Explanations/Velocity.md`
DEFAULT_X0 = np.array([2.0, 4.0], dtype=float)
DEFAULT_X1 = np.array([8.0, 10.0], dtype=float)


def position_at_t(x0: np.ndarray, x1: np.ndarray, t: float) -> np.ndarray:
    """Linear interpolation $x_t = (1-t)x_0 + t x_1$."""
    x0 = np.asarray(x0, dtype=float).reshape(2)
    x1 = np.asarray(x1, dtype=float).reshape(2)
    t = float(t)
    return (1.0 - t) * x0 + t * x1


def constant_velocity(x0: np.ndarray, x1: np.ndarray) -> np.ndarray:
    """Target velocity $u_t = \\frac{d}{dt}x_t = x_1 - x_0$ (independent of $t$)."""
    x0 = np.asarray(x0, dtype=float).reshape(2)
    x1 = np.asarray(x1, dtype=float).reshape(2)
    return x1 - x0


def integrate_constant_velocity(x0: np.ndarray, u: np.ndarray, duration: float = 1.0) -> np.ndarray:
    """Position after traveling at constant velocity `u` for `duration` from `x0`."""
    x0 = np.asarray(x0, dtype=float).reshape(2)
    u = np.asarray(u, dtype=float).reshape(2)
    return x0 + float(duration) * u


def position_samples_markdown(x0: np.ndarray, x1: np.ndarray, ts: list[float] | tuple[float, ...]) -> str:
    """Markdown table rows for selected times (for notebooks)."""
    lines = ["| $t$ | $x_t$ |", "|---:|---|"]
    for t in ts:
        xt = position_at_t(x0, x1, float(t))
        lines.append(f"| ${float(t):g}$ | $(${xt[0]:g}$,\\;${xt[1]:g}$)$ |")
    return "\n".join(lines)
