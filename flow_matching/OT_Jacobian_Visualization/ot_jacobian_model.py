"""1D OT setup: Gaussian base vs two-component Gaussian mixture target."""

import numpy as np
from scipy.stats import norm

# --- Mixture weights and components ---
w_left, w_right = 0.2, 0.8
mu_left, mu_right = -5.0, 5.0
sigma_left, sigma_right = 1.0, 1.0

# --- Domain for quantile grid / plots ---
x_min, x_max = -12.0, 12.0


def base_pdf(x):
    return norm.pdf(x)


def base_cdf(x):
    return norm.cdf(x)


def base_ppf(u):
    return norm.ppf(u)


def target_pdf(x):
    return (
        w_left * norm.pdf(x, loc=mu_left, scale=sigma_left)
        + w_right * norm.pdf(x, loc=mu_right, scale=sigma_right)
    )


def target_cdf(x):
    return (
        w_left * norm.cdf(x, loc=mu_left, scale=sigma_left)
        + w_right * norm.cdf(x, loc=mu_right, scale=sigma_right)
    )


# Numerical inverse CDF for the mixture (1D OT map uses this).
x_quantile_grid = np.linspace(x_min, x_max, 120_001)
u_grid = target_cdf(x_quantile_grid)


def target_ppf(u):
    u = np.asarray(u)
    u_clipped = np.clip(u, 1e-6, 1.0 - 1e-6)
    return np.interp(u_clipped, u_grid, x_quantile_grid)


def T_ot(x0):
    """Monge OT map from base to target in 1D."""
    return target_ppf(base_cdf(x0))
