"""Build matched random and OT couplings on the same finite point clouds."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from flow_matching.OT_2D_Gaussian_to_Bimodal import build_couplings, sample_base_and_target


@dataclass
class CoupledPointClouds:
    x0: np.ndarray
    x1: np.ndarray
    x1_random: np.ndarray
    x1_ot: np.ndarray
    perm_random: np.ndarray
    perm_ot: np.ndarray
    random_cost: float
    ot_cost: float
    improvement: float
    n_small: int
    n_large: int


def build_ot_random_coupling_clouds(
    *,
    n_points: int = 600,
    small_mode_weight: float = 0.25,
    seed: int = 7,
) -> CoupledPointClouds:
    """Sample one source/target cloud and build random and discrete OT pairings."""
    x0, x1, counts = sample_base_and_target(
        n_points=n_points,
        small_mode_weight=small_mode_weight,
        seed=seed,
    )
    perm_random, perm_ot, random_cost, ot_cost = build_couplings(x0, x1, seed=seed)
    improvement = 100.0 * (1.0 - ot_cost / max(random_cost, 1e-12))

    return CoupledPointClouds(
        x0=x0,
        x1=x1,
        x1_random=x1[perm_random],
        x1_ot=x1[perm_ot],
        perm_random=perm_random,
        perm_ot=perm_ot,
        random_cost=float(random_cost),
        ot_cost=float(ot_cost),
        improvement=float(improvement),
        n_small=int(counts["n_small"]),
        n_large=int(counts["n_large"]),
    )
