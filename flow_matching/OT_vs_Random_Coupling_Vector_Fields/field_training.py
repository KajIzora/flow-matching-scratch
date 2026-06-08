"""Train vector fields from random and OT endpoint couplings."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from flow_matching.OT_Mesh_Deformation_Visualization import VelocityMLP, resolve_torch_device
from flow_matching.Random_Coupling_Field_Visualization import (
    make_random_coupling_velocity_dataset,
    train_random_coupling_velocity_model,
)

from .coupling_data import CoupledPointClouds, build_ot_random_coupling_clouds


@dataclass
class VectorFieldComparisonArtifacts:
    clouds: CoupledPointClouds
    random_model: nn.Module
    ot_model: nn.Module
    random_losses: list[float]
    ot_losses: list[float]
    device: torch.device


def make_velocity_dataset_for_pairs(
    x0: np.ndarray,
    x1_paired: np.ndarray,
    *,
    n_time_samples: int = 6,
    seed: int = 0,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the flow-matching supervised dataset for fixed endpoint pairs."""
    rng = np.random.default_rng(seed)
    return make_random_coupling_velocity_dataset(
        x0,
        x1_paired,
        n_time_samples=n_time_samples,
        rng=rng,
        device=device,
    )


def _train_field_for_pairs(
    x0: np.ndarray,
    x1_paired: np.ndarray,
    *,
    device: torch.device,
    seed: int,
    hidden: int,
    n_time_samples: int,
    train_steps: int,
    batch_size: int,
    lr: float,
    print_every: int,
    label: str,
) -> tuple[nn.Module, list[float]]:
    torch.manual_seed(seed)
    xt, t, ut = make_velocity_dataset_for_pairs(
        x0,
        x1_paired,
        n_time_samples=n_time_samples,
        seed=seed,
        device=device,
    )
    model = VelocityMLP(hidden=hidden).to(device)
    if print_every:
        print(f"Training {label} vector field")
    losses = train_random_coupling_velocity_model(
        model,
        xt,
        t,
        ut,
        steps=train_steps,
        batch_size=batch_size,
        lr=lr,
        print_every=print_every,
        loss_label=f"{label} field",
    )
    return model, losses


def train_ot_vs_random_vector_fields(
    *,
    n_points: int = 600,
    small_mode_weight: float = 0.25,
    seed: int = 7,
    device: torch.device | str | None = None,
    hidden: int = 128,
    n_time_samples: int = 6,
    train_steps: int = 1200,
    batch_size: int = 512,
    lr: float = 1e-3,
    print_every: int = 200,
) -> VectorFieldComparisonArtifacts:
    """Build random/OT couplings and train one VelocityMLP on each."""
    if device is None:
        device = resolve_torch_device()
    device = torch.device(device)

    clouds = build_ot_random_coupling_clouds(
        n_points=n_points,
        small_mode_weight=small_mode_weight,
        seed=seed,
    )

    print("Coupling costs")
    print(f"random cost: {clouds.random_cost:.2f}")
    print(f"OT cost:     {clouds.ot_cost:.2f}")
    print(f"reduction:   {clouds.improvement:.2f}%")

    random_model, random_losses = _train_field_for_pairs(
        clouds.x0,
        clouds.x1_random,
        device=device,
        seed=seed + 101,
        hidden=hidden,
        n_time_samples=n_time_samples,
        train_steps=train_steps,
        batch_size=batch_size,
        lr=lr,
        print_every=print_every,
        label="random-coupling",
    )
    ot_model, ot_losses = _train_field_for_pairs(
        clouds.x0,
        clouds.x1_ot,
        device=device,
        seed=seed + 202,
        hidden=hidden,
        n_time_samples=n_time_samples,
        train_steps=train_steps,
        batch_size=batch_size,
        lr=lr,
        print_every=print_every,
        label="OT-coupling",
    )

    return VectorFieldComparisonArtifacts(
        clouds=clouds,
        random_model=random_model,
        ot_model=ot_model,
        random_losses=random_losses,
        ot_losses=ot_losses,
        device=device,
    )
