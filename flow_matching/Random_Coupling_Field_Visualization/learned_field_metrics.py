"""Train a field from random couplings, roll it out, and compute mesh metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from flow_matching.Random_Coupling_Mesh_Deformation.random_coupling_mesh import (
    RandomCouplingMeshArtifacts,
    cell_metrics_from_random_vertices,
)

from .ode_rollout import integrate_euler_numpy
from .train_velocity_model import train_random_coupling_velocity_model
from .training_data import make_random_coupling_velocity_dataset
from .velocity_model import RandomCouplingVelocityMLP, resolve_torch_device


@dataclass
class LearnedFieldArtifacts:
    model: nn.Module
    losses: list[float]
    mesh_traj: np.ndarray
    particle_traj: np.ndarray
    metric_frames: dict[str, np.ndarray]
    t_eval: np.ndarray
    device: torch.device


def compute_metric_frames(
    mesh_traj: np.ndarray,
    random_art: RandomCouplingMeshArtifacts,
) -> dict[str, np.ndarray]:
    metric_frames_lists: dict[str, list[np.ndarray]] = {
        "signed_area_ratio": [],
        "area_ratio": [],
        "log_det": [],
        "density_proxy": [],
        "flipped_triangle_fraction": [],
    }
    for verts_t in mesh_traj:
        metrics = cell_metrics_from_random_vertices(
            verts_t,
            random_art.quads,
            random_art.triangles,
            random_art.tri_parent,
            random_art.base_area,
            random_art.base_mass,
        )
        for key in metric_frames_lists:
            metric_frames_lists[key].append(metrics[key])
    return {key: np.asarray(vals) for key, vals in metric_frames_lists.items()}


def train_and_rollout_random_coupling_field(
    random_art: RandomCouplingMeshArtifacts,
    *,
    device: torch.device | str | None = None,
    seed: int = 13,
    hidden: int = 128,
    depth: int = 3,
    n_time_samples: int = 6,
    train_steps: int = 1200,
    batch_size: int = 512,
    lr: float = 1e-3,
    print_every: int = 200,
    euler_substeps: int = 8,
) -> LearnedFieldArtifacts:
    """Train one global field from random pairs and roll out mesh/particles."""
    if device is None:
        device = resolve_torch_device()
    device = torch.device(device)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    xt, t, ut = make_random_coupling_velocity_dataset(
        random_art.particle_source,
        random_art.particle_target,
        n_time_samples=n_time_samples,
        rng=rng,
        device=device,
    )

    model = RandomCouplingVelocityMLP(hidden=hidden, depth=depth).to(device)
    losses = train_random_coupling_velocity_model(
        model,
        xt,
        t,
        ut,
        steps=train_steps,
        batch_size=batch_size,
        lr=lr,
        print_every=print_every,
    )

    mesh_traj = integrate_euler_numpy(
        model,
        random_art.source_vertices,
        random_art.t_eval,
        device=device,
        n_substeps=euler_substeps,
    )
    particle_traj = integrate_euler_numpy(
        model,
        random_art.particle_source,
        random_art.t_eval,
        device=device,
        n_substeps=euler_substeps,
    )
    metric_frames = compute_metric_frames(mesh_traj, random_art)

    print("Learned-field rollout complete.")
    print("learned mesh_traj shape:", mesh_traj.shape, "(time, vertices, 2)")
    print("learned particle_traj shape:", particle_traj.shape, "(time, particles, 2)")

    return LearnedFieldArtifacts(
        model=model,
        losses=losses,
        mesh_traj=mesh_traj,
        particle_traj=particle_traj,
        metric_frames=metric_frames,
        t_eval=random_art.t_eval,
        device=device,
    )
