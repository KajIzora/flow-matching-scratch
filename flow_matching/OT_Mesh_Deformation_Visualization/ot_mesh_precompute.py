"""Train the flow, integrate mesh and particles, and stack per-frame cell metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .ot_mesh_flow_model import integrate_euler, sample_target_bimodal, train_flow_matching
from .ot_mesh_geometry import build_grid_mesh, cell_metrics_from_vertices, gaussian_pdf_2d


@dataclass
class MeshDeformationArtifacts:
    losses: list[float]
    mesh_vertices: np.ndarray
    quads: np.ndarray
    triangles: np.ndarray
    tri_parent: np.ndarray
    centers: np.ndarray
    base_area: float
    base_mass: np.ndarray
    mesh_traj: np.ndarray
    particle_traj: np.ndarray
    metric_frames: dict[str, np.ndarray]
    t_eval: np.ndarray
    target_ref: np.ndarray


def precompute_mesh_deformation(
    model: nn.Module,
    device: torch.device,
    *,
    train_steps: int = 1500,
    batch_size: int = 2048,
    lr: float = 1e-3,
    print_every: int = 250,
    mesh_nx: int = 29,
    mesh_ny: int = 29,
    mesh_xlim: tuple[float, float] = (-3.0, 3.0),
    mesh_ylim: tuple[float, float] = (-3.0, 3.0),
    n_particles: int = 1800,
    t_eval: np.ndarray | None = None,
    euler_substeps: int = 8,
) -> MeshDeformationArtifacts:
    if t_eval is None:
        t_eval = np.linspace(0.0, 1.0, 61)

    losses = train_flow_matching(
        model,
        device,
        steps=train_steps,
        batch_size=batch_size,
        lr=lr,
        print_every=print_every,
    )

    mesh_vertices, quads, triangles, tri_parent, centers, base_area = build_grid_mesh(
        nx=mesh_nx,
        ny=mesh_ny,
        xlim=mesh_xlim,
        ylim=mesh_ylim,
    )
    base_mass = gaussian_pdf_2d(centers) * base_area

    particles0 = torch.randn(n_particles, 2, device=device)
    target_ref = sample_target_bimodal(n_particles, device).detach().cpu().numpy()

    mesh0_torch = torch.tensor(mesh_vertices, dtype=torch.float32, device=device)
    mesh_traj = integrate_euler(
        model, mesh0_torch, t_eval=t_eval, n_substeps=euler_substeps
    ).detach().cpu().numpy()
    particle_traj = integrate_euler(
        model, particles0, t_eval=t_eval, n_substeps=euler_substeps
    ).detach().cpu().numpy()

    metric_frames_lists: dict[str, list[np.ndarray]] = {
        "area_ratio": [],
        "log_det": [],
        "density_proxy": [],
    }
    for k in range(len(t_eval)):
        m = cell_metrics_from_vertices(mesh_traj[k], quads, base_area, base_mass)
        for key in metric_frames_lists:
            metric_frames_lists[key].append(m[key])

    metric_frames = {key: np.asarray(vals) for key, vals in metric_frames_lists.items()}

    print("Precomputation complete.")
    print("mesh_traj shape:", mesh_traj.shape, "(time, vertices, 2)")
    print("particle_traj shape:", particle_traj.shape, "(time, particles, 2)")

    return MeshDeformationArtifacts(
        losses=losses,
        mesh_vertices=mesh_vertices,
        quads=quads,
        triangles=triangles,
        tri_parent=tri_parent,
        centers=centers,
        base_area=float(base_area),
        base_mass=base_mass,
        mesh_traj=mesh_traj,
        particle_traj=particle_traj,
        metric_frames=metric_frames,
        t_eval=t_eval,
        target_ref=target_ref,
    )
