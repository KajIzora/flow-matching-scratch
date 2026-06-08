"""Comparison plots for raw random interpolation versus learned ODE flow."""

from __future__ import annotations

import ipywidgets as widgets
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import torch
from IPython.display import display
from matplotlib.collections import LineCollection, PolyCollection

from flow_matching.Random_Coupling_Mesh_Deformation.random_coupling_mesh import (
    RandomCouplingMeshArtifacts,
)
from flow_matching.Random_Coupling_Mesh_Deformation.random_coupling_viz import (
    METRIC_LABELS,
)

from .learned_field_metrics import LearnedFieldArtifacts


def _shared_color_limits(
    metric_key: str,
    raw_vals: np.ndarray,
    learned_vals: np.ndarray,
) -> tuple[float | None, float | None]:
    vals = np.concatenate([raw_vals.reshape(-1), learned_vals.reshape(-1)])
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return None, None
    if metric_key == "signed_area_ratio":
        scale = max(float(np.percentile(np.abs(vals), 95)), 1.0)
        return -scale, scale
    if metric_key == "flipped_triangle_fraction":
        return 0.0, 1.0
    if metric_key == "area_ratio":
        return 0.0, float(np.percentile(vals, 95))
    return None, None


def _add_mesh_panel(
    ax: plt.Axes,
    verts: np.ndarray,
    vals: np.ndarray,
    art: RandomCouplingMeshArtifacts,
    *,
    metric_key: str,
    mesh_kind: str,
    vmin: float | None,
    vmax: float | None,
):
    cmap = "coolwarm" if metric_key == "signed_area_ratio" else "viridis"
    if mesh_kind == "quads":
        mappable = PolyCollection(
            verts[art.quads],
            array=vals,
            cmap=cmap,
            edgecolors="none",
            alpha=0.88,
        )
        if vmin is not None:
            mappable.set_clim(vmin, vmax)
        ax.add_collection(mappable)
    else:
        tri = mtri.Triangulation(verts[:, 0], verts[:, 1], triangles=art.triangles)
        mappable = ax.tripcolor(
            tri,
            facecolors=vals[art.tri_parent],
            cmap=cmap,
            edgecolors="none",
            alpha=0.88,
            vmin=vmin,
            vmax=vmax,
        )

    ax.add_collection(
        LineCollection(
            verts[art.edges],
            colors="black",
            linewidths=0.20,
            alpha=0.58,
            zorder=4,
        )
    )
    ax.set_aspect("equal")
    ax.set_xlim(-7, 7)
    ax.set_ylim(-7, 7)
    ax.grid(alpha=0.18)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    return mappable


def plot_learned_field_training_loss(losses: list[float]) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.plot(losses)
    ax.set_title("Random-coupling field training loss")
    ax.set_xlabel("Step")
    ax.set_ylabel("MSE")
    ax.grid(alpha=0.3)
    plt.show()


def plot_side_by_side_deformation_frame(
    art: RandomCouplingMeshArtifacts,
    learned: LearnedFieldArtifacts,
    *,
    time_idx: int,
    metric_key: str = "signed_area_ratio",
    mesh_kind: str = "quads",
) -> None:
    raw_vals = art.metric_frames[metric_key][time_idx]
    learned_vals = learned.metric_frames[metric_key][time_idx]
    vmin, vmax = _shared_color_limits(metric_key, raw_vals, learned_vals)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2), constrained_layout=True)
    mappable = _add_mesh_panel(
        axes[0],
        art.mesh_traj[time_idx],
        raw_vals,
        art,
        metric_key=metric_key,
        mesh_kind=mesh_kind,
        vmin=vmin,
        vmax=vmax,
    )
    _add_mesh_panel(
        axes[1],
        learned.mesh_traj[time_idx],
        learned_vals,
        art,
        metric_key=metric_key,
        mesh_kind=mesh_kind,
        vmin=vmin,
        vmax=vmax,
    )

    raw_fold = 100.0 * np.mean(art.metric_frames["flipped_triangle_fraction"][time_idx] > 0.0)
    learned_fold = 100.0 * np.mean(
        learned.metric_frames["flipped_triangle_fraction"][time_idx] > 0.0
    )
    axes[0].set_title(f"Raw pair interpolation | folded cells: {raw_fold:.1f}%")
    axes[1].set_title(f"Learned ODE field | folded cells: {learned_fold:.1f}%")
    fig.suptitle(f"t = {art.t_eval[time_idx]:.2f} | {METRIC_LABELS[metric_key]}")
    cbar = fig.colorbar(mappable, ax=axes, fraction=0.032, pad=0.02)
    cbar.set_label(METRIC_LABELS[metric_key])
    plt.show()


def plot_fold_fraction_over_time(
    art: RandomCouplingMeshArtifacts,
    learned: LearnedFieldArtifacts,
) -> None:
    raw_fold = np.mean(art.metric_frames["flipped_triangle_fraction"] > 0.0, axis=1)
    learned_fold = np.mean(learned.metric_frames["flipped_triangle_fraction"] > 0.0, axis=1)

    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.plot(art.t_eval, raw_fold, label="raw random-pair interpolation", linewidth=2)
    ax.plot(learned.t_eval, learned_fold, label="learned ODE field", linewidth=2)
    ax.set_title("Folded-cell fraction over time")
    ax.set_xlabel("t")
    ax.set_ylabel("fraction of cells with a flipped triangle")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    plt.show()


@torch.no_grad()
def plot_endpoint_lines_vs_learned_field(
    art: RandomCouplingMeshArtifacts,
    learned: LearnedFieldArtifacts,
    *,
    t_value: float = 0.5,
    n_lines: int = 90,
    grid_n: int = 17,
) -> None:
    n = min(n_lines, len(art.particle_source))
    pair_segments = np.stack([art.particle_source[:n], art.particle_target[:n]], axis=1)

    xs = np.linspace(-5.5, 5.5, grid_n)
    ys = np.linspace(-5.5, 5.5, grid_n)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    grid = np.column_stack([xx.reshape(-1), yy.reshape(-1)]).astype(np.float32)

    device = next(learned.model.parameters()).device
    x_torch = torch.as_tensor(grid, dtype=torch.float32, device=device)
    t_torch = torch.full((len(grid), 1), float(t_value), dtype=torch.float32, device=device)
    vel = learned.model(x_torch, t_torch).detach().cpu().numpy()

    fig, ax = plt.subplots(figsize=(7.2, 6.6))
    ax.add_collection(
        LineCollection(
            pair_segments,
            colors="0.35",
            linewidths=0.65,
            alpha=0.22,
            label="random endpoint suggestions",
        )
    )
    ax.quiver(
        grid[:, 0],
        grid[:, 1],
        vel[:, 0],
        vel[:, 1],
        color="darkred",
        angles="xy",
        scale_units="xy",
        scale=18,
        width=0.0035,
        alpha=0.85,
    )
    ax.scatter(art.particle_source[:n, 0], art.particle_source[:n, 1], s=14, c="midnightblue", alpha=0.60)
    ax.scatter(art.particle_target[:n, 0], art.particle_target[:n, 1], s=14, c="darkorange", alpha=0.60)
    ax.set_title(f"Random endpoint lines versus learned field at t = {t_value:.2f}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    ax.set_xlim(-6.5, 6.5)
    ax.set_ylim(-6.5, 6.5)
    ax.grid(alpha=0.25)
    plt.show()


def plot_particle_trajectory_comparison(
    art: RandomCouplingMeshArtifacts,
    learned: LearnedFieldArtifacts,
    *,
    n_paths: int = 45,
) -> None:
    n = min(n_paths, art.particle_traj.shape[1], learned.particle_traj.shape[1])
    raw_segments = np.stack([art.particle_source[:n], art.particle_target[:n]], axis=1)
    learned_paths = [learned.particle_traj[:, i, :] for i in range(n)]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.9), constrained_layout=True)
    axes[0].add_collection(LineCollection(raw_segments, colors="0.2", linewidths=0.9, alpha=0.45))
    axes[0].scatter(art.particle_source[:n, 0], art.particle_source[:n, 1], s=16, c="midnightblue", alpha=0.75)
    axes[0].scatter(art.particle_target[:n, 0], art.particle_target[:n, 1], s=16, c="darkorange", alpha=0.75)
    axes[0].set_title("Raw straight-line pair paths")

    axes[1].add_collection(LineCollection(learned_paths, colors="darkred", linewidths=0.9, alpha=0.55))
    axes[1].scatter(learned.particle_traj[0, :n, 0], learned.particle_traj[0, :n, 1], s=16, c="midnightblue", alpha=0.75)
    axes[1].scatter(learned.particle_traj[-1, :n, 0], learned.particle_traj[-1, :n, 1], s=16, c="darkred", alpha=0.75)
    axes[1].set_title("Learned ODE particle paths")

    for ax in axes:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")
        ax.set_xlim(-6.5, 6.5)
        ax.set_ylim(-6.5, 6.5)
        ax.grid(alpha=0.25)
    plt.show()


def show_learned_vs_random_explorer(
    art: RandomCouplingMeshArtifacts,
    learned: LearnedFieldArtifacts,
) -> None:
    def plot_frame(
        time_idx: int = 0,
        metric_key: str = "signed_area_ratio",
        mesh_kind: str = "quads",
    ):
        plot_side_by_side_deformation_frame(
            art,
            learned,
            time_idx=time_idx,
            metric_key=metric_key,
            mesh_kind=mesh_kind,
        )

    play = widgets.Play(value=0, min=0, max=len(art.t_eval) - 1, step=1, interval=140)
    time_slider = widgets.IntSlider(
        value=0,
        min=0,
        max=len(art.t_eval) - 1,
        step=1,
        description="Frame",
        continuous_update=False,
    )
    widgets.jslink((play, "value"), (time_slider, "value"))

    metric_dropdown = widgets.Dropdown(
        options=[
            ("Signed area / flips", "signed_area_ratio"),
            ("Absolute area", "area_ratio"),
            ("log absolute area", "log_det"),
            ("Density proxy", "density_proxy"),
            ("Flipped triangle fraction", "flipped_triangle_fraction"),
        ],
        value="signed_area_ratio",
        description="Color",
    )
    mesh_dropdown = widgets.Dropdown(
        options=[("Quad cells", "quads"), ("Triangulated", "triangles")],
        value="quads",
        description="Mesh",
    )

    ui = widgets.VBox(
        [
            widgets.HBox([play, time_slider]),
            widgets.HBox([metric_dropdown, mesh_dropdown]),
        ]
    )
    out = widgets.interactive_output(
        plot_frame,
        {
            "time_idx": time_slider,
            "metric_key": metric_dropdown,
            "mesh_kind": mesh_dropdown,
        },
    )
    display(ui, out)
