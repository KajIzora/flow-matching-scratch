"""Matplotlib loss curve and ipywidgets explorer for mesh deformation under the flow."""

from __future__ import annotations

import ipywidgets as widgets
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from IPython.display import display
from matplotlib.collections import PolyCollection

from .ot_mesh_precompute import MeshDeformationArtifacts

METRIC_LABELS = {
    "area_ratio": "Relative area change (A_t / A_0 - 1)",
    "log_det": "log|det J_t| approx log(A_t/A_0)",
    "density_proxy": "Density proxy (base mass / deformed area)",
}


def plot_flow_matching_loss(losses: list[float]) -> None:
    plt.figure(figsize=(5, 3))
    plt.plot(losses)
    plt.title("Flow matching training loss")
    plt.xlabel("Step")
    plt.ylabel("MSE")
    plt.grid(alpha=0.3)
    plt.show()


def plot_mesh_deformation_frame(
    *,
    time_idx: int,
    metric_key: str,
    mesh_kind: str,
    mesh_traj: np.ndarray,
    metric_frames: dict[str, np.ndarray],
    particle_traj: np.ndarray,
    target_ref: np.ndarray,
    quads: np.ndarray,
    triangles: np.ndarray,
    tri_parent: np.ndarray,
    t_eval: np.ndarray,
) -> None:
    verts = mesh_traj[time_idx]
    vals_raw = metric_frames[metric_key][time_idx]

    if metric_key == "area_ratio":
        vals = vals_raw - 1.0
        vmin, vmax = -1.0, 1.0
    else:
        vals = vals_raw
        vmin, vmax = None, None

    fig, ax = plt.subplots(figsize=(8.2, 8.2))

    if mesh_kind == "quads":
        polys = verts[quads]
        pc = PolyCollection(
            polys,
            array=vals,
            cmap="coolwarm",
            edgecolors="k",
            linewidths=0.18,
            alpha=0.92,
        )
        if vmin is not None:
            pc.set_clim(vmin, vmax)
        ax.add_collection(pc)
        mappable = pc
    else:
        tri = mtri.Triangulation(verts[:, 0], verts[:, 1], triangles=triangles)
        tri_vals = vals[tri_parent]
        tpc = ax.tripcolor(
            tri,
            facecolors=tri_vals,
            cmap="coolwarm",
            edgecolors="k",
            linewidth=0.13,
            alpha=0.92,
            vmin=vmin,
            vmax=vmax,
        )
        mappable = tpc

    p_t = particle_traj[time_idx]
    ax.scatter(
        target_ref[:, 0],
        target_ref[:, 1],
        s=5,
        alpha=0.10,
        c="orange",
        label="Target reference",
    )
    ax.scatter(
        p_t[:, 0],
        p_t[:, 1],
        s=4,
        alpha=0.23,
        c="midnightblue",
        label="Transported particles",
    )

    cbar = fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(METRIC_LABELS[metric_key])

    ax.set_title(f"t = {t_eval[time_idx]:.2f} | {METRIC_LABELS[metric_key]} | {mesh_kind}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    ax.set_xlim(-7, 7)
    ax.set_ylim(-7, 7)
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left")
    plt.show()


def show_mesh_deformation_explorer(art: MeshDeformationArtifacts) -> None:
    t_eval = art.t_eval

    def plot_frame(time_idx: int = 0, metric_key: str = "area_ratio", mesh_kind: str = "quads"):
        plot_mesh_deformation_frame(
            time_idx=time_idx,
            metric_key=metric_key,
            mesh_kind=mesh_kind,
            mesh_traj=art.mesh_traj,
            metric_frames=art.metric_frames,
            particle_traj=art.particle_traj,
            target_ref=art.target_ref,
            quads=art.quads,
            triangles=art.triangles,
            tri_parent=art.tri_parent,
            t_eval=t_eval,
        )

    play = widgets.Play(value=0, min=0, max=len(t_eval) - 1, step=1, interval=140)
    time_slider = widgets.IntSlider(
        value=0,
        min=0,
        max=len(t_eval) - 1,
        step=1,
        description="Frame",
        continuous_update=False,
    )
    widgets.jslink((play, "value"), (time_slider, "value"))

    metric_dropdown = widgets.Dropdown(
        options=[
            ("Area change (centered)", "area_ratio"),
            ("log|det J|", "log_det"),
            ("Density proxy", "density_proxy"),
        ],
        value="area_ratio",
        description="Color",
    )
    mesh_dropdown = widgets.Dropdown(
        options=[("Regular quads", "quads"), ("Triangulated", "triangles")],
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
