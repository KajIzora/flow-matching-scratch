"""Plots and widgets for the random-coupling mesh deformation notebook."""

from __future__ import annotations

import ipywidgets as widgets
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
from IPython.display import display
from matplotlib.collections import LineCollection, PolyCollection

from .random_coupling_mesh import RandomCouplingMeshArtifacts

METRIC_LABELS = {
    "signed_area_ratio": "Signed area ratio (negative means orientation flip)",
    "area_ratio": "Absolute area ratio |A_t| / A_0",
    "log_det": "log absolute area ratio",
    "density_proxy": "Density proxy (base mass / deformed area)",
    "flipped_triangle_fraction": "Fraction of flipped triangles per cell",
}


def _metric_color_limits(metric_key: str, values: np.ndarray) -> tuple[float | None, float | None]:
    if metric_key == "signed_area_ratio":
        scale = float(np.nanpercentile(np.abs(values), 95))
        scale = max(scale, 1.0)
        return -scale, scale
    if metric_key == "flipped_triangle_fraction":
        return 0.0, 1.0
    if metric_key == "area_ratio":
        return 0.0, float(np.nanpercentile(values, 95))
    return None, None


def plot_endpoint_coupling_sample(
    art: RandomCouplingMeshArtifacts,
    *,
    n_lines: int = 90,
) -> None:
    """Plot a small sample of randomly coupled source-target endpoint pairs."""
    n = min(n_lines, len(art.particle_source))
    segments = np.stack([art.particle_source[:n], art.particle_target[:n]], axis=1)

    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    lc = LineCollection(segments, colors="0.35", linewidths=0.7, alpha=0.25)
    ax.add_collection(lc)
    ax.scatter(
        art.particle_source[:n, 0],
        art.particle_source[:n, 1],
        s=18,
        c="midnightblue",
        alpha=0.70,
        label="source samples",
    )
    ax.scatter(
        art.particle_target[:n, 0],
        art.particle_target[:n, 1],
        s=18,
        c="darkorange",
        alpha=0.70,
        label="random target partners",
    )

    ax.set_title("A small sample of random endpoint pairs")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    ax.set_xlim(-6.5, 6.5)
    ax.set_ylim(-6.5, 6.5)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    plt.show()


def plot_random_coupling_frame(
    *,
    time_idx: int,
    metric_key: str,
    mesh_kind: str,
    show_pair_lines: bool,
    art: RandomCouplingMeshArtifacts,
) -> None:
    verts = art.mesh_traj[time_idx]
    vals = art.metric_frames[metric_key][time_idx]
    vmin, vmax = _metric_color_limits(metric_key, vals)
    cmap = "coolwarm" if metric_key == "signed_area_ratio" else "viridis"

    fig, ax = plt.subplots(figsize=(8.2, 8.2))

    if mesh_kind == "quads":
        pc = PolyCollection(
            verts[art.quads],
            array=vals,
            cmap=cmap,
            edgecolors="none",
            alpha=0.88,
        )
        if vmin is not None:
            pc.set_clim(vmin, vmax)
        ax.add_collection(pc)
        mappable = pc
    else:
        tri = mtri.Triangulation(verts[:, 0], verts[:, 1], triangles=art.triangles)
        tri_vals = vals[art.tri_parent]
        mappable = ax.tripcolor(
            tri,
            facecolors=tri_vals,
            cmap=cmap,
            edgecolors="none",
            alpha=0.88,
            vmin=vmin,
            vmax=vmax,
        )

    edge_segments = verts[art.edges]
    ax.add_collection(
        LineCollection(
            edge_segments,
            colors="black",
            linewidths=0.20,
            alpha=0.58,
            zorder=4,
        )
    )

    if show_pair_lines:
        n_lines = min(80, len(art.particle_source))
        pair_segments = np.stack(
            [art.particle_source[:n_lines], art.particle_target[:n_lines]],
            axis=1,
        )
        ax.add_collection(
            LineCollection(
                pair_segments,
                colors="0.15",
                linewidths=0.55,
                alpha=0.15,
                zorder=1,
            )
        )

    p_t = art.particle_traj[time_idx]
    ax.scatter(
        art.target_ref[:, 0],
        art.target_ref[:, 1],
        s=5,
        alpha=0.09,
        c="orange",
        label="target reference",
        zorder=2,
    )
    ax.scatter(
        p_t[:, 0],
        p_t[:, 1],
        s=4,
        alpha=0.22,
        c="midnightblue",
        label="interpolated particles",
        zorder=3,
    )

    cbar = fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(METRIC_LABELS[metric_key])

    fold_fraction = np.mean(art.metric_frames["flipped_triangle_fraction"][time_idx] > 0.0)
    ax.set_title(
        f"t = {art.t_eval[time_idx]:.2f} | {METRIC_LABELS[metric_key]} | "
        f"folded cells: {100.0 * fold_fraction:.1f}%"
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    ax.set_xlim(-7, 7)
    ax.set_ylim(-7, 7)
    ax.grid(alpha=0.18)
    ax.legend(loc="upper left")
    plt.show()


def show_random_coupling_mesh_explorer(art: RandomCouplingMeshArtifacts) -> None:
    def plot_frame(
        time_idx: int = 0,
        metric_key: str = "signed_area_ratio",
        mesh_kind: str = "quads",
        show_pair_lines: bool = False,
    ):
        plot_random_coupling_frame(
            time_idx=time_idx,
            metric_key=metric_key,
            mesh_kind=mesh_kind,
            show_pair_lines=show_pair_lines,
            art=art,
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
    pair_lines_check = widgets.Checkbox(
        value=False,
        description="Show sampled endpoint lines",
    )

    ui = widgets.VBox(
        [
            widgets.HBox([play, time_slider]),
            widgets.HBox([metric_dropdown, mesh_dropdown]),
            pair_lines_check,
        ]
    )
    out = widgets.interactive_output(
        plot_frame,
        {
            "time_idx": time_slider,
            "metric_key": metric_dropdown,
            "mesh_kind": mesh_dropdown,
            "show_pair_lines": pair_lines_check,
        },
    )
    display(ui, out)
