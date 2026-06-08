"""Vector-field comparison plots for random versus OT couplings."""

from __future__ import annotations

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
import torch
from IPython.display import display
from matplotlib.collections import LineCollection

from .field_training import VectorFieldComparisonArtifacts


def _grid_points(
    *,
    xlim: tuple[float, float] = (-6.0, 6.0),
    ylim: tuple[float, float] = (-6.0, 6.0),
    grid_n: int = 21,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = np.linspace(xlim[0], xlim[1], grid_n)
    ys = np.linspace(ylim[0], ylim[1], grid_n)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    points = np.column_stack([xx.reshape(-1), yy.reshape(-1)]).astype(np.float32)
    return xx, yy, points


@torch.no_grad()
def _eval_model_on_grid(
    model: torch.nn.Module,
    points: np.ndarray,
    *,
    t_value: float,
) -> np.ndarray:
    device = next(model.parameters()).device
    x = torch.as_tensor(points, dtype=torch.float32, device=device)
    t = torch.full((len(points), 1), float(t_value), dtype=torch.float32, device=device)
    return model(x, t).detach().cpu().numpy()


def plot_training_loss_comparison(art: VectorFieldComparisonArtifacts) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(art.random_losses, label="random coupling")
    ax.plot(art.ot_losses, label="OT coupling")
    ax.set_title("Vector-field training loss")
    ax.set_xlabel("Step")
    ax.set_ylabel("MSE")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.show()


def plot_coupling_line_comparison(
    art: VectorFieldComparisonArtifacts,
    *,
    n_lines: int = 120,
) -> None:
    clouds = art.clouds
    n = min(n_lines, len(clouds.x0))
    raw_segments = np.stack([clouds.x0[:n], clouds.x1_random[:n]], axis=1)
    ot_segments = np.stack([clouds.x0[:n], clouds.x1_ot[:n]], axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.8), constrained_layout=True)
    for ax, segments, title, color in [
        (axes[0], raw_segments, "Random coupling endpoint lines", "0.25"),
        (axes[1], ot_segments, "OT coupling endpoint lines", "indigo"),
    ]:
        ax.add_collection(LineCollection(segments, colors=color, linewidths=0.65, alpha=0.28))
        ax.scatter(clouds.x0[:n, 0], clouds.x0[:n, 1], s=12, c="midnightblue", alpha=0.70)
        ax.scatter(segments[:, 1, 0], segments[:, 1, 1], s=12, c="darkorange", alpha=0.70)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")
        ax.set_xlim(-6.5, 6.5)
        ax.set_ylim(-6.5, 6.5)
        ax.grid(alpha=0.22)

    fig.suptitle(
        f"same clouds | random cost {clouds.random_cost:.1f} | "
        f"OT cost {clouds.ot_cost:.1f} | reduction {clouds.improvement:.1f}%"
    )
    plt.show()


def plot_vector_field_comparison(
    art: VectorFieldComparisonArtifacts,
    *,
    t_value: float = 0.5,
    grid_n: int = 21,
    scale: float = 18.0,
) -> None:
    xx, yy, points = _grid_points(grid_n=grid_n)
    v_random = _eval_model_on_grid(art.random_model, points, t_value=t_value)
    v_ot = _eval_model_on_grid(art.ot_model, points, t_value=t_value)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.8), constrained_layout=True)
    configs = [
        (axes[0], v_random, "Learned field from random coupling", "darkred"),
        (axes[1], v_ot, "Learned field from OT coupling", "indigo"),
    ]
    for ax, vel, title, color in configs:
        speed = np.linalg.norm(vel, axis=1).reshape(xx.shape)
        bg = ax.contourf(xx, yy, speed, levels=18, cmap="magma", alpha=0.58)
        ax.quiver(
            points[:, 0],
            points[:, 1],
            vel[:, 0],
            vel[:, 1],
            color=color,
            angles="xy",
            scale_units="xy",
            scale=scale,
            width=0.003,
            alpha=0.88,
        )
        ax.scatter(art.clouds.x0[:, 0], art.clouds.x0[:, 1], s=4, c="midnightblue", alpha=0.10)
        ax.scatter(art.clouds.x1[:, 0], art.clouds.x1[:, 1], s=4, c="darkorange", alpha=0.10)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")
        ax.set_xlim(-6.5, 6.5)
        ax.set_ylim(-6.5, 6.5)
        ax.grid(alpha=0.18)
        fig.colorbar(bg, ax=ax, fraction=0.046, pad=0.04, label="speed")

    fig.suptitle(f"Vector fields at t = {t_value:.2f}")
    plt.show()


def plot_field_difference_heatmap(
    art: VectorFieldComparisonArtifacts,
    *,
    t_value: float = 0.5,
    grid_n: int = 35,
) -> None:
    xx, yy, points = _grid_points(grid_n=grid_n)
    v_random = _eval_model_on_grid(art.random_model, points, t_value=t_value)
    v_ot = _eval_model_on_grid(art.ot_model, points, t_value=t_value)
    diff = np.linalg.norm(v_ot - v_random, axis=1).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7.0, 6.2))
    im = ax.contourf(xx, yy, diff, levels=24, cmap="viridis")
    ax.scatter(art.clouds.x0[:, 0], art.clouds.x0[:, 1], s=4, c="white", alpha=0.18)
    ax.scatter(art.clouds.x1[:, 0], art.clouds.x1[:, 1], s=4, c="orange", alpha=0.15)
    ax.set_title(f"Field difference ||v_OT - v_random|| at t = {t_value:.2f}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    ax.set_xlim(-6.5, 6.5)
    ax.set_ylim(-6.5, 6.5)
    ax.grid(alpha=0.18)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="velocity difference")
    plt.show()


@torch.no_grad()
def _integrate_model_points(
    model: torch.nn.Module,
    x_init: np.ndarray,
    t_eval: np.ndarray,
    *,
    n_substeps: int = 8,
) -> np.ndarray:
    device = next(model.parameters()).device
    x = torch.as_tensor(x_init, dtype=torch.float32, device=device).clone()
    states = [x.detach().cpu().numpy()]
    t_prev = float(t_eval[0])

    for t_next_np in t_eval[1:]:
        t_next = float(t_next_np)
        dt = (t_next - t_prev) / n_substeps
        for k in range(n_substeps):
            t_mid = t_prev + (k + 0.5) * dt
            t_tensor = torch.full((x.shape[0], 1), t_mid, dtype=x.dtype, device=x.device)
            x = x + dt * model(x, t_tensor)
        states.append(x.detach().cpu().numpy())
        t_prev = t_next

    return np.stack(states, axis=0)


def plot_sample_point_motion_frame(
    art: VectorFieldComparisonArtifacts,
    *,
    time_idx: int,
    sample_idx: np.ndarray,
    t_eval: np.ndarray,
    random_traj: np.ndarray,
    ot_traj: np.ndarray,
) -> None:
    colors = plt.get_cmap("tab20")(np.arange(len(sample_idx)) % 20)
    current_t = float(t_eval[time_idx])

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.8), constrained_layout=True)
    configs = [
        (
            axes[0],
            random_traj,
            art.clouds.x1_random[sample_idx],
            "Random-coupling learned model",
        ),
        (
            axes[1],
            ot_traj,
            art.clouds.x1_ot[sample_idx],
            "OT-coupling learned model",
        ),
    ]

    for ax, traj, paired_targets, title in configs:
        paths = [traj[: time_idx + 1, i, :] for i in range(len(sample_idx))]
        if time_idx > 0:
            ax.add_collection(
                LineCollection(paths, colors=colors, linewidths=1.35, alpha=0.75)
            )
        ax.scatter(
            art.clouds.x0[:, 0],
            art.clouds.x0[:, 1],
            s=4,
            c="midnightblue",
            alpha=0.08,
            label="source cloud",
        )
        ax.scatter(
            art.clouds.x1[:, 0],
            art.clouds.x1[:, 1],
            s=4,
            c="darkorange",
            alpha=0.09,
            label="target cloud",
        )
        ax.scatter(
            art.clouds.x0[sample_idx, 0],
            art.clouds.x0[sample_idx, 1],
            s=32,
            c=colors,
            marker="o",
            edgecolors="black",
            linewidths=0.35,
            alpha=0.95,
            label="start",
        )
        ax.scatter(
            paired_targets[:, 0],
            paired_targets[:, 1],
            s=42,
            c=colors,
            marker="x",
            linewidths=1.6,
            alpha=0.95,
            label="paired endpoints",
        )
        ax.scatter(
            traj[time_idx, :, 0],
            traj[time_idx, :, 1],
            s=58,
            c=colors,
            marker="o",
            edgecolors="white",
            linewidths=0.9,
            alpha=0.98,
            label="current",
            zorder=5,
        )
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")
        ax.set_xlim(-6.5, 6.5)
        ax.set_ylim(-6.5, 6.5)
        ax.grid(alpha=0.20)
        ax.legend(loc="upper left", fontsize=8)

    fig.suptitle(f"Sample point motion under learned vector fields | t = {current_t:.2f}")
    plt.show()


def show_sample_point_motion_explorer(
    art: VectorFieldComparisonArtifacts,
    *,
    n_points: int = 18,
    seed: int = 0,
    n_frames: int = 61,
    euler_substeps: int = 8,
) -> None:
    """Animate a small subset of source points under both learned fields."""
    rng = np.random.default_rng(seed)
    n_points = min(n_points, len(art.clouds.x0))
    sample_idx = rng.choice(len(art.clouds.x0), size=n_points, replace=False)
    t_eval = np.linspace(0.0, 1.0, n_frames, dtype=np.float32)

    x_init = art.clouds.x0[sample_idx]
    random_traj = _integrate_model_points(
        art.random_model,
        x_init,
        t_eval,
        n_substeps=euler_substeps,
    )
    ot_traj = _integrate_model_points(
        art.ot_model,
        x_init,
        t_eval,
        n_substeps=euler_substeps,
    )

    play = widgets.Play(value=0, min=0, max=n_frames - 1, step=1, interval=130)
    time_slider = widgets.IntSlider(
        value=0,
        min=0,
        max=n_frames - 1,
        step=1,
        description="Frame",
        continuous_update=False,
    )
    widgets.jslink((play, "value"), (time_slider, "value"))

    def redraw(time_idx: int = 0):
        plot_sample_point_motion_frame(
            art,
            time_idx=time_idx,
            sample_idx=sample_idx,
            t_eval=t_eval,
            random_traj=random_traj,
            ot_traj=ot_traj,
        )

    ui = widgets.VBox([widgets.HBox([play, time_slider])])
    out = widgets.interactive_output(redraw, {"time_idx": time_slider})
    display(ui, out)


def show_vector_field_comparison_explorer(art: VectorFieldComparisonArtifacts) -> None:
    t_slider = widgets.FloatSlider(
        value=0.5,
        min=0.0,
        max=1.0,
        step=0.05,
        description="t",
        continuous_update=False,
    )
    grid_slider = widgets.IntSlider(
        value=21,
        min=11,
        max=31,
        step=2,
        description="grid",
        continuous_update=False,
    )
    view_dropdown = widgets.Dropdown(
        options=[
            ("Fields side by side", "fields"),
            ("Difference heatmap", "diff"),
        ],
        value="fields",
        description="View",
    )

    def redraw(t_value: float, grid_n: int, view: str):
        if view == "fields":
            plot_vector_field_comparison(art, t_value=t_value, grid_n=grid_n)
        else:
            plot_field_difference_heatmap(art, t_value=t_value, grid_n=max(grid_n, 15))

    ui = widgets.VBox([widgets.HBox([t_slider, grid_slider, view_dropdown])])
    out = widgets.interactive_output(
        redraw,
        {"t_value": t_slider, "grid_n": grid_slider, "view": view_dropdown},
    )
    display(ui, out)
