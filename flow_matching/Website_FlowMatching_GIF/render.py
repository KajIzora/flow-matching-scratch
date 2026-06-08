"""Matplotlib frame rendering for the website flow matching GIF asset.

Designed to be iterated on from Examples/Website_FlowMatching_GIF.ipynb.
All heavy model/data loading happens in the notebook; this module only
handles frame rendering and export.
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless — must be set before importing pyplot
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

# ── Website palette ───────────────────────────────────────────────────────────
BG_COLOR      = "#fafaf7"   # off-white background (matches site)
COLOR_SRC     = "#5c5c56"   # dark grey — source Gaussian (t=0)
TEXT_COLOR    = "#1c1c1a"   # near-black for labels
BORDER_COLOR  = "#d8d8d2"   # faint rule under the header

# Three distinct greens for the three GMM target modes.
# Listed by descending mode weight (mode 0 = 55%, mode 1 = 30%, mode 2 = 15%).
MODE_COLORS = [
    "#1a3d2a",  # deep forest green  — dominant mode
    "#3d7a50",  # medium green       — secondary mode
    "#68b088",  # sage / light green — minor mode
]


# ── Color helpers ─────────────────────────────────────────────────────────────

def _hex_to_rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def _lerp_rgb(
    src: tuple[float, float, float],
    tgt: tuple[float, float, float],
    t: float,
) -> tuple[float, float, float]:
    t = float(np.clip(t, 0.0, 1.0))
    return (src[0] + t * (tgt[0] - src[0]),
            src[1] + t * (tgt[1] - src[1]),
            src[2] + t * (tgt[2] - src[2]))


# ── Mode assignment ───────────────────────────────────────────────────────────

def assign_particle_modes(
    x1_targets: np.ndarray,
    mode_means: np.ndarray,
) -> np.ndarray:
    """Assign each particle to its nearest GMM mode by target position.

    Parameters
    ----------
    x1_targets:
        ``(n_particles, 3)`` OT-matched target positions for each particle.
    mode_means:
        ``(n_modes, 3)`` GMM component means.

    Returns
    -------
    np.ndarray
        Integer array of shape ``(n_particles,)`` with values in ``[0, n_modes)``.
    """
    x1 = np.asarray(x1_targets, dtype=np.float64)
    mu = np.asarray(mode_means, dtype=np.float64)
    diffs = x1[:, None, :] - mu[None, :, :]   # (n, n_modes, 3)
    dists = np.sum(diffs ** 2, axis=-1)        # (n, n_modes)
    return np.argmin(dists, axis=-1)           # (n_particles,)


def _compute_per_particle_colors(
    particle_modes: np.ndarray,
    mode_colors: list[str],
    t_val: float,
    src_color: str = COLOR_SRC,
) -> np.ndarray:
    """Return (n_particles, 3) float RGB array for the current time step."""
    src_rgb = _hex_to_rgb(src_color)
    tgt_rgbs = [_hex_to_rgb(c) for c in mode_colors]
    n = len(particle_modes)
    colors = np.zeros((n, 3), dtype=float)
    for i, mode in enumerate(particle_modes):
        tgt = tgt_rgbs[int(mode) % len(tgt_rgbs)]
        colors[i] = _lerp_rgb(src_rgb, tgt, t_val)
    return colors


# ── Trajectory integration ────────────────────────────────────────────────────

@torch.no_grad()
def integrate_trajectories(
    model: torch.nn.Module,
    x0_subset: np.ndarray,
    t_frames: np.ndarray,
    device: torch.device,
    *,
    n_substeps: int = 4,
) -> np.ndarray:
    """Integrate the learned flow and return all frame positions.

    Returns
    -------
    np.ndarray
        Shape ``(n_frames, n_particles, 3)``.
    """
    from flow_matching.ThreeD_FlowMatching import integrate_euler_3d

    x0_subset = np.asarray(x0_subset, dtype=np.float32)
    t_frames = np.asarray(t_frames, dtype=np.float64)
    x_init = torch.from_numpy(x0_subset).to(device)
    traj = integrate_euler_3d(model, x_init, t_frames, n_substeps=n_substeps)
    return traj.detach().cpu().numpy()   # (n_frames, n_particles, 3)


def compute_scene_bounds(
    traj: np.ndarray,
    *,
    pad: float = 0.6,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Compute consistent axis limits across all frames so the camera never jumps."""
    pts = traj.reshape(-1, 3)
    return (
        (float(pts[:, 0].min()) - pad, float(pts[:, 0].max()) + pad),
        (float(pts[:, 1].min()) - pad, float(pts[:, 1].max()) + pad),
        (float(pts[:, 2].min()) - pad, float(pts[:, 2].max()) + pad),
    )


# ── Vector field pre-computation ─────────────────────────────────────────────

@torch.no_grad()
def compute_vector_field(
    model: torch.nn.Module,
    device: torch.device,
    x_lim: tuple[float, float],
    y_lim: tuple[float, float],
    z_lim: tuple[float, float],
    *,
    grid_n: int = 4,
    t_eval: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate v_θ on a sparse grid at a fixed time.

    Call this once after computing scene bounds; pass the results to
    ``render_frame`` as ``vf_pts`` / ``vf_vecs`` so the field is static
    across all frames (no per-frame model calls).

    Parameters
    ----------
    grid_n:
        Points per axis. 4 → 64 arrows, 5 → 125 arrows.
    t_eval:
        Time at which to evaluate the field. ``0.5`` gives a mid-flow snapshot.

    Returns
    -------
    vf_pts : np.ndarray, shape ``(grid_n**3, 3)``
    vf_vecs : np.ndarray, shape ``(grid_n**3, 3)``
    """
    xs = np.linspace(x_lim[0], x_lim[1], grid_n, dtype=np.float32)
    ys = np.linspace(y_lim[0], y_lim[1], grid_n, dtype=np.float32)
    zs = np.linspace(z_lim[0], z_lim[1], grid_n, dtype=np.float32)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)  # (n, 3)

    pts_t  = torch.from_numpy(pts).to(device)
    t_tensor = torch.full((len(pts), 1), float(t_eval), device=device, dtype=torch.float32)

    model.eval()
    vecs = model(pts_t, t_tensor).cpu().numpy()   # (n, 3)
    return pts, vecs


@torch.no_grad()
def compute_vector_field_keyframes(
    model: torch.nn.Module,
    device: torch.device,
    x_lim: tuple[float, float],
    y_lim: tuple[float, float],
    z_lim: tuple[float, float],
    *,
    grid_n: int = 4,
    n_keyframes: int = 11,
    x_bias: float = 0.0,
    y_bias: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate v_θ on a sparse grid at several evenly-spaced times.

    Cheap to compute (``grid_n³ × n_keyframes`` forward passes). Pass the
    results to ``render_all_frames`` via ``vf_vecs_all`` / ``vf_t_keyframes``
    and the renderer will linearly interpolate between keyframes each frame,
    giving smooth temporal variation without per-frame model calls.

    Returns
    -------
    vf_pts : np.ndarray, shape ``(grid_n**3, 3)``
        Grid point positions (fixed across all keyframes).
    vf_vecs_all : np.ndarray, shape ``(n_keyframes, grid_n**3, 3)``
        Velocity vectors at each keyframe time.
    vf_t_keyframes : np.ndarray, shape ``(n_keyframes,)``
        The time values at which the field was sampled.
    """
    xs = np.linspace(x_lim[0] + x_bias, x_lim[1] + x_bias, grid_n, dtype=np.float32)
    ys = np.linspace(y_lim[0] + y_bias, y_lim[1] + y_bias, grid_n, dtype=np.float32)
    zs = np.linspace(z_lim[0], z_lim[1], grid_n, dtype=np.float32)
    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)   # (n, 3)
    pts_t = torch.from_numpy(pts).to(device)

    t_keyframes = np.linspace(0.0, 1.0, n_keyframes, dtype=np.float32)
    vf_vecs_all = np.empty((n_keyframes, len(pts), 3), dtype=np.float32)

    model.eval()
    for k, t_val in enumerate(t_keyframes):
        t_tensor = torch.full((len(pts), 1), float(t_val), device=device, dtype=torch.float32)
        vf_vecs_all[k] = model(pts_t, t_tensor).cpu().numpy()

    return pts, vf_vecs_all, t_keyframes


def interpolate_vf(
    vf_vecs_all: np.ndarray,
    vf_t_keyframes: np.ndarray,
    t_val: float,
) -> np.ndarray:
    """Linearly interpolate vector field keyframes to an arbitrary time.

    Parameters
    ----------
    vf_vecs_all : np.ndarray, shape ``(n_keyframes, n_pts, 3)``
    vf_t_keyframes : np.ndarray, shape ``(n_keyframes,)``
    t_val : float

    Returns
    -------
    np.ndarray, shape ``(n_pts, 3)``
    """
    t_arr = np.asarray(vf_t_keyframes, dtype=np.float64)
    t_val = float(np.clip(t_val, t_arr[0], t_arr[-1]))
    idx = int(np.clip(np.searchsorted(t_arr, t_val, side="right") - 1, 0, len(t_arr) - 2))
    t0, t1 = t_arr[idx], t_arr[idx + 1]
    alpha = float((t_val - t0) / (t1 - t0)) if t1 > t0 else 0.0
    return (1.0 - alpha) * vf_vecs_all[idx] + alpha * vf_vecs_all[idx + 1]


# ── Grid helper ───────────────────────────────────────────────────────────────

def _draw_grid(
    ax,
    x_lim: tuple[float, float],
    y_lim: tuple[float, float],
    z_lim: tuple[float, float],
    *,
    n_lines: int = 6,
    color: str = "#b0b0a8",
    alpha: float = 0.18,
    linewidth: float = 0.5,
    x_bias: float = 0.0,
    y_bias: float = 0.0,
) -> None:
    """Draw a faint floor grid, two back walls, and bounding-box edges.

    Floor grid   : lines at z_min in the x/y plane.
    Back y-wall  : grid at y_max in the x/z plane (visible from default azim).
    Back x-wall  : grid at x_min in the y/z plane.
    Box edges    : the 12 edges of the bounding box, slightly fainter.
    Wall fills   : near-invisible polygon faces to subtly separate walls from bg.
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    xlo, xhi = x_lim[0] + x_bias, x_lim[1] + x_bias
    ylo, yhi = y_lim[0] + y_bias, y_lim[1] + y_bias
    zlo, zhi = z_lim

    kw     = dict(color=color, alpha=alpha,       linewidth=linewidth,       zorder=0)
    box_kw = dict(color=color, alpha=alpha * 0.6, linewidth=linewidth * 0.8, zorder=0)

    xs = np.linspace(xlo, xhi, n_lines)
    ys = np.linspace(ylo, yhi, n_lines)
    zs = np.linspace(zlo, zhi, n_lines)

    # ── Floor grid at z_min ────────────────────────────────────────────────────
    for x in xs:
        ax.plot([x, x],   [ylo, yhi], [zlo, zlo], **kw)
    for y in ys:
        ax.plot([xlo, xhi], [y, y],   [zlo, zlo], **kw)

    # ── Back y-wall at y_max (x/z plane) ──────────────────────────────────────
    for x in xs:
        ax.plot([x, x],   [yhi, yhi], [zlo, zhi], **kw)
    for z in zs:
        ax.plot([xlo, xhi], [yhi, yhi], [z, z],   **kw)

    # ── Back x-wall at x_min (y/z plane) ──────────────────────────────────────
    for y in ys:
        ax.plot([xlo, xlo], [y, y],   [zlo, zhi], **kw)
    for z in zs:
        ax.plot([xlo, xlo], [ylo, yhi], [z, z],   **kw)

    # ── Subtle wall fills — very low alpha so they just tint the background ────
    fill_color = (*[c / 255 for c in bytes.fromhex(color.lstrip("#"))], 0.04)
    wall_verts = [
        # Floor
        [(xlo, ylo, zlo), (xhi, ylo, zlo), (xhi, yhi, zlo), (xlo, yhi, zlo)],
        # Back y-wall
        [(xlo, yhi, zlo), (xhi, yhi, zlo), (xhi, yhi, zhi), (xlo, yhi, zhi)],
        # Back x-wall
        [(xlo, ylo, zlo), (xlo, yhi, zlo), (xlo, yhi, zhi), (xlo, ylo, zhi)],
    ]
    poly = Poly3DCollection(wall_verts, zsort="min")
    poly.set_facecolor([fill_color] * len(wall_verts))
    poly.set_edgecolor("none")
    ax.add_collection3d(poly)

    # ── Bounding box edges ─────────────────────────────────────────────────────
    edges = [
        # Bottom face
        ([xlo, xhi], [ylo, ylo], [zlo, zlo]),
        ([xlo, xhi], [yhi, yhi], [zlo, zlo]),
        ([xlo, xlo], [ylo, yhi], [zlo, zlo]),
        ([xhi, xhi], [ylo, yhi], [zlo, zlo]),
        # Top face
        ([xlo, xhi], [ylo, ylo], [zhi, zhi]),
        ([xlo, xhi], [yhi, yhi], [zhi, zhi]),
        ([xlo, xlo], [ylo, yhi], [zhi, zhi]),
        ([xhi, xhi], [ylo, yhi], [zhi, zhi]),
        # Vertical edges
        ([xlo, xlo], [ylo, ylo], [zlo, zhi]),
        ([xhi, xhi], [ylo, ylo], [zlo, zhi]),
        ([xlo, xlo], [yhi, yhi], [zlo, zhi]),
        ([xhi, xhi], [yhi, yhi], [zlo, zhi]),
    ]
    for xc, yc, zc in edges:
        ax.plot(xc, yc, zc, **box_kw)


# ── Frame rendering ───────────────────────────────────────────────────────────

def render_frame(
    pts: np.ndarray,
    t_val: float,
    *,
    # OT lines (set both to None to hide)
    ot_x0: np.ndarray | None = None,
    ot_x1: np.ndarray | None = None,
    # Static vector field (pre-computed; pass None to hide)
    vf_pts: np.ndarray | None = None,
    vf_vecs: np.ndarray | None = None,
    vf_scale: float = 0.6,      # arrow length in world-space units
    vf_alpha: float = 0.35,
    vf_color: str = "#7aaa8a",  # muted green, lighter than the particle target colors
    # Per-mode coloring
    particle_modes: np.ndarray | None = None,
    mode_colors: list[str] | None = None,
    # Header
    header_equation: str = r"$dx_t = v_\theta(x_t,\,t)\,dt$",
    header_fontsize: float = 12.0,
    # Camera
    elev: float = 22.0,
    azim: float = -55.0,
    # How far to overflow the 3D axes rect beyond the figure edges (figure-fraction units).
    # Matplotlib clips at the figure boundary, so overflowing crops the internal 3D margins.
    # 0.0 = no overflow (lots of whitespace), 0.2 = moderate zoom, 0.35 = aggressive zoom.
    scene_expand: float = 0.22,
    # Output size — 16:10 to match website card aspect ratio
    fig_size: tuple[float, float] = (8.0, 5.0),
    dpi: int = 100,
    # Particles
    particle_size: float = 10.0,
    particle_alpha: float = 0.75,
    # OT lines
    ot_alpha: float = 0.18,
    ot_linewidth: float = 0.6,
    # Grid
    show_grid: bool = True,
    grid_n_lines: int = 6,
    grid_alpha: float = 0.18,
    grid_x_bias: float = 0.0,
    grid_y_bias: float = 0.0,
    # Misc
    show_t_label: bool = True,
    x_lim: tuple[float, float] | None = None,
    y_lim: tuple[float, float] | None = None,
    z_lim: tuple[float, float] | None = None,
) -> np.ndarray:
    """Render a single animation frame.

    Parameters
    ----------
    pts:
        ``(n_particles, 3)`` positions at this time step.
    t_val:
        Current time in ``[0, 1]``, used for color interpolation and the label.
    particle_modes:
        Optional ``(n_particles,)`` integer array mapping each particle to a
        GMM mode index. When provided, each mode gets its own shade of green.
    mode_colors:
        List of hex colors, one per mode. Defaults to ``MODE_COLORS``.
    header_equation:
        Matplotlib mathtext string shown as a centered header above the 3D scene.
    ot_x0, ot_x1:
        Optional ``(n_lines, 3)`` arrays for OT transport lines drawn as faint
        straight segments in the background.

    Returns
    -------
    np.ndarray
        ``(H, W, 3)`` uint8 RGB frame at exactly ``fig_size * dpi`` pixels.
    """
    if mode_colors is None:
        mode_colors = MODE_COLORS

    # ── Figure ─────────────────────────────────────────────────────────────────
    plt.rcParams["mathtext.fontset"] = "cm"   # Computer Modern for the equation
    fig = plt.figure(figsize=fig_size, facecolor=BG_COLOR, dpi=dpi)

    # ── Header strip ───────────────────────────────────────────────────────────
    # Reserve the top ~12% for the equation; 3D axes get the rest.
    header_y = 0.91   # figure-fraction y position of the equation text
    rule_y   = 0.865  # thin horizontal rule separating header from plot

    fig.text(
        0.5, header_y,
        header_equation,
        ha="center", va="center",
        fontsize=header_fontsize,
        color=TEXT_COLOR,
        fontfamily="serif",
    )

    # Thin rule
    line = plt.Line2D([0.05, 0.95], [rule_y, rule_y],
                      transform=fig.transFigure,
                      color=BORDER_COLOR, linewidth=0.7)
    fig.add_artist(line)

    # ── 3D axes — overflow the rect to crop matplotlib's internal 3D margins ────
    # Extending left/right/bottom beyond [0,1] causes matplotlib to clip at the
    # figure edge, which eats the whitespace and pushes the content to fill the frame.
    e = scene_expand
    ax = fig.add_axes(
        [-e, -e, 1.0 + 2 * e, rule_y + e],
        projection="3d",
        facecolor=BG_COLOR,
    )

    # ── Floor grid + bounding box ──────────────────────────────────────────────
    if show_grid and x_lim is not None and y_lim is not None and z_lim is not None:
        _draw_grid(ax, x_lim, y_lim, z_lim,
                   n_lines=grid_n_lines, alpha=grid_alpha,
                   x_bias=grid_x_bias, y_bias=grid_y_bias)

    # OT transport lines — drawn on top of grid, below particles
    if ot_x0 is not None and ot_x1 is not None:
        for p0, p1 in zip(ot_x0, ot_x1):
            ax.plot(
                [p0[0], p1[0]],
                [p0[1], p1[1]],
                [p0[2], p1[2]],
                color="#b8b8b2",
                alpha=ot_alpha,
                linewidth=ot_linewidth,
                zorder=1,
            )

    # ── Static vector field ────────────────────────────────────────────────────
    if vf_pts is not None and vf_vecs is not None:
        ax.quiver(
            vf_pts[:, 0], vf_pts[:, 1], vf_pts[:, 2],
            vf_vecs[:, 0], vf_vecs[:, 1], vf_vecs[:, 2],
            length=vf_scale,
            normalize=True,
            color=vf_color,
            alpha=vf_alpha,
            linewidth=0.7,
            arrow_length_ratio=0.35,
            zorder=1,
        )

    # ── Particles ──────────────────────────────────────────────────────────────
    if particle_modes is not None:
        # Per-particle color: interpolate each from grey → its mode's green
        colors = _compute_per_particle_colors(particle_modes, mode_colors, t_val)
        ax.scatter(
            pts[:, 0], pts[:, 1], pts[:, 2],
            c=colors,
            s=particle_size,
            alpha=particle_alpha,
            zorder=2,
            edgecolors="none",
            depthshade=False,
        )
    else:
        # Single-color fallback: all particles share the same interpolated green
        color = _lerp_rgb(_hex_to_rgb(COLOR_SRC), _hex_to_rgb(mode_colors[0]), t_val)
        ax.scatter(
            pts[:, 0], pts[:, 1], pts[:, 2],
            c=[color],
            s=particle_size,
            alpha=particle_alpha,
            zorder=2,
            edgecolors="none",
            depthshade=False,
        )

    # ── Axis limits ────────────────────────────────────────────────────────────
    if x_lim is not None:
        ax.set_xlim(x_lim)
    if y_lim is not None:
        ax.set_ylim(y_lim)
    if z_lim is not None:
        ax.set_zlim(z_lim)

    # ── Clean up axis chrome ───────────────────────────────────────────────────
    ax.set_axis_off()
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor("none")
    ax.grid(False)

    ax.view_init(elev=elev, azim=azim)

    # ── t label — bottom-left corner ───────────────────────────────────────────
    if show_t_label:
        fig.text(
            0.04, 0.04,
            f"$t = {t_val:.2f}$",
            fontsize=9,
            color=TEXT_COLOR,
            fontfamily="serif",
            alpha=0.55,
        )

    # ── Capture at exact figsize × dpi pixels (no bbox trimming) ──────────────
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG_COLOR, dpi=dpi)
    plt.close(fig)
    buf.seek(0)
    img = np.array(Image.open(buf).convert("RGB"))
    return img


def render_all_frames(
    traj: np.ndarray,
    t_frames: np.ndarray,
    *,
    hold_start: int = 4,
    hold_end: int = 10,
    verbose: bool = True,
    vf_vecs_all: np.ndarray | None = None,
    vf_t_keyframes: np.ndarray | None = None,
    **render_kwargs,
) -> list[np.ndarray]:
    """Render every frame in ``traj``, with optional hold at start and end.

    If ``vf_vecs_all`` and ``vf_t_keyframes`` are provided (from
    ``compute_vector_field_keyframes``), the vector field is linearly
    interpolated to each frame's t value and injected as ``vf_vecs``
    into ``render_frame`` — giving smooth temporal variation with no
    per-frame model calls.
    """
    use_animated_vf = vf_vecs_all is not None and vf_t_keyframes is not None
    n_frames = len(t_frames)
    frames: list[np.ndarray] = []

    for i, t_val in enumerate(t_frames):
        kw = render_kwargs
        if use_animated_vf:
            kw = {**render_kwargs, "vf_vecs": interpolate_vf(vf_vecs_all, vf_t_keyframes, t_val)}
        frame = render_frame(traj[i], float(t_val), **kw)
        if i == 0:
            frames.extend([frame] * max(hold_start, 1))
        elif i == n_frames - 1:
            frames.append(frame)
            frames.extend([frame] * hold_end)
        else:
            frames.append(frame)

        if verbose and (i + 1) % 10 == 0:
            print(f"  {i + 1}/{n_frames} frames rendered")

    if verbose:
        print(f"Total frames (with holds): {len(frames)}")
    return frames


# ── Export ────────────────────────────────────────────────────────────────────

def export_gif(
    frames: list[np.ndarray],
    output_path: str | Path,
    *,
    fps: int = 15,
    loop: int = 0,
) -> Path:
    """Write frames to an animated GIF.

    Parameters
    ----------
    frames:
        List of ``(H, W, 3)`` uint8 arrays.
    output_path:
        Destination path (e.g. ``Website/assets/flow-matching.gif``).
    fps:
        Frames per second.
    loop:
        GIF loop count. ``0`` = infinite loop.
    """
    import imageio

    path = Path(output_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    duration = 1.0 / fps
    imageio.mimsave(str(path), frames, format="GIF", duration=duration, loop=loop)
    return path
