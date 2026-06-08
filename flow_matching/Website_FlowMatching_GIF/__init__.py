"""GIF rendering helpers for the website flow matching asset."""

from .render import (
    BG_COLOR,
    COLOR_SRC,
    MODE_COLORS,
    assign_particle_modes,
    compute_scene_bounds,
    compute_vector_field,
    compute_vector_field_keyframes,
    export_gif,
    interpolate_vf,
    integrate_trajectories,
    render_all_frames,
    render_frame,
)

__all__ = [
    "BG_COLOR",
    "COLOR_SRC",
    "MODE_COLORS",
    "assign_particle_modes",
    "compute_scene_bounds",
    "compute_vector_field",
    "compute_vector_field_keyframes",
    "export_gif",
    "interpolate_vf",
    "integrate_trajectories",
    "render_all_frames",
    "render_frame",
]
