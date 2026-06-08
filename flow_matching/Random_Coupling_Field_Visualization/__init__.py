"""Learned-field comparison helpers for the random-coupling mesh notebook."""

from .learned_field_metrics import (
    LearnedFieldArtifacts,
    compute_metric_frames,
    train_and_rollout_random_coupling_field,
)
from .learned_field_viz import (
    plot_endpoint_lines_vs_learned_field,
    plot_fold_fraction_over_time,
    plot_learned_field_training_loss,
    plot_particle_trajectory_comparison,
    plot_side_by_side_deformation_frame,
    show_learned_vs_random_explorer,
)
from .ode_rollout import integrate_euler_numpy
from .train_velocity_model import train_random_coupling_velocity_model
from .training_data import make_random_coupling_velocity_dataset
from .velocity_model import RandomCouplingVelocityMLP, resolve_torch_device

__all__ = [
    "LearnedFieldArtifacts",
    "RandomCouplingVelocityMLP",
    "compute_metric_frames",
    "integrate_euler_numpy",
    "make_random_coupling_velocity_dataset",
    "plot_endpoint_lines_vs_learned_field",
    "plot_fold_fraction_over_time",
    "plot_learned_field_training_loss",
    "plot_particle_trajectory_comparison",
    "plot_side_by_side_deformation_frame",
    "resolve_torch_device",
    "show_learned_vs_random_explorer",
    "train_and_rollout_random_coupling_field",
    "train_random_coupling_velocity_model",
]
