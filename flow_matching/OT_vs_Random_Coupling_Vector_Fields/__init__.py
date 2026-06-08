"""Helpers for `Examples/OT_vs_Random_Coupling_Vector_Fields.ipynb`."""

from .coupling_data import CoupledPointClouds, build_ot_random_coupling_clouds
from .field_training import (
    VectorFieldComparisonArtifacts,
    make_velocity_dataset_for_pairs,
    train_ot_vs_random_vector_fields,
)
from .field_viz import (
    plot_coupling_line_comparison,
    plot_field_difference_heatmap,
    plot_sample_point_motion_frame,
    plot_training_loss_comparison,
    plot_vector_field_comparison,
    show_sample_point_motion_explorer,
    show_vector_field_comparison_explorer,
)

__all__ = [
    "CoupledPointClouds",
    "VectorFieldComparisonArtifacts",
    "build_ot_random_coupling_clouds",
    "make_velocity_dataset_for_pairs",
    "plot_coupling_line_comparison",
    "plot_field_difference_heatmap",
    "plot_sample_point_motion_frame",
    "plot_training_loss_comparison",
    "plot_vector_field_comparison",
    "show_sample_point_motion_explorer",
    "show_vector_field_comparison_explorer",
    "train_ot_vs_random_vector_fields",
]
