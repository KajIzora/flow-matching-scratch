"""Figure helpers for `Examples/OT_Mesh_Deformation_Visualization.ipynb`."""

from .ot_mesh_flow_model import (
    VelocityMLP,
    integrate_euler,
    resolve_torch_device,
    sample_target_bimodal,
    train_flow_matching,
)
from .ot_mesh_geometry import build_grid_mesh, cell_metrics_from_vertices, gaussian_pdf_2d
from .ot_mesh_precompute import MeshDeformationArtifacts, precompute_mesh_deformation
from .ot_mesh_viz import METRIC_LABELS, plot_flow_matching_loss, show_mesh_deformation_explorer

__all__ = [
    "METRIC_LABELS",
    "MeshDeformationArtifacts",
    "VelocityMLP",
    "build_grid_mesh",
    "cell_metrics_from_vertices",
    "gaussian_pdf_2d",
    "integrate_euler",
    "plot_flow_matching_loss",
    "precompute_mesh_deformation",
    "resolve_torch_device",
    "sample_target_bimodal",
    "show_mesh_deformation_explorer",
    "train_flow_matching",
]
