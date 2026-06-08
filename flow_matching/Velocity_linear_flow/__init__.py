"""Figure helpers for the linear-flow velocity explanation notebook."""

from .velocity_math import (
    DEFAULT_X0,
    DEFAULT_X1,
    constant_velocity,
    integrate_constant_velocity,
    position_at_t,
    position_samples_markdown,
)
from .velocity_plot import make_linear_flow_velocity_figure
from .velocity_widgets import show_linear_flow_velocity_explorer

__all__ = [
    "DEFAULT_X0",
    "DEFAULT_X1",
    "constant_velocity",
    "integrate_constant_velocity",
    "position_at_t",
    "position_samples_markdown",
    "make_linear_flow_velocity_figure",
    "show_linear_flow_velocity_explorer",
]
