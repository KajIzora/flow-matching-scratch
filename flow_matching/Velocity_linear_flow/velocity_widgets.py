"""ipywidgets explorer for scrubbing time along a linear flow."""

from __future__ import annotations

import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Markdown, display

from .velocity_math import DEFAULT_X0, DEFAULT_X1, constant_velocity, position_at_t
from .velocity_plot import make_linear_flow_velocity_figure


def show_linear_flow_velocity_explorer(
    x0: np.ndarray | None = None,
    x1: np.ndarray | None = None,
    *,
    t_init: float = 0.0,
) -> None:
    """
    Interactive $t$ slider: updates $x_t$ while the velocity vector $u = x_1-x_0$ stays fixed.
    """
    x0 = DEFAULT_X0 if x0 is None else np.asarray(x0, dtype=float).reshape(2)
    x1 = DEFAULT_X1 if x1 is None else np.asarray(x1, dtype=float).reshape(2)

    t_slider = widgets.FloatSlider(
        value=float(t_init),
        min=0.0,
        max=1.0,
        step=0.01,
        description=r"$t$",
        continuous_update=True,
        readout_format=".2f",
    )

    output = widgets.Output()

    def redraw(*_):
        t = float(t_slider.value)
        xt = position_at_t(x0, x1, t)
        u = constant_velocity(x0, x1)
        with output:
            output.clear_output(wait=True)
            fig, _ = make_linear_flow_velocity_figure(x0, x1, t)
            display(fig)
            plt.close(fig)

            display(
                Markdown(
                    "\n".join(
                        [
                            f"**$t$** = ${t:.4f}$",
                            f"\n**$x_t$** = $({xt[0]:.4f},\\; {xt[1]:.4f})$",
                            f"\n**$u = x_1-x_0$** = $({u[0]:.4f},\\; {u[1]:.4f})$ *(constant in $t$)*",
                        ]
                    )
                )
            )

    t_slider.observe(redraw, names="value")

    display(widgets.VBox([t_slider, output]))
    redraw()
