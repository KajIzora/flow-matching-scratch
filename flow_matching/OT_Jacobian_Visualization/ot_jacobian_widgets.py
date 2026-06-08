"""ipywidgets UI for the OT Jacobian slice explorer."""

import ipywidgets as widgets
from IPython.display import Markdown, display

from .ot_jacobian_plot import make_ot_slice_figure


def show_ot_jacobian_explorer() -> None:
    q_slider = widgets.FloatSlider(
        value=10.0,
        min=1.0,
        max=99.0,
        step=1.0,
        description="Quantile q",
        continuous_update=True,
    )

    w_slider = widgets.FloatSlider(
        value=1.0,
        min=0.5,
        max=5.0,
        step=0.1,
        description="Slice width w",
        continuous_update=True,
    )

    output = widgets.Output()

    def redraw(*_):
        with output:
            output.clear_output(wait=True)
            fig, stats = make_ot_slice_figure(q_slider.value, w_slider.value)
            display(fig)

            density_relation = (
                "\nFor equal probability mass, a larger target width means lower density, "
                "while a smaller target width means higher density."
            )

            display(
                Markdown(
                    "\n".join(
                        [
                            f"**Base slice**: $x_0 \\in [{stats['x0_l']:.4f},\\ {stats['x0_r']:.4f}]$, width $\\Delta x_0={stats['dx0']:.4f}$",
                            f"\n**Target slice**: $x_1 \\in [{stats['x1_l']:.4f},\\ {stats['x1_r']:.4f}]$, width $\\Delta x_1={stats['dx1']:.4f}$",
                            f"\n**Estimated Jacobian**: $\\frac{{dx_1}}{{dx_0}}\\approx\\frac{{\\Delta x_1}}{{\\Delta x_0}}={stats['jac']:.4f}$",
                            density_relation,
                        ]
                    )
                )
            )

    q_slider.observe(redraw, names="value")
    w_slider.observe(redraw, names="value")

    controls = widgets.HBox([q_slider, w_slider])
    display(controls, output)
    redraw()
