"""ipywidgets UI for the Gaussian coupling scatter demo."""

import ipywidgets as widgets
from IPython.display import display

from .coupling_plot import plot_coupling


def show_coupling_explorer() -> None:
    rho_slider = widgets.FloatSlider(
        value=0.0,
        min=-0.95,
        max=0.95,
        step=0.05,
        description=r"$\rho$",
        continuous_update=True,
    )

    n_slider = widgets.IntSlider(
        value=400, min=50, max=2000, step=50, description="n samples"
    )

    lines_check = widgets.Checkbox(
        value=False, description="Show projection lines (first 80 pairs)"
    )

    seed_slider = widgets.IntSlider(
        value=0, min=0, max=99, step=1, description="RNG seed"
    )

    ui = widgets.VBox(
        [
            widgets.HBox([rho_slider, n_slider]),
            widgets.HBox([lines_check, seed_slider]),
        ]
    )

    out = widgets.interactive_output(
        plot_coupling,
        {
            "rho": rho_slider,
            "n": n_slider,
            "show_lines": lines_check,
            "seed": seed_slider,
        },
    )

    display(ui, out)
