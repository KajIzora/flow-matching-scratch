"""ipywidgets UI for the 2D Gaussian-to-bimodal OT explorer."""

import ipywidgets as widgets
from IPython.display import Markdown, display

from .ot_2d_gaussian_bimodal import make_2d_ot_figure


def show_ot_2d_gaussian_bimodal_explorer() -> None:
    n_slider = widgets.IntSlider(
        value=80,
        min=20,
        max=1000,
        step=20,
        description="Num points",
        continuous_update=False,
    )

    small_mass_slider = widgets.FloatSlider(
        value=0.25,
        min=0.10,
        max=0.45,
        step=0.05,
        description="Small mode mass",
        continuous_update=False,
    )

    seed_slider = widgets.IntSlider(
        value=7,
        min=0,
        max=100,
        step=1,
        description="Seed",
        continuous_update=False,
    )

    output = widgets.Output()

    def redraw(*_):
        with output:
            output.clear_output(wait=True)
            fig, stats = make_2d_ot_figure(
                n_points=n_slider.value,
                small_mode_weight=small_mass_slider.value,
                seed=seed_slider.value,
            )
            display(fig)

            display(
                Markdown(
                    "\n".join(
                        [
                            f"**Random coupling cost**: ${stats['random_cost']:.2f}$",
                            f"\n**OT coupling cost**: ${stats['ot_cost']:.2f}$",
                            f"\n**Relative cost reduction**: ${stats['improvement']:.2f}\\%$",
                            (
                                f"\n**Target imbalance**: small mode count = {stats['n_small']}, "
                                f"\nlarge mode count = {stats['n_large']}"
                            ),
                        ]
                    )
                )
            )

    for w in [n_slider, small_mass_slider, seed_slider]:
        w.observe(redraw, names="value")

    controls = widgets.VBox([
        widgets.HBox([n_slider, small_mass_slider, seed_slider]),
    ])

    display(controls, output)
    redraw()
