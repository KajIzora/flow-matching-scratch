"""Plotly figure for OT Jacobian slice visualization."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .ot_jacobian_model import (
    base_pdf,
    base_ppf,
    target_pdf,
    target_ppf,
    x_max,
    x_min,
)

x_plot = np.linspace(x_min, x_max, 2400)
y_base = base_pdf(x_plot)
y_target = target_pdf(x_plot)


def _to_paper_x(x, xmin=x_min, xmax=x_max):
    return (x - xmin) / (xmax - xmin)


def make_ot_slice_figure(quantile=10.0, slice_width=1.0):
    q0 = float(np.clip(quantile / 100.0, 1e-6, 0.999))
    q1 = float(np.clip((quantile + slice_width) / 100.0, q0 + 1e-6, 0.999999))

    x0_l, x0_r = base_ppf(q0), base_ppf(q1)
    x1_l, x1_r = target_ppf(q0), target_ppf(q1)

    dx0 = x0_r - x0_l
    dx1 = x1_r - x1_l
    jac_est = dx1 / dx0

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.22,
        subplot_titles=(
            "Base density p0(x) = N(0,1)",
            "",
        ),
    )

    fig.add_trace(
        go.Scatter(x=x_plot, y=y_base, mode="lines", name="Base p0", line=dict(width=2)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(x=x_plot, y=y_target, mode="lines", name="Target p1", line=dict(width=2)),
        row=2,
        col=1,
    )

    mask0 = (x_plot >= x0_l) & (x_plot <= x0_r)
    mask1 = (x_plot >= x1_l) & (x_plot <= x1_r)

    fig.add_trace(
        go.Scatter(
            x=x_plot[mask0],
            y=y_base[mask0],
            mode="lines",
            fill="tozeroy",
            name=f"Base slice [{quantile:.1f}%, {quantile + slice_width:.1f}%]",
            line=dict(color="crimson", width=2),
            fillcolor="rgba(220,20,60,0.25)",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=x_plot[mask1],
            y=y_target[mask1],
            mode="lines",
            fill="tozeroy",
            name="Mapped target slice",
            line=dict(color="darkgreen", width=2),
            fillcolor="rgba(0,128,0,0.25)",
        ),
        row=2,
        col=1,
    )

    for xv in (x0_l, x0_r):
        fig.add_vline(x=xv, line_width=1, line_dash="dash", line_color="crimson", row=1, col=1)
    for xv in (x1_l, x1_r):
        fig.add_vline(x=xv, line_width=1, line_dash="dash", line_color="darkgreen", row=2, col=1)

    fig.add_shape(
        type="line",
        xref="paper",
        yref="paper",
        x0=_to_paper_x(x0_l),
        y0=0.60,
        x1=_to_paper_x(x1_l),
        y1=0.40,
        line=dict(color="purple", width=2),
    )
    fig.add_shape(
        type="line",
        xref="paper",
        yref="paper",
        x0=_to_paper_x(x0_r),
        y0=0.60,
        x1=_to_paper_x(x1_r),
        y1=0.40,
        line=dict(color="purple", width=2),
    )

    label = "stretching" if jac_est > 1.0 else "compression"

    fig.add_annotation(
        x=0.5,
        y=1.16,
        xref="paper",
        yref="paper",
        showarrow=False,
        text=(
            f"q=[{100 * q0:.2f}%, {100 * q1:.2f}%] | "
            f"Δx0={dx0:.4f}, Δx1={dx1:.4f}, "
            f"Δx1/Δx0≈{jac_est:.3f} ({label})"
        ),
        font=dict(size=13),
    )

    fig.add_annotation(
        x=0.5,
        y=-0.14,
        xref="paper",
        yref="paper",
        showarrow=False,
        text="Target density p1(x) = 0.2 N(-5,1) + 0.8 N(5,1)",
        font=dict(size=16),
    )

    fig.update_layout(
        height=760,
        width=1000,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="center", x=0.5),
        margin=dict(t=180, b=120, l=70, r=30),
    )
    fig.update_xaxes(title_text="x", range=[x_min, x_max], row=2, col=1)
    fig.update_yaxes(title_text="Density", row=1, col=1)
    fig.update_yaxes(title_text="Density", row=2, col=1)

    return fig, dict(
        q0=q0,
        q1=q1,
        x0_l=x0_l,
        x0_r=x0_r,
        x1_l=x1_l,
        x1_r=x1_r,
        dx0=dx0,
        dx1=dx1,
        jac=jac_est,
    )
