"""2D OT visualization: Gaussian base vs imbalanced bimodal target."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def sample_base_and_target(n_points=80, small_mode_weight=0.25, seed=7):
    """
    Base: N(0, I)
    Target: bimodal mixture at (-3, 3) and (3, -3)
            with imbalanced weights (small vs large mode).
    """
    rng = np.random.default_rng(seed)

    # Base cloud
    x0 = rng.normal(loc=0.0, scale=1.0, size=(n_points, 2))

    # Target cloud with specified mass imbalance
    w_small = float(np.clip(small_mode_weight, 0.05, 0.95))
    n_small = int(round(w_small * n_points))
    n_small = min(max(n_small, 1), n_points - 1)
    n_large = n_points - n_small

    center_small = np.array([-3.0, 3.0])
    center_large = np.array([3.0, -3.0])

    cov_small = np.array([0.70, 0.70])
    cov_large = np.array([0.95, 0.95])

    x1_small = rng.normal(loc=center_small, scale=cov_small, size=(n_small, 2))
    x1_large = rng.normal(loc=center_large, scale=cov_large, size=(n_large, 2))

    x1 = np.vstack([x1_small, x1_large])
    rng.shuffle(x1, axis=0)

    return x0, x1, dict(n_small=n_small, n_large=n_large)


def build_couplings(x0, x1, seed=7):
    n = x0.shape[0]

    # Random coupling baseline
    rng = np.random.default_rng(seed + 123)
    perm_random = rng.permutation(n)

    # OT coupling using squared Euclidean transport cost
    cost_matrix = cdist(x0, x1, metric="sqeuclidean")
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    # row_ind should be [0..n-1] for a square assignment, but enforce ordering for safety
    order = np.argsort(row_ind)
    perm_ot = col_ind[order]

    random_cost = np.sum(np.sum((x0 - x1[perm_random]) ** 2, axis=1))
    ot_cost = np.sum(np.sum((x0 - x1[perm_ot]) ** 2, axis=1))

    return perm_random, perm_ot, random_cost, ot_cost


def _segment_trace(points_a, points_b, color, name, width=1.0, opacity=0.45, showlegend=True):
    xs, ys = [], []
    for a, b in zip(points_a, points_b):
        xs.extend([a[0], b[0], None])
        ys.extend([a[1], b[1], None])
    return go.Scatter(
        x=xs,
        y=ys,
        mode="lines",
        line=dict(color=color, width=width),
        opacity=opacity,
        name=name,
        showlegend=showlegend,
        hoverinfo="skip",
    )


def make_2d_ot_figure(n_points=80, small_mode_weight=0.25, seed=7):
    x0, x1, counts = sample_base_and_target(
        n_points=n_points, small_mode_weight=small_mode_weight, seed=seed
    )
    perm_random, perm_ot, random_cost, ot_cost = build_couplings(x0, x1, seed=seed)

    inv_perm_random = np.empty_like(perm_random)
    inv_perm_random[perm_random] = np.arange(len(perm_random))

    inv_perm_ot = np.empty_like(perm_ot)
    inv_perm_ot[perm_ot] = np.arange(len(perm_ot))

    fig = go.FigureWidget(
        make_subplots(
            rows=2,
            cols=1,
            vertical_spacing=0.12,
            subplot_titles=(
                "Random coupling",
                "Optimal transport coupling",
            ),
        )
    )

    # Top panel: random coupling
    fig.add_trace(
        _segment_trace(x0, x1[perm_random], color="rgba(180, 60, 60, 0.45)", name="Random paths"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x0[:, 0],
            y=x0[:, 1],
            mode="markers",
            marker=dict(size=6, color="royalblue"),
            name="Base samples",
            customdata=np.column_stack([np.arange(len(x0)), x1[perm_random][:, 0], x1[perm_random][:, 1]]),
            hovertemplate=(
                "Base idx %{customdata[0]:.0f}<br>"
                "x0=(%{x:.3f}, %{y:.3f})<br>"
                "Random target=(%{customdata[1]:.3f}, %{customdata[2]:.3f})"
                "<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x1[:, 0],
            y=x1[:, 1],
            mode="markers",
            marker=dict(size=6, color="darkorange"),
            name="Target samples",
            customdata=np.column_stack([np.arange(len(x1)), x0[inv_perm_random][:, 0], x0[inv_perm_random][:, 1]]),
            hovertemplate=(
                "Target idx %{customdata[0]:.0f}<br>"
                "x1=(%{x:.3f}, %{y:.3f})<br>"
                "Random source=(%{customdata[1]:.3f}, %{customdata[2]:.3f})"
                "<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )

    # Bright red highlight trace for random panel (updated on hover)
    fig.add_trace(
        go.Scatter(
            x=[],
            y=[],
            mode="lines+markers",
            line=dict(color="rgb(255, 0, 0)", width=6),
            marker=dict(size=9, color="rgb(255, 0, 0)"),
            opacity=1.0,
            name="Hovered path",
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )

    # Bottom panel: OT coupling
    fig.add_trace(
        _segment_trace(x0, x1[perm_ot], color="rgba(75, 0, 130, 0.42)", name="OT paths", showlegend=True),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x0[:, 0],
            y=x0[:, 1],
            mode="markers",
            marker=dict(size=6, color="rgba(65,105,225,0.9)"),
            name="OT base samples",
            customdata=np.column_stack([np.arange(len(x0)), x1[perm_ot][:, 0], x1[perm_ot][:, 1]]),
            hovertemplate=(
                "Base idx %{customdata[0]:.0f}<br>"
                "x0=(%{x:.3f}, %{y:.3f})<br>"
                "OT target=(%{customdata[1]:.3f}, %{customdata[2]:.3f})"
                "<extra></extra>"
            ),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=x1[:, 0],
            y=x1[:, 1],
            mode="markers",
            marker=dict(size=6, color="rgba(255,140,0,0.9)"),
            name="OT target samples",
            customdata=np.column_stack([np.arange(len(x1)), x0[inv_perm_ot][:, 0], x0[inv_perm_ot][:, 1]]),
            hovertemplate=(
                "Target idx %{customdata[0]:.0f}<br>"
                "x1=(%{x:.3f}, %{y:.3f})<br>"
                "OT source=(%{customdata[1]:.3f}, %{customdata[2]:.3f})"
                "<extra></extra>"
            ),
        ),
        row=2,
        col=1,
    )

    # Bright red highlight trace for OT panel (updated on hover)
    fig.add_trace(
        go.Scatter(
            x=[],
            y=[],
            mode="lines+markers",
            line=dict(color="rgb(255, 0, 0)", width=6),
            marker=dict(size=9, color="rgb(255, 0, 0)"),
            opacity=1.0,
            name="Hovered OT path",
            showlegend=False,
            hoverinfo="skip",
        ),
        row=2,
        col=1,
    )

    # Trace index references for callbacks
    random_base_idx = 1
    random_target_idx = 2
    random_highlight_idx = 3
    ot_base_idx = 5
    ot_target_idx = 6
    ot_highlight_idx = 7

    def set_random_highlight(base_index):
        p0 = x0[base_index]
        p1 = x1[perm_random[base_index]]
        with fig.batch_update():
            fig.data[random_highlight_idx].x = [p0[0], p1[0]]
            fig.data[random_highlight_idx].y = [p0[1], p1[1]]

    def clear_random_highlight(*_):
        with fig.batch_update():
            fig.data[random_highlight_idx].x = []
            fig.data[random_highlight_idx].y = []

    def set_ot_highlight(base_index):
        p0 = x0[base_index]
        p1 = x1[perm_ot[base_index]]
        with fig.batch_update():
            fig.data[ot_highlight_idx].x = [p0[0], p1[0]]
            fig.data[ot_highlight_idx].y = [p0[1], p1[1]]

    def clear_ot_highlight(*_):
        with fig.batch_update():
            fig.data[ot_highlight_idx].x = []
            fig.data[ot_highlight_idx].y = []

    def on_random_base_hover(trace, points, selector):
        if points.point_inds:
            set_random_highlight(points.point_inds[0])

    def on_random_base_click(trace, points, selector):
        if points.point_inds:
            set_random_highlight(points.point_inds[0])

    def on_random_target_hover(trace, points, selector):
        if points.point_inds:
            target_idx = points.point_inds[0]
            set_random_highlight(inv_perm_random[target_idx])

    def on_random_target_click(trace, points, selector):
        if points.point_inds:
            target_idx = points.point_inds[0]
            set_random_highlight(inv_perm_random[target_idx])

    def on_ot_base_hover(trace, points, selector):
        if points.point_inds:
            set_ot_highlight(points.point_inds[0])

    def on_ot_base_click(trace, points, selector):
        if points.point_inds:
            set_ot_highlight(points.point_inds[0])

    def on_ot_target_hover(trace, points, selector):
        if points.point_inds:
            target_idx = points.point_inds[0]
            set_ot_highlight(inv_perm_ot[target_idx])

    def on_ot_target_click(trace, points, selector):
        if points.point_inds:
            target_idx = points.point_inds[0]
            set_ot_highlight(inv_perm_ot[target_idx])

    fig.data[random_base_idx].on_hover(on_random_base_hover)
    fig.data[random_target_idx].on_hover(on_random_target_hover)
    fig.data[random_base_idx].on_click(on_random_base_click)
    fig.data[random_target_idx].on_click(on_random_target_click)
    fig.data[random_base_idx].on_unhover(clear_random_highlight)
    fig.data[random_target_idx].on_unhover(clear_random_highlight)

    fig.data[ot_base_idx].on_hover(on_ot_base_hover)
    fig.data[ot_target_idx].on_hover(on_ot_target_hover)
    fig.data[ot_base_idx].on_click(on_ot_base_click)
    fig.data[ot_target_idx].on_click(on_ot_target_click)
    fig.data[ot_base_idx].on_unhover(clear_ot_highlight)
    fig.data[ot_target_idx].on_unhover(clear_ot_highlight)

    # Common axis formatting
    for r in [1, 2]:
        fig.update_xaxes(range=[-7, 7], title_text="x", row=r, col=1, zeroline=True)
        fig.update_yaxes(range=[-7, 7], title_text="y", row=r, col=1, scaleanchor=f"x{r}", scaleratio=1)

    improvement = (random_cost - ot_cost) / random_cost * 100.0

    fig.add_annotation(
        x=0.5,
        y=1.08,
        xref="paper",
        yref="paper",
        showarrow=False,
        text=(
            f"Random cost = {random_cost:.2f} | OT cost = {ot_cost:.2f} "
            f"| Cost reduction = {improvement:.1f}%"
        ),
        font=dict(size=14),
    )

    fig.add_annotation(
        x=0.5,
        y=-0.08,
        xref="paper",
        yref="paper",
        showarrow=False,
        text=(
            f"Target mode counts: small mode @ (-3, 3): {counts['n_small']} points, "
            f"large mode @ (3, -3): {counts['n_large']} points"
        ),
        font=dict(size=13),
    )

    fig.update_layout(
        height=1100,
        width=1200,
        template="plotly_white",
        margin=dict(t=130, b=100, l=40, r=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="center", x=0.5),
    )

    stats = dict(
        random_cost=random_cost,
        ot_cost=ot_cost,
        improvement=improvement,
        n_small=counts["n_small"],
        n_large=counts["n_large"],
    )
    return fig, stats
