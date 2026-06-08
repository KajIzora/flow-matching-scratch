"""Regular grid mesh and Jacobian proxies from deformed quad vertices (2D)."""

from __future__ import annotations

import numpy as np


def build_grid_mesh(
    nx: int = 29,
    ny: int = 29,
    xlim: tuple[float, float] = (-3.0, 3.0),
    ylim: tuple[float, float] = (-3.0, 3.0),
):
    xs = np.linspace(xlim[0], xlim[1], nx)
    ys = np.linspace(ylim[0], ylim[1], ny)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")
    vertices = np.column_stack([xx.reshape(-1), yy.reshape(-1)])

    def idx(i, j):
        return j * nx + i

    quads = []
    triangles = []
    tri_parent = []

    for j in range(ny - 1):
        for i in range(nx - 1):
            v00 = idx(i, j)
            v10 = idx(i + 1, j)
            v11 = idx(i + 1, j + 1)
            v01 = idx(i, j + 1)

            q_idx = len(quads)
            quads.append([v00, v10, v11, v01])
            triangles.append([v00, v10, v11])
            triangles.append([v00, v11, v01])
            tri_parent.extend([q_idx, q_idx])

    quads = np.asarray(quads, dtype=np.int32)
    triangles = np.asarray(triangles, dtype=np.int32)
    tri_parent = np.asarray(tri_parent, dtype=np.int32)

    dx = (xlim[1] - xlim[0]) / (nx - 1)
    dy = (ylim[1] - ylim[0]) / (ny - 1)
    base_area = dx * dy
    centers = vertices[quads].mean(axis=1)
    return vertices, quads, triangles, tri_parent, centers, base_area


def gaussian_pdf_2d(x: np.ndarray) -> np.ndarray:
    r2 = np.sum(x**2, axis=1)
    return np.exp(-0.5 * r2) / (2.0 * np.pi)


def cell_metrics_from_vertices(
    verts_t: np.ndarray,
    quads: np.ndarray,
    base_area: float,
    base_mass: np.ndarray,
    eps: float = 1e-9,
) -> dict[str, np.ndarray]:
    polys = verts_t[quads]
    x = polys[:, :, 0]
    y = polys[:, :, 1]

    area_t = 0.5 * np.abs(np.sum(x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1), axis=1))
    area_ratio = area_t / (base_area + eps)
    log_abs_det_j = np.log(np.clip(area_ratio, eps, None))

    density_proxy = base_mass / (area_t + eps)
    density_proxy /= np.mean(density_proxy)

    return {
        "area_ratio": area_ratio,
        "log_det": log_abs_det_j,
        "density_proxy": density_proxy,
    }
