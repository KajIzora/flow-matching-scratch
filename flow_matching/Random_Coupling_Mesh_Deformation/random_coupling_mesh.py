"""Random-coupling mesh interpolation and deformation metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from flow_matching.OT_Mesh_Deformation_Visualization.ot_mesh_geometry import (
    build_grid_mesh,
    gaussian_pdf_2d,
)


@dataclass
class RandomCouplingMeshArtifacts:
    source_vertices: np.ndarray
    target_vertices: np.ndarray
    quads: np.ndarray
    triangles: np.ndarray
    tri_parent: np.ndarray
    edges: np.ndarray
    centers: np.ndarray
    base_area: float
    base_mass: np.ndarray
    mesh_traj: np.ndarray
    particle_source: np.ndarray
    particle_target: np.ndarray
    particle_traj: np.ndarray
    metric_frames: dict[str, np.ndarray]
    t_eval: np.ndarray
    target_ref: np.ndarray


def sample_target_bimodal_np(n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample the same two-mode target used by the learned-flow notebook."""
    w_small = 0.25
    choose_small = rng.random(n) < w_small

    means = np.array([[-3.0, 3.0], [3.0, -3.0]], dtype=float)
    std_small = np.array([0.70, 0.70], dtype=float)
    std_large = np.array([0.95, 0.95], dtype=float)

    x_small = means[0] + rng.normal(size=(n, 2)) * std_small
    x_large = means[1] + rng.normal(size=(n, 2)) * std_large
    return np.where(choose_small[:, None], x_small, x_large)


def interpolate_pairs(x0: np.ndarray, x1: np.ndarray, t_eval: np.ndarray) -> np.ndarray:
    """Straight-line interpolation x_t = (1 - t) x_0 + t x_1 for fixed pairs."""
    t = np.asarray(t_eval, dtype=float)[:, None, None]
    return (1.0 - t) * x0[None, :, :] + t * x1[None, :, :]


def unique_edges_from_quads(quads: np.ndarray) -> np.ndarray:
    """Return unique undirected mesh edges from quad connectivity."""
    edges: set[tuple[int, int]] = set()
    for q in quads:
        for a, b in ((q[0], q[1]), (q[1], q[2]), (q[2], q[3]), (q[3], q[0])):
            i, j = int(a), int(b)
            edges.add((i, j) if i < j else (j, i))
    return np.asarray(sorted(edges), dtype=np.int32)


def _signed_polygon_areas(verts_t: np.ndarray, quads: np.ndarray) -> np.ndarray:
    polys = verts_t[quads]
    x = polys[:, :, 0]
    y = polys[:, :, 1]
    return 0.5 * np.sum(
        x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1),
        axis=1,
    )


def _signed_triangle_areas(verts_t: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    tri = verts_t[triangles]
    a = tri[:, 0]
    b = tri[:, 1]
    c = tri[:, 2]
    return 0.5 * (
        (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
        - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    )


def _parent_mean(values: np.ndarray, parent: np.ndarray, n_parent: int) -> np.ndarray:
    out = np.zeros(n_parent, dtype=float)
    counts = np.zeros(n_parent, dtype=float)
    np.add.at(out, parent, values)
    np.add.at(counts, parent, 1.0)
    return out / np.maximum(counts, 1.0)


def cell_metrics_from_random_vertices(
    verts_t: np.ndarray,
    quads: np.ndarray,
    triangles: np.ndarray,
    tri_parent: np.ndarray,
    base_area: float,
    base_mass: np.ndarray,
    eps: float = 1e-9,
) -> dict[str, np.ndarray]:
    """Compute area, density, and folding proxies for a deformed quad mesh."""
    signed_area = _signed_polygon_areas(verts_t, quads)
    abs_area = np.abs(signed_area)
    signed_area_ratio = signed_area / (base_area + eps)
    area_ratio = abs_area / (base_area + eps)
    log_abs_det_j = np.log(np.clip(area_ratio, eps, None))

    density_proxy = base_mass / (abs_area + eps)
    density_proxy /= np.mean(density_proxy)

    tri_signed_area = _signed_triangle_areas(verts_t, triangles)
    tri_flipped = (tri_signed_area < 0.0).astype(float)
    flipped_triangle_fraction = _parent_mean(tri_flipped, tri_parent, len(quads))

    return {
        "signed_area_ratio": signed_area_ratio,
        "area_ratio": area_ratio,
        "log_det": log_abs_det_j,
        "density_proxy": density_proxy,
        "flipped_triangle_fraction": flipped_triangle_fraction,
    }


def precompute_random_coupling_mesh(
    *,
    seed: int = 7,
    mesh_nx: int = 29,
    mesh_ny: int = 29,
    mesh_xlim: tuple[float, float] = (-3.0, 3.0),
    mesh_ylim: tuple[float, float] = (-3.0, 3.0),
    n_particles: int = 1800,
    n_target_ref: int = 2500,
    t_eval: np.ndarray | None = None,
) -> RandomCouplingMeshArtifacts:
    """Build a random endpoint coupling and stack all straight-line frames."""
    if t_eval is None:
        t_eval = np.linspace(0.0, 1.0, 61)
    t_eval = np.asarray(t_eval, dtype=float)

    rng = np.random.default_rng(seed)

    source_vertices, quads, triangles, tri_parent, centers, base_area = build_grid_mesh(
        nx=mesh_nx,
        ny=mesh_ny,
        xlim=mesh_xlim,
        ylim=mesh_ylim,
    )
    edges = unique_edges_from_quads(quads)
    base_mass = gaussian_pdf_2d(centers) * base_area

    target_vertices = sample_target_bimodal_np(len(source_vertices), rng)
    particle_source = rng.normal(size=(n_particles, 2))
    particle_target = sample_target_bimodal_np(n_particles, rng)
    target_ref = sample_target_bimodal_np(n_target_ref, rng)

    mesh_traj = interpolate_pairs(source_vertices, target_vertices, t_eval)
    particle_traj = interpolate_pairs(particle_source, particle_target, t_eval)

    metric_frames_lists: dict[str, list[np.ndarray]] = {
        "signed_area_ratio": [],
        "area_ratio": [],
        "log_det": [],
        "density_proxy": [],
        "flipped_triangle_fraction": [],
    }
    for verts_t in mesh_traj:
        metrics = cell_metrics_from_random_vertices(
            verts_t,
            quads,
            triangles,
            tri_parent,
            float(base_area),
            base_mass,
        )
        for key in metric_frames_lists:
            metric_frames_lists[key].append(metrics[key])

    metric_frames = {key: np.asarray(vals) for key, vals in metric_frames_lists.items()}

    print("Random-coupling precomputation complete.")
    print("mesh_traj shape:", mesh_traj.shape, "(time, vertices, 2)")
    print("particle_traj shape:", particle_traj.shape, "(time, particles, 2)")

    return RandomCouplingMeshArtifacts(
        source_vertices=source_vertices,
        target_vertices=target_vertices,
        quads=quads,
        triangles=triangles,
        tri_parent=tri_parent,
        edges=edges,
        centers=centers,
        base_area=float(base_area),
        base_mass=base_mass,
        mesh_traj=mesh_traj,
        particle_source=particle_source,
        particle_target=particle_target,
        particle_traj=particle_traj,
        metric_frames=metric_frames,
        t_eval=t_eval,
        target_ref=target_ref,
    )
