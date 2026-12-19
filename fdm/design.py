"""Spatial source generation and nonlinear radiative diffusion."""

import numba
import numpy as np

from .config import DESIGN_SNAPSHOTS

GRID = 66
STEPS = 40000
SPACING = 1.0 / (GRID - 1)
COORD = np.linspace(0, 1, GRID)[1:-1]
X, Y = np.meshgrid(COORD, COORD)


@numba.jit(nopython=True, fastmath=True)
def _time_loop_numba(
    T, S, mask_x_in_rect, mask_y_in_rect, results_3d, sample_indices, nt, nx, ny, dt, dx, dy, Cv, T_floor
):
    sample_idx_counter = 0
    for n in range(nt):
        Tn = T.copy()
        for j in range(1, ny - 1):
            for i in range(1, nx - 1):
                t_avg_right = (Tn[j, i + 1] + Tn[j, i]) / 2.0
                kappa_right = (
                    (t_avg_right**3) / 50.0 if mask_x_in_rect[j, i] else (t_avg_right**3) / 300.0
                )
                flux_right = kappa_right * (Tn[j, i + 1] - Tn[j, i]) / dx
                t_avg_left = (Tn[j, i] + Tn[j, i - 1]) / 2.0
                kappa_left = (
                    (t_avg_left**3) / 50.0 if mask_x_in_rect[j, i - 1] else (t_avg_left**3) / 300.0
                )
                flux_left = kappa_left * (Tn[j, i] - Tn[j, i - 1]) / dx
                t_avg_top = (Tn[j + 1, i] + Tn[j, i]) / 2.0
                kappa_top = (t_avg_top**3) / 50.0 if mask_y_in_rect[j, i] else (t_avg_top**3) / 300.0
                flux_top = kappa_top * (Tn[j + 1, i] - Tn[j, i]) / dy
                t_avg_bottom = (Tn[j, i] + Tn[j - 1, i]) / 2.0
                kappa_bottom = (
                    (t_avg_bottom**3) / 50.0
                    if mask_y_in_rect[j - 1, i]
                    else (t_avg_bottom**3) / 300.0
                )
                flux_bottom = kappa_bottom * (Tn[j, i] - Tn[j - 1, i]) / dy
                divergence = (flux_right - flux_left) / dx + (flux_top - flux_bottom) / dy
                T[j, i] = Tn[j, i] + (dt / Cv) * (divergence + S[j, i])
        for j in range(ny):
            for i in range(nx):
                if T[j, i] < T_floor:
                    T[j, i] = T_floor
        if sample_idx_counter < len(sample_indices) and n == sample_indices[sample_idx_counter]:
            for j in range(ny - 2):
                for i in range(nx - 2):
                    results_3d[sample_idx_counter, j, i] = T[j + 1, i + 1]
            sample_idx_counter += 1
    return T, results_3d


def solve_nonlinear_heat_explicit(nx, ny, nt, S_interior, n_time_samples):
    Lx, Ly, t_final = 1.0, 1.0, 0.5
    Cv, T0, T_floor = 1.0, 0.1, 1e-9
    dx, dy, dt = Lx / (nx - 1), Ly / (ny - 1), t_final / nt
    T = np.full((ny, nx), T0, dtype=np.float64)
    S = np.zeros((ny, nx), dtype=np.float64)
    S[1:-1, 1:-1] = S_interior
    rect_x_range, rect_y_range = (0.25, 0.75), (0.25, 0.75)
    x_coords_full, y_coords_full = np.linspace(0, Lx, nx), np.linspace(0, Ly, ny)
    x_faces_v = x_coords_full[:-1] + dx / 2
    X_faces_v, Y_faces_v = np.meshgrid(x_faces_v, y_coords_full)
    mask_x_in_rect = (
        (X_faces_v >= rect_x_range[0])
        & (X_faces_v <= rect_x_range[1])
        & (Y_faces_v >= rect_y_range[0])
        & (Y_faces_v <= rect_y_range[1])
    )
    y_faces_h = y_coords_full[:-1] + dy / 2
    X_faces_h, Y_faces_h = np.meshgrid(x_coords_full, y_faces_h)
    mask_y_in_rect = (
        (X_faces_h >= rect_x_range[0])
        & (X_faces_h <= rect_x_range[1])
        & (Y_faces_h >= rect_y_range[0])
        & (Y_faces_h <= rect_y_range[1])
    )
    sample_indices = np.arange(1, n_time_samples + 1) * nt // n_time_samples - 1
    results_3d = np.zeros((n_time_samples, ny - 2, nx - 2), dtype=np.float64)
    _, results_3d = _time_loop_numba(
        T,
        S,
        mask_x_in_rect,
        mask_y_in_rect,
        results_3d,
        sample_indices,
        nt,
        nx,
        ny,
        dt,
        dx,
        dy,
        Cv,
        T_floor,
    )
    return results_3d, (sample_indices + 1) * dt


def reference_source():
    distance = np.abs(np.arange(1, GRID - 1) - (GRID - 1) / 2) / (GRID - 1)
    u, v = np.meshgrid(distance, distance)
    return 10.0 * ((np.minimum(u, v) < 0.1) & (np.maximum(u, v) < 0.4))


def perturbation(rng):
    family = rng.integers(6)
    if family == 0:
        kx, ky = rng.uniform(7, 16, size=2)
        return rng.uniform(0, 5) * np.sin(kx * np.pi * X) * np.sin(ky * np.pi * Y)
    if family == 1:
        k = rng.integers(10, 15)
        return -rng.uniform(1, 5) * (-1.0) ** (np.floor(k * X) + np.floor(k * Y))
    if family == 2:
        from perlin_noise import PerlinNoise

        noise = PerlinNoise(octaves=int(rng.integers(4, 10)), seed=int(rng.integers(1, 2**31)))
        return rng.uniform(2, 8) * np.array([[noise([x, y]) for x in COORD] for y in COORD])
    if family == 3:
        k, direction = rng.uniform(7, 15), rng.choice([-1, 1])
        return rng.uniform(2, 5) * np.sin(k * np.pi * (X + direction * Y))
    if family == 4:
        x0, y0 = rng.uniform(0.4, 0.6, size=2)
        radius = np.hypot(X - x0, Y - y0)
        return rng.uniform(1, 3) * np.sin(rng.uniform(20, 30) * radius)
    field = np.zeros_like(X)
    size = rng.integers(int(np.ceil(0.005 * field.size)), int(0.05 * field.size) + 1)
    indices = rng.choice(field.size, size=size, replace=False)
    field.flat[indices] = rng.uniform(5, 10, size=size) * rng.choice([-1, 1], size=size)
    return field


def training_source(seed, index):
    rng = np.random.default_rng([seed, index])
    cx, cy = rng.uniform(0.4, 0.6, size=2)
    source = rng.uniform(5, 15) * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / 0.2)
    if rng.random() < 0.7:
        source += perturbation(rng)
    return np.maximum(source, 0.0)


def solve(source, snapshots=DESIGN_SNAPSHOTS):
    fields, _ = solve_nonlinear_heat_explicit(GRID, GRID, STEPS, source, snapshots)
    if not np.isfinite(fields).all():
        raise FloatingPointError("Non-finite temperature in the forward solution")
    return fields


def training_pair(seed_and_index):
    seed, index = seed_and_index
    source = training_source(seed, index)
    return index, solve(source).astype("f4"), source.astype("f4")


def objectives(source):
    gy, gx = np.gradient(source, SPACING)
    return {
        "energy": float(np.sum(source**2) * SPACING**2),
        "variation": float(np.sum(gx**2 + gy**2) * SPACING**2),
        "peak": float(np.max(np.abs(source))),
    }
