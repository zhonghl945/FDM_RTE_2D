"""Implicit diamond-difference transport solver and boundary signals."""
import time
import math
import numba
import numpy as np
from scipy.interpolate import interp1d
from scipy.special import roots_legendre

TASK_SPECS = {
    "node_scan": {
        "total_time": 1.0,
        "T_initial": 1e-3,
        "time_mode": "adaptive",
        "initial_step": 1e-6,
        "max_step": 5e-4,
        "front_ratio": 0.1,
        "bottom_factor": 0.2,
        "roi_slices": (slice(None), slice(None), slice(16, 48)),
    },
    "ablation": {
        "total_time": 0.5,
        "T_initial": 1.0,
        "time_mode": "uniform",
        "num_uniform_steps": 128,
        "bottom_factor": 0.2,
        "roi_slices": (slice(None), slice(None), slice(16, 48)),
    },
    "center": {
        "total_time": 1.0,
        "T_initial": 1e-6,
        "time_mode": "adaptive",
        "initial_step": 5e-7,
        "max_step": 1e-4,
        "front_ratio": 0.1,
        "bottom_factor": 0.2,
        "roi_slices": (slice(None), slice(10, 21), slice(0, 63)),
    },
    "tophat": {
        "total_time": 1.0,
        "T_initial": 1e-6,
        "time_mode": "adaptive",
        "initial_step": 5e-7,
        "max_step": 1e-4,
        "front_ratio": 0.1,
        "bottom_factor": 0.0,
        "roi_slices": (slice(None), slice(11, 21), slice(0, 40)),
    },
}


def get_task_spec(task):
    if task not in TASK_SPECS:
        raise ValueError(f"Unknown task '{task}'. Choices: {list(TASK_SPECS.keys())}")
    return TASK_SPECS[task]


def build_sigma_map(task, Nx=33, Ny=65, Lx=0.2, Ly=0.4):
    dx = Lx / (Nx - 1)
    dy = Ly / (Ny - 1)
    x_vec = np.linspace(dx / 2.0, Lx - dx / 2.0, Nx - 1)
    y_vec = np.linspace(dy / 2.0, Ly - dy / 2.0, Ny - 1)
    X, Y = np.meshgrid(x_vec, y_vec, indexing="ij")

    if task in ("node_scan", "ablation"):
        return np.full((Nx - 1, Ny - 1), 100.0, dtype=np.float64)
    elif task == "center":
        sigma_map = np.full((Nx - 1, Ny - 1), 30.0, dtype=np.float64)
        mask = (X >= 0.05) & (X <= 0.15) & (Y >= 0.1) & (Y <= 0.3)
        sigma_map[mask] = 300.0
        return sigma_map
    elif task == "tophat":
        sigma_map = np.full((Nx - 1, Ny - 1), 0.3, dtype=np.float64)
        m1 = (X >= 0.0) & (X <= 0.075) & (Y >= 0.3) & (Y <= 0.375)
        m2 = (X >= 0.125) & (X <= 0.2) & (Y >= 0.3) & (Y <= 0.375)
        m3 = (X >= 0.05) & (X <= 0.15) & (Y >= 0.15) & (Y <= 0.25)
        m4 = (X >= 0.0) & (X <= 0.01) & (Y >= 0.1) & (Y <= 0.3)
        m5 = (X >= 0.19) & (X <= 0.2) & (Y >= 0.1) & (Y <= 0.3)
        m6 = (X >= 0.0) & (X <= 0.075) & (Y >= 0.0) & (Y <= 0.1)
        m7 = (X >= 0.125) & (X <= 0.2) & (Y >= 0.0) & (Y <= 0.1)
        sigma_map[m1 | m2 | m3 | m4 | m5 | m6 | m7] = 30.0
        return sigma_map
    raise ValueError(f"Unknown task: {task}")


def generate_time_grid(task):
    spec = get_task_spec(task)
    total_time = spec["total_time"]
    if spec["time_mode"] == "uniform":
        n_steps = spec["num_uniform_steps"]
        dt = total_time / float(n_steps)
        all_steps = np.full(n_steps, dt, dtype=np.float64)
        t_moment = np.cumsum(np.concatenate(([0.0], all_steps)))
        idx_end_front = 0
        return all_steps, t_moment, idx_end_front

    front_time = total_time * spec["front_ratio"]
    initial_step = spec["initial_step"]
    max_step = spec["max_step"]
    growth_factor = 1.005

    steps_front = []
    current_time = 0.0
    step = initial_step
    while current_time < front_time:
        step = min(step * growth_factor, max_step, front_time - current_time)
        steps_front.append(step)
        current_time += step

    idx_end_front = len(steps_front)
    rear_time = total_time - front_time
    n_rear = int(np.ceil(rear_time / max_step))
    all_steps = np.concatenate((steps_front, np.full(n_rear, rear_time / n_rear)))
    t_moment = np.cumsum(np.concatenate(([0.0], all_steps)))
    t_moment[-1] = total_time
    return all_steps, t_moment, idx_end_front


def node_indices(task, n):
    """Zero-based indices into the positive-time solver steps."""
    dt, _, split = generate_time_grid(task)
    count = len(dt)
    if not 2 <= n <= count:
        raise ValueError(f"Invalid node count {n} for {count} steps")
    if not split:
        return np.rint(np.linspace(0, count - 1, n)).astype(np.int64)
    first = math.ceil(get_task_spec(task)["front_ratio"] * n)
    if first > split or n - first > count - split:
        raise ValueError("Insufficient steps for the requested node distribution")
    return np.rint(
        np.concatenate(
            (
                np.linspace(0, split - 1, first),
                np.linspace(split, count - 1, n - first),
            )
        )
    ).astype(np.int64)


def evaluation_indices(task, n):
    if task == "ablation":
        return np.arange(get_task_spec(task)["num_uniform_steps"])
    return node_indices(task, n)


def make_training_controls(num_samples, t_points, total_time, seed=99):

    rng = np.random.default_rng(seed)
    tau = np.clip(np.asarray(t_points, dtype=np.float64) / float(total_time), 0.0, 1.0)
    S_t = np.zeros((num_samples, len(tau)), dtype=np.float64)

    for i in range(num_samples):
        fam = int(rng.integers(1, 9))
        if fam == 1:
            k1 = float(rng.uniform(0.0, 1.0))
            curve = np.abs(np.sin(4.0 * np.pi * k1 * tau))
        elif fam == 2:
            a = float(rng.uniform(-1.0, 1.0))
            c = 1.0 if a > 0.0 else 0.0
            curve = np.exp(a * (tau - c))
        elif fam == 3:
            a = float(rng.uniform(-1.0, 1.0))
            c = 1.0 if a < 0.0 else 0.0
            curve = np.abs(a * (tau - c))
        elif fam == 4:
            k1 = float(rng.uniform(0.0, 1.0))
            curve = (tau - k1) ** 2
        elif fam == 5:
            k1 = float(rng.uniform(0.0, 1.0))
            k2 = float(rng.uniform(0.0, 1.0))
            curve = (1.0 / 3.0) * np.abs(tau - k1) ** 3 + (2.0 / 3.0) * k2
        elif fam == 6:
            k1 = float(rng.uniform(0.0, 20.0))
            curve = (2.0 / 3.0) * np.arctan(k1 * tau)
        elif fam == 7:
            mu = float(rng.uniform(0.0, 1.0))
            sigma_r = float(rng.uniform(0.02, 0.2))
            curve = np.exp(-((tau - mu) ** 2) / (2.0 * sigma_r**2))
        else:
            k1 = float(rng.uniform(-1.0, 1.0))
            k2 = float(rng.uniform(-1.0, 1.0))
            curve = abs(k1) / (k2 * tau + 2.0)

        amp = float(rng.uniform(0.5, 2.0))
        S_t[i, :] = amp * curve

    perm = rng.permutation(num_samples)
    return S_t[perm]


def make_test_controls(task, t_points, total_time):

    tau = np.clip(np.asarray(t_points, dtype=np.float64) / float(total_time), 0.0, 1.0)
    if task in ("node_scan", "ablation"):
        s1 = 1.8 * (2.0**tau - 1.0)
        s2 = -np.log(0.5 * tau + 0.3)
        s3 = 1.5 * (tau - 0.35) ** 2
        s4 = 1.2 * ((1.0 / 3.0) * np.abs(tau - 0.65) ** 3 + (2.0 / 3.0) * 0.45)
        return np.stack([s1, s2, s3, s4], axis=0)
    elif task == "center":
        s1 = 0.5 * np.arccos(tau)
        s2 = np.where(tau < 0.5, 0.2, 0.8)
        s3 = tau**0.3
        return np.stack([s1, s2, s3], axis=0)
    elif task == "tophat":
        s1 = 0.5 * (1.0 + np.cos(2.0 * np.pi * tau))
        s2 = 4.0 * tau * (1.0 - tau)
        s3 = 0.5 * tau
        return np.stack([s1, s2, s3], axis=0)
    raise ValueError(f"Unknown task: {task}")


def make_val_controls(t_points, total_time):

    tau = np.clip(np.asarray(t_points, dtype=np.float64) / float(total_time), 0.0, 1.0)
    v1 = 0.3 + 0.7 * np.sin(np.pi * tau)
    v2 = 0.9 * np.exp(-1.5 * tau) + 0.1
    v3 = 0.2 + 0.6 * (tau**2)
    return np.stack([v1, v2, v3], axis=0)


def generate_sn_directions(N_theta=8, N_phi_per_theta=8):
    mu, w_mu = roots_legendre(N_theta)
    theta = np.arccos(mu)
    delta = (2.0 * np.pi) / (4.0 * N_phi_per_theta)
    phi = np.linspace(delta, 2.0 * np.pi + delta, N_phi_per_theta, endpoint=False)
    theta_list, phi_list, weight_list = [], [], []
    for i in range(N_theta):
        for j in range(N_phi_per_theta):
            theta_list.append(theta[i])
            phi_list.append(phi[j])
            weight_list.append(w_mu[i] * (2.0 * np.pi / N_phi_per_theta))
    return (
        np.array(theta_list, dtype=np.float64),
        np.array(phi_list, dtype=np.float64),
        np.array(weight_list, dtype=np.float64),
        len(theta_list),
    )


@numba.njit(fastmath=True, parallel=True, boundscheck=False)
def _compute_S_numba(I_cell, weights, S_out):
    P, M, Nx_c, Ny_c = I_cell.shape
    for p in numba.prange(P):
        for i in range(Nx_c):
            for j in range(Ny_c):
                tmp = 0.0
                for m in range(M):
                    tmp += I_cell[p, m, i, j] * weights[m]
                S_out[p, i, j] = tmp


@numba.njit(fastmath=True, parallel=True, boundscheck=False)
def _sweep_sn_numba(
    I_old_cell,
    I_new_cell,
    I_new_node,
    I_BC_left,
    I_BC_right,
    I_BC_top,
    I_BC_bottom,
    T_k4,
    sigma_T,
    mu_x,
    mu_y,
    dx,
    dy,
    dt,
    c,
    a,
    M,
):
    num_p, _, Nx, Ny = I_new_node.shape
    total_tasks = num_p * M
    const_source = a * c / (4.0 * np.pi)
    inv_c_dt = 1.0 / (c * dt)

    for task in numba.prange(total_tasks):
        p = task // M
        m = task % M
        mux = mu_x[m]
        muy = mu_y[m]
        abs_mux = abs(mux)
        abs_muy = abs(muy)
        mux_dx = abs_mux / dx
        muy_dy = abs_muy / dy
        base_denom = inv_c_dt + 2.0 * mux_dx + 2.0 * muy_dy

        bc_x_left = I_BC_left[p]
        bc_x_right = I_BC_right[p]
        bc_y_left = I_BC_bottom[p]
        bc_y_right = I_BC_top[p]

        if mux > 0.0 and muy > 0.0:
            for j in range(Ny):
                I_new_node[p, m, 0, j] = bc_x_left
            for i in range(Nx):
                I_new_node[p, m, i, 0] = bc_y_left
            for i in range(Nx - 1):
                for j in range(Ny - 1):
                    source = (
                        const_source * sigma_T[p, i, j] * T_k4[p, i, j]
                        + I_old_cell[p, m, i, j] * inv_c_dt
                    )
                    term_x = mux_dx * (I_new_node[p, m, i, j] + I_new_node[p, m, i, j + 1])
                    term_y = muy_dy * (I_new_node[p, m, i, j] + I_new_node[p, m, i + 1, j])
                    val = (source + term_x + term_y) / (base_denom + sigma_T[p, i, j])
                    if val < 0.0:
                        val = 0.0
                    I_new_cell[p, m, i, j] = val
                    nv = (
                        4.0 * val
                        - I_new_node[p, m, i, j]
                        - I_new_node[p, m, i, j + 1]
                        - I_new_node[p, m, i + 1, j]
                    )
                    I_new_node[p, m, i + 1, j + 1] = nv if nv > 0.0 else 0.0

        elif mux < 0.0 and muy < 0.0:
            for j in range(Ny):
                I_new_node[p, m, Nx - 1, j] = bc_x_right
            for i in range(Nx):
                I_new_node[p, m, i, Ny - 1] = bc_y_right
            for i in range(Nx - 2, -1, -1):
                for j in range(Ny - 2, -1, -1):
                    source = (
                        const_source * sigma_T[p, i, j] * T_k4[p, i, j]
                        + I_old_cell[p, m, i, j] * inv_c_dt
                    )
                    term_x = mux_dx * (I_new_node[p, m, i + 1, j] + I_new_node[p, m, i + 1, j + 1])
                    term_y = muy_dy * (I_new_node[p, m, i, j + 1] + I_new_node[p, m, i + 1, j + 1])
                    val = (source + term_x + term_y) / (base_denom + sigma_T[p, i, j])
                    if val < 0.0:
                        val = 0.0
                    I_new_cell[p, m, i, j] = val
                    nv = (
                        4.0 * val
                        - I_new_node[p, m, i + 1, j + 1]
                        - I_new_node[p, m, i, j + 1]
                        - I_new_node[p, m, i + 1, j]
                    )
                    I_new_node[p, m, i, j] = nv if nv > 0.0 else 0.0

        elif mux > 0.0 and muy < 0.0:
            for j in range(Ny):
                I_new_node[p, m, 0, j] = bc_x_left
            for i in range(Nx):
                I_new_node[p, m, i, Ny - 1] = bc_y_right
            for i in range(Nx - 1):
                for j in range(Ny - 2, -1, -1):
                    source = (
                        const_source * sigma_T[p, i, j] * T_k4[p, i, j]
                        + I_old_cell[p, m, i, j] * inv_c_dt
                    )
                    term_x = mux_dx * (I_new_node[p, m, i, j] + I_new_node[p, m, i, j + 1])
                    term_y = muy_dy * (I_new_node[p, m, i, j + 1] + I_new_node[p, m, i + 1, j + 1])
                    val = (source + term_x + term_y) / (base_denom + sigma_T[p, i, j])
                    if val < 0.0:
                        val = 0.0
                    I_new_cell[p, m, i, j] = val
                    nv = (
                        4.0 * val
                        - I_new_node[p, m, i, j]
                        - I_new_node[p, m, i, j + 1]
                        - I_new_node[p, m, i + 1, j + 1]
                    )
                    I_new_node[p, m, i + 1, j] = nv if nv > 0.0 else 0.0

        elif mux < 0.0 and muy > 0.0:
            for j in range(Ny):
                I_new_node[p, m, Nx - 1, j] = bc_x_right
            for i in range(Nx):
                I_new_node[p, m, i, 0] = bc_y_left
            for i in range(Nx - 2, -1, -1):
                for j in range(Ny - 1):
                    source = (
                        const_source * sigma_T[p, i, j] * T_k4[p, i, j]
                        + I_old_cell[p, m, i, j] * inv_c_dt
                    )
                    term_x = mux_dx * (I_new_node[p, m, i + 1, j] + I_new_node[p, m, i + 1, j + 1])
                    term_y = muy_dy * (I_new_node[p, m, i, j] + I_new_node[p, m, i + 1, j])
                    val = (source + term_x + term_y) / (base_denom + sigma_T[p, i, j])
                    if val < 0.0:
                        val = 0.0
                    I_new_cell[p, m, i, j] = val
                    nv = (
                        4.0 * val
                        - I_new_node[p, m, i, j]
                        - I_new_node[p, m, i + 1, j]
                        - I_new_node[p, m, i + 1, j + 1]
                    )
                    I_new_node[p, m, i, j + 1] = nv if nv > 0.0 else 0.0


def interpolate_nodes_to_solver_grid(task, bc_nodes):

    bc_nodes = np.asarray(bc_nodes, dtype=np.float64)
    if bc_nodes.ndim == 1:
        bc_nodes = bc_nodes[None, :]
    n_nodes = bc_nodes.shape[1]

    _, t_moment, _ = generate_time_grid(task)
    t_solver = t_moment[1:]

    if n_nodes == len(t_solver):
        return np.maximum(bc_nodes, 0.0)
    sel_idx = node_indices(task, n_nodes)
    t_nodes = t_solver[sel_idx]
    interp_fn = interp1d(
        t_nodes,
        bc_nodes,
        kind="linear",
        axis=1,
        bounds_error=False,
        fill_value=(bc_nodes[:, 0], bc_nodes[:, -1]),
    )
    bc_full = interp_fn(t_solver)
    return np.clip(bc_full, 0.0, None)


def solve_rte_batch(task, bc_full, indices, batch_size=200, verbose=True):
    """Advance on every solver step; return fields only at the requested indices."""
    t0 = time.perf_counter()
    spec = get_task_spec(task)
    c, a, C_v = 29.98, 0.01372, 0.3
    Lx, Ly = 0.2, 0.4
    Nx, Ny = 33, 65
    dx, dy = Lx / (Nx - 1), Ly / (Ny - 1)
    max_outer_iters, max_source_iters = 30000, 30000
    I_tol, T_tol = 1e-5, 1e-4

    sigma_map = build_sigma_map(task, Nx=Nx, Ny=Ny, Lx=Lx, Ly=Ly)
    theta, phi, weights, M = generate_sn_directions(8, 8)
    mu_x = np.sin(theta) * np.cos(phi)
    mu_y = np.sin(theta) * np.sin(phi)

    dt_inho, t_moment, _ = generate_time_grid(task)
    Nt = len(t_moment)

    indices = np.asarray(indices, dtype=np.int64)
    if (
        indices.ndim != 1
        or not len(indices)
        or indices[0] < 0
        or indices[-1] >= Nt - 1
        or np.any(np.diff(indices) <= 0)
    ):
        raise ValueError("Expected increasing positive-time step indices")
    index_set = set(indices.tolist())
    bottom_factor = spec["bottom_factor"]
    T_initial = spec["T_initial"]

    bc_full = np.asarray(bc_full, dtype=np.float64)
    if bc_full.ndim != 2 or bc_full.shape[1] != Nt - 1:
        raise ValueError(f"Expected {Nt-1} boundary values per trajectory")

    N = bc_full.shape[0]
    rho_out = np.zeros((N, len(indices), Nx - 1, Ny - 1), dtype=np.float32)
    bc_out = bc_full[:, indices].astype(np.float32)

    n_batches = int(np.ceil(N / float(batch_size)))
    for b_idx in range(n_batches):
        s_i = b_idx * batch_size
        e_i = min((b_idx + 1) * batch_size, N)
        cur_b = e_i - s_i
        bt0 = time.perf_counter()

        T_cell = np.full((cur_b, Nx - 1, Ny - 1), T_initial, dtype=np.float64)
        I_init = a * c * (T_initial**4) / (4.0 * np.pi)
        I_cell = np.full((cur_b, M, Nx - 1, Ny - 1), I_init, dtype=np.float64)
        I_new_cell_buf = np.zeros_like(I_cell)
        I_new_node_buf = np.zeros((cur_b, M, Nx, Ny), dtype=np.float64)
        S_old = np.zeros((cur_b, Nx - 1, Ny - 1), dtype=np.float64)
        S_new = np.zeros((cur_b, Nx - 1, Ny - 1), dtype=np.float64)
        rho_batch = np.zeros((cur_b, len(indices), Nx - 1, Ny - 1), dtype=np.float64)

        zeros_bc = np.zeros(cur_b, dtype=np.float64)
        ss = 0
        for step_idx in range(Nt - 1):
            dt = dt_inho[step_idx]
            I_top = bc_full[s_i:e_i, step_idx]
            I_bot = bottom_factor * I_top

            T_old = 1.0001 * T_cell
            _compute_S_numba(I_cell, weights, S_old)
            cv_inv_dt = C_v / dt

            outer_ok = False
            for outer_it in range(max_outer_iters):
                T_old_3 = T_old**3
                T_old_4 = T_old_3 * T_old
                sigma_T = sigma_map[None, :, :] / T_old_3
                term_const1 = cv_inv_dt * T_cell + 3.0 * sigma_T * a * c * T_old_4
                inv_term_const2 = 1.0 / (cv_inv_dt + 4.0 * sigma_T * a * c * T_old_3)
                four_T_old_3 = 4.0 * T_old_3

                src_ok = False
                for src_it in range(max_source_iters):
                    T_calc = (term_const1 + sigma_T * S_old) * inv_term_const2
                    T_calc_4 = T_old_4 + four_T_old_3 * (T_calc - T_old)

                    _sweep_sn_numba(
                        I_cell,
                        I_new_cell_buf,
                        I_new_node_buf,
                        zeros_bc,
                        zeros_bc,
                        I_top,
                        I_bot,
                        T_calc_4,
                        sigma_T,
                        mu_x,
                        mu_y,
                        dx,
                        dy,
                        dt,
                        c,
                        a,
                        M,
                    )
                    _compute_S_numba(I_new_cell_buf, weights, S_new)
                    max_s = np.max(np.abs(S_new))
                    rel_s = np.max(np.abs(S_new - S_old)) / (max_s if max_s > 1e-30 else 1.0)
                    S_old, S_new = S_new, S_old
                    if rel_s < I_tol and src_it > 0:
                        src_ok = True
                        break
                if not src_ok:
                    raise RuntimeError(f"Source iteration failed at step {step_idx} (rel={rel_s:.2e})")

                T_new = (dt * (sigma_T * S_old - a * c * sigma_T * T_calc_4) + C_v * T_cell) / C_v
                max_t = np.max(np.abs(T_new))
                rel_t = np.max(np.abs(T_new - T_old)) / (max_t if max_t > 1e-30 else 1.0)
                T_old = T_new
                if rel_t < T_tol and outer_it > 0:
                    outer_ok = True
                    break
            if not outer_ok:
                raise RuntimeError(f"Outer iteration failed at step {step_idx} (rel={rel_t:.2e})")

            T_cell = T_old
            I_cell, I_new_cell_buf = I_new_cell_buf, I_cell
            if step_idx in index_set:
                rho_batch[:, ss, :, :] = S_old / (4.0 * np.pi)
                ss += 1

        rho_out[s_i:e_i] = rho_batch.astype(np.float32)
        if verbose:
            print(
                f"[Sn:{task}] Batch {b_idx+1}/{n_batches} (size={cur_b}) done in {time.perf_counter()-bt0:.2f}s",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    return rho_out, bc_out, elapsed
