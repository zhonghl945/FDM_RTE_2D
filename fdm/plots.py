"""Figures generated from evaluated controls and forward solutions."""

import os
from decimal import Decimal, ROUND_HALF_UP

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from .transport import (
    build_sigma_map,
    generate_time_grid,
    make_test_controls,
    interpolate_nodes_to_solver_grid,
    solve_rte_batch,
)

DEFAULT_CASE_LABELS = [
    "Case 1: Exponential (OOD)",
    "Case 2: Logarithmic (OOD)",
    "Case 3: Quadratic (ID)",
    "Case 4: Cubic (ID)",
]
DEFAULT_COLORS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]
DEFAULT_MARKERS = ["o", "s", "^", "d", "v", "P"]


def configure_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "stix",
            "axes.linewidth": 1.0,
            "axes.edgecolor": "#2C3E50",
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.9,
            "ytick.major.width": 0.9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def plot_node_scan(
    node_data,
    train_hrs=None,
    output_path="node_scan_u_shape.png",
    case_labels=None,
    dpi=300,
):
    configure_style()

    by_nodes = node_data["by_nodes"]
    nodes = sorted(int(k) for k in by_nodes.keys())
    if not nodes:
        raise ValueError("No node-count entries found ('by_nodes' is empty).")

    x = np.arange(len(nodes), dtype=float)
    num_cases = len(by_nodes[str(nodes[0])]["cases"])
    if case_labels is None:
        if num_cases <= len(DEFAULT_CASE_LABELS):
            case_labels = DEFAULT_CASE_LABELS[:num_cases]
        else:
            case_labels = [f"Case {i + 1}" for i in range(num_cases)]

    ov_means = np.array([float(by_nodes[str(n)]["overall_seed_mean_pct"]) for n in nodes], dtype=float)
    ov_stds = np.array([by_nodes[str(n)]["overall_seed_std_pct"] for n in nodes], dtype=float)
    lower, upper = ov_means - ov_stds, ov_means + ov_stds
    opt_idx = int(np.argmin(ov_means))
    opt_n = nodes[opt_idx]
    opt_mean = ov_means[opt_idx]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=dpi)
    plt.subplots_adjust(wspace=0.28)

    for ax in (ax1, ax2):
        ax.axvline(opt_idx, color="#0F766E", linestyle="--", linewidth=1.2, alpha=0.75, zorder=1)

    all_case_vals = []
    for c_idx in range(num_cases):
        means = [float(by_nodes[str(n)]["cases"][c_idx]["seed_mean_pct"]) for n in nodes]
        stds = [float(by_nodes[str(n)]["cases"][c_idx]["seed_std_pct"]) for n in nodes]
        all_case_vals.extend(
            [max(1e-3, m - s) for m, s in zip(means, stds)] + [m + s for m, s in zip(means, stds)]
        )
        ax1.errorbar(
            x,
            means,
            yerr=stds,
            label=case_labels[c_idx],
            color=DEFAULT_COLORS[c_idx % len(DEFAULT_COLORS)],
            marker=DEFAULT_MARKERS[c_idx % len(DEFAULT_MARKERS)],
            linewidth=2.0,
            markersize=6.2,
            capsize=3.5,
            capthick=1.1,
            elinewidth=1.1,
            zorder=4,
        )

    ax1.set_yscale("log")
    ymin_a = min(0.20, min(all_case_vals) * 0.72)
    ymax_a = max(15.5, max(all_case_vals) * 2.2)
    ax1.set_ylim(ymin_a, ymax_a)
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(n) for n in nodes], fontsize=10.5)
    ax1.set_xlabel(r"Number of control parameterization nodes $n$", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel(r"Target Relative $L_2$ Error (%)", fontsize=11.5, fontweight="bold")
    ax1.set_title(
        "(a) Per-Case Error",
        fontsize=12.0,
        fontweight="bold",
        pad=10,
    )
    ax1.grid(True, which="major", linestyle="--", alpha=0.35, color="#94A3B8")
    ax1.grid(True, which="minor", linestyle=":", alpha=0.20, color="#CBD5E1")
    ax1.legend(
        loc="upper left",
        ncol=2,
        fontsize=8.1,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.95,
        columnspacing=0.8,
        handletextpad=0.45,
    )

    ax2.fill_between(x, lower, upper, color="#6366F1", alpha=0.17, linewidth=0, zorder=2)
    (l1,) = ax2.plot(
        x,
        ov_means,
        color="#312E81",
        marker="D",
        linewidth=2.4,
        markersize=6.8,
        label=r"Mean Relative $L_2$ Error ($\pm$1 SD)",
        zorder=5,
    )

    opt_label = rf"Empirical Optimum ($n={opt_n}$: {opt_mean:.2f}%)"
    l_opt = ax2.scatter(
        [opt_idx],
        [opt_mean],
        s=195,
        facecolors="none",
        edgecolors="#DC2626",
        linewidths=2.3,
        zorder=6,
        label=opt_label,
    )

    high_b = float(np.max(upper))
    span_b = max(high_b - float(np.min(lower)), 0.5)
    y1_min = min(0.0, float(np.min(lower)))
    y1_max = max(3.65, high_b + 0.42 * span_b)
    ax2.set_ylim(y1_min, y1_max)

    handles = [l1, l_opt]
    labels = [l1.get_label(), opt_label]

    y2_min, y2_max = 0.0, 1.0
    if train_hrs is not None:
        ax2_r = ax2.twinx()
        l2 = ax2_r.plot(
            x,
            train_hrs,
            color="#C2410C",
            linestyle="--",
            marker="s",
            markerfacecolor="white",
            markeredgewidth=1.8,
            markersize=5.8,
            linewidth=1.9,
            label="Training Time (h)",
            zorder=4,
        )
        ax2_r.set_ylabel(
            "Training Time (h)",
            fontsize=10.8,
            fontweight="bold",
            color="#9A3412",
        )
        ax2_r.tick_params(axis="y", colors="#9A3412")
        y2_max = max(20.0, float(np.max(train_hrs)) * 1.25)
        y2_min = 0.0
        ax2_r.set_ylim(y2_min, y2_max)

        annot_indices = sorted({min(1, len(nodes) - 1), opt_idx, len(nodes) - 1})
        for idx in annot_indices:
            dx, dy = (-18, 13) if idx in (opt_idx, len(nodes) - 1) else (18, -9)
            ax2_r.annotate(
                f"{train_hrs[idx]:.2f}",
                xy=(x[idx], train_hrs[idx]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.3,
                fontweight="bold",
                color="#9A3412",
                ha="center",
                va="center",
            )

        handles.append(l2[0])
        labels.append(l2[0].get_label())

    for i, ym in enumerate(ov_means):
        place_below = False
        if train_hrs is not None:
            norm_err = (ym - y1_min) / (y1_max - y1_min)
            norm_hrs = (train_hrs[i] - y2_min) / (y2_max - y2_min)
            if norm_hrs > norm_err - 0.12 and i >= len(nodes) - 2:
                place_below = True
        place_below = (place_below or i == opt_idx) and i != len(nodes) - 1
        dy = -10 if place_below else 9
        dx = 6 if i == 0 else (14 if i == 1 else 0)
        if i == len(nodes) - 1:
            dx = -4
        label_pct = Decimal(str(ym)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        ax2.annotate(
            f"{label_pct}%",
            xy=(x[i], lower[i] if place_below else upper[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="#1E1B4B",
            ha="center",
            va="center",
            zorder=7,
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels([str(n) for n in nodes], fontsize=10.5)
    ax2.set_xlabel(r"Number of control parameterization nodes $n$", fontsize=11.5, fontweight="bold")
    ax2.set_ylabel(r"Mean Relative $L_2$ Error (%)", fontsize=11.5, fontweight="bold", color="#1E1B4B")
    ax2.tick_params(axis="y", colors="#1E1B4B")
    title_b = (
        "(b) Accuracy-Cost Trade-off"
        if train_hrs is not None
        else "(b) Overall Accuracy Across Node Counts"
    )
    ax2.set_title(title_b, fontsize=12.0, fontweight="bold", pad=10)
    ax2.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax2.legend(
        handles,
        labels,
        loc="upper left",
        fontsize=8.1,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.95,
    )

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)

    print(f"Saved figure: {os.path.abspath(output_path)}")
    print(f"Nodes scanned: {nodes}")
    print(f"Empirical optimum: n={opt_n} ({opt_mean:.2f}% +/- {ov_stds[opt_idx]:.2f}%)")


def create_exploration_plot(
    ref_data, sample1_data, sample2_data, sample3_data, constraint_params, grid_params
):

    S_ref, T_ref = ref_data
    S1, T1, info1 = sample1_data
    S2, T2, info2 = sample2_data
    S3, T3, info3 = sample3_data

    NX, NY = grid_params["NX"], grid_params["NY"]
    x = np.linspace(0, 1.0, NX)
    y = np.linspace(0, 1.0, NY)
    X_full, Y_full = np.meshgrid(x, y)
    X_interior, Y_interior = X_full[1:-1, 1:-1], Y_full[1:-1, 1:-1]
    plot_extent = [x[1], x[-2], y[1], y[-2]]

    fig = plt.figure(figsize=(15, 22))
    gs = gridspec.GridSpec(5, 3, figure=fig)

    ax_s_ref = fig.add_subplot(gs[0, 0], projection="3d")
    ax_s_ref.set_title("$F_{ref}$")
    ax_s_ref.plot_surface(X_interior, Y_interior, S_ref, cmap="viridis", rstride=2, cstride=2)

    ax_t_ref = fig.add_subplot(gs[0, 1:])
    ax_t_ref.set_title("$T_{ref}$")
    im_t_ref = ax_t_ref.imshow(T_ref, extent=plot_extent, origin="lower", cmap="inferno")
    fig.colorbar(im_t_ref, ax=ax_t_ref, fraction=0.046, pad=0.04)

    s_plots = [(S1, " "), (S2, "$F_{gen}$"), (S3, " ")]
    for i, (s_data, title) in enumerate(s_plots):
        ax = fig.add_subplot(gs[1, i], projection="3d")
        ax.set_title(title)
        ax.plot_surface(X_interior, Y_interior, s_data, cmap="viridis", rstride=2, cstride=2)

    s_diff_plots = [(S1 - S_ref, " "), (S2 - S_ref, "$F_{gen} - F_{ref}$"), (S3 - S_ref, " ")]
    for i, (s_diff, title) in enumerate(s_diff_plots):
        ax = fig.add_subplot(gs[2, i], projection="3d")
        ax.set_title(title)
        ax.plot_surface(X_interior, Y_interior, s_diff, cmap="coolwarm", rstride=2, cstride=2)

    t_plots = [(T1, " "), (T2, "$T_{sol}$ (t=0.5)"), (T3, " ")]
    vmin_t = min(T1.min(), T2.min(), T3.min(), T_ref.min())
    vmax_t = max(T1.max(), T2.max(), T3.max(), T_ref.max())
    for i, (t_data, title) in enumerate(t_plots):
        ax = fig.add_subplot(gs[3, i])
        ax.set_title(title)
        im = ax.imshow(
            t_data, extent=plot_extent, origin="lower", cmap="inferno", vmin=vmin_t, vmax=vmax_t
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    err_plots = [(T1, info1, " "), (T2, info2, " Pointwise relative error"), (T3, info3, " ")]
    epsilon = 1e-9
    for i, (t_data, info, title) in enumerate(err_plots):
        ax = fig.add_subplot(gs[4, i])
        ax.set_title(title)
        rel_err_map = np.abs(t_data - T_ref) / (np.abs(T_ref) + epsilon)
        im = ax.imshow(rel_err_map, extent=plot_extent, origin="lower", cmap="magma")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        x_range, y_range = constraint_params["x_range"], constraint_params["y_range"]
        rect_width = x_range[1] - x_range[0]
        rect_height = y_range[1] - y_range[0]
        rect = patches.Rectangle(
            (x_range[0], y_range[0]),
            rect_width,
            rect_height,
            linewidth=2,
            edgecolor="lime",
            facecolor="none",
        )
        ax.add_patch(rect)

        error_text = f"Relative L2 error:\n{info['error']:.2e}"
        ax.text(
            0.95,
            0.05,
            error_text,
            ha="right",
            va="bottom",
            transform=ax.transAxes,
            fontsize=12,
            bbox=dict(boxstyle="round,pad=0.3", fc="wheat", alpha=0.8),
        )

    fig.subplots_adjust(left=0.04, right=0.96, bottom=0.08, top=0.90, hspace=0.3, wspace=0.3)


def create_multiobjective_plot(records, highlighted_indices):
    errors_np = np.array([r["relative_error"] for r in records])
    energies_np = np.array([r["energy"] for r in records])
    smoothness_np = np.array([r["variation"] for r in records])
    peaks_np = np.array([r["peak"] for r in records])

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    axes[0, 0].hist(errors_np, bins=15, color="skyblue", edgecolor="black")
    axes[0, 0].set_title("Primary objective: final temperature error")
    axes[0, 0].set_xlabel("Relative $L_2$ error")
    axes[0, 0].set_ylabel("Count")
    axes[0, 0].grid(True, linestyle="--", alpha=0.6)

    scatter_plots_info = [
        (axes[0, 1], energies_np, "Secondary objective: energy"),
        (axes[1, 0], smoothness_np, "Secondary objective: spatial variation"),
        (axes[1, 1], peaks_np, "Secondary objective: peak"),
    ]

    highlight_errors = errors_np[highlighted_indices]
    highlight_energies = energies_np[highlighted_indices]
    highlight_smoothness = smoothness_np[highlighted_indices]
    highlight_peaks = peaks_np[highlighted_indices]
    highlight_data = [highlight_energies, highlight_smoothness, highlight_peaks]

    for i, (ax, y_data, title) in enumerate(scatter_plots_info):

        ax.scatter(errors_np, y_data, alpha=0.6, label="All samples")

        ax.scatter(
            highlight_errors,
            highlight_data[i],
            color="red",
            s=150,
            marker="*",
            edgecolor="black",
            zorder=5,
            label="Selected samples",
        )

        ax.set_title(title)
        ax.set_xlabel("Relative $L_2$ error")
        ax.set_ylabel("Value")
        ax.grid(True, linestyle="--", alpha=0.6)
        ax.legend()

    plt.subplots_adjust(hspace=0.4, wspace=0.3)


def plot_design(folder, source, truth, candidates, fields, records):
    eligible = sorted(
        (i for i, r in enumerate(records) if r["accepted"]),
        key=lambda i: records[i]["relative_error"],
    )
    selected = eligible[6:9] if len(eligible) >= 9 else eligible[:3]
    create_multiobjective_plot(records, selected)
    plt.savefig(folder / "objectives.png", dpi=180, bbox_inches="tight")
    plt.close()
    if len(selected) == 3:
        examples = [
            (candidates[i], fields[i], {"error": records[i]["relative_error"]}) for i in selected
        ]
        create_exploration_plot(
            (source, truth),
            *examples,
            constraint_params={"x_range": (0.4, 0.6), "y_range": (0.4, 0.6)},
            grid_params={"NX": source.shape[1] + 2, "NY": source.shape[0] + 2},
        )
        plt.savefig(folder / "solutions.png", dpi=180, bbox_inches="tight")
        plt.close()


def plot_transport(folder, exp, generated):
    """Plot the first draw per target, with additional solves at the requested display times."""
    _, times, _ = generate_time_grid(exp.task)
    times = times[1:]
    reference = make_test_controls(exp.task, times, times[-1])
    predicted = interpolate_nodes_to_solver_grid(exp.task, generated)
    extent = (0, 0.2, 0, 0.4)
    fig, ax = plt.subplots(figsize=(5, 6))
    image = ax.imshow(
        build_sigma_map(exp.task).T, origin="lower", extent=extent, interpolation="nearest"
    )
    fig.colorbar(image, ax=ax, label="Opacity coefficient")
    ax.set(xlabel="x", ylabel="y")
    fig.savefig(folder / "medium.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, color in enumerate(("red", "black", "orange")):
        ax.plot(times, reference[i], color=color, label=f"Case {i+1}: reference")
        ax.plot(times, predicted[i], "--", color=color, label=f"Case {i+1}: generated")
    ax.set(xlabel="t", ylabel="S(t)")
    ax.legend()
    fig.savefig(folder / "controls.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    if exp.task == "center":
        case, selected = 1, (0.390, 0.791, 1.000)
    else:
        case, selected = 0, (0.389, 0.582, 0.791)
    indices = np.array([np.argmin(np.abs(times - t)) for t in selected])
    fields, _, _ = solve_rte_batch(
        exp.task, np.stack([reference[case], predicted[case]]), indices, verbose=False
    )
    _, xs, ys = exp.roi
    dx, dy = 0.2 / fields.shape[-2], 0.4 / fields.shape[-1]
    fig, axes = plt.subplots(len(indices), 3, figsize=(12, 14), constrained_layout=True)
    for row, idx in enumerate(indices):
        truth, solution = fields[:, row]
        limits = dict(vmin=min(truth.min(), solution.min()), vmax=max(truth.max(), solution.max()))
        for col, (data, label) in enumerate(
            (
                (truth, "Reference"),
                (solution, "Reconstruction"),
                (np.abs(solution - truth), "Absolute error"),
            )
        ):
            ax = axes[row, col]
            image = ax.imshow(
                data.T,
                origin="lower",
                extent=extent,
                cmap="magma" if col == 2 else "viridis",
                **(limits if col != 2 else {"vmin": 0}),
            )
            ax.set(title=f"{label} (t={times[idx]:.3f})", xlabel="x", ylabel="y")
            ax.add_patch(
                patches.Rectangle(
                    (xs.start * dx, ys.start * dy),
                    (xs.stop - xs.start) * dx,
                    0.4 if exp.task == "center" else (ys.stop - ys.start) * dy,
                    fill=False,
                    edgecolor="red",
                    lw=1.5,
                )
            )
            fig.colorbar(image, ax=ax)
    fig.savefig(folder / "flux.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
