"""Evaluate trained checkpoints with the forward solver.

    python Main_Test.py node_scan --plot
    python Main_Test.py ablation
    python Main_Test.py center --plot
    python Main_Test.py tophat --plot
    python Main_Test.py design --plot
    python Main_Test.py center --tune
    python Main_Test.py center --benchmark

The optional plots require Matplotlib. Tuning uses validation targets only.
"""

from fdm.cli import parser, positive, select
from fdm.config import DESIGN_CANDIDATES, GUIDANCE, SAMPLES


def main():
    options = parser(__doc__)
    mode = options.add_mutually_exclusive_group()
    mode.add_argument(
        "--benchmark", action="store_true", help="Measure batch-one latency for the central absorber"
    )
    mode.add_argument(
        "--tune", action="store_true", help="Compare DiffPhyCon guidance weights using one training seed"
    )
    options.add_argument(
        "--weights", type=float, nargs="+", default=[0.001, 0.01, 0.1, 0.2, 0.5, 1, 2, 5, 10]
    )
    options.add_argument("--repeats", type=positive, default=3)
    options.add_argument(
        "--samples", type=positive, help="Diffusion draws per target (transport: 10; design: 50)"
    )
    options.add_argument("--noise-seed", type=int, default=13, help="First design sampling seed")
    options.add_argument(
        "--batch-size", type=positive, default=1, help="Transport samples per inference batch"
    )
    options.add_argument("--plot", action="store_true")
    args = options.parse_args()
    if args.tune:
        if args.task not in GUIDANCE or args.variants not in (None, ["diffphycon"]):
            options.error("--tune requires center or tophat with DiffPhyCon")
        if args.seeds and len(args.seeds) != 1:
            options.error("Select one training seed for guidance tuning")
        args.variants = ["diffphycon"]
    if args.benchmark and args.task != "center":
        options.error("Use center for the cost comparison")
    if args.plot and (args.tune or args.benchmark or args.task == "ablation"):
        options.error("--plot is available for scan, heterogeneous and design evaluations")
    experiments, seeds = select(options, args)
    if args.plot and args.task in GUIDANCE and "fdm_plus" not in [e.variant for e in experiments]:
        options.error("Heterogeneous figures use the fdm_plus variant")
    if args.task == "node_scan" and args.plot and len(seeds) < 2:
        options.error("The node-count figure requires at least two seeds")

    import torch
    from fdm.evaluation import benchmark, evaluate_design, evaluate_transport, scan_plot, tune_guidance

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    results = {}
    for exp in experiments:
        if args.tune:
            tune_guidance(
                args.root, exp, device, seeds[0], args.batch_size, args.weights, args.samples or SAMPLES
            )
        elif args.benchmark:
            benchmark(args.root, exp, seeds, device, args.repeats)
        elif exp.task == "design":
            for seed in seeds:
                evaluate_design(
                    args.root,
                    exp,
                    seed,
                    device,
                    args.samples or DESIGN_CANDIDATES,
                    args.noise_seed,
                    args.plot,
                )
        else:
            results[exp.variant] = evaluate_transport(
                args.root, exp, seeds, device, args.samples or SAMPLES, args.batch_size, args.plot
            )
    if args.task == "node_scan" and args.plot:
        scan_plot(args.root, results)


if __name__ == "__main__":
    main()
