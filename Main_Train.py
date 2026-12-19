"""Train selected configurations after generating their data.

    python Main_Train.py node_scan --variants 8 16 32 64 128 256
    python Main_Train.py ablation --variants dc_p dc_up c_p c_up
    python Main_Train.py center --variants fdm_plus diffphycon fno deeponet
    python Main_Train.py tophat
    python Main_Train.py design

Training requires PyTorch, ema-pytorch and tqdm in addition to the data dependencies.
"""

from fdm.cli import parser, positive, select


def main():
    options = parser(__doc__)
    options.add_argument(
        "--batch-size", type=positive, help="Override the model-specific training batch size"
    )
    options.add_argument("--steps", type=positive, help="Override the diffusion optimizer updates")
    options.add_argument("--epochs", type=positive, help="Override the supervised training epochs")
    args = options.parse_args()
    experiments, seeds = select(options, args)
    if args.steps and all(e.supervised for e in experiments):
        options.error("--steps applies only to diffusion models")
    if args.epochs and not any(e.supervised for e in experiments):
        options.error("--epochs applies only to FNO and DeepONet")

    import torch
    from fdm.training import train

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    for exp in experiments:
        for seed in seeds:
            print(f"Training {exp.task}/{exp.variant}, seed {seed}", flush=True)
            budget = args.epochs if exp.supervised else args.steps
            train(args.root, exp, seed, device, budget, args.batch_size)


if __name__ == "__main__":
    main()
