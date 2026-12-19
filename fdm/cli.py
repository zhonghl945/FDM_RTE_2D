"""Shared command line options for training and forward verification."""

import argparse
from pathlib import Path

from .config import SEEDS, TASKS, Experiment, variants


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def parser(description):
    options = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    options.add_argument("task", choices=TASKS)
    options.add_argument("--root", type=Path, default=Path("outputs"))
    options.add_argument("--variants", nargs="+", help="Default: all variants for the selected task")
    options.add_argument("--seeds", nargs="+", type=int, help="Default: 42 123 2026 (design: 42)")
    options.add_argument("--device", choices=("cpu", "cuda"), help="Default: CUDA when available")
    return options


def select(options, args):
    names = args.variants or variants(args.task)
    invalid = set(names).difference(variants(args.task))
    if invalid or len(set(names)) != len(names):
        options.error(f"Select distinct variants from {variants(args.task)}")
    seeds = args.seeds or ((42,) if args.task == "design" else SEEDS)
    if len(set(seeds)) != len(seeds):
        options.error("Training seeds must be distinct")
    return [Experiment(args.task, name) for name in names], seeds
