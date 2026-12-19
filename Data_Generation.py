"""Generate HDF5 inputs for one experiment.

Example: python Data_Generation.py node_scan
Requires NumPy, SciPy, Numba, h5py and perlin-noise (for design).
"""

import argparse
from pathlib import Path

import numba

from fdm.cli import positive
from fdm.config import TASKS
from fdm.data import generate


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--seed", type=int, default=99)
    parser.add_argument("--count", type=positive, help="Training size (transport: 1000; design: 50000)")
    parser.add_argument("--batch-size", type=positive, default=200, help="Transport solver batch size")
    parser.add_argument("--threads", type=positive, default=min(32, numba.get_num_threads()))
    parser.add_argument("--workers", type=positive, default=4, help="Design data generation processes")
    args = parser.parse_args()
    numba.set_num_threads(args.threads)
    print(
        generate(
            args.root,
            args.task,
            seed=args.seed,
            batch_size=args.batch_size,
            workers=args.workers,
            count=args.count,
        )
    )


if __name__ == "__main__":
    main()
