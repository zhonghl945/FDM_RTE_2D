"""Generate trajectories and read paired states and controls."""

import multiprocessing as mp
import time
from pathlib import Path

import h5py
import numpy as np

from .config import DESIGN_SNAPSHOTS, GUIDANCE, NODE_COUNTS
from .transport import (
    evaluation_indices,
    generate_time_grid,
    get_task_spec,
    make_test_controls,
    make_training_controls,
    make_val_controls,
    node_indices,
    solve_rte_batch,
)


def _allocate(group, count, shape, control_shape):
    for key, dims in (("state", shape), ("control", control_shape)):
        group.create_dataset(key, shape=(count, *dims), dtype="f4", chunks=(1, *dims))


def _transport_data(file, task, count, batch_size, seed, validation_count):
    _, time_grid, _ = generate_time_grid(task)
    times = time_grid[1:]
    final = get_task_spec(task)["total_time"]
    sizes = NODE_COUNTS if task == "node_scan" else (128,) if task == "ablation" else (64,)
    selections = {n: evaluation_indices(task, n) for n in sizes}
    indices = np.unique(np.concatenate(list(selections.values())))
    splits = {
        "train": make_training_controls(count, times, final, seed),
        "test": make_test_controls(task, times, final),
    }
    if task in GUIDANCE:
        splits["validation"] = make_training_controls(validation_count, times, final, seed + 1)
        splits["guidance"] = make_val_controls(times, final)

    for n, selected in selections.items():
        group = file.create_group(str(n))
        group.create_dataset("indices", data=selected)
        group.create_dataset("times", data=times[selected])
        group.attrs["scale"] = 0.0
        for split, controls in splits.items():
            _allocate(group.create_group(split), len(controls), (n, 32, 64), (n,))

    for split, controls in splits.items():
        start = time.perf_counter()
        for lo in range(0, len(controls), batch_size):
            rows = slice(lo, min(lo + batch_size, len(controls)))
            states, values, _ = solve_rte_batch(task, controls[rows], indices, batch_size, verbose=False)
            if not np.isfinite(states).all():
                raise FloatingPointError("Non-finite scalar flux")
            for n, selected in selections.items():
                group = file[str(n)]
                positions = np.searchsorted(indices, selected)
                field, boundary = states[:, positions], values[:, positions]
                group[split]["state"][rows] = field
                group[split]["control"][rows] = boundary
                if split == "train":
                    group.attrs["scale"] = max(
                        group.attrs["scale"], np.abs(field).max(), np.abs(boundary).max()
                    )
            print(f"{task} {split}: {rows.stop}/{len(controls)}", flush=True)
        file.attrs[f"{split}_seconds"] = time.perf_counter() - start

    _, _, seconds = solve_rte_batch(task, splits["test"][:1], indices, batch_size=1, verbose=False)
    file.attrs["single_forward_seconds"] = seconds


def _source_data(file, count, seed, workers):
    from .design import GRID, reference_source, solve, training_pair

    shape = (GRID - 2, GRID - 2)
    group = file.create_group(str(DESIGN_SNAPSHOTS))
    train, test = group.create_group("train"), group.create_group("test")
    _allocate(train, count, (DESIGN_SNAPSHOTS, *shape), shape)
    _allocate(test, 1, (DESIGN_SNAPSHOTS, *shape), shape)
    source = reference_source()
    test["state"][0] = solve(source)
    test["control"][0] = source
    start = time.perf_counter()
    scale = 0.0
    with mp.get_context("spawn").Pool(workers) as pool:
        jobs = ((seed, i) for i in range(count))
        for done, (i, field, control) in enumerate(pool.imap_unordered(training_pair, jobs), 1):
            train["state"][i] = field
            train["control"][i] = control
            scale = max(scale, field.max(), control.max())
            if done % 100 == 0 or done == count:
                print(f"design train: {done}/{count}", flush=True)
    group.attrs["scale"] = scale
    file.attrs["train_seconds"] = time.perf_counter() - start


def generate(root, task, seed=99, batch_size=200, workers=4, count=None, validation_count=100):
    folder = Path(root) / "data"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (task + ".h5")
    if path.exists():
        raise FileExistsError(f"{path} already exists; select another --root for a separate run")
    count = count if count is not None else (50000 if task == "design" else 1000)
    partial = path.with_suffix(".partial")
    with h5py.File(partial, "x") as file:
        file.attrs.update(task=task, seed=seed, train_size=count)
        if task == "design":
            _source_data(file, count, seed, workers)
        else:
            _transport_data(file, task, count, batch_size, seed, validation_count)
        print(f"Training data generated in {file.attrs['train_seconds']:.2f} s")
    partial.rename(path)
    return path


class Pairs:
    """Read full reference trajectories or their training nodes from a shared file."""

    def __init__(self, root, experiment, split):
        self.file = h5py.File(experiment.data_file(root), "r")
        n = experiment.nodes
        group = self.file[str(128 if experiment.task == "ablation" else n)]
        self.scale = float(group.attrs["scale"])
        self.data = group[split]
        self.subset = None
        if experiment.task != "design":
            stored = group["indices"][:]
            if not np.array_equal(stored, evaluation_indices(experiment.task, n)):
                raise ValueError("Unexpected time grid in dataset")
            if len(stored) != n:
                self.subset = node_indices(experiment.task, n)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.file.close()

    def __len__(self):
        return len(self.data["state"])

    def __getitem__(self, i):
        state, control = self.data["state"][i], self.data["control"][i]
        if self.subset is not None:
            state, control = state[self.subset], control[self.subset]
        return 2 * (state / self.scale) - 1, 2 * (control / self.scale) - 1

    def references(self):
        return self.data["state"][:], self.data["control"][:]
