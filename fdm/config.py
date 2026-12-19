"""Experiment definitions and training budgets."""

from dataclasses import dataclass
from pathlib import Path

from .transport import get_task_spec

NODE_COUNTS = (8, 16, 32, 64, 128, 256)
ABLATIONS = ("dc_p", "dc_up", "c_p", "c_up")
COMPARISON_MODELS = ("fdm_plus", "diffphycon", "fno", "deeponet")
GUIDANCE = {"center": 0.5, "tophat": 2.0}
SEEDS = (42, 123, 2026)
DIFFUSION_STEPS = 1000
WARMUP = 5000
EMA_DECAY = 0.995
SAMPLES = 10
DESIGN_CANDIDATES = 50
TEMPERATURE_TOLERANCE = 0.03
DESIGN_SNAPSHOTS = 16
DESIGN_ROI = (slice(-1, None), slice(25, 39), slice(25, 39))
TASKS = ("node_scan", "ablation", "center", "tophat", "design")


@dataclass(frozen=True)
class Experiment:
    task: str
    variant: str

    def __post_init__(self):
        if self.variant not in variants(self.task):
            raise ValueError(f"Unknown configuration {self.task}/{self.variant}")

    @property
    def nodes(self):
        if self.task == "node_scan":
            return int(self.variant)
        if self.task == "design":
            return DESIGN_SNAPSHOTS
        return 128 if self.variant.endswith("_up") else 64

    @property
    def roi(self):
        return DESIGN_ROI if self.task == "design" else get_task_spec(self.task)["roi_slices"]

    @property
    def supervised(self):
        return self.variant in ("fno", "deeponet")

    @property
    def coupled(self):
        return self.variant in ("c_p", "c_up")

    @property
    def budget(self):
        if self.supervised:
            return 4000
        return 200000 if self.task == "design" else 100000

    @property
    def batch_size(self):
        return 32 if self.supervised else 8

    @property
    def learning_rate(self):
        return 1e-3 if self.supervised else 1e-4

    def data_file(self, root):
        return Path(root) / "data" / (self.task + ".h5")

    def run_dir(self, root, seed):
        return Path(root) / "runs" / self.task / self.variant / f"seed_{seed}"


def variants(task):
    if task == "node_scan":
        return tuple(str(n) for n in NODE_COUNTS)
    if task == "ablation":
        return ABLATIONS
    if task in GUIDANCE:
        return COMPARISON_MODELS
    if task == "design":
        return ("fdm_plus",)
    raise ValueError(f"Unknown task: {task}")
