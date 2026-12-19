"""Forward verification, model comparisons and design selection."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from .config import DESIGN_CANDIDATES, SAMPLES, TEMPERATURE_TOLERANCE, GUIDANCE
from .data import Pairs
from .diffusion import operator_input
from .training import load_model, seed_all, synchronize, write_json
from .transport import evaluation_indices, interpolate_nodes_to_solver_grid, solve_rte_batch


def relative_error(prediction, reference):
    prediction = np.asarray(prediction, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    denominator = np.linalg.norm(reference)
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError("The reference norm must be finite and nonzero")
    error = np.linalg.norm(prediction - reference) / denominator
    if not np.isfinite(error):
        raise FloatingPointError("Non-finite reconstruction error")
    return float(error)


def summarize(errors):
    """Rows are independent training seeds, columns are test cases."""
    errors = np.asarray(errors, dtype=np.float64)

    def stats(values):
        return {
            "seed_mean_pct": float(values.mean()),
            "seed_std_pct": float(values.std(ddof=1)) if len(values) > 1 else None,
        }

    overall = stats(errors.mean(axis=1))
    return {
        "cases": [stats(column) for column in errors.T],
        "overall_seed_mean_pct": overall["seed_mean_pct"],
        "overall_seed_std_pct": overall["seed_std_pct"],
    }


@torch.no_grad()
def predict(model, exp, target, scale, **guidance):
    if exp.supervised:
        prediction = model(operator_input(target, exp))
    else:
        prediction = model.sample(target, **guidance)
    return (prediction.clamp(-1.0, 1.0) + 1.0) * (0.5 * scale)


def inputs(root, exp, split, scale, device):
    with Pairs(root, exp, split) as pairs:
        if pairs.scale != scale:
            raise ValueError("Training scale does not match the checkpoint")
        full, controls = pairs.references()
        selected = full if pairs.subset is None else full[:, pairs.subset]
    target = torch.as_tensor(2 * selected / scale - 1, device=device)
    return target, full, controls


def infer_targets(model, exp, target, scale, samples, batch_size, device, **guidance):
    predictions = []
    synchronize(device)
    start = time.perf_counter()
    for field in target:
        for i in range(0, samples, batch_size):
            batch = field.expand(min(batch_size, samples - i), *field.shape)
            predictions.append(predict(model, exp, batch, scale, **guidance))
    synchronize(device)
    elapsed = time.perf_counter() - start
    values = torch.cat(predictions).cpu().numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError("Non-finite control")
    return values, elapsed


def verify_transport(exp, generated, reference, samples):
    controls = interpolate_nodes_to_solver_grid(exp.task, generated)
    idx = evaluation_indices(exp.task, exp.nodes)
    solved, _, seconds = solve_rte_batch(exp.task, controls, idx, verbose=False)
    errors = np.array(
        [
            100 * relative_error(state[exp.roi], reference[i // samples][exp.roi])
            for i, state in enumerate(solved)
        ]
    ).reshape(len(reference), samples)
    return errors, seconds


def evaluate_transport(root, exp, seeds, device, samples=SAMPLES, batch_size=1, plot=False):
    samples = 1 if exp.supervised else samples
    per_seed, means, hours = {}, [], []
    for seed in seeds:
        folder = exp.run_dir(root, seed)
        model, scale = load_model(root, exp, seed, device)
        target, reference, _ = inputs(root, exp, "test", scale, device)
        offset = {"node_scan": 1000, "ablation": 2000}.get(exp.task, 3000)
        seed_all(offset + seed)
        values, elapsed = infer_targets(model, exp, target, scale, samples, batch_size, device)
        errors, solve_seconds = verify_transport(exp, values, reference, samples)
        means.append(errors.mean(axis=1))
        per_seed[seed] = {
            "errors_pct": errors.tolist(),
            "case_means_pct": means[-1].tolist(),
            "inference_seconds": elapsed,
            "verification_seconds": solve_seconds,
        }
        training = json.loads((folder / "training.json").read_text(encoding="utf8"))
        hours.append(training["training_seconds"] / 3600)
        np.savez_compressed(
            folder / "controls.npz", controls=values.reshape(len(reference), samples, -1)
        )
        if plot and exp.variant == "fdm_plus" and seed == seeds[0]:
            from .plots import plot_transport

            plot_transport(folder, exp, values[::samples])
        del model
    result = summarize(means)
    result.update(per_seed=per_seed, samples=samples, mean_training_hours=float(np.mean(hours)))
    if exp.variant == "diffphycon":
        result["guidance_weight"] = GUIDANCE[exp.task]
    write_json(folder.parent / "evaluation.json", result)
    print(exp.task, exp.variant, result["cases"])
    return result


def tune_guidance(root, exp, device, seed, batch_size, weights, samples=SAMPLES):
    """Use a single model and common random draws for every validation setting."""
    model, scale = load_model(root, exp, seed, device)
    target, reference, _ = inputs(root, exp, "guidance", scale, device)
    scores = []
    for schedule in ("constant", "cosine"):
        for weight in weights:
            seed_all(9001)
            values, _ = infer_targets(
                model, exp, target, scale, samples, batch_size, device, weight=weight, schedule=schedule
            )
            errors, _ = verify_transport(exp, values, reference, samples)
            scores.append(
                {"weight": weight, "schedule": schedule, "mean_error_pct": float(errors.mean())}
            )
            print(scores[-1], flush=True)
    result = {
        "samples_per_target": samples,
        "scores": scores,
        "best": min(scores, key=lambda row: row["mean_error_pct"]),
    }
    write_json(exp.run_dir(root, seed) / "guidance.json", result)
    return result


def evaluate_design(root, exp, seed, device, samples=DESIGN_CANDIDATES, noise_seed=13, plot=False):
    from .design import solve, objectives

    model, scale = load_model(root, exp, seed, device)
    target, reference, source = inputs(root, exp, "test", scale, device)
    roi = exp.roi[1:]
    truth = reference[0, -1]
    candidates, fields, records = [], [], []
    for i in range(samples):
        seed_all(noise_seed + i)
        candidate = predict(model, exp, target, scale)[0].cpu().numpy()
        if not np.isfinite(candidate).all():
            raise FloatingPointError("Non-finite source")
        field = solve(candidate, snapshots=1)[0]
        error = relative_error(field[roi], truth[roi])
        records.append(
            {
                "index": i + 1,
                "noise_seed": noise_seed + i,
                "relative_error": error,
                "accepted": error <= TEMPERATURE_TOLERANCE,
                **objectives(candidate),
            }
        )
        candidates.append(candidate)
        fields.append(field)
        print(f"Candidate {i+1}/{samples}: {error:.3%}", flush=True)

    folder = exp.run_dir(root, seed)
    accepted = [r for r in records if r["accepted"]]
    result = {
        "threshold": TEMPERATURE_TOLERANCE,
        "candidates": records,
        "accepted": [r["index"] for r in accepted],
        "minimizers": {
            key: min(accepted, key=lambda r: r[key])["index"] if accepted else None
            for key in ("energy", "variation", "peak")
        },
    }
    write_json(folder / "evaluation.json", result)
    np.savez_compressed(folder / "ensemble.npz", sources=candidates, temperatures=fields)
    if plot:
        from .plots import plot_design

        plot_design(folder, source[0], truth, candidates, fields, records)
    return result


def _measure_inference(root, exp, seed, device, repeats):
    """Measure batch-one inference only, with the checkpoint and a real test target."""
    model, scale = load_model(root, exp, seed, device)
    target, _, _ = inputs(root, exp, "test", scale, device)
    target = target[:1]
    seed_all(seed)
    predict(model, exp, target, scale)
    timings = []
    for _ in range(repeats):
        synchronize(device)
        start = time.perf_counter()
        result = predict(model, exp, target, scale)
        synchronize(device)
        timings.append(time.perf_counter() - start)
        if not torch.isfinite(result).all():
            raise FloatingPointError("Non-finite prediction")
    folder = exp.run_dir(root, seed)
    stats = json.loads((folder / "training.json").read_text(encoding="utf8"))
    stats.update(
        inference_seconds=float(np.mean(timings)),
        repeats=repeats,
        reverse_steps=getattr(model, "steps", None),
        inference_device=str(device),
    )
    write_json(folder / "cost.json", stats)
    print(exp.variant, stats)
    return stats


def benchmark(root, exp, seeds, device, repeats):
    measurements = [_measure_inference(root, exp, seed, device, repeats) for seed in seeds]
    with Pairs(root, exp, "test") as pairs:
        forward = float(pairs.file.attrs["single_forward_seconds"])
    result = {
        "per_seed": measurements,
        "mean_training_hours": float(np.mean([row["training_seconds"] for row in measurements]) / 3600),
        "mean_inference_seconds": float(np.mean([row["inference_seconds"] for row in measurements])),
        "single_forward_seconds": forward,
    }
    write_json(exp.run_dir(root, seeds[0]).parent / "benchmark.json", result)
    return result


def scan_plot(root, results):
    from .plots import plot_node_scan

    order = sorted(results, key=int)
    if any(results[k]["overall_seed_std_pct"] is None for k in order):
        raise ValueError("The plot requires at least two independent training seeds")
    hours = np.asarray([results[k]["mean_training_hours"] for k in order])
    plot_node_scan({"by_nodes": results}, hours, Path(root) / "runs/node_scan/node_scan.png")
