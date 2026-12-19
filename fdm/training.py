"""Training, model selection and resource measurement for the five experiments."""

import json
import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import EMA_DECAY, WARMUP
from .data import Pairs
from .diffusion import build_model, operator_input


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def parameter_counts(model):
    parameters = list(model.parameters())
    return {
        "parameters": sum(p.numel() for p in parameters),
        "real_scalars": sum(p.numel() * (2 if p.is_complex() else 1) for p in parameters),
    }


def save_model(folder, model, exp, seed, scale, step):
    path = folder / "model.pt"
    tmp = path.with_suffix(".partial")
    torch.save(
        {
            "task": exp.task,
            "variant": exp.variant,
            "seed": seed,
            "scale": float(scale),
            "step": step,
            "model": model.state_dict(),
        },
        tmp,
    )
    tmp.replace(path)


def load_model(root, exp, seed, device):
    path = exp.run_dir(root, seed) / "model.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["task"], state["variant"], state["seed"]) != (exp.task, exp.variant, seed):
        raise ValueError(f"Checkpoint metadata mismatch: {path}")
    model = build_model(exp)
    model.load_state_dict(state["model"])
    return model.to(device).eval().requires_grad_(False), state["scale"]


def _repeat(loader):
    while True:
        yield from loader


def _diffusion(model, exp, loader, opt, budget, device, save):
    warmup = min(WARMUP, budget // 10)

    def multiplier(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / (budget - warmup)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, multiplier)
    ema = None
    if exp.task != "design":
        from ema_pytorch import EMA

        ema = EMA(model, beta=EMA_DECAY, update_every=10).to(device)
    amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    batches = _repeat(loader)
    model.train()
    step = 0
    save_every = 10000 if exp.task == "design" else 50000
    with tqdm(total=budget, desc="Updates", mininterval=5) as bar:
        while step < budget:
            state, control = next(batches)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp):
                loss = model(state.to(device), control.to(device))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not amp)
            previous_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < previous_scale:
                if scaler.get_scale() < 1e-8:
                    raise FloatingPointError("Persistent non-finite diffusion gradients")
                continue
            scheduler.step()
            if ema is not None:
                ema.update()
            step += 1
            if step % save_every == 0 or step == budget:
                save(model if ema is None else ema.ema_model, step)
            if step % 500 == 0 or step == budget:
                bar.set_postfix(loss=float(loss.detach()))
            bar.update()
    return {"updates": step, "warmup": warmup, "ema_decay": EMA_DECAY if ema is not None else None}


def _supervised(model, exp, loader, opt, epochs, device, validation, save):
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_epoch = math.inf, 0
    for epoch in tqdm(range(1, epochs + 1), desc="Epochs", mininterval=5):
        model.train()
        for state, control in loader:
            opt.zero_grad(set_to_none=True)
            prediction = model(operator_input(state.to(device), exp))
            loss = F.mse_loss(prediction, control.to(device))
            loss.backward()
            opt.step()
        scheduler.step()
        model.eval()
        total = 0.0
        with torch.no_grad():
            for state, control in validation:
                prediction = model(operator_input(state.to(device), exp))
                total += F.mse_loss(prediction, control.to(device), reduction="sum").item()
        mse = total / (len(validation.dataset) * exp.nodes)
        if not math.isfinite(mse):
            raise FloatingPointError("Non-finite validation error")
        if mse < best:
            best, best_epoch = mse, epoch
            save(model, epoch)
    return {"epochs": epochs, "best_epoch": best_epoch, "validation_mse": best}


def train(root, exp, seed, device, budget=None, batch_size=None):
    seed_all(seed)
    budget = budget or exp.budget
    batch_size = batch_size or exp.batch_size
    folder = exp.run_dir(root, seed)
    folder.mkdir(parents=True, exist_ok=True)
    model = build_model(exp).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=exp.learning_rate)
    with Pairs(root, exp, "train") as pairs:
        loader = DataLoader(
            pairs,
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
            pin_memory=device.type == "cuda",
        )

        def save(net, step):
            save_model(folder, net, exp, seed, pairs.scale, step)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        synchronize(device)
        start = time.perf_counter()
        if exp.supervised:
            with Pairs(root, exp, "validation") as val:
                validation = DataLoader(val, batch_size=batch_size)
                stats = _supervised(model, exp, loader, opt, budget, device, validation, save)
        else:
            stats = _diffusion(model, exp, loader, opt, budget, device, save)
        synchronize(device)
        stats.update(
            parameter_counts(model),
            task=exp.task,
            variant=exp.variant,
            seed=seed,
            training_seconds=time.perf_counter() - start,
            batch_size=batch_size,
            learning_rate=exp.learning_rate,
            training_samples=len(pairs),
            gpu_peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            torch_version=torch.__version__,
        )
    write_json(folder / "training.json", stats)
    return stats
