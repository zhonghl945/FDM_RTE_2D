"""Joint state and control diffusion with frozen or gradient-guided sampling."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .config import DIFFUSION_STEPS, GUIDANCE
from .operators import DeepONet, FNO
from .unet import Unet3D


def cosine_schedule(steps):
    time = torch.arange(steps + 1, dtype=torch.float64) / steps
    curve = torch.cos((time + 0.008) / 1.008 * math.pi / 2).square()
    return (1.0 - curve[1:] / curve[:-1]).clamp(0.0, 0.999)


def operator_input(state, experiment):
    """Mask after scaling so unobserved entries are exactly zero."""
    roi = experiment.roi
    field = torch.zeros_like(state)
    field[(slice(None), *roi)] = state[(slice(None), *roi)]
    return field.unsqueeze(1) if experiment.variant == "fno" else field


class JointDiffusion(nn.Module):
    def __init__(self, model, experiment, steps=DIFFUSION_STEPS):
        super().__init__()
        self.model = model
        self.control_weight = 1.0
        self.steps = steps
        self.source = experiment.task == "design"
        self.guided = experiment.variant == "diffphycon"
        self.coupled = experiment.coupled
        self.target = (slice(None), *experiment.roi)
        self.state_roi = (slice(None), 0, *experiment.roi)
        self.weight = GUIDANCE[experiment.task] if self.guided else 0.0
        beta = cosine_schedule(steps)
        alpha = 1 - beta
        abar = alpha.cumprod(dim=0)
        previous = F.pad(abar[:-1], (1, 0), value=1.0)
        for name, values in {
            "signal": abar.sqrt(),
            "noise": (1 - abar).sqrt(),
            "clean_coef": beta * previous.sqrt() / (1 - abar),
            "noisy_coef": alpha.sqrt() * (1 - previous) / (1 - abar),
            "sigma": (beta * (1 - previous) / (1 - abar)).sqrt(),
        }.items():
            self.register_buffer(name, values.float())

    def expand(self, control, state):
        if self.source:
            return control[:, None].expand_as(state)
        return control[:, :, None, None].expand_as(state)

    def forward(self, state, control):
        clean = torch.stack((state, self.expand(control, state)), dim=1)
        t = torch.randint(self.steps, (len(state),), device=state.device)
        eps = torch.randn_like(clean)
        noisy = self.signal[t, None, None, None, None] * clean
        noisy = noisy + self.noise[t, None, None, None, None] * eps
        if not self.guided:
            noisy[self.state_roi] = state[self.target]
            eps[self.state_roi] = 0
        prediction = self.model(noisy, t)
        if self.coupled:
            state_pred, control_pred = prediction.unbind(1)
            control_target = eps[:, 1]
        else:
            state_pred, control_pred = prediction
            state_pred = state_pred.squeeze(1)
            if self.source:
                control_pred = control_pred.squeeze(1)
            control_target = control
        return F.mse_loss(state_pred, eps[:, 0]) + self.control_weight * F.mse_loss(
            control_pred, control_target
        )

    def clean_prediction(self, x, k):
        time = torch.full((x.size(0),), k, device=x.device, dtype=torch.long)
        prediction = self.model(x, time)
        if self.coupled:
            return (x - self.noise[k] * prediction) / self.signal[k]
        eps, control = prediction
        state = (x[:, 0] - self.noise[k] * eps[:, 0]) / self.signal[k]
        if self.source:
            control = control.squeeze(1)
        return torch.stack((state, self.expand(control, state)), dim=1)

    @torch.no_grad()
    def sample(self, target, weight=None, schedule="constant"):
        """Generate one control per target; the first reverse step has index steps - 1."""
        weight = self.weight if weight is None else weight
        if schedule not in ("constant", "cosine"):
            raise ValueError("Unknown guidance schedule")
        x = torch.randn((len(target), 2, *target.shape[1:]), device=target.device)
        prescribed = target[self.target]
        if not self.guided:
            x[self.state_roi] = prescribed
        for k in reversed(range(self.steps)):
            if self.guided:
                with torch.enable_grad():
                    noisy = x.detach().requires_grad_(True)
                    clean = self.clean_prediction(noisy, k)
                    residual = clean[self.state_roi] - prescribed
                    objective = torch.linalg.vector_norm(residual.flatten(1), dim=1).sum()
                    gradient = torch.autograd.grad(objective, noisy)[0]
                clean = clean.detach().clamp(-1.0, 1.0)
            else:
                clean = self.clean_prediction(x, k).clamp(-1.0, 1.0)
                clean[self.state_roi] = prescribed

            x = self.clean_coef[k] * clean + self.noisy_coef[k] * x
            if self.guided:
                strength = weight if schedule == "constant" else weight * self.signal[k].square()
                x = x - strength * gradient
            if k:
                x = x + self.sigma[k] * torch.randn_like(x)
            if not self.guided:
                x[self.state_roi] = prescribed

        control = x[:, 1]
        if self.source:
            return control.mean(1)
        return control.mean((-2, -1))


def build_model(experiment):
    if experiment.variant == "fno":
        return FNO()
    if experiment.variant == "deeponet":
        return DeepONet(n_nodes=experiment.nodes)
    net = Unet3D(
        dim=64,
        dim_mults=(1, 2, 4),
        time_emb_dim_input=256,
        resnet_block_groups=8,
        padding_mode="reflect",
        control_type="source" if experiment.task == "design" else "boundary",
        decoupled=not experiment.coupled,
    )
    return JointDiffusion(net, experiment)
