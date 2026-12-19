import math
from functools import partial
import torch
from torch import nn


def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim, theta=10000):
        super().__init__()
        self.dim = dim
        self.theta = theta

    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(self.theta) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t.unsqueeze(-1) * emb.unsqueeze(0)
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class Block3D(nn.Module):
    def __init__(self, dim, dim_out, groups=8, padding_mode="zeros"):
        super().__init__()
        self.proj = nn.Conv3d(dim, dim_out, 3, padding=1, padding_mode=padding_mode)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()

    def forward(self, x, scale_shift=None):
        x = self.proj(x)
        x = self.norm(x)
        if exists(scale_shift):
            scale, shift = scale_shift
            scale = scale.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) if exists(scale) else 1.0
            shift = shift.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) if exists(shift) else 0.0
            x = x * (scale + 1.0) + shift
        x = self.act(x)
        return x


class ResnetBlock3D(nn.Module):
    def __init__(self, dim, dim_out, *, time_emb_dim=None, groups=8, padding_mode="zeros"):
        super().__init__()
        self.mlp_time = None
        if exists(time_emb_dim):
            self.mlp_time = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, dim_out * 2))
        self.block1 = Block3D(dim, dim_out, groups=groups, padding_mode=padding_mode)
        self.block2 = Block3D(dim_out, dim_out, groups=groups, padding_mode=padding_mode)
        self.res_conv = nn.Conv3d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb=None):
        scale_shift = None
        if exists(self.mlp_time) and exists(time_emb):
            scale_shift = self.mlp_time(time_emb).chunk(2, dim=1)
        h = self.block1(x, scale_shift=scale_shift)
        h = self.block2(h)
        return h + self.res_conv(x)


def Upsample3D(dim, dim_out=None, padding_mode="zeros"):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False),
        nn.Conv3d(dim, default(dim_out, dim), 3, padding=1, padding_mode=padding_mode),
    )


def Downsample3D(dim, dim_out=None, padding_mode="zeros"):
    return nn.Conv3d(
        dim, default(dim_out, dim), kernel_size=3, stride=2, padding=1, padding_mode=padding_mode
    )


class Unet3D(nn.Module):
    def __init__(
        self,
        dim=64,
        init_dim=None,
        dim_mults=(1, 2, 4),
        solution_channels=1,
        conditioning_channels=1,
        time_emb_dim_input=256,
        time_emb_dim_internal=None,
        resnet_block_groups=8,
        padding_mode="reflect",
        control_type="boundary",
        decoupled=True,
    ):
        super().__init__()
        self.in_channels = solution_channels + conditioning_channels
        self.control_type = control_type
        self.decoupled = decoupled

        init_dim = default(init_dim, dim)
        self.init_conv = nn.Conv3d(self.in_channels, init_dim, 7, padding=3, padding_mode=padding_mode)

        dims = [init_dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))
        num_resolutions = len(in_out)

        if exists(time_emb_dim_input):
            time_emb_dim_internal = default(time_emb_dim_internal, dim * 4)
            self.time_mlp = nn.Sequential(
                SinusoidalPosEmb(time_emb_dim_input),
                nn.Linear(time_emb_dim_input, time_emb_dim_internal),
                nn.GELU(),
                nn.Linear(time_emb_dim_internal, time_emb_dim_internal),
            )
        else:
            time_emb_dim_internal = None
            self.time_mlp = None

        block_klass = partial(
            ResnetBlock3D,
            groups=resnet_block_groups,
            time_emb_dim=time_emb_dim_internal,
            padding_mode=padding_mode,
        )

        self.downs = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)
            self.downs.append(
                nn.ModuleList(
                    [
                        block_klass(dim_in, dim_in),
                        block_klass(dim_in, dim_in),
                        Downsample3D(dim_in, dim_out, padding_mode=padding_mode)
                        if not is_last
                        else nn.Conv3d(dim_in, dim_out, 3, padding=1, padding_mode=padding_mode),
                    ]
                )
            )

        mid_dim = dims[-1]
        self.mid_block1 = block_klass(mid_dim, mid_dim)
        self.mid_block2 = block_klass(mid_dim, mid_dim)

        self.ups = nn.ModuleList([])
        for ind, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = ind == (len(in_out) - 1)
            self.ups.append(
                nn.ModuleList(
                    [
                        block_klass(dim_out + dim_in, dim_out),
                        block_klass(dim_out + dim_in, dim_out),
                        Upsample3D(dim_out, dim_in, padding_mode=padding_mode)
                        if not is_last
                        else nn.Conv3d(dim_out, dim_in, 3, padding=1, padding_mode=padding_mode),
                    ]
                )
            )

        self.final_res_block = block_klass(init_dim * 2, init_dim)

        if self.decoupled:
            self.final_conv_state = nn.Conv3d(init_dim, solution_channels, 1)
            if control_type == "boundary":
                self.spatial_avg_pool_bc = nn.AdaptiveAvgPool3d((None, 1, 1))
                self.final_projection_bc = nn.Conv1d(init_dim, conditioning_channels, kernel_size=1)
            elif control_type == "source":
                self.head_S_x0 = nn.Sequential(
                    nn.AdaptiveAvgPool3d((1, None, None)),
                    nn.Conv2d(init_dim, init_dim // 2, 3, padding=1),
                    nn.SiLU(),
                    nn.Conv2d(init_dim // 2, conditioning_channels, 1),
                )
            else:
                raise ValueError(f"Unknown control_type: {control_type}")
        else:
            self.final_conv_coupled = nn.Conv3d(init_dim, self.in_channels, 1)

    def forward(self, x, time):
        t_emb = self.time_mlp(time) if exists(self.time_mlp) else None

        x = self.init_conv(x)
        r = x
        h_skips = []

        for block1, block2, downsample in self.downs:
            x = block1(x, time_emb=t_emb)
            h_skips.append(x)
            x = block2(x, time_emb=t_emb)
            h_skips.append(x)
            x = downsample(x)

        x = self.mid_block1(x, time_emb=t_emb)
        x = self.mid_block2(x, time_emb=t_emb)

        for block1, block2, upsample in self.ups:
            x = torch.cat((x, h_skips.pop()), dim=1)
            x = block1(x, time_emb=t_emb)
            x = torch.cat((x, h_skips.pop()), dim=1)
            x = block2(x, time_emb=t_emb)
            x = upsample(x)

        x = torch.cat((x, r), dim=1)
        x_final_feat = self.final_res_block(x, time_emb=t_emb)

        if not self.decoupled:
            return self.final_conv_coupled(x_final_feat)

        state_eps_pred = self.final_conv_state(x_final_feat)
        if self.control_type == "boundary":
            pooled = self.spatial_avg_pool_bc(x_final_feat).squeeze(-1).squeeze(-1)
            bc_x0_pred = self.final_projection_bc(pooled).squeeze(1)
            return state_eps_pred, bc_x0_pred
        else:
            src_feat = self.head_S_x0[0](x_final_feat).squeeze(2)
            src_x0_pred = self.head_S_x0[1:](src_feat)
            return state_eps_pred, src_x0_pred
