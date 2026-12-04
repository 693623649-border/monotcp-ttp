import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig


def context_scale(h):
    return h.sign() * h.abs().log1p()


def inverse_linear_quantile(knots, levels, deadline):
    deadline = torch.as_tensor(deadline, device=knots.device, dtype=knots.dtype)
    deadline = torch.broadcast_to(deadline, knots.shape[:-1]).contiguous().unsqueeze(-1)
    i = torch.searchsorted(knots.contiguous(), deadline, right=True).clamp(
        1, knots.size(-1) - 1
    )
    lo, hi = knots.gather(-1, i - 1), knots.gather(-1, i)
    fraction = (
        (deadline - lo) / (hi - lo).clamp_min(torch.finfo(knots.dtype).tiny)
    ).clamp(0, 1)
    result = levels[i - 1] + fraction * (levels[i] - levels[i - 1])
    return torch.where(deadline >= knots[..., -1:], 1.0, result).squeeze(-1)


def discrete_knots(atoms, mass):
    cumulative = mass.cumsum(-1)
    cumulative = torch.cat(
        (
            torch.zeros_like(cumulative[..., :1]),
            cumulative[..., :-1],
            torch.ones_like(cumulative[..., :1]),
        ),
        -1,
    )
    return atoms.repeat_interleave(2, -1), cumulative.repeat_interleave(2, -1)[
        ..., 1:-1
    ]


class QuantileModel(nn.Module):
    def quantile_knots(self, h, sizes):
        raise NotImplementedError

    def forward_ladder(self, h, sizes, u=None):
        q = self.quantile_knots(h, sizes)
        if u is None:
            return q
        u = torch.as_tensor(u, dtype=q.dtype, device=q.device)
        right = torch.searchsorted(self.levels, u.contiguous(), right=True).clamp(
            1, self.levels.numel() - 1
        )
        left = right - 1
        frac = (u - self.levels[left]) / (self.levels[right] - self.levels[left])
        return q[..., left] * (1 - frac) + q[..., right] * frac

    def forward(self, h, sizes, u=None):
        return self.forward_ladder(h, sizes[:, None], u).squeeze(1)

    def cdf(self, h, sizes, deadline):
        return inverse_linear_quantile(
            self.quantile_knots(h, sizes), self.levels, deadline
        )

    def inference_ladder(self, h, sizes, deadline):
        q = self.quantile_knots(h, sizes)
        if self.unordered:
            q = q.sort(dim=-1).values
        cdf = inverse_linear_quantile(q, self.levels, deadline)
        return q, 1 - cdf

    def distribution_knots(self, h, sizes):
        q = self.quantile_knots(h, sizes)
        return (q.sort(-1).values if self.unordered else q), self.levels

    unordered = False


class SizeHead(nn.Module):
    def __init__(self, width, outputs, variant):
        super().__init__()
        self.variant = variant
        self.shift = nn.Linear(width, width)
        self.base = nn.Linear(width, outputs)
        self.input_weights = nn.Parameter(torch.full((width,), 0.5))
        self.output_weights = nn.Parameter(torch.full((outputs, width), -5.0))
        self.register_buffer("bias_grid", torch.linspace(-3.0, 0.0, width))

    def forward(self, context, size):
        z = size[..., None] * F.softplus(self.input_weights)
        z = z + self.shift(context)[:, None, :] + self.bias_grid
        if self.variant == "convex":
            z = z.relu()
        else:
            bounded, reflected, rectified = z.split(
                (z.size(-1) // 3, z.size(-1) // 3, z.size(-1) - 2 * (z.size(-1) // 3)),
                dim=-1,
            )
            z = torch.cat(
                (bounded.clamp(0.0, 1.0), reflected.clamp_max(0.0), rectified.relu()),
                dim=-1,
            )
        return F.softplus(
            F.linear(z, F.softplus(self.output_weights))
            + self.base(context)[:, None, :]
            - 2.0
        )


DEFAULT_MODEL = ModelConfig()


class MonoTCPTTPModel(QuantileModel):
    def __init__(
        self, n_features, config=DEFAULT_MODEL, variant="primary", floor=True, raw=False
    ):
        super().__init__()
        if variant not in {
            "primary",
            "variant",
            "convex",
            "unconstrained",
            "uncoupled",
        }:
            raise ValueError(f"Unknown model size branch: {variant}")
        self.config, self.variant, self.floor, self.raw = config, variant, floor, raw
        self.unordered = variant == "uncoupled"
        width, k = config.width, config.K
        self.context = nn.Sequential(
            nn.Linear(n_features, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
        )
        self.register_buffer("levels", torch.linspace(0.0, 1.0, k + 1))
        if variant == "variant":
            self.register_buffer("size_knots", torch.tensor(config.size_knots))
            self.head = nn.Linear(width, (k + 1) * len(config.size_knots))
        elif variant == "unconstrained":
            self.head = nn.Sequential(
                nn.Linear(width + 1, width), nn.SiLU(), nn.Linear(width, k + 1)
            )
        else:
            self.head = SizeHead(width, k + 1, variant)

    def size_coordinate(self, sizes):
        scaled = sizes / self.config.s_0
        return scaled if self.raw else torch.log1p(scaled)

    def coefficients(self, h, sizes):
        context = self.context(context_scale(h))
        x = self.size_coordinate(sizes)
        if self.variant == "variant":
            intervals = self.size_knots.diff()
            ramps = ((x[..., None] - self.size_knots[:-1]) / intervals).clamp(0.0, 1.0)
            increments = F.softplus(
                self.head(context).unflatten(-1, (self.config.K + 1, -1)) - 2.0
            )
            return increments[:, None, :, 0] + torch.einsum(
                "bmk,bqk->bmq", ramps, increments[..., 1:]
            )
        if self.variant == "unconstrained":
            expanded = context[:, None, :].expand(-1, x.size(1), -1)
            return F.softplus(
                self.head(torch.cat((expanded, x[..., None]), dim=-1)) - 2.0
            )
        return self.head(context, x)

    def quantile_knots(self, h, sizes):
        coefficients = self.coefficients(h, sizes)
        floor = h[:, :1].clamp_min(0.0) if self.floor else torch.zeros_like(h[:, :1])
        if self.unordered:
            return coefficients + floor[..., None]
        return (
            coefficients.cumsum(dim=-1)
            + floor[..., None]
            + self.config.eps_u * self.levels
        )


def pinball(q, y, levels):
    error = y[..., None] - q
    return torch.maximum(error * levels, error * (levels - 1))


def linear_quantile_crps(q, y, levels):
    error = y[..., None] - q
    left, right = error[..., :-1], error[..., 1:]
    lower, upper = levels[..., :-1], levels[..., 1:]
    duration = upper - lower
    integrand_left = lower * left - left.clamp_max(0.0)
    integrand_right = upper * right - right.clamp_max(0.0)
    zero_fraction = torch.where(
        left == right, 0.0, left / torch.where(left == right, 1.0, left - right)
    ).clamp(0.0, 1.0)
    kink = (left > 0) != (right > 0)
    correction = kink * (left - right).abs() * zero_fraction * (1 - zero_fraction)
    integral = duration * (
        (integrand_left + integrand_right - correction) / 2
        - duration * (right - left) / 6
    )
    return 2 * integral.sum(dim=-1)


def normal_quantiles(location, scale, u):
    n = math.sqrt(2.0) * torch.erfinv(2 * u.clamp(0.0005, 0.9995) - 1)
    return location[..., None] + scale[..., None] * n
