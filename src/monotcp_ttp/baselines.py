from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch
from scipy.optimize import isotonic_regression
from scipy.special import ndtr
from torch import nn
from torch.nn import functional as F

from ._accel import compile_lgbm_ensemble, predict_lgbm_fast
from .config import PROJECTION_BASE
from .models import (
    MonoTCPTTPModel,
    QuantileModel,
    context_scale,
    discrete_knots,
    normal_quantiles,
    pinball,
)

FUGU_CENTERS = (0.125, *(0.5 * i for i in range(1, 20)), 20.0)
COMPARATORS = (
    "Fugu-21bin-MLP",
    "T3P-Transformer",
    "T3P-Quantile",
    "AAR-Style Conditional Flow",
    "Xatu-TTFB-Style",
    "Simple-Physical",
    "CausalSim-Style",
    "Veritas-HMM-Style",
    "Kairos-Percentile-MPC",
    "Memento + Fugu",
    "NQ-Quantile-Only",
    "SCQRNN-Sorted",
    PROJECTION_BASE,
    "LightGBM-Quantile",
    "MCQRNN-Convex",
    "DeepLattice-BiMono-CDF",
    "PostHoc-IDR",
    "Smooth-IDR",
    "Ladder-Isotonic-Projection (Quantile)",
    "Ladder-Isotonic-Projection (CDF)",
)
ABLATIONS = (
    "No-MinRTT-Floor",
    "Convex-ReLU-Mono",
    "No-Size-FSD",
    "Uncoupled-Quantile-Head",
)
PRIMARY = "MonoTCP-TTP (3a)"
VARIANT = "MonoTCP-TTP (3b)"
PROJECTIONS = COMPARATORS[-2:]
IDR_MODELS = ("PostHoc-IDR", "Smooth-IDR")


@dataclass(frozen=True)
class LadderMeasure:
    state_weights: np.ndarray
    sizes: tuple
    inverse: tuple
    size_weights: tuple
    active_pairs: dict


def ladder_measure(ladders):
    sizes, inverse, weights = [], [], []
    active = {}
    for n, ladder in enumerate(ladders):
        atoms, mapping, counts = np.unique(
            ladder, return_inverse=True, return_counts=True
        )
        sizes.append(atoms)
        inverse.append(mapping)
        weights.append(counts / len(ladder))
        for a, b in combinations(atoms, 2):
            active.setdefault((a.item(), b.item()), []).append(n)
    return LadderMeasure(
        np.full(len(sizes), 1 / len(sizes)),
        tuple(sizes),
        tuple(inverse),
        tuple(weights),
        {pair: tuple(indices) for pair, indices in active.items()},
    )


def floor_reference(times, floor):
    return (np.asarray(times) >= max(0.0, floor)).astype(float)


def _pava(values, weights, axis, increasing=True):
    output = np.empty_like(values)
    if axis == 0:
        return _pava(values.T, weights, 1, increasing).T
    for i, row in enumerate(values):
        output[i] = isotonic_regression(row, weights=weights, increasing=increasing).x
    return output


def project_quantiles(samples, sizes, probabilities, floor, tol=1e-10):
    measure = ladder_measure([sizes])
    inverse, ws = measure.inverse[0], measure.size_weights[0]
    z = np.stack([samples[inverse == i].mean(axis=0) for i in range(len(ws))]).astype(
        float
    )
    row_residual, column_residual = np.zeros_like(z), np.zeros_like(z)
    for _ in range(10_000):
        before = z
        row_input = z + row_residual
        row = _pava(row_input, probabilities, 1).clip(min=max(0.0, floor))
        row_residual = row_input - row
        column_input = row + column_residual
        z = _pava(column_input, ws, 0)
        column_residual = column_input - z
        if (
            np.max(np.abs(before - z)) <= tol
            and np.min(np.diff(z, axis=1), initial=0.0) >= -tol
        ):
            return np.maximum.accumulate(z, axis=1)[inverse]
    raise RuntimeError("Joint quantile projection failed to converge")


def project_cdfs(cdfs, sizes, times, floor):
    measure = ladder_measure([sizes])
    inverse, ws = measure.inverse[0], measure.size_weights[0]
    collapsed = np.stack(
        [cdfs[inverse == i].mean(axis=0) for i in range(len(ws))]
    ).astype(float)
    projected = _pava(collapsed, ws, 0, increasing=False).clip(0.0, 1.0)
    return (projected * floor_reference(times, floor))[inverse]


def project_ladder(q, sizes, floor, space):
    q = np.asarray(q, dtype=float)
    if space == "quantile":
        probabilities = np.full(q.shape[-1], 1 / q.shape[-1])
        result = project_quantiles(q, sizes, probabilities, floor)
        u = np.repeat(np.r_[0.0, np.cumsum(probabilities)], 2)[1:-1]
        return np.repeat(result, 2, axis=-1), u
    times = np.unique(np.r_[q.ravel(), max(0.0, floor)])
    cdfs = (q[..., None] <= times).mean(axis=1)
    projected = project_cdfs(cdfs, sizes, times, floor)
    u = np.repeat(np.column_stack((np.zeros(len(sizes)), projected)), 2, axis=-1)[
        :, 1:-1
    ]
    return np.tile(np.repeat(times, 2), (len(sizes), 1)), u


def design(h, sizes, scale):
    state = context_scale(h)[:, None, :].expand(-1, sizes.size(1), -1)
    return torch.cat((state, torch.log1p(sizes[..., None] / scale)), dim=-1)


class Tabular(QuantileModel):
    def __init__(self, features, config, kind):
        super().__init__()
        self.kind = kind
        self.features = tuple(features)
        self.s_0 = config.s_0
        width = config.width
        self.register_buffer("levels", torch.linspace(0.0, 1.0, config.K + 1))
        self.unordered = kind == PROJECTION_BASE
        outputs = {
            "Fugu-21bin-MLP": 21,
            "Memento + Fugu": 21,
            "T3P-Transformer": 1,
            "AAR-Style Conditional Flow": 4,
            "Xatu-TTFB-Style": 2,
        }.get(kind, config.K + 1)
        inputs = 4 if kind == "Xatu-TTFB-Style" else len(features) + 1
        self.backbone = nn.Sequential(
            nn.Linear(inputs, width), nn.GELU(), nn.Linear(width, width), nn.GELU()
        )
        self.head = nn.Linear(width, outputs)
        if kind.startswith("T3P-"):
            self.token_embed = nn.Linear(1, width)
            self.position = nn.Parameter(torch.zeros(inputs, width))
            self.attention = nn.TransformerEncoderLayer(
                width, 4, 2 * width, dropout=0.0, batch_first=True
            )
        if kind == "CausalSim-Style":
            self.adversary = nn.Linear(width, 64)
        if outputs == 21:
            self.register_buffer("bin_centers", torch.tensor(FUGU_CENTERS))
            self.register_buffer("bin_edges", torch.arange(0.25, 10.0, 0.5))
        self.register_buffer("residuals", torch.zeros(config.K + 1))

    def _input(self, h, sizes):
        if self.kind == "Xatu-TTFB-Style":
            lag_tau = h[:, self.features.index("lagged_tau_1")]
            lag_size = h[:, self.features.index("lagged_size_1")]
            throughput = torch.where(
                lag_tau > 0, lag_size / lag_tau.clamp_min(1e-6), 0.0
            )
            h = torch.stack((h[:, 0], h[:, 1], throughput), dim=-1)
        return design(h, sizes, self.s_0)

    def latent(self, h, sizes):
        x = self._input(h, sizes)
        if self.kind.startswith("T3P-"):
            tokens = self.token_embed(x.flatten(0, 1)[..., None]) + self.position
            attention = self.attention(tokens).mean(dim=-2).unflatten(0, x.shape[:2])
            return self.backbone(x) + attention
        return self.backbone(x)

    def head_values(self, h, sizes):
        return self.head(self.latent(h, sizes))

    def flow_parameters(self, raw):
        return (
            raw[..., 0] - 1,
            F.softplus(raw[..., 1]) + 0.05,
            raw[..., 2],
            F.softplus(raw[..., 3]) + 0.25,
        )

    def quantile_knots(self, h, sizes):
        raw = self.head_values(h, sizes)
        if self.kind in ("Fugu-21bin-MLP", "Memento + Fugu"):
            u = self.levels.expand(*sizes.shape, -1).contiguous()
            return self.bin_centers[
                torch.searchsorted(
                    raw.softmax(-1).cumsum(-1), u, right=False
                ).clamp_max(20)
            ]
        if self.kind == "T3P-Transformer":
            return (F.softplus(raw - 1) + self.residuals).clamp_min(0.0)
        if self.kind == "AAR-Style Conditional Flow":
            location, scale, skew, tail = self.flow_parameters(raw)
            z = normal_quantiles(
                torch.zeros_like(location), torch.ones_like(location), self.levels
            )
            return (
                (
                    location[..., None]
                    + scale[..., None]
                    * torch.sinh((torch.asinh(z) + skew[..., None]) / tail[..., None])
                )
                .clamp(-18.0, 12.0)
                .exp()
            )
        if self.kind == "Xatu-TTFB-Style":
            return normal_quantiles(
                F.softplus(raw[..., 0] - 1), F.softplus(raw[..., 1] - 2), self.levels
            ).clamp_min(0.0)
        q = F.softplus(raw - 1)
        if self.kind == "SCQRNN-Sorted":
            return q.sort(-1).values
        if self.kind in ("NQ-Quantile-Only", "CausalSim-Style"):
            return (q / q.size(-1)).cumsum(-1)
        return q

    def projection_input(self, h, sizes):
        midpoint = (self.levels[:-1] + self.levels[1:]) / 2
        return self.forward_ladder(h, sizes, midpoint)

    def distribution_knots(self, h, sizes):
        if self.kind in ("Fugu-21bin-MLP", "Memento + Fugu"):
            logits = self.head_values(h, sizes)
            return discrete_knots(
                self.bin_centers.expand_as(logits), logits.softmax(-1)
            )
        if self.kind == PROJECTION_BASE:
            atoms = self.projection_input(h, sizes).sort(-1).values
            return discrete_knots(atoms, torch.full_like(atoms, 1 / atoms.size(-1)))
        return super().distribution_knots(h, sizes)

    def inference_ladder(self, h, sizes, deadline):
        if self.kind in ("Fugu-21bin-MLP", "Memento + Fugu"):
            logits = self.head_values(h, sizes)
            tail = (logits.softmax(-1) * (self.bin_centers > deadline[..., None])).sum(
                -1
            )
            return self.quantile_knots(h, sizes), tail
        if self.kind == "AAR-Style Conditional Flow":
            location, scale, skew, tail = self.flow_parameters(
                self.head_values(h, sizes)
            )
            z = torch.sinh(
                tail * torch.asinh((deadline.clamp_min(1e-10).log() - location) / scale)
                - skew
            )
            return self.quantile_knots(h, sizes), torch.where(
                deadline > 0, torch.special.ndtr(-z), 1.0
            )
        return super().inference_ladder(h, sizes, deadline)

    def loss(self, h, s, y, domains):
        raw = self.head_values(h, s[:, None]).squeeze(1)
        if self.kind in ("Fugu-21bin-MLP", "Memento + Fugu"):
            return F.cross_entropy(raw, torch.bucketize(y, self.bin_edges, right=True))
        if self.kind == "T3P-Transformer":
            return F.mse_loss(F.softplus(raw[:, 0] - 1), y)
        if self.kind == "AAR-Style Conditional Flow":
            location, scale, skew, tail = self.flow_parameters(raw)
            log_y = y.clamp_min(1e-10).log()
            x = (log_y - location) / scale
            transformed = tail * torch.asinh(x) - skew
            z = torch.sinh(transformed.clamp(-10.0, 10.0))
            log_cosh = (
                transformed.abs() + F.softplus(-2 * transformed.abs()) - np.log(2.0)
            )
            return (
                0.5 * z.square()
                + log_y
                + scale.log()
                + 0.5 * torch.log1p(x.square())
                - log_cosh
                - tail.log()
            ).mean()
        q = self(h, s)
        loss = pinball(q, y, self.levels).mean()
        if self.kind == "CausalSim-Style":
            latent = self.latent(h, s[:, None]).squeeze(1)
            reversed_gradient = 2 * latent.detach() - latent
            loss = loss + 0.05 * F.cross_entropy(
                self.adversary(reversed_gradient), domains
            )
        return loss


class LatticeCDF(QuantileModel):
    def __init__(self, n_features, config, grid=12):
        super().__init__()
        self.s_0 = config.s_0
        self.context = nn.Sequential(
            nn.Linear(n_features, config.width), nn.SiLU(), nn.Linear(config.width, 4)
        )
        self.vertices = nn.Parameter(torch.full((4, grid, grid), -2.5))
        self.register_buffer(
            "times", torch.expm1(torch.linspace(0.0, np.log1p(30.0), grid + 2))
        )
        self.register_buffer("levels", torch.linspace(0.0, 1.0, config.K + 1))

    def cdf_grid(self, h, sizes):
        mixed = self.context(context_scale(h)).softmax(-1)
        vertices = F.softplus(self.vertices).flip((1,)).cumsum(1).flip((1,)).cumsum(2)
        logits = torch.einsum("bk,kst->bst", mixed, vertices) - 6.0
        coordinate = (
            torch.log1p(sizes / self.s_0).clamp(0.0, 5.0) / 5.0 * (logits.size(1) - 1)
        )
        i = coordinate.floor().long().clamp_max(logits.size(1) - 2)
        i = i[..., None].expand(-1, -1, logits.size(-1))
        lower, upper = logits.gather(1, i), logits.gather(1, i + 1)
        middle = torch.lerp(lower, upper, (coordinate - i[..., 0])[..., None]).sigmoid()
        return torch.cat(
            (
                torch.zeros_like(middle[..., :1]),
                middle,
                torch.ones_like(middle[..., :1]),
            ),
            -1,
        )

    def _invert(self, cdf):
        u = self.levels.expand(*cdf.shape[:-1], -1).contiguous()
        index = torch.searchsorted(cdf.contiguous(), u, right=True).clamp(
            1, cdf.size(-1) - 1
        )
        a, b = cdf.gather(-1, index - 1), cdf.gather(-1, index)
        return torch.lerp(
            self.times[index - 1], self.times[index], (u - a) / (b - a).clamp_min(1e-8)
        )

    def quantile_knots(self, h, sizes):
        return self._invert(self.cdf_grid(h, sizes))

    def distribution_knots(self, h, sizes):
        cdf = self.cdf_grid(h, sizes)
        return self.times.expand_as(cdf), cdf

    def inference_ladder(self, h, sizes, deadline):
        cdf = self.cdf_grid(h, sizes)
        b = torch.broadcast_to(deadline, sizes.shape).contiguous()
        i = torch.searchsorted(self.times, b, right=True).clamp(
            1, self.times.numel() - 1
        )
        fraction = (
            (b - self.times[i - 1]) / (self.times[i] - self.times[i - 1])
        ).clamp(0, 1)
        lo, hi = cdf.gather(-1, i[..., None] - 1), cdf.gather(-1, i[..., None])
        return self._invert(cdf), 1 - torch.lerp(lo, hi, fraction[..., None]).squeeze(
            -1
        )


class Physical(QuantileModel):
    def __init__(self, config):
        super().__init__()
        self.register_buffer("levels", torch.linspace(0.0, 1.0, config.K + 1))

    def quantile_knots(self, h, sizes):
        point = h[:, :1].clamp_min(0.0) + sizes / h[:, 5:6].clamp_min(1e-6)
        return point[..., None].expand(-1, -1, self.levels.numel())


class Throughput(Physical):
    def __init__(self, config, kind, features):
        super().__init__(config)
        self.kind = kind
        self.lag = features.index("lagged_tau_1")
        self.buffer_index = (
            features.index("buffer")
            if kind == "Kairos-Percentile-MPC" and "buffer" in features
            else None
        )
        self.register_buffer("edges", torch.linspace(9.0, 19.0, 9))
        self.register_buffer("buffer_edges", torch.tensor([3.0, 8.0, 13.5]))
        self.register_buffer(
            "throughput_quantiles",
            torch.ones(32 if self.buffer_index is not None else 8, self.levels.numel()),
        )

    def fit(self, h, s, y):
        states = self.states(h)
        effective = (s / y.clamp_min(1e-6)).log()
        target_states = torch.bucketize(effective, self.edges[1:-1])
        for state in range(len(self.throughput_quantiles)):
            selected = effective[states == state]
            if not len(selected):
                selected = effective[states % 8 == state % 8]
                if not len(selected):
                    selected = effective
            if self.kind == "Veritas-HMM-Style":
                transition = (
                    torch.bincount(target_states[states == state], minlength=8).float()
                    + 1.0
                )
                centers = (self.edges[1:] + self.edges[:-1]) / 2
                span = torch.linspace(
                    self.edges[0], self.edges[-1], 128, device=h.device
                )
                cdf = torch.special.ndtr((span[:, None] - centers) * 2.0) @ (
                    transition / transition.sum()
                )
                selected = span[
                    torch.searchsorted(cdf, self.levels).clamp_max(len(span) - 1)
                ]
                self.throughput_quantiles[state] = selected.exp()
            else:
                self.throughput_quantiles[state] = torch.quantile(
                    selected, self.levels
                ).exp()

    def prior_rate(self, h):
        lag_tau, lag_size = h[:, self.lag], h[:, self.lag + 1]
        return torch.where(
            lag_tau > 0.0, lag_size / lag_tau.clamp_min(1e-6), h[:, 5]
        ).clamp_min(1.0)

    def states(self, h):
        states = torch.bucketize(self.prior_rate(h).log(), self.edges[1:-1])
        if self.buffer_index is not None:
            states = states + 8 * torch.bucketize(
                h[:, self.buffer_index].contiguous(), self.buffer_edges
            )
        return states

    def quantile_knots(self, h, sizes):
        return sizes[..., None] / self.throughput_quantiles[
            self.states(h), None, :
        ].flip(-1)


class LightGBMQuantiles(Physical):
    unordered = True

    def __init__(self, config):
        super().__init__(config)
        self.s_0 = config.s_0
        self.boosters = []
        self._fitted = None
        self._fitted_boosters = None
        self._compiled = None
        self._device_cache = {}

    def fit(self, h, sizes, y, seed):
        import lightgbm as lgb

        x = design(h, sizes[:, None], self.s_0).squeeze(1).cpu().numpy()
        self.boosters = [
            lgb.train(
                {
                    "objective": "quantile",
                    "alpha": alpha,
                    "num_threads": 1,
                    "verbosity": -1,
                    "num_leaves": 31,
                    "seed": seed,
                },
                lgb.Dataset(x, label=y.cpu().numpy()),
                num_boost_round=80,
            ).model_to_string()
            for alpha in self.levels.cpu().numpy().clip(0.005, 0.995).tolist()
        ]
        self._fitted = None
        self._fitted_boosters = None
        self._compiled = None
        self._device_cache = {}

    def _ensure_fitted(self):
        import lightgbm as lgb

        if self._fitted is None or self._fitted_boosters is not self.boosters:
            self._fitted = [lgb.Booster(model_str=m) for m in self.boosters]
            self._fitted_boosters = self.boosters
            self._compiled = compile_lgbm_ensemble(self._fitted)
            self._device_cache = {}

    def quantile_knots(self, h, sizes):
        x_t = design(h, sizes, self.s_0).flatten(0, 1)
        self._ensure_fitted()
        if self._compiled is not None:
            fast = predict_lgbm_fast(x_t, self._compiled, self._device_cache)
            if fast is not None:
                return fast.reshape(*sizes.shape, -1)
        x = x_t.cpu().numpy()
        q = np.column_stack([model.predict(x, num_threads=1) for model in self._fitted])
        return torch.as_tensor(q, dtype=h.dtype, device=h.device).reshape(
            *sizes.shape, -1
        )


class IDR:
    def __init__(self, smooth=False):
        self.smooth = smooth
        self.smooth_cache = {}
        self.discrete_cache = {}
        self._gpu_cache = {}

    def fit(self, score, y):
        order = np.argsort(score, kind="stable")
        unique, inverse, weights = np.unique(
            score[order], return_counts=True, return_inverse=True
        )
        if len(unique) > 256:
            edges = np.unique(np.quantile(score, np.linspace(0.0, 1.0, 257)))
            _, inverse, weights = np.unique(
                np.searchsorted(edges[1:-1], score[order], side="right"),
                return_inverse=True,
                return_counts=True,
            )
            unique = np.bincount(inverse, weights=score[order]) / weights
        self.scores = unique
        self.times = np.unique(np.quantile(y, np.linspace(0.0, 1.0, min(len(y), 257))))
        counts = np.stack(
            [np.bincount(inverse, weights=y[order] <= t) for t in self.times], axis=1
        )
        self.cdfs = _pava(counts / weights[:, None], weights, 0, increasing=False)
        differences = np.diff(self.times)
        self.bandwidth = float(np.median(differences)) if len(differences) else 0.005
        self.smooth_cache = {}
        self.discrete_cache = {}
        self._gpu_cache = {}
        return self

    def indices(self, scores):
        return (np.searchsorted(self.scores, scores, side="right") - 1).clip(0)

    def distributions(self, scores):
        return self.times, np.diff(
            self.cdfs[self.indices(scores)], axis=-1, prepend=0.0
        )

    def _quantile_table(self, levels):
        levels = np.asarray(levels, dtype=float)
        key = tuple(levels.tolist())
        if self.smooth:
            if key not in self.smooth_cache:
                distributions = np.diff(self.cdfs, axis=-1, prepend=0.0)
                table = []
                for chunk in np.array_split(
                    distributions, max(1, (len(distributions) + 15) // 16)
                ):
                    lo = np.full(
                        (len(chunk), len(levels)), self.times[0] - 8 * self.bandwidth
                    )
                    hi = np.full_like(lo, self.times[-1] + 8 * self.bandwidth)
                    for _ in range(32):
                        mid = (lo + hi) / 2
                        cdf = (
                            ndtr((mid[..., None] - self.times) / self.bandwidth)
                            * chunk[:, None, :]
                        ).sum(-1)
                        lo, hi = (
                            np.where(cdf < levels, mid, lo),
                            np.where(cdf < levels, hi, mid),
                        )
                    table.append((lo + hi) / 2)
                self.smooth_cache[key] = np.concatenate(table)
            return self.smooth_cache[key]
        cache = getattr(self, "discrete_cache", None)
        if cache is None:
            cache = {}
            self.discrete_cache = cache
        if key not in cache:
            mass_all = np.diff(self.cdfs, axis=-1, prepend=0.0)
            cumulative = mass_all.cumsum(axis=-1)
            indices = (
                (cumulative[..., None, :] < levels[:, None])
                .sum(-1)
                .clip(max=len(self.times) - 1)
            )
            cache[key] = self.times[indices]
        return cache[key]

    def device_tables(self, levels, device):
        levels = np.asarray(levels, dtype=float)
        key = (tuple(levels.tolist()), str(device))
        cache = getattr(self, "_gpu_cache", None)
        if cache is None:
            cache = {}
            self._gpu_cache = cache
        if key not in cache:
            scores_t = torch.as_tensor(self.scores, dtype=torch.float64, device=device)
            q_np = self._quantile_table(levels)
            q_table_f32 = torch.as_tensor(q_np, dtype=torch.float32, device=device)
            q_table_f64 = torch.as_tensor(q_np, dtype=torch.float64, device=device)
            if self.smooth:
                disc_q, disc_u = None, None
            else:
                mass_all = np.diff(self.cdfs, axis=-1, prepend=0.0)
                atoms_all = np.broadcast_to(self.times, mass_all.shape).copy()
                disc_q, disc_u = discrete_knots(
                    torch.as_tensor(atoms_all, dtype=torch.float32, device=device),
                    torch.as_tensor(mass_all, dtype=torch.float32, device=device),
                )
            cache[key] = (scores_t, q_table_f32, q_table_f64, disc_q, disc_u)
        return cache[key]

    def evaluate(self, scores, levels, deadline):
        times, mass = self.distributions(scores)
        table = self._quantile_table(levels)
        if self.smooth:
            tail = (ndtr((times - deadline[..., None]) / self.bandwidth) * mass).sum(-1)
            return table[self.indices(scores)], tail
        tail = (mass * (times > deadline[..., None])).sum(-1)
        return table[self.indices(scores)], tail


def coverage_order(h, y, seed):
    rng = np.random.default_rng(seed)
    axes = np.column_stack((h[:, 0], h[:, 5], y))
    ranks = np.column_stack(
        [np.searchsorted(np.quantile(x, np.arange(0.1, 1.0, 0.1)), x) for x in axes.T]
    )
    cell = ranks @ np.array([100, 10, 1])
    order = rng.permutation(len(y))
    ordered_cells = cell[order]
    by_cell = np.argsort(ordered_cells, kind="stable")
    groups = ordered_cells[by_cell]
    first = np.r_[0, np.flatnonzero(np.diff(groups)) + 1]
    priority = np.arange(len(y)) - np.repeat(first, np.diff(np.r_[first, len(y)]))
    return order[by_cell[np.lexsort((rng.random(len(y)), priority))]]


def build_models(features, config):
    n = len(features)
    models = {
        PRIMARY: MonoTCPTTPModel(n, config),
        VARIANT: MonoTCPTTPModel(n, config, "variant"),
    }
    for name in COMPARATORS:
        if name in PROJECTIONS or name in IDR_MODELS:
            continue
        if name == "Simple-Physical":
            model = Physical(config)
        elif name in ("Veritas-HMM-Style", "Kairos-Percentile-MPC"):
            model = Throughput(config, name, features)
        elif name == "LightGBM-Quantile":
            model = LightGBMQuantiles(config)
        elif name == "MCQRNN-Convex":
            model = MonoTCPTTPModel(n, config, "convex", floor=False, raw=True)
        elif name == "DeepLattice-BiMono-CDF":
            model = LatticeCDF(n, config)
        else:
            model = Tabular(features, config, name)
        models[name] = model
    models.update(
        {
            "No-MinRTT-Floor": MonoTCPTTPModel(n, config, floor=False),
            "Convex-ReLU-Mono": MonoTCPTTPModel(n, config, "convex"),
            "No-Size-FSD": MonoTCPTTPModel(n, config, "unconstrained"),
            "Uncoupled-Quantile-Head": MonoTCPTTPModel(n, config, "uncoupled"),
        }
    )
    return models
