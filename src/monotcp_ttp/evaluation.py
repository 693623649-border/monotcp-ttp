import platform
from dataclasses import dataclass
from itertools import combinations
from time import perf_counter_ns

import numpy as np
import torch

from .baselines import ladder_measure, project_cdfs, project_quantiles
from .models import linear_quantile_crps, pinball


def rate_pct(count, eligible):
    return 100.0 * count / eligible if eligible else None


SCORE_NAMES = ("CRPS", "pinball_q90", "pinball_q95", "pinball_q99")
QUANTILE_TIE_TOL = 1e-12


def generalized_inverse_interp(x, xp, fp, tol=QUANTILE_TIE_TOL):
    """Canonical left-continuous discrete generalized inverse with tie tolerance.

    Evaluates Q(0+) = inf{t : F(t) > 0} at x <= xp[0] + tol (essential infimum,
    skipping zero-mass atoms below the support floor) and Q(x) = inf{t : F(t) >= x - tol}
    for x > xp[0] + tol on non-decreasing knot arrays (xp, fp) representing either
    step CDFs (with duplicate probability coordinates at jumps) or continuous
    piecewise-linear quantile functions. Matches `_accel.py` bit-for-bit.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    xp_arr = np.asarray(xp, dtype=np.float64)
    fp_arr = np.asarray(fp, dtype=np.float64)
    scalar = x_arr.ndim == 0
    xs = np.atleast_1d(x_arr)
    out = np.empty_like(xs, dtype=np.float64)
    n = len(xp_arr)
    zero_cut = xp_arr[0] + tol
    for idx, xv in enumerate(xs):
        if xv <= zero_cut:
            last = int(np.searchsorted(xp_arr, zero_cut, side="right")) - 1
            if last < 0:
                last = 0
            elif last >= n:
                last = n - 1
            out[idx] = fp_arr[last]
            continue
        target = xv - tol
        if target > xp_arr[-1]:
            out[idx] = fp_arr[-1]
            continue
        j = int(np.searchsorted(xp_arr, target, side="left"))
        if j <= 0:
            out[idx] = fp_arr[0]
        elif j >= n:
            out[idx] = fp_arr[-1]
        else:
            x0, x1 = xp_arr[j - 1], xp_arr[j]
            denom = x1 - x0
            if denom <= 0.0 or xv >= x1 - tol:
                out[idx] = fp_arr[j]
            else:
                w = (xv - x0) / denom
                if w < 0.0:
                    w = 0.0
                elif w > 1.0:
                    w = 1.0
                out[idx] = fp_arr[j - 1] + w * (fp_arr[j] - fp_arr[j - 1])
    return float(out[0]) if scalar else out


def quantiles_at(q, levels, u):
    u = (
        torch.as_tensor(u, dtype=q.dtype, device=q.device)
        .expand(*q.shape[:-1], -1)
        .contiguous()
    )
    levels = levels.expand_as(q).contiguous()
    right = torch.searchsorted(levels, u).clamp(1, q.size(-1) - 1)
    left = right - 1
    lo, hi = levels.gather(-1, left), levels.gather(-1, right)
    weight = ((u - lo) / (hi - lo).clamp_min(1e-12)).clamp(0, 1)
    return torch.lerp(q.gather(-1, left), q.gather(-1, right), weight)


def score_quantiles(q, levels, y):
    crps = linear_quantile_crps(q, y, levels)
    u = q.new_tensor([0.90, 0.95, 0.99])
    tails = quantiles_at(q, levels, u)
    return torch.cat((crps[..., None], pinball(tails, y, u)), dim=-1)


def quantile_measure(q, u, observation):
    q, u = np.asarray(q, dtype=float), np.array(u, dtype=float, copy=True)
    values = torch.from_numpy(q)
    crps = linear_quantile_crps(
        values, torch.tensor(observation, dtype=values.dtype), torch.from_numpy(u)
    )
    tails = np.array([0.90, 0.95, 0.99])
    error = observation - generalized_inverse_interp(tails, u, q)
    return [float(crps), *np.maximum(tails * error, (tails - 1) * error).tolist()]


def ladder_structure(q, sizes, floors):
    q, sizes, floors = np.asarray(q), np.asarray(sizes), np.asarray(floors)
    inv, pair_points = 0, 0
    for a, b in combinations(range(sizes.shape[1]), 2):
        left, right = sizes[:, a] < sizes[:, b], sizes[:, a] > sizes[:, b]
        inv += int((left[:, None] & (q[:, a] > q[:, b])).sum())
        inv += int((right[:, None] & (q[:, b] > q[:, a])).sum())
        pair_points += int((left | right).sum()) * q.shape[-1]
    return {
        "size_order_fsd_inversion": (inv, pair_points),
        "quantile_crossing": (int((np.diff(q, axis=-1) < 0).sum()), q[..., 1:].size),
        "min_rtt_floor_violation": (int((q < floors[:, None, None]).sum()), q.size),
    }


def cluster_sums(sessions, values):
    unique, inverse = np.unique(sessions, return_inverse=True)
    return {
        sid: (count, total)
        for sid, count, total in zip(
            unique,
            np.bincount(inverse),
            np.bincount(inverse, weights=values),
            strict=True,
        )
    }


def session_bootstrap(clusters, replicates=2000, seed=42):
    counts, sums = np.asarray(list(clusters.values()), dtype=float).T
    n = len(counts)
    estimate = sums.sum() / counts.sum()
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates)
    for i in range(replicates):
        chosen = rng.integers(n, size=n)
        draws[i] = sums[chosen].sum() / counts[chosen].sum()
    centered = draws - estimate
    return {
        "delta_crps": float(estimate),
        "sessions": n,
        "B": replicates,
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "p_value": (1 + int((np.abs(centered) >= abs(estimate)).sum()))
        / (replicates + 1),
    }


def holm(p_values):
    ordered = sorted(p_values, key=p_values.__getitem__)
    adjusted, upper = {}, 0.0
    for index, key in enumerate(ordered):
        upper = max(upper, min(1.0, (len(ordered) - index) * p_values[key]))
        adjusted[key] = upper
    return adjusted


def _sides(interpolation_axis, values, grid):
    values = np.asarray(values)
    axis, starts, counts = np.unique(
        interpolation_axis, return_index=True, return_counts=True
    )
    ends = starts + counts - 1
    lower_index = (np.searchsorted(axis, grid, side="right") - 1).clip(0, len(axis) - 1)
    upper_index = (lower_index + 1).clip(0, len(axis) - 1)
    delta = axis[upper_index] - axis[lower_index]
    fraction = np.divide(
        grid - axis[lower_index], delta, out=np.zeros(len(grid)), where=delta != 0
    )
    a, b = values[ends[lower_index]], values[starts[upper_index]]
    interpolated = a + fraction * (b - a)
    interpolated[grid < axis[0]] = values[0]
    exact = grid == axis[lower_index]
    left = np.where(exact, values[starts[lower_index]], interpolated)
    right = np.where(exact, values[ends[lower_index]], interpolated)
    return left, right


def _square_integral(grid, left, right):
    a, b = right[:-1], left[1:]
    return float(np.sum(np.diff(grid) * (a * a + a * b + b * b) / 3))


def cdf_distance_squared(q, u, truth_q, truth_u):
    grid = np.union1d(q, truth_q)
    qleft, qright = _sides(q, u, grid)
    zleft, zright = _sides(truth_q, truth_u, grid)
    return _square_integral(grid, qleft - zleft, qright - zright)


def wasserstein_squared(q, u, truth_q, truth_u):
    grid = np.union1d(u, truth_u)
    qleft, qright = _sides(u, q, grid)
    zleft, zright = _sides(truth_u, truth_q, grid)
    return _square_integral(grid, qleft - zleft, qright - zright)


def known_law_audit():
    sizes = np.array([1.0, 1.0, 2.0, 4.0])
    weight = np.full(len(sizes), 1 / len(sizes))
    step_weight = np.array([0.25, 0.5, 0.25])
    levels = np.repeat(np.r_[0.0, step_weight.cumsum()], 2)[1:-1]
    q = np.array(
        [[0.3, 0.15, 0.7], [0.3, 0.15, 0.7], [0.05, 0.5, 0.35], [0.2, 0.25, 0.8]]
    )
    z = np.array(
        [[0.15, 0.3, 0.45], [0.15, 0.3, 0.45], [0.2, 0.4, 0.55], [0.3, 0.5, 0.65]]
    )
    floor = 0.1
    projection = project_quantiles(q, sizes, step_weight, floor)
    point = project_quantiles(q[:1], sizes[:1], step_weight, -np.inf)[0]

    def quant_risk(a, b):
        return ((a - b) ** 2) @ step_weight

    grid = np.unique(np.r_[q.ravel(), z.ravel(), floor])

    def cdfs(a):
        return (step_weight[None, :, None] * (a[..., None] <= grid)).sum(axis=1)

    cdf_q, cdf_z = cdfs(q), cdfs(z)
    cdf_p = project_cdfs(cdf_q, sizes, grid, floor)

    def cdf_risk(a, b):
        return (a[:, :-1] - b[:, :-1]) ** 2 @ np.diff(grid)

    target_weight = np.array([0.1, 0.1, 0.3, 0.5])
    bound = float(max(target_weight / weight))
    output = {
        "rho_eval": [1.0],
        "pi_lad": ladder_measure([sizes]).size_weights[0].tolist(),
        "active_distinct_pairs": len(ladder_measure([sizes]).active_pairs),
        "pointwise_L2_contraction": bool(
            quant_risk(point, z[0]) + quant_risk(q[0], point)
            <= quant_risk(q[0], z[0]) + 1e-10
        ),
    }
    for name, risk, base, projected, truth in (
        ("W2_squared", quant_risk, q, projection, z),
        ("D_CDF_mu_squared", cdf_risk, cdf_q, cdf_p, cdf_z),
    ):
        atomic = risk(projected, truth)
        before, after, residual = (
            float(weight @ value)
            for value in (risk(base, truth), atomic, risk(base, projected))
        )
        transfer = float(target_weight @ atomic)
        output[name] = {
            "input_risk": before,
            "projected_risk": after,
            "projection_residual": residual,
            "pythagorean_holds": after + residual <= before + 1e-10,
            "Lambda_max": bound,
            "target_projected_risk": transfer,
            "transfer_upper_bound": bound * (before - residual),
            "transfer_holds": transfer
            <= bound * after + 1e-10
            <= bound * (before - residual) + 2e-10,
        }

    output["W2_squared"]["input_risk_space"] = "raw L2 quantile-forecast error"
    order = q[0].argsort()
    first_input = np.repeat(q[0, order], 2)
    first_u = np.repeat(np.r_[0.0, step_weight[order].cumsum()], 2)[1:-1]
    z = np.repeat(z, 2, axis=-1)
    output["conditional_example"] = {
        "D_CDF_squared_first_atom_forecast": cdf_distance_squared(
            first_input, first_u, z[0], levels
        ),
        "W2_squared_first_atom_projected": wasserstein_squared(
            np.repeat(projection[0], 2), levels, z[0], levels
        ),
    }
    return output


@dataclass
class IPS:
    n: int = 0
    acked: int = 0
    total_weight: float = 0.0
    acked_weight: float = 0.0
    squared_weight: float = 0.0
    timeout_weight: float = 0.0

    def update(self, propensity, target, selected, tau, deadline, p_min=0.001):
        propensity, target = np.asarray(propensity), np.asarray(target)
        if (
            propensity.shape != (10,)
            or not np.isfinite(propensity).all()
            or not np.isclose(propensity.sum(), 1.0)
            or np.any(propensity < p_min)
        ):
            raise ValueError(
                "L2 requires verified propensity >= 0.001 on all ten actions"
            )
        weight = float(target[selected] / propensity[selected])
        self.n += 1
        self.total_weight += weight
        if np.isfinite(tau):
            self.acked += 1
            self.acked_weight += weight
            self.squared_weight += weight**2
            self.timeout_weight += weight * (tau > deadline)

    def summary(self):
        missing = self.total_weight - self.acked_weight
        return {
            "eligible": self.n,
            "acked": self.acked,
            "unacked": self.n - self.acked,
            "HT": self.timeout_weight / self.acked if self.acked else None,
            "SNIPS": self.timeout_weight / self.acked_weight
            if self.acked_weight
            else None,
            "Kish_ESS": self.acked_weight**2 / self.squared_weight
            if self.squared_weight
            else 0.0,
            "unacked_sensitivity_HT": (
                [self.timeout_weight / self.n, (self.timeout_weight + missing) / self.n]
                if self.n
                else None
            ),
            "unacked_sensitivity_SNIPS": (
                [
                    self.timeout_weight / self.total_weight,
                    (self.timeout_weight + missing) / self.total_weight,
                ]
                if self.total_weight
                else None
            ),
        }


def select_action(sizes, quality, risk, alpha_stall):
    sizes, quality, risk = map(np.asarray, (sizes, quality, risk))
    allowed = risk <= alpha_stall
    if not allowed.any():
        return int(sizes.argmin()), True
    return int(np.where(allowed, quality, -np.inf).argmax()), False


def byte_paradox_counts(sizes, risks):
    sizes, risks = map(np.asarray, (sizes, risks))
    active = sizes[..., :, None] < sizes[..., None, :]
    inverted = risks[..., :, None] > risks[..., None, :]
    return int((active & inverted).sum()), int(active.sum())


def bitrate_safety_paradox(sizes, risks):
    inverted, active = byte_paradox_counts(sizes, risks)
    return 100.0 * inverted / active if active else "N/A"


@dataclass
class Replay:
    decisions: int = 0
    fallbacks: int = 0
    stall_seconds: float = 0.0
    play_seconds: float = 0.0
    quality_total: float = 0.0
    inversions: int = 0
    eligible_pairs: int = 0

    def update(self, sizes, quality, risk, buffer, min_rtt, tau, logged_size, policy):
        action, fallback = select_action(sizes, quality, risk, policy.alpha_stall)
        floor = max(0.0, min_rtt)
        predicted_duration = floor + sizes[action] / logged_size * max(tau - floor, 0.0)
        stall = max(0.0, predicted_duration - buffer)
        self.decisions += 1
        self.fallbacks += fallback
        self.stall_seconds += stall
        self.play_seconds += policy.chunk_seconds
        self.quality_total += quality[action]
        inv, n = byte_paradox_counts(sizes, risk)
        self.inversions += inv
        self.eligible_pairs += n
        return (
            max(0.0, buffer - predicted_duration) + policy.chunk_seconds,
            stall,
            predicted_duration,
            sizes[action],
        )

    def summary(self):
        elapsed = self.stall_seconds + self.play_seconds
        return {
            "decisions": self.decisions,
            "stall_ratio": self.stall_seconds / elapsed if elapsed else None,
            "SSIM": self.quality_total / self.decisions if self.decisions else None,
            "fallback_pct": rate_pct(self.fallbacks, self.decisions),
            "Bitrate-Safety Paradox %": rate_pct(self.inversions, self.eligible_pairs)
            if self.eligible_pairs
            else "N/A",
            "eligible_byte_pairs": self.eligible_pairs,
            "protocol": "emulated closed-loop trace replay",
        }


@torch.inference_mode()
def latency_benchmark(model, h, sizes, deadline, config):
    if sizes.shape != (config.states, config.formats):
        raise ValueError(
            "Latency input must match the locked one-state ten-format batch"
        )
    device = h.device
    if str(device) != config.device or str(h.dtype) != f"torch.{config.dtype}":
        raise ValueError("Latency input differs from the locked device and dtype")
    if device.type == "cuda":

        def sync():
            torch.cuda.synchronize(device)

        hardware = torch.cuda.get_device_name(device)
    else:

        def sync():
            return None

        hardware = platform.processor() or platform.machine()

    def infer():
        return model.inference_ladder(h, sizes, deadline)

    for _ in range(config.warmup):
        infer()
    elapsed = []
    for _ in range(config.iterations):
        sync()
        start = perf_counter_ns()
        infer()
        sync()
        elapsed.append((perf_counter_ns() - start) / 1e6)
    p50, p95 = np.percentile(elapsed, [50, 95])
    return {
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "device": str(device),
        "hardware": hardware,
        "dtype": str(h.dtype),
        "shape": list(sizes.shape),
        "torch_threads": torch.get_num_threads(),
        "iterations": config.iterations,
        "warmup": config.warmup,
        "operation": config.operation,
    }


def stop_gates(
    audit_pct, p95_ms, contrasts, prereg, latency, root_cause_verified=False
):
    no_go = []
    if (
        audit_pct is not None
        and audit_pct > prereg.rtt_stop_pct
        and not root_cause_verified
    ):
        no_go.append("empirical tau < min_rtt exceeds 1.0%")
    if p95_ms is not None and p95_ms > latency.stop_ms:
        no_go.append("10-format p95 latency exceeds 2.0 ms")
    pivot = set(contrasts) == {"R1", "R2", "R3", "R4"} and all(
        crps >= 0.0 and q95 >= 0.0 for crps, q95 in contrasts.values()
    )
    return {
        "status": "NO-GO" if no_go else "DIAGNOSTIC PIVOT" if pivot else "GO",
        "no_go_reasons": no_go,
        "diagnostic_pivot": pivot,
        "floor_target_met": audit_pct < prereg.rtt_target_pct
        if audit_pct is not None
        else None,
        "latency_target_met": p95_ms < latency.target_ms
        if p95_ms is not None
        else None,
    }
