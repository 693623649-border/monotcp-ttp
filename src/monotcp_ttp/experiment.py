import io
import json
import os
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from ._accel import project_eval_fast
from .baselines import (
    ABLATIONS,
    COMPARATORS,
    IDR,
    IDR_MODELS,
    PRIMARY,
    PROJECTIONS,
    VARIANT,
    Tabular,
    build_models,
    coverage_order,
    project_ladder,
)
from .config import COHORTS, FULL, PROJECTION_BASE, ROOT, SHARED
from .data_puffer import (
    BBA_SOURCE,
    LAG_FIELDS,
    PUFFER_IPS_COMMIT,
    VIDEO_STEP,
    CausalFeatures,
    CohortAssigner,
    PufferStream,
    audit_day,
    complete_ladders,
    epsilon_greedy_propensities,
    locked_tracks,
    pack_ladders,
    selected_action,
    synthetic_stream,
)
from .evaluation import (
    IPS,
    SCORE_NAMES,
    Replay,
    byte_paradox_counts,
    cluster_sums,
    generalized_inverse_interp,
    holm,
    known_law_audit,
    ladder_structure,
    latency_benchmark,
    quantile_measure,
    quantiles_at,
    rate_pct,
    score_quantiles,
    select_action,
    session_bootstrap,
    stop_gates,
)
from .models import discrete_knots, linear_quantile_crps, pinball

LATENCY_MODELS = (
    PRIMARY,
    VARIANT,
    "DeepLattice-BiMono-CDF",
    "AAR-Style Conditional Flow",
)
POLICY_MODELS = (PRIMARY, VARIANT, "Fugu-21bin-MLP", "Kairos-Percentile-MPC")
METRIC_LEVELS = np.unique(np.r_[np.linspace(0.0, 1.0, 65), 0.9, 0.95, 0.99])


@dataclass(frozen=True)
class FitOptions:
    epochs: int = 3
    batch_size: int = 1024
    learning_rate: float = 0.002
    auxiliary_rows_per_day: int = 100_000
    memento_fraction: float = 0.75
    seed: int = 42


def tensor(x, device):
    return torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)


def frame_tensors(frame, features, device):
    return (
        tensor(frame[list(features)], device),
        tensor(frame["size"], device),
        tensor(frame["tau"], device),
    )


def merge_clusters(sums, clusters):
    for sid, (n, total) in clusters.items():
        prev_n, prev_total = sums.get(sid, (0, 0.0))
        sums[sid] = (prev_n + n, prev_total + total)


class RealData:
    def __init__(self, config, mss_root):
        self.config = config
        self.stream = PufferStream(config.split.bucket, mss_root)
        self.tracks = locked_tracks(config.split)
        self.audit = {}
        self.ips_excluded = {}

    def days(self):
        return {
            d for t in self.tracks.values() for b in t.days.values() for d in b
        } | set(self.config.split.ips["days"])

    def assign(self, raw, day, assignment):
        masks = {cohort: np.zeros(len(raw), dtype=bool) for cohort in COHORTS}
        track_masks = {}
        for track_name, track in self.tracks.items():
            for cohort in COHORTS[:3]:
                if day in track.days[cohort]:
                    mask = track.mask(raw, cohort).to_numpy()
                    masks[cohort] |= mask
                    track_masks[track_name, cohort] = mask
        if day in self.config.split.ips["days"]:
            ips_arm = (raw["abr"] == "epsilon_greedy_bba") & (raw["cc"] == "bbr")
            verified = (
                ips_arm
                & (raw["expt_id"] == 2223)
                & (raw["commit"] == PUFFER_IPS_COMMIT)
            )
            masks["ips_eval"] = verified.to_numpy()
            self.ips_excluded[day] = int((ips_arm & ~verified).sum())
        assigned = assignment.assign(raw["session_id"], raw["sent_time_ns"], masks)
        track_masks = {
            key: mask & assigned[key[1]] for key, mask in track_masks.items()
        }
        return track_masks, assigned["ips_eval"]

    def record_audit(self, raw, day, tracks, ips):
        limit = self.config.split.slow_threshold
        report = audit_day(raw, limit)
        report["cohorts"] = {
            f"{track}/{cohort}": audit_day(raw[mask], limit)
            for (track, cohort), mask in tracks.items()
        }
        if day in self.config.split.ips["days"]:
            report["cohorts"]["ips_eval"] = audit_day(raw[ips], limit)
            report["ips_unverified_commit_rows"] = self.ips_excluded[day]
        self.audit[day] = report

    def batches(
        self,
        requested,
        tracks=None,
        *,
        stop_after_day=None,
        only_day=None,
        skip_audit_on_prefix=False,
    ):
        config = self.config
        tracks = (
            self.tracks
            if tracks is None
            else {name: self.tracks[name] for name in tracks}
        )
        ips_days = set(config.split.ips["days"])
        all_days = self.days()
        days = set(all_days)
        if only_day is not None:
            if only_day not in all_days:
                raise ValueError(f"Unknown locked day for only_day: {only_day}")
            stop_after_day = (
                only_day if stop_after_day is None else min(stop_after_day, only_day)
            )
        if stop_after_day is not None:
            days = {day for day in days if day <= stop_after_day}
        elif requested <= {"train", "val"}:
            days = {
                day
                for day in days
                if day
                <= max(
                    day
                    for track in tracks.values()
                    for cohort in requested
                    for day in track.days[cohort]
                )
            }
        assignment, history = CohortAssigner(), CausalFeatures()
        timing = {
            "only_day": only_day,
            "stop_after_day": stop_after_day,
            "days_read": [],
            "days_read_before_target": 0,
            "days_read_after_target": 0,
            "ladders_days_read": [],
            "prefix_io_wall_seconds": 0.0,
            "target_day_io_wall_seconds": 0.0,
            "per_day_io_wall_seconds": {},
            "total_io_wall_seconds": 0.0,
        }
        self.last_batch_timing = timing
        for day in sorted(days):
            t_io0 = perf_counter()
            all_consumers = [
                (name, cohort, track)
                for name, track in self.tracks.items()
                for cohort in requested.intersection(track.days)
                if day in track.days[cohort]
            ]
            yield_consumers = [
                item for item in all_consumers if item[0] in tracks
            ]
            ips_needed = day in ips_days and "ips_eval" in requested
            is_target_day = only_day is None or day == only_day
            fast_prefix = (
                skip_audit_on_prefix
                and not all_consumers
                and not ips_needed
                and hasattr(self.stream, "day_for_assignment")
            )
            if fast_prefix:
                raw = self.stream.day_for_assignment(day)
            else:
                raw = self.stream.day(day, features=bool(all_consumers or ips_needed))
            timing["days_read"].append(day)
            if only_day is not None:
                if day < only_day:
                    timing["days_read_before_target"] += 1
                elif day > only_day:
                    timing["days_read_after_target"] += 1
            track_masks, ips_mask = self.assign(raw, day, assignment)
            if not fast_prefix:
                self.record_audit(raw, day, track_masks, ips_mask)
            if not all_consumers and not ips_needed:
                dt_io = perf_counter() - t_io0
                timing["per_day_io_wall_seconds"][day] = dt_io
                timing["total_io_wall_seconds"] += dt_io
                if only_day is not None and day < only_day:
                    timing["prefix_io_wall_seconds"] += dt_io
                continue
            owned = np.zeros(len(raw), dtype=bool)
            for name, cohort, _ in all_consumers:
                owned |= track_masks[name, cohort]
            if ips_needed:
                owned |= ips_mask
            owned_sessions = raw.loc[owned, "session_id"].unique()
            if not len(owned_sessions):
                dt_io = perf_counter() - t_io0
                timing["per_day_io_wall_seconds"][day] = dt_io
                timing["total_io_wall_seconds"] += dt_io
                if only_day is not None and day < only_day:
                    timing["prefix_io_wall_seconds"] += dt_io
                elif only_day is not None and day == only_day:
                    timing["target_day_io_wall_seconds"] += dt_io
                continue
            history_frame = raw[raw["session_id"].isin(owned_sessions)]
            schema = SHARED if day.startswith("2019") else FULL
            featured = history.transform(history_frame, schema, config.split)
            if is_target_day and (
                any(cohort == "blind_test" for _, cohort, _ in yield_consumers)
                or ips_needed
            ):
                raw_ladders = self.stream.ladders(day)
                timing["ladders_days_read"].append(day)
                self.audit[day]["ladder_conflicts"] = raw_ladders.attrs.get(
                    "ladder_conflicts", {}
                )
                day_ladders = complete_ladders(raw_ladders)
            else:
                day_ladders = None
            dt_io = perf_counter() - t_io0
            timing["per_day_io_wall_seconds"][day] = dt_io
            timing["total_io_wall_seconds"] += dt_io
            if only_day is not None and day < only_day:
                timing["prefix_io_wall_seconds"] += dt_io
                continue
            if only_day is not None and day == only_day:
                timing["target_day_io_wall_seconds"] += dt_io
            for name, cohort, _ in sorted(yield_consumers, key=lambda v: (v[0], v[1])):
                frame = featured.loc[raw.index[track_masks[name, cohort]]]
                if len(frame):
                    yield name, cohort, frame, day_ladders
            if ips_needed and ips_mask.any():
                ips = featured.loc[raw.index[ips_mask]]
                yield config.split.checkpoint_track(day), "ips_eval", ips, day_ladders
            if stop_after_day is not None and day >= stop_after_day:
                break
        assignment.assert_disjoint()

    def full_audit(self):
        assignment = CohortAssigner()
        for day in sorted(self.days()):
            raw = self.stream.day(day)
            track_masks, ips = self.assign(raw, day, assignment)
            self.record_audit(raw, day, track_masks, ips)
        assignment.assert_disjoint()
        return self.audit


class FittedSuite:
    def __init__(self, features, config, device, options):
        self.features, self.device, self.options = tuple(features), device, options
        self.models = build_models(features, config.model)
        for model in self.models.values():
            model.to(device)
        self.optimizers = {
            name: torch.optim.AdamW(model.parameters(), lr=options.learning_rate)
            for name, model in self.models.items()
            if any(p.requires_grad for p in model.parameters())
        }
        self.rng = np.random.default_rng(options.seed)
        self.domain_ids = {}
        self.auxiliary = {"train": [], "val": []}
        self.idr = {name: IDR(smooth=name == "Smooth-IDR") for name in IDR_MODELS}
        self.loss = config.model.loss

    def train_day(self, frame, collect=False):
        frame = frame[frame["tau"].notna()]
        if not len(frame):
            return {}
        h, sizes, y = frame_tensors(frame, self.features, self.device)
        domain = frame["abr"].astype(str) + "/" + frame["cc"]
        for key in domain.unique():
            self.domain_ids.setdefault(key, len(self.domain_ids))
        domains = torch.as_tensor(
            domain.map(self.domain_ids).to_numpy(copy=True), device=self.device
        )
        sampled = self.rng.permutation(len(frame))
        retained = max(1, round(self.options.memento_fraction * len(sampled)))
        cover = coverage_order(h.cpu().numpy(), y.cpu().numpy(), self.options.seed)[
            :retained
        ]
        losses = {}
        for name, optimizer in self.optimizers.items():
            model = self.models[name].train()
            if name == "Memento + Fugu":
                rows = cover
            elif name == "Fugu-21bin-MLP":
                rows = sampled[:retained]
            else:
                rows = sampled
            total = 0.0
            for indices in np.array_split(
                rows, max(1, int(np.ceil(len(rows) / self.options.batch_size)))
            ):
                idx = torch.as_tensor(indices, device=self.device)
                optimizer.zero_grad(set_to_none=True)
                state, size, label = h[idx], sizes[idx], y[idx]
                if isinstance(model, Tabular):
                    loss = model.loss(state, size, label, domains[idx])
                else:
                    q = model(state, size)
                    if model.unordered or self.loss == "pinball":
                        loss = pinball(q, label, model.levels).mean()
                    else:
                        loss = linear_quantile_crps(q, label, model.levels).mean()
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(idx)
            losses[name] = float(total) / len(rows)
        if collect:
            self.collect(frame, "train")
        return losses

    def collect(self, frame, cohort):
        frame = frame[frame["tau"].notna()]
        if len(frame):
            limit = self.options.auxiliary_rows_per_day
            self.auxiliary[cohort].append(
                frame.sample(n=min(limit, len(frame)), random_state=self.options.seed)
            )

    @torch.no_grad()
    def calibrate(self):
        for model in self.models.values():
            model.eval()
        if not self.auxiliary["train"] or not self.auxiliary["val"]:
            raise ValueError(
                "A fitted suite requires non-empty ACKed train and validation cohorts"
            )
        train, val = (
            pd.concat(self.auxiliary[key], ignore_index=True)
            for key in ("train", "val")
        )
        h, sizes, y = frame_tensors(train, self.features, self.device)
        for name in ("Veritas-HMM-Style", "Kairos-Percentile-MPC"):
            self.models[name].fit(h, sizes, y)
        self.models["LightGBM-Quantile"].fit(h, sizes, y, self.options.seed)
        transformer = self.models["T3P-Transformer"]
        base = self.models[PROJECTION_BASE]
        residuals, scores, targets = [], [], []
        for offset in range(0, len(val), self.options.batch_size):
            h, sizes, y = frame_tensors(
                val.iloc[offset : offset + self.options.batch_size],
                self.features,
                self.device,
            )
            point = torch.nn.functional.softplus(
                transformer.head_values(h, sizes[:, None])[:, 0, 0] - 1
            )
            residuals.append(y - point)
            q, levels = base.distribution_knots(h, sizes[:, None])
            scores.append(quantiles_at(q, levels, [0.5])[:, 0, 0].cpu().numpy())
            targets.append(y.cpu().numpy())
        transformer.residuals.copy_(
            torch.quantile(torch.cat(residuals), transformer.levels)
        )
        for idr in self.idr.values():
            idr.fit(np.concatenate(scores), np.concatenate(targets))
        self.auxiliary.clear()

    def checkpoint(self, config, track):
        return {
            "config": config.wandb_config(),
            "track": track,
            "features": self.features,
            "options": asdict(self.options),
            "models": {name: model.state_dict() for name, model in self.models.items()},
            "lightgbm": self.models["LightGBM-Quantile"].boosters,
            "idr": {
                name: (
                    [torch.from_numpy(a) for a in (idr.scores, idr.times, idr.cdfs)],
                    idr.bandwidth,
                )
                for name, idr in self.idr.items()
            },
        }

    def restore(self, checkpoint, config, track):
        saved = checkpoint["config"]
        current = config.wandb_config()
        if (
            any(
                saved[k] != current[k]
                for k in (
                    "spec_hashes",
                    "model",
                    "policy",
                    "ladder_projection_supplier",
                )
            )
            or checkpoint["features"] != self.features
            or checkpoint["track"] != track
            or checkpoint["options"]["seed"] != self.options.seed
        ):
            raise ValueError(
                "Checkpoint is incompatible with the frozen experiment, track, or seed"
            )
        for name, model in self.models.items():
            model.load_state_dict(checkpoint["models"][name])
            model.eval()
        self.models["LightGBM-Quantile"].boosters = checkpoint["lightgbm"]
        for name, idr in self.idr.items():
            arrays, idr.bandwidth = checkpoint["idr"][name]
            idr.scores, idr.times, idr.cdfs = (a.numpy() for a in arrays)
            idr.smooth_cache = {}
            idr.discrete_cache = {}
            idr._gpu_cache = {}


def _import_paper_drive():
    import sys

    for candidate in (
        Path(__file__).resolve().parents[3] / "scripts",
        Path(__file__).resolve().parents[2] / "scripts",
        Path(__file__).resolve().parents[1],
    ):
        if (candidate / "paper_drive.py").is_file() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))
    import paper_drive

    return paper_drive


def _gcs_storage_options(uri):
    token_file = os.environ.get("PAPER_GCS_TOKEN_FILE", "").strip()
    if not uri.startswith("gs://") or not token_file:
        return {}
    token = Path(token_file).read_text(encoding="utf-8").strip()
    if not token:
        return {}
    from google.oauth2.credentials import Credentials

    return {"token": Credentials(token=token), "skip_instance_cache": True}


def save_checkpoint(uri, checkpoint):
    buffer = io.BytesIO()
    torch.save(checkpoint, buffer)
    if uri.startswith("gdrive://"):
        paper_drive = _import_paper_drive()
        client = paper_drive.DriveClient.from_env(readonly_ok=False)
        client.upload_bytes(
            buffer.getvalue(), paper_drive.parse_gdrive_uri(uri), overwrite=True
        )
        return
    import fsspec

    fs, key = fsspec.core.url_to_fs(uri, **_gcs_storage_options(uri))
    if fs.protocol in ("file", ("file", "local")):
        fs.makedirs(str(Path(key).parent), exist_ok=True)
    with fs.open(key, "wb") as handle:
        handle.write(buffer.getbuffer())


def load_checkpoint(uri):
    if uri.startswith("gdrive://"):
        paper_drive = _import_paper_drive()
        client = paper_drive.DriveClient.from_env(readonly_ok=True)
        raw = client.read_bytes(paper_drive.parse_gdrive_uri(uri))
        return torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    import fsspec

    with fsspec.open(uri, "rb", **_gcs_storage_options(uri)) as handle:
        return torch.load(
            io.BytesIO(handle.read()), map_location="cpu", weights_only=True
        )


@dataclass
class SliceMetrics:
    totals: dict = field(
        default_factory=lambda: defaultdict(lambda: np.zeros(len(SCORE_NAMES)))
    )
    n: Counter = field(default_factory=Counter)
    structure: dict = field(default_factory=lambda: defaultdict(Counter))
    differences: dict = field(default_factory=lambda: defaultdict(dict))
    observed_rows: int = 0
    complete_ladder_rows: int = 0

    def update(self, name, scores, sessions, reference, counts):
        self.totals[name] += scores.sum(axis=0)
        self.n[name] += len(scores)
        for metric, (bad, eligible) in counts.items():
            self.structure[name][f"{metric}_count"] += bad
            self.structure[name][f"{metric}_denominator"] += eligible
        if name != PRIMARY and len(scores):
            merge_clusters(
                self.differences[name], cluster_sums(sessions, reference - scores[:, 0])
            )

    def summary(self, bootstrap, seed):
        output = {}
        for name, n in self.n.items():
            details = (
                {
                    key: float(value) / n
                    for key, value in zip(SCORE_NAMES, self.totals[name], strict=True)
                }
                if n
                else {}
            )
            details["scored_rows"] = n
            stats = self.structure[name]
            for k in (
                "quantile_crossing",
                "size_order_fsd_inversion",
                "min_rtt_floor_violation",
            ):
                details[f"{k}_pct"] = rate_pct(
                    stats[f"{k}_count"], stats[f"{k}_denominator"]
                )
            details.update(stats)
            if self.differences[name]:
                details["paired_primary_minus_comparator"] = session_bootstrap(
                    self.differences[name], bootstrap, seed
                )
            output[name] = details
        return {
            "observed_rows": self.observed_rows,
            "complete_ladder_rows": self.complete_ladder_rows,
            "models": output,
        }


def pair_contexts(frame, ladders):
    pairs = []
    for row in frame.itertuples():
        ladder = ladders.get((row.channel, row.video_ts))
        if ladder is not None:
            action = selected_action(ladder, row.format, row.size)
            if action is not None:
                pairs.append((row.Index, ladder, action))
    return pairs


def factual_batch(suite, chunk, state_ladders, metrics):
    h, sizes, y = frame_tensors(chunk, suite.features, suite.device)
    sessions = chunk["session_id"].to_numpy()
    pairs = pair_contexts(chunk, state_ladders)
    index = chunk.index.get_indexer([i for i, _, _ in pairs])
    ladder = np.stack([a[1] for _, a, _ in pairs]) if pairs else np.empty((0, 10))
    action = np.array([a for _, _, a in pairs], dtype=int)
    hl, sl = h[index], tensor(ladder, suite.device)
    metrics.observed_rows += len(chunk)
    metrics.complete_ladder_rows += len(index)
    reference = None
    for name, model in suite.models.items():
        q, levels = model.distribution_knots(h, sizes[:, None])
        values = (
            score_quantiles(q[:, 0], levels if levels.ndim == 1 else levels[:, 0], y)
            .cpu()
            .numpy()
        )
        if name == PRIMARY:
            reference = values[:, 0]
        if len(index):
            if model.unordered:
                q_ladder = model.quantile_knots(hl, sl)
            else:
                q_ladder = quantiles_at(
                    *model.distribution_knots(hl, sl), METRIC_LEVELS
                )
            counts = ladder_structure(
                q_ladder.cpu().numpy(), ladder, hl[:, 0].clamp_min(0.0).cpu().numpy()
            )
            if model.unordered:
                valid_q = quantiles_at(*model.distribution_knots(hl, sl), METRIC_LEVELS)
                counts["size_order_fsd_inversion"] = ladder_structure(
                    valid_q.cpu().numpy(), ladder, hl[:, 0].clamp_min(0.0).cpu().numpy()
                )["size_order_fsd_inversion"]
        else:
            counts = {}
        metrics.update(name, values, sessions, reference, counts)

    base = suite.models[PROJECTION_BASE]
    base_q, base_u = base.distribution_knots(h, sizes[:, None])
    medians = quantiles_at(base_q, base_u, [0.5])[:, 0, 0].cpu().numpy()
    if len(index):
        base_q_l, base_u_l = base.distribution_knots(hl, sl)
        ladder_medians = quantiles_at(base_q_l, base_u_l, [0.5])[..., 0].cpu().numpy()
    for name, idr in suite.idr.items():
        if idr.smooth:
            q, _ = idr.evaluate(medians, METRIC_LEVELS, np.zeros_like(medians))
            scores = score_quantiles(
                tensor(q, suite.device), tensor(METRIC_LEVELS, suite.device), y
            )
        else:
            atoms, mass = idr.distributions(medians)
            q, u = discrete_knots(
                tensor(np.broadcast_to(atoms, mass.shape).copy(), suite.device),
                tensor(mass, suite.device),
            )
            scores = score_quantiles(q, u, y)
        counts = {}
        if len(index):
            ql, _ = idr.evaluate(
                ladder_medians, METRIC_LEVELS, np.zeros_like(ladder_medians)
            )
            counts = ladder_structure(ql, ladder, hl[:, 0].clamp_min(0.0).cpu().numpy())
        metrics.update(name, scores.cpu().numpy(), sessions, reference, counts)

    inputs = base.projection_input(hl, sl).cpu().numpy() if len(index) else []
    floors = hl[:, 0].clamp_min(0.0).cpu().numpy()
    labels = y[index].cpu().numpy()
    for name, space in zip(PROJECTIONS, ("quantile", "cdf"), strict=True):
        values, ladders_q = [], []
        for i, (raw, candidates, floor) in enumerate(
            zip(inputs, ladder, floors, strict=True)
        ):
            q, u = project_ladder(raw, candidates, floor, space)
            u = np.broadcast_to(u, q.shape)
            values.append(quantile_measure(q[action[i]], u[action[i]], labels[i]))
            ladders_q.append(
                [
                    generalized_inverse_interp(METRIC_LEVELS, uj, qj)
                    for qj, uj in zip(q, u, strict=True)
                ]
            )
        counts = ladder_structure(ladders_q, ladder, floors) if len(index) else {}
        metrics.update(
            name,
            np.asarray(values).reshape(-1, len(SCORE_NAMES)),
            sessions[index],
            reference[index],
            counts,
        )


@torch.inference_mode()
def evaluate_factual(suite, frame, ladders, metrics):
    acked = frame[frame["tau"].notna()]
    batch_size = min(256, suite.options.batch_size)
    for i in range(0, len(acked), batch_size):
        factual_batch(suite, acked.iloc[i : i + batch_size], ladders, metrics)


def _ladder_structure_torch(q, sizes_f64, floors, slow_mask=None):
    n, m, n_levels = q.shape
    inv_row = torch.zeros(n, dtype=torch.int64, device=q.device)
    pair_row = torch.zeros(n, dtype=torch.int64, device=q.device)
    for a in range(m - 1):
        sa = sizes_f64[:, a : a + 1]
        sb = sizes_f64[:, a + 1 :]
        qa = q[:, a : a + 1, :]
        qb = q[:, a + 1 :, :]
        left = sa < sb
        right = sa > sb
        inv_row += (left.unsqueeze(-1) & (qa > qb)).sum(dim=(-2, -1))
        inv_row += (right.unsqueeze(-1) & (qb > qa)).sum(dim=(-2, -1))
        pair_row += (left | right).sum(dim=-1).to(torch.int64) * n_levels
    cross_row = (q.diff(dim=-1) < 0).sum(dim=(-2, -1))
    floor_row = (q < floors[:, None, None]).sum(dim=(-2, -1))
    cross_denom_per = m * (n_levels - 1)
    floor_denom_per = m * n_levels

    def _pack(mask):
        if mask is None:
            cnt = n
            if cnt == 0:
                return {}
            vals = torch.stack(
                (inv_row.sum(), pair_row.sum(), cross_row.sum(), floor_row.sum())
            ).tolist()
        else:
            cnt = int(mask.sum().item())
            if cnt == 0:
                return {}
            vals = torch.stack(
                (
                    inv_row[mask].sum(),
                    pair_row[mask].sum(),
                    cross_row[mask].sum(),
                    floor_row[mask].sum(),
                )
            ).tolist()
        return {
            "size_order_fsd_inversion": (int(vals[0]), int(vals[1])),
            "quantile_crossing": (int(vals[2]), cnt * cross_denom_per),
            "min_rtt_floor_violation": (int(vals[3]), cnt * floor_denom_per),
        }

    if slow_mask is None:
        return _pack(None), None
    return _pack(None), _pack(slow_mask)


def _counts_array_to_dict(totals6):
    return {
        "size_order_fsd_inversion": (int(totals6[0]), int(totals6[1])),
        "quantile_crossing": (int(totals6[2]), int(totals6[3])),
        "min_rtt_floor_violation": (int(totals6[4]), int(totals6[5])),
    }


def _prepare_acked_day(frame, packed_ladders, features, slow_threshold=None):
    acked = frame[frame["tau"].notna()]
    if not len(acked):
        return None
    paired_pos, paired_lidx, paired_act = packed_ladders.pair_frame(acked)
    pos_to_pair = np.full(len(acked), -1, dtype=np.int64)
    if len(paired_pos):
        pos_to_pair[paired_pos] = np.arange(len(paired_pos), dtype=np.int64)
    unique_sids, inv_sids = np.unique(
        acked["session_id"].to_numpy(), return_inverse=True
    )
    slow_mask = (
        acked["delivery_rate"].to_numpy() < slow_threshold
        if slow_threshold is not None
        else None
    )
    return {
        "n": len(acked),
        "h": np.ascontiguousarray(acked[list(features)].to_numpy(dtype=np.float32)),
        "sizes": np.ascontiguousarray(acked["size"].to_numpy(dtype=np.float32)),
        "y": np.ascontiguousarray(acked["tau"].to_numpy(dtype=np.float32)),
        "paired_pos": paired_pos,
        "paired_lidx": paired_lidx,
        "paired_act": paired_act,
        "pos_to_pair": pos_to_pair,
        "unique_sids": unique_sids,
        "inv_sids": inv_sids,
        "slow_mask": slow_mask,
    }


@torch.inference_mode()
def evaluate_factual_fast(
    suite,
    frame,
    ladders,
    metrics,
    slow_metrics=None,
    slow_threshold=None,
    prepaired=None,
):
    packed = pack_ladders(ladders)
    if prepaired is None:
        prepaired = _prepare_acked_day(
            frame,
            packed,
            suite.features,
            slow_threshold=slow_threshold if slow_metrics is not None else None,
        )
    if prepaired is None:
        return
    n_total = prepaired["n"]
    h_all = prepaired["h"]
    sizes_all = prepaired["sizes"]
    y_all = prepaired["y"]
    paired_pos = prepaired["paired_pos"]
    paired_lidx = prepaired["paired_lidx"]
    paired_act = prepaired["paired_act"]
    pos_to_pair = prepaired["pos_to_pair"]
    unique_sids = prepaired["unique_sids"]
    inv_sids = prepaired["inv_sids"]
    slow_mask_all = prepaired["slow_mask"] if slow_metrics is not None else None

    metrics.observed_rows += n_total
    metrics.complete_ladder_rows += len(paired_pos)
    if slow_metrics is not None:
        slow_metrics.observed_rows += int(slow_mask_all.sum())
        slow_metrics.complete_ladder_rows += int(slow_mask_all[paired_pos].sum())

    n_sids = len(unique_sids)
    day_cnt = defaultdict(lambda: np.zeros(n_sids, dtype=np.int64))
    day_sum = defaultdict(lambda: np.zeros(n_sids, dtype=np.float64))
    slow_day_cnt = (
        defaultdict(lambda: np.zeros(n_sids, dtype=np.int64))
        if slow_metrics is not None
        else None
    )
    slow_day_sum = (
        defaultdict(lambda: np.zeros(n_sids, dtype=np.float64))
        if slow_metrics is not None
        else None
    )

    device = suite.device
    batch_size = 16384 if device.type == "cuda" else min(1024, suite.options.batch_size)
    ml_gpu = torch.as_tensor(METRIC_LEVELS, dtype=torch.float32, device=device)
    levels_cache = {}

    def _record(target_metrics, c_map, s_map, name, scores_np, inv_b, ref_np, counts):
        if len(scores_np):
            target_metrics.totals[name] += scores_np.sum(axis=0, dtype=np.float64)
            target_metrics.n[name] += len(scores_np)
            if name != PRIMARY:
                diff = ref_np - scores_np[:, 0]
                c_map[name] += np.bincount(inv_b, minlength=n_sids)
                s_map[name] += np.bincount(inv_b, weights=diff, minlength=n_sids)
        if counts:
            for metric, (bad, eligible) in counts.items():
                target_metrics.structure[name][f"{metric}_count"] += bad
                target_metrics.structure[name][f"{metric}_denominator"] += eligible

    for start in range(0, n_total, batch_size):
        end = min(start + batch_size, n_total)
        b_len = end - start
        h = torch.as_tensor(h_all[start:end], dtype=torch.float32, device=device)
        sizes = torch.as_tensor(sizes_all[start:end], dtype=torch.float32, device=device)
        y = torch.as_tensor(y_all[start:end], dtype=torch.float32, device=device)
        inv_b = inv_sids[start:end]
        slow_b_np = slow_mask_all[start:end] if slow_mask_all is not None else None
        has_slow = bool(slow_b_np is not None and slow_b_np.any())

        bp = pos_to_pair[start:end]
        is_paired = bp >= 0
        loc_idx_np = np.flatnonzero(is_paired)
        unp_idx_np = np.flatnonzero(~is_paired)
        n_paired = len(loc_idx_np)
        n_unp = len(unp_idx_np)

        if n_paired:
            pair_ids = bp[loc_idx_np]
            loc_idx_t = torch.as_tensor(loc_idx_np, dtype=torch.long, device=device)
            hl = h[loc_idx_t]
            sl_np = packed.sizes[paired_lidx[pair_ids]]
            sl_f64 = torch.as_tensor(sl_np, dtype=torch.float64, device=device)
            sl = sl_f64.to(dtype=torch.float32)
            act_t = torch.as_tensor(paired_act[pair_ids], dtype=torch.long, device=device)
            arange_p = torch.arange(n_paired, device=device)
            floors_t = hl[:, 0].clamp_min(0.0)
            slow_p_np = slow_b_np[loc_idx_np] if slow_b_np is not None else None
            slow_p_t = (
                torch.as_tensor(slow_p_np, dtype=torch.bool, device=device)
                if slow_p_np is not None
                else None
            )
            inv_p = inv_b[loc_idx_np]
        else:
            loc_idx_t = hl = sl_np = sl_f64 = sl = act_t = arange_p = floors_t = None
            slow_p_np = slow_p_t = inv_p = None

        if n_unp:
            unp_idx_t = torch.as_tensor(unp_idx_np, dtype=torch.long, device=device)
            hu = h[unp_idx_t]
            su = sizes[unp_idx_t, None]
        else:
            unp_idx_t = hu = su = None

        reference_np = None
        reference_slow_np = None
        base_medians_t = None
        base_ladder_medians_t = None
        proj_inputs_t = None

        for name, model in suite.models.items():
            if name == PROJECTION_BASE:
                if n_paired:
                    q_raw_l = model.quantile_knots(hl, sl)
                    proj_inputs_t = 0.5 * (q_raw_l[..., :-1] + q_raw_l[..., 1:])
                    atoms_l = proj_inputs_t.sort(-1).values
                    base_q_l, base_u_l = discrete_knots(
                        atoms_l, torch.full_like(atoms_l, 1.0 / atoms_l.size(-1))
                    )
                    base_ladder_medians_t = quantiles_at(base_q_l, base_u_l, [0.5])[..., 0]
                    counts_f, counts_s = _ladder_structure_torch(
                        q_raw_l, sl_f64, floors_t, slow_p_t
                    )
                    valid_q = quantiles_at(base_q_l, base_u_l, ml_gpu)
                    fsd_f, fsd_s = _ladder_structure_torch(
                        valid_q, sl_f64, floors_t, slow_p_t
                    )
                    counts_f["size_order_fsd_inversion"] = fsd_f[
                        "size_order_fsd_inversion"
                    ]
                    if counts_s is not None and fsd_s:
                        counts_s["size_order_fsd_inversion"] = fsd_s[
                            "size_order_fsd_inversion"
                        ]
                    q_f_p = base_q_l[arange_p, act_t]
                    u_f_p = base_u_l[arange_p, act_t]
                    med_p = base_ladder_medians_t[arange_p, act_t]
                else:
                    counts_f, counts_s = {}, ({} if slow_metrics is not None else None)
                    q_f_p = u_f_p = med_p = None
                if n_unp:
                    q_f_u, u_f_u = model.distribution_knots(hu, su)
                    q_f_u, u_f_u = q_f_u[:, 0], u_f_u[:, 0]
                    med_u = quantiles_at(q_f_u, u_f_u, [0.5])[:, 0]
                else:
                    q_f_u = u_f_u = med_u = None
                if n_unp == 0:
                    scores_t = score_quantiles(q_f_p, u_f_p, y)
                    base_medians_t = med_p
                elif n_paired == 0:
                    scores_t = score_quantiles(q_f_u, u_f_u, y)
                    base_medians_t = med_u
                else:
                    q_f = torch.empty((b_len, q_f_p.size(-1)), dtype=q_f_p.dtype, device=device)
                    u_f = torch.empty((b_len, u_f_p.size(-1)), dtype=u_f_p.dtype, device=device)
                    q_f[loc_idx_t] = q_f_p
                    q_f[unp_idx_t] = q_f_u
                    u_f[loc_idx_t] = u_f_p
                    u_f[unp_idx_t] = u_f_u
                    scores_t = score_quantiles(q_f, u_f, y)
                    base_medians_t = torch.empty(b_len, dtype=med_p.dtype, device=device)
                    base_medians_t[loc_idx_t] = med_p
                    base_medians_t[unp_idx_t] = med_u
            elif model.unordered:
                if n_paired:
                    q_raw_l = model.quantile_knots(hl, sl)
                    q_sorted_l = q_raw_l.sort(-1).values
                    counts_f, counts_s = _ladder_structure_torch(
                        q_raw_l, sl_f64, floors_t, slow_p_t
                    )
                    valid_q = quantiles_at(q_sorted_l, model.levels, ml_gpu)
                    fsd_f, fsd_s = _ladder_structure_torch(
                        valid_q, sl_f64, floors_t, slow_p_t
                    )
                    counts_f["size_order_fsd_inversion"] = fsd_f[
                        "size_order_fsd_inversion"
                    ]
                    if counts_s is not None and fsd_s:
                        counts_s["size_order_fsd_inversion"] = fsd_s[
                            "size_order_fsd_inversion"
                        ]
                    q_f_p = q_sorted_l[arange_p, act_t]
                else:
                    counts_f, counts_s = {}, ({} if slow_metrics is not None else None)
                    q_f_p = None
                if n_unp:
                    q_f_u, _ = model.distribution_knots(hu, su)
                    q_f_u = q_f_u[:, 0]
                else:
                    q_f_u = None
                if n_unp == 0:
                    scores_t = score_quantiles(q_f_p, model.levels, y)
                elif n_paired == 0:
                    scores_t = score_quantiles(q_f_u, model.levels, y)
                else:
                    q_f = torch.empty((b_len, q_f_p.size(-1)), dtype=q_f_p.dtype, device=device)
                    q_f[loc_idx_t] = q_f_p
                    q_f[unp_idx_t] = q_f_u
                    scores_t = score_quantiles(q_f, model.levels, y)
            else:
                if n_paired:
                    q_dist_l, levels_l = model.distribution_knots(hl, sl)
                    q_ladder = quantiles_at(q_dist_l, levels_l, ml_gpu)
                    counts_f, counts_s = _ladder_structure_torch(
                        q_ladder, sl_f64, floors_t, slow_p_t
                    )
                    q_f_p = q_dist_l[arange_p, act_t]
                    u_f_p = (
                        levels_l[arange_p, act_t] if levels_l.ndim == 3 else levels_l
                    )
                else:
                    counts_f, counts_s = {}, ({} if slow_metrics is not None else None)
                    q_f_p = u_f_p = None
                if n_unp:
                    q_f_u, u_f_u = model.distribution_knots(hu, su)
                    q_f_u = q_f_u[:, 0]
                    u_f_u = u_f_u[:, 0] if u_f_u.ndim == 3 else u_f_u
                else:
                    q_f_u = u_f_u = None
                if n_unp == 0:
                    scores_t = score_quantiles(q_f_p, u_f_p, y)
                elif n_paired == 0:
                    scores_t = score_quantiles(q_f_u, u_f_u, y)
                else:
                    q_f = torch.empty((b_len, q_f_p.size(-1)), dtype=q_f_p.dtype, device=device)
                    q_f[loc_idx_t] = q_f_p
                    q_f[unp_idx_t] = q_f_u
                    if u_f_p.ndim == 1:
                        u_f = u_f_p
                    else:
                        u_f = torch.empty(
                            (b_len, u_f_p.size(-1)), dtype=u_f_p.dtype, device=device
                        )
                        u_f[loc_idx_t] = u_f_p
                        u_f[unp_idx_t] = u_f_u
                    scores_t = score_quantiles(q_f, u_f, y)

            scores_np = scores_t.cpu().numpy()
            if name == PRIMARY:
                reference_np = scores_np[:, 0]
                if has_slow:
                    reference_slow_np = reference_np[slow_b_np]
            _record(
                metrics, day_cnt, day_sum, name, scores_np, inv_b, reference_np, counts_f
            )
            if has_slow:
                _record(
                    slow_metrics,
                    slow_day_cnt,
                    slow_day_sum,
                    name,
                    scores_np[slow_b_np],
                    inv_b[slow_b_np],
                    reference_slow_np,
                    counts_s,
                )

        for name, idr in suite.idr.items():
            scores_tab, q_table_f32, q_table_f64, disc_q, disc_u = idr.device_tables(
                METRIC_LEVELS, device
            )
            idx_t = (
                torch.searchsorted(scores_tab, base_medians_t.double(), right=True) - 1
            ).clamp_min(0)
            if idr.smooth:
                scores_t = score_quantiles(q_table_f32[idx_t], ml_gpu, y)
            else:
                scores_t = score_quantiles(disc_q[idx_t], disc_u[idx_t], y)
            if n_paired:
                lidx_t = (
                    torch.searchsorted(
                        scores_tab, base_ladder_medians_t.double(), right=True
                    )
                    - 1
                ).clamp_min(0)
                counts_f, counts_s = _ladder_structure_torch(
                    q_table_f64[lidx_t], sl_f64, floors_t.double(), slow_p_t
                )
            else:
                counts_f, counts_s = {}, ({} if slow_metrics is not None else None)
            scores_np = scores_t.cpu().numpy()
            _record(
                metrics, day_cnt, day_sum, name, scores_np, inv_b, reference_np, counts_f
            )
            if has_slow:
                _record(
                    slow_metrics,
                    slow_day_cnt,
                    slow_day_sum,
                    name,
                    scores_np[slow_b_np],
                    inv_b[slow_b_np],
                    reference_slow_np,
                    counts_s,
                )

        if n_paired:
            ref_p_np = reference_np[loc_idx_np]
            has_slow_p = bool(slow_p_np is not None and slow_p_np.any())
            for name, space in zip(PROJECTIONS, ("quantile", "cdf"), strict=True):
                fast = project_eval_fast(
                    proj_inputs_t,
                    sl_f64,
                    floors_t,
                    act_t,
                    y[loc_idx_t],
                    METRIC_LEVELS,
                    space,
                    levels_cache=levels_cache,
                )
                if fast is not None:
                    scores_p_np, counts_p_np = fast
                    counts_f = _counts_array_to_dict(counts_p_np.sum(axis=0, dtype=np.int64))
                    counts_s = (
                        _counts_array_to_dict(
                            counts_p_np[slow_p_np].sum(axis=0, dtype=np.int64)
                        )
                        if has_slow_p
                        else {}
                    )
                else:
                    inputs_cpu = proj_inputs_t.cpu().numpy()
                    floors_cpu = floors_t.cpu().numpy()
                    labels_cpu = y[loc_idx_t].cpu().numpy()
                    act_cpu = paired_act[pair_ids]
                    values, ladders_q = [], []
                    for i, (raw, candidates, floor) in enumerate(
                        zip(inputs_cpu, sl_np, floors_cpu, strict=True)
                    ):
                        q, u = project_ladder(raw, candidates, floor, space)
                        u = np.broadcast_to(u, q.shape)
                        values.append(
                            quantile_measure(q[act_cpu[i]], u[act_cpu[i]], labels_cpu[i])
                        )
                        ladders_q.append(
                            [
                                generalized_inverse_interp(METRIC_LEVELS, uj, qj)
                                for qj, uj in zip(q, u, strict=True)
                            ]
                        )
                    scores_p_np = np.asarray(values).reshape(-1, len(SCORE_NAMES))
                    counts_f = ladder_structure(ladders_q, sl_np, floors_cpu)
                    counts_s = (
                        ladder_structure(
                            np.asarray(ladders_q)[slow_p_np],
                            sl_np[slow_p_np],
                            floors_cpu[slow_p_np],
                        )
                        if has_slow_p
                        else {}
                    )
                _record(
                    metrics,
                    day_cnt,
                    day_sum,
                    name,
                    scores_p_np,
                    inv_p,
                    ref_p_np,
                    counts_f,
                )
                if has_slow_p:
                    _record(
                        slow_metrics,
                        slow_day_cnt,
                        slow_day_sum,
                        name,
                        scores_p_np[slow_p_np],
                        inv_p[slow_p_np],
                        ref_p_np[slow_p_np],
                        counts_s,
                    )

    for name, c_arr in day_cnt.items():
        nz = np.flatnonzero(c_arr)
        if len(nz):
            s_arr = day_sum[name]
            merge_clusters(
                metrics.differences[name],
                {unique_sids[i]: (int(c_arr[i]), float(s_arr[i])) for i in nz},
            )
    if slow_metrics is not None:
        for name, c_arr in slow_day_cnt.items():
            nz = np.flatnonzero(c_arr)
            if len(nz):
                s_arr = slow_day_sum[name]
                merge_clusters(
                    slow_metrics.differences[name],
                    {unique_sids[i]: (int(c_arr[i]), float(s_arr[i])) for i in nz},
                )


def policy_risks(model, h, ladder, deadline):
    return model.inference_ladder(h, ladder, deadline)[1].cpu().numpy()


@torch.inference_mode()
def ips_day(suite, frame, ladders, policy, synthetic=False):
    diagnostics = Counter(total_sends=len(frame))
    estimators = {name: IPS() for name in POLICY_MODELS}
    pairs = pair_contexts(frame, ladders)
    diagnostics["incomplete_or_size_mismatch"] = len(frame) - len(pairs)
    for label, (_, sizes, quality), selected in pairs:
        row = frame.loc[label]
        buffer = max(0.0, row["buffer"])
        try:
            p, greedy = epsilon_greedy_propensities(
                sizes,
                quality,
                row["buffer"],
                policy.epsilon,
                None if synthetic else row["video_ts"],
            )
        except ValueError:
            diagnostics["logger_invalid_candidate"] += 1
            continue
        if not synthetic and p.min() < policy.propensity_floor:
            diagnostics["non_exploration_ts"] += 1
            diagnostics["non_exploration_action_mismatch"] += int(selected != greedy)
            continue
        if synthetic:
            p = np.full(10, 0.1)
        h = tensor(
            row[list(suite.features)].to_numpy(dtype=float)[None, :], suite.device
        )
        s = tensor(sizes[None, :], suite.device)
        b = tensor([[buffer]], suite.device)
        for name in POLICY_MODELS:
            model = suite.models[name]
            risk = policy_risks(model, h, s, b)[0]
            action, _ = select_action(sizes, quality, risk, policy.alpha_stall)
            estimators[name].update(
                p,
                np.eye(10)[action],
                selected,
                row["tau"],
                buffer,
                policy.propensity_floor,
            )
    return {
        "diagnostics": dict(diagnostics),
        "estimators": {name: est.summary() for name, est in estimators.items()},
        "logger": "synthetic uniform logger"
        if synthetic
        else {
            "puffer_commit": PUFFER_IPS_COMMIT,
            "bba_commit": BBA_SOURCE,
            "expt_id": 2223,
            "scope": "ten-format, positive-support exploration timestamps; p=0.1 conditional on replayed ts flag",
        },
    }


@torch.inference_mode()
def replay_day(suite, frame, ladders, policy, states, reports):
    if "buffer" not in frame or "buffer" not in suite.features:
        return
    acked = frame[frame["tau"].notna()]
    pairs = {label: (ladder, i) for label, ladder, i in pair_contexts(acked, ladders)}
    field_index = {key: i for i, key in enumerate(suite.features)}
    for row in acked.itertuples():
        if row.Index not in pairs:
            continue
        (_, sizes, quality), _ = pairs[row.Index]
        raw_state = np.array(
            [getattr(row, key) for key in suite.features], dtype=np.float32
        )
        size_tensor = tensor(sizes[None, :], suite.device)
        for name, report in reports.items():
            key = (name, row.session_id, row.channel, row.index)
            previous = states.get(key)
            if previous is None or row.video_ts != previous[0] + VIDEO_STEP:
                buffer, cumulative, prev_tau, prev_size = (
                    max(0.0, row.buffer),
                    row.cum_rebuf,
                    0.0,
                    0.0,
                )
                valid = 0.0
            else:
                _, buffer, cumulative, prev_tau, prev_size = previous
                valid = 1.0
            h = raw_state.copy()
            lag = (
                prev_tau,
                prev_size,
                prev_size / max(row.delivery_rate, 1e-6),
                prev_size / max(row.cwnd, 1e-6),
                valid,
            )
            for field_name, value in zip(
                ("buffer", "cum_rebuf", *LAG_FIELDS),
                (buffer, cumulative, *lag),
                strict=True,
            ):
                h[field_index[field_name]] = value
            h = tensor(h[None, :], suite.device)
            b = tensor([[buffer]], suite.device)
            risk = policy_risks(suite.models[name], h, size_tensor, b)[0]
            next_buffer, stall, tau, selected = report.update(
                sizes, quality, risk, buffer, row.min_rtt, row.tau, row.size, policy
            )
            states[key] = (row.video_ts, next_buffer, cumulative + stall, tau, selected)


@torch.inference_mode()
def ips_day_fast(suite, frame, ladders, policy, synthetic=False, prepaired=None):
    if synthetic:
        return ips_day(suite, frame, ladders, policy, synthetic=True)
    diagnostics = Counter(total_sends=len(frame))
    estimators = {name: IPS() for name in POLICY_MODELS}
    packed = pack_ladders(ladders)
    if prepaired is None:
        paired_pos, paired_lidx, paired_act = packed.pair_frame(frame)
    else:
        paired_pos, paired_lidx, paired_act = prepaired
    diagnostics["incomplete_or_size_mismatch"] = len(frame) - len(paired_pos)
    if len(paired_pos):
        sizes = packed.sizes[paired_lidx]
        quality = packed.ssims[paired_lidx]
        sizes_mb = sizes / 1e6
        valid_cand = ~(
            (np.abs(sizes_mb - 3.0) < 1e-6) & (np.abs(quality - 0.85) < 1e-6)
        )
        row_valid = valid_cand.all(axis=1)
        n_invalid = int((~row_valid).sum())
        if n_invalid:
            diagnostics["logger_invalid_candidate"] += n_invalid
        if row_valid.any():
            v_pos = paired_pos[row_valid]
            v_sizes = sizes[row_valid]
            v_sizes_mb = sizes_mb[row_valid]
            v_qual = quality[row_valid]
            v_sel = paired_act[row_valid]
            v_buf_raw = frame["buffer"].to_numpy(dtype=np.float64)[v_pos]
            v_vts = frame["video_ts"].to_numpy(dtype=np.int64)[v_pos]
            v_tau = frame["tau"].to_numpy(dtype=np.float64)[v_pos]

            lo = v_sizes_mb.argmin(axis=1)
            hi = v_sizes_mb.argmax(axis=1)
            idx_v = np.arange(len(v_pos))
            s_lo = v_sizes_mb[idx_v, lo]
            s_hi = v_sizes_mb[idx_v, hi]
            budget = s_lo + ((v_buf_raw - 3.0) / 10.5) * (s_hi - s_lo)
            mid_greedy = np.where(
                v_sizes_mb <= budget[:, None], v_qual, -np.inf
            ).argmax(axis=1)
            greedy = np.where(
                v_buf_raw < 3.0, lo, np.where(v_buf_raw >= 13.5, hi, mid_greedy)
            )

            uniq_vts, inv_vts = np.unique(v_vts, return_inverse=True)
            explore_flags = np.fromiter(
                (
                    np.random.default_rng(int(ts)).random() < policy.epsilon
                    for ts in uniq_vts
                ),
                dtype=bool,
                count=len(uniq_vts),
            )
            is_explore = explore_flags[inv_vts]
            non_exp = ~is_explore
            n_non_exp = int(non_exp.sum())
            if n_non_exp:
                diagnostics["non_exploration_ts"] += n_non_exp
                diagnostics["non_exploration_action_mismatch"] += int(
                    (v_sel[non_exp] != greedy[non_exp]).sum()
                )
            if is_explore.any():
                exp_pos = v_pos[is_explore]
                exp_sizes = v_sizes[is_explore]
                exp_qual = v_qual[is_explore]
                exp_sel = v_sel[is_explore]
                exp_buf = np.maximum(0.0, v_buf_raw[is_explore])
                exp_tau = v_tau[is_explore]
                exp_h = np.ascontiguousarray(
                    frame.iloc[exp_pos][list(suite.features)].to_numpy(dtype=np.float32)
                )
                p_uniform = np.full(10, 0.1)
                batch_size = 16384 if suite.device.type == "cuda" else 1024
                for name in POLICY_MODELS:
                    model = suite.models[name]
                    est = estimators[name]
                    for start in range(0, len(exp_pos), batch_size):
                        end = min(start + batch_size, len(exp_pos))
                        hb = torch.as_tensor(
                            exp_h[start:end], dtype=torch.float32, device=suite.device
                        )
                        sb = torch.as_tensor(
                            exp_sizes[start:end],
                            dtype=torch.float32,
                            device=suite.device,
                        )
                        bb = torch.as_tensor(
                            exp_buf[start:end, None],
                            dtype=torch.float32,
                            device=suite.device,
                        )
                        risks = policy_risks(model, hb, sb, bb)
                        allowed = risks <= policy.alpha_stall
                        has_allowed = allowed.any(axis=1)
                        best_allowed = np.where(
                            allowed, exp_qual[start:end], -np.inf
                        ).argmax(axis=1)
                        smallest = exp_sizes[start:end].argmin(axis=1)
                        actions = np.where(has_allowed, best_allowed, smallest)
                        for i, act in enumerate(actions):
                            est.update(
                                p_uniform,
                                np.eye(10)[int(act)],
                                int(exp_sel[start + i]),
                                float(exp_tau[start + i]),
                                float(exp_buf[start + i]),
                                policy.propensity_floor,
                            )
    return {
        "diagnostics": dict(diagnostics),
        "estimators": {name: est.summary() for name, est in estimators.items()},
        "logger": {
            "puffer_commit": PUFFER_IPS_COMMIT,
            "bba_commit": BBA_SOURCE,
            "expt_id": 2223,
            "scope": "ten-format, positive-support exploration timestamps; p=0.1 conditional on replayed ts flag",
        },
    }


def _prepare_replay_day(frame, packed_ladders, features):
    if "buffer" not in frame or "buffer" not in features:
        return None
    acked = frame[frame["tau"].notna()]
    if not len(acked):
        return None
    paired_pos, paired_lidx, _ = packed_ladders.pair_frame(acked)
    if not len(paired_pos):
        return None
    sub = acked.iloc[paired_pos]
    sids = sub["session_id"].to_numpy()
    chs = sub["channel"].to_numpy()
    idxs = sub["index"].to_numpy()
    vts = sub["video_ts"].to_numpy(dtype=np.int64)
    stream_keys = pd.MultiIndex.from_arrays([sids, chs, idxs])
    codes, uniques = pd.factorize(stream_keys, sort=False)
    order = np.argsort(codes, kind="mergesort")

    o_codes = codes[order]
    o_vts = vts[order]
    n_rows = len(order)
    same_stream = np.zeros(n_rows, dtype=bool)
    same_stream[1:] = o_codes[1:] == o_codes[:-1]
    is_contig = same_stream.copy()
    is_contig[1:] &= o_vts[1:] == (o_vts[:-1] + VIDEO_STEP)

    run_starts = np.flatnonzero(~is_contig)
    n_runs = len(run_starts)
    run_ends = np.empty(n_runs, dtype=np.int64)
    run_ends[:-1] = run_starts[1:]
    run_ends[-1] = n_rows
    run_lens = run_ends - run_starts

    # Sort runs by descending length so active runs at step t are always [0:active_t]
    run_order = np.argsort(-run_lens, kind="mergesort")
    s_starts = run_starts[run_order]
    s_lens = run_lens[run_order]
    max_step = int(s_lens[0])

    # Identify which sorted runs are first/last in their original stream
    is_stream_first_orig = ~same_stream[run_starts]
    is_stream_last_orig = np.ones(n_runs, dtype=bool)
    is_stream_last_orig[:-1] = ~same_stream[run_starts[1:]]
    is_stream_first = is_stream_first_orig[run_order]
    is_stream_last = is_stream_last_orig[run_order]

    stream_codes_sorted = o_codes[s_starts]
    first_run_indices = np.flatnonzero(is_stream_first)
    last_run_indices = np.flatnonzero(is_stream_last)
    stream_tuples = list(uniques)

    # Pre-index rows for each step t: for each t, row_indices_by_step[t] gives
    # indices into `sub` (ordered 0..n_active-1 matching sorted runs)
    counts_by_step = np.zeros(max_step, dtype=np.int64)
    # Since s_lens is non-increasing, active count at step t is count(s_lens > t)
    # Compute via searchsorted on reversed s_lens
    rev_lens = s_lens[::-1]
    step_active = n_runs - np.searchsorted(rev_lens, np.arange(max_step), side="right")

    raw_state = np.ascontiguousarray(sub[list(features)].to_numpy(dtype=np.float32))
    row_sizes = packed_ladders.sizes[paired_lidx]
    row_quals = packed_ladders.ssims[paired_lidx]
    row_buf = np.maximum(0.0, sub["buffer"].to_numpy(dtype=np.float64))
    row_cum = sub["cum_rebuf"].to_numpy(dtype=np.float64)
    row_dr = np.maximum(sub["delivery_rate"].to_numpy(dtype=np.float64), 1e-6)
    row_cwnd = np.maximum(sub["cwnd"].to_numpy(dtype=np.float64), 1e-6)
    row_min_rtt = np.maximum(0.0, sub["min_rtt"].to_numpy(dtype=np.float64))
    row_tau = sub["tau"].to_numpy(dtype=np.float64)
    row_logged_size = sub["size"].to_numpy(dtype=np.float64)

    return {
        "order": order,
        "s_starts": s_starts,
        "s_lens": s_lens,
        "max_step": max_step,
        "step_active": step_active,
        "n_runs": n_runs,
        "stream_codes_sorted": stream_codes_sorted,
        "first_run_indices": first_run_indices,
        "last_run_indices": last_run_indices,
        "stream_tuples": stream_tuples,
        "vts": vts,
        "raw_state": raw_state,
        "row_sizes": row_sizes,
        "row_quals": row_quals,
        "row_buf": row_buf,
        "row_cum": row_cum,
        "row_dr": row_dr,
        "row_cwnd": row_cwnd,
        "row_min_rtt": row_min_rtt,
        "row_tau": row_tau,
        "row_logged_size": row_logged_size,
        "counts_by_step": counts_by_step,
    }


@torch.inference_mode()
def replay_day_batched(suite, frame, ladders, policy, states, reports, prepared=None):
    if "buffer" not in frame or "buffer" not in suite.features:
        return
    if prepared is None:
        prepared = _prepare_replay_day(frame, pack_ladders(ladders), suite.features)
    if prepared is None:
        return

    order = prepared["order"]
    s_starts = prepared["s_starts"]
    s_lens = prepared["s_lens"]
    max_step = prepared["max_step"]
    step_active = prepared["step_active"]
    n_runs = prepared["n_runs"]
    stream_codes_sorted = prepared["stream_codes_sorted"]
    first_run_indices = prepared["first_run_indices"]
    last_run_indices = prepared["last_run_indices"]
    stream_tuples = prepared["stream_tuples"]
    vts = prepared["vts"]
    raw_state = prepared["raw_state"]
    row_sizes = prepared["row_sizes"]
    row_quals = prepared["row_quals"]
    row_buf = prepared["row_buf"]
    row_cum = prepared["row_cum"]
    row_dr = prepared["row_dr"]
    row_cwnd = prepared["row_cwnd"]
    row_min_rtt = prepared["row_min_rtt"]
    row_tau = prepared["row_tau"]
    row_logged_size = prepared["row_logged_size"]

    field_index = {key: i for i, key in enumerate(suite.features)}
    i_buf = field_index["buffer"]
    i_cum = field_index["cum_rebuf"]
    i_ltau = field_index["lagged_tau_1"]
    i_lsize = field_index["lagged_size_1"]
    i_ldr = field_index["lagged_size_over_dr"]
    i_lcwnd = field_index["lagged_size_over_cwnd"]
    i_lval = field_index["lagged_valid"]

    first_row_idx = order[s_starts]
    last_row_idx = order[s_starts + s_lens - 1]
    batch_limit = 32768 if suite.device.type == "cuda" else 2048

    for name, report in reports.items():
        model = suite.models[name]
        buf = row_buf[first_row_idx].copy()
        cum = row_cum[first_row_idx].copy()
        prev_tau = np.zeros(n_runs, dtype=np.float64)
        prev_size = np.zeros(n_runs, dtype=np.float64)
        valid = np.zeros(n_runs, dtype=np.float64)

        for r in first_run_indices:
            sid, ch, idx_val = stream_tuples[int(stream_codes_sorted[r])]
            previous = states.get((name, sid, ch, idx_val))
            if (
                previous is not None
                and int(vts[first_row_idx[r]]) == previous[0] + VIDEO_STEP
            ):
                buf[r] = previous[1]
                cum[r] = previous[2]
                prev_tau[r] = previous[3]
                prev_size[r] = previous[4]
                valid[r] = 1.0

        for step in range(max_step):
            active = int(step_active[step])
            sub_idx = order[s_starts[:active] + step]
            for start in range(0, active, batch_limit):
                end = min(start + batch_limit, active)
                sl_idx = sub_idx[start:end]
                h_np = raw_state[sl_idx].copy()
                b_cur = buf[start:end]
                c_cur = cum[start:end]
                pt_cur = prev_tau[start:end]
                ps_cur = prev_size[start:end]
                v_cur = valid[start:end]
                h_np[:, i_buf] = b_cur
                h_np[:, i_cum] = c_cur
                h_np[:, i_ltau] = pt_cur
                h_np[:, i_lsize] = ps_cur
                h_np[:, i_ldr] = ps_cur / row_dr[sl_idx]
                h_np[:, i_lcwnd] = ps_cur / row_cwnd[sl_idx]
                h_np[:, i_lval] = v_cur

                sz_b = row_sizes[sl_idx]
                q_b = row_quals[sl_idx]
                h_t = torch.as_tensor(h_np, dtype=torch.float32, device=suite.device)
                s_t = torch.as_tensor(sz_b, dtype=torch.float32, device=suite.device)
                b_t = torch.as_tensor(
                    b_cur[:, None], dtype=torch.float32, device=suite.device
                )
                risks = policy_risks(model, h_t, s_t, b_t)

                allowed = risks <= policy.alpha_stall
                has_allowed = allowed.any(axis=1)
                best_allowed = np.where(allowed, q_b, -np.inf).argmax(axis=1)
                smallest = sz_b.argmin(axis=1)
                action = np.where(has_allowed, best_allowed, smallest)
                fallback = ~has_allowed

                ar = np.arange(end - start)
                sel_size = sz_b[ar, action]
                sel_qual = q_b[ar, action]
                floor_b = row_min_rtt[sl_idx]
                pred_dur = floor_b + (sel_size / row_logged_size[sl_idx]) * np.maximum(
                    row_tau[sl_idx] - floor_b, 0.0
                )
                stall = np.maximum(0.0, pred_dur - b_cur)

                inv, elig = byte_paradox_counts(sz_b, risks)
                report.decisions += end - start
                report.fallbacks += int(fallback.sum())
                report.stall_seconds += float(stall.sum())
                report.play_seconds += policy.chunk_seconds * (end - start)
                report.quality_total += float(sel_qual.sum())
                report.inversions += inv
                report.eligible_pairs += elig

                buf[start:end] = (
                    np.maximum(0.0, b_cur - pred_dur) + policy.chunk_seconds
                )
                cum[start:end] = c_cur + stall
                prev_tau[start:end] = pred_dur
                prev_size[start:end] = sel_size
                valid[start:end] = 1.0

        for r in last_run_indices:
            sid, ch, idx_val = stream_tuples[int(stream_codes_sorted[r])]
            states[(name, sid, ch, idx_val)] = (
                int(vts[last_row_idx[r]]),
                float(buf[r]),
                float(cum[r]),
                float(prev_tau[r]),
                float(prev_size[r]),
            )


def latency_suite(suite, frame, ladders, config):
    packed = pack_ladders(ladders)
    paired_pos, paired_lidx, _ = packed.pair_frame(frame)
    if not len(paired_pos):
        return {}
    row = frame.iloc[int(paired_pos[0])]
    sizes = packed.sizes[int(paired_lidx[0])]
    state = tensor(
        row[list(suite.features)].to_numpy(dtype=float)[None, :], suite.device
    )
    ladder = tensor(sizes[None, :], suite.device)
    deadline = tensor([[max(0.0, row["buffer"])]], suite.device)
    return {
        name: latency_benchmark(
            suite.models[name], state, ladder, deadline, config.latency
        )
        for name in LATENCY_MODELS
    }


def collect_table_one(metrics, bootstrap, seed):
    output = {name: value.summary(bootstrap, seed) for name, value in metrics.items()}
    tests = {}
    for regime, row in output.items():
        for model, result in row["models"].items():
            if "paired_primary_minus_comparator" in result:
                tests[(regime, model)] = result["paired_primary_minus_comparator"][
                    "p_value"
                ]
    for (regime, model), adjusted in holm(tests).items():
        result = output[regime]["models"][model]["paired_primary_minus_comparator"]
        result["holm_p_value"] = adjusted
    return output


def ablation_table(table):
    return {
        regime: {
            name: row["models"][name]
            for name in (PRIMARY, *ABLATIONS)
            if name in row["models"]
        }
        for regime, row in table.items()
    }


def aggregate_gates(audits, latency, table, config):
    count = sum(row["matched"] for row in audits.values())
    floor = rate_pct(sum(row["tau_below_min_rtt"] for row in audits.values()), count)
    decision_p95 = [v[PRIMARY]["p95_ms"] for v in latency.values() if PRIMARY in v]
    grouped = defaultdict(list)
    for regime, output in table.items():
        group = regime[:2]
        rows = output["models"]
        if "CRPS" in rows.get(PRIMARY, {}) and "CRPS" in rows.get(
            "Convex-ReLU-Mono", {}
        ):
            grouped[group].append(
                tuple(
                    rows[PRIMARY][score] - rows["Convex-ReLU-Mono"][score]
                    for score in ("CRPS", "pinball_q95")
                )
            )
    contrasts = {key: tuple(np.min(values, axis=0)) for key, values in grouped.items()}
    slow_contrasts = {
        name: rows["models"]
        .get("Convex-ReLU-Mono", {})
        .get("paired_primary_minus_comparator")
        for name, rows in table.items()
        if name.startswith("R4")
    }
    return stop_gates(
        floor, max(decision_p95, default=None), contrasts, config.prereg, config.latency
    ) | {
        "empirical_floor_violation_pct": floor,
        "slow_path_primary_vs_convex": slow_contrasts,
        "convex_pivot_contrasts": contrasts,
    }


def synthetic_run(config, seeds, device):
    start = perf_counter()
    tables = []
    features = config.split.features(FULL)
    for seed in seeds:
        torch.manual_seed(seed)
        suite = FittedSuite(
            features,
            config,
            device,
            FitOptions(epochs=1, batch_size=128, auxiliary_rows_per_day=128, seed=seed),
        )
        train, _ = synthetic_stream(seed=seed, sessions=9, chunks=8)
        val, _ = synthetic_stream("2025-06-08", seed + 1, sessions=5, chunks=8)
        blind, ladders = synthetic_stream("2025-06-10", seed + 2, sessions=4, chunks=8)
        ips, ips_ladders = synthetic_stream(
            "2025-06-17", seed + 3, sessions=4, chunks=8
        )
        assigner = CohortAssigner()
        processed, audits = {}, {}
        for role, raw in zip(COHORTS, (train, val, blind, ips), strict=True):
            masks = {key: np.full(len(raw), key == role) for key in COHORTS}
            assigned = assigner.assign(raw["session_id"], raw["sent_time_ns"], masks)
            processed[role] = CausalFeatures().transform(
                raw[assigned[role]], FULL, config.split
            )
            audits[role] = audit_day(raw, config.split.slow_threshold)
        assigner.assert_disjoint()
        suite.train_day(processed["train"], collect=True)
        suite.collect(processed["val"], "val")
        suite.calibrate()
        blind, ladders = processed["blind_test"], complete_ladders(ladders)
        factual = defaultdict(SliceMetrics)
        for name, part in (
            ("R1", blind.iloc[:8]),
            ("R2", blind.iloc[8:16]),
            ("R3", blind.iloc[16:]),
            ("R4", blind[blind["delivery_rate"] < config.split.slow_threshold]),
        ):
            evaluate_factual(suite, part, ladders, factual[name])
        table_one = collect_table_one(factual, config.prereg.bootstrap, seed)
        replay = {name: Replay() for name in POLICY_MODELS}
        replay_day(suite, blind, ladders, config.policy, {}, replay)
        latency = {"synthetic": latency_suite(suite, blind, ladders, config)}
        gates = aggregate_gates(audits, latency, table_one, config)
        tables.append(
            {
                "seed": seed,
                "entry_audit": audits,
                "table_1": table_one,
                "table_2_ablations": ablation_table(table_one),
                "table_3": {
                    "L2": ips_day(
                        suite,
                        processed["ips_eval"],
                        complete_ladders(ips_ladders),
                        config.policy,
                        synthetic=True,
                    ),
                    "L3": {name: report.summary() for name, report in replay.items()},
                    "latency": latency,
                },
                "gates": gates,
            }
        )
    return {
        "mode": "dry_run_synthetic",
        "evidence": "synthetic smoke fixtures",
        "seeds": list(seeds),
        "config": config.wandb_config(),
        "comparators": list(COMPARATORS),
        "ablations": list(ABLATIONS),
        "runs": tables,
        "table_2_known_law": known_law_audit(),
        "elapsed_seconds": perf_counter() - start,
    }


def train_real(data, config, device, options, checkpoint_root, log):
    torch.manual_seed(options.seed)
    suites = {
        name: FittedSuite(config.split.features(track.schema), config, device, options)
        for name, track in data.tracks.items()
    }
    validation = {}
    for epoch in range(options.epochs):
        collect = epoch == options.epochs - 1
        cohorts = {"train", "val"} if collect else {"train"}
        for track, cohort, frame, _ in data.batches(cohorts):
            suite = suites[track]
            if cohort == "val":
                suite.collect(frame, cohort)
            else:
                losses = suite.train_day(frame, collect)
                log(
                    {f"{track}/train/{name}": loss for name, loss in losses.items()}
                    | {
                        "epoch": epoch + 1,
                        "seed": options.seed,
                        "day": frame["day"].iloc[0],
                    }
                )
    for name, suite in suites.items():
        suite.calibrate()
        save_checkpoint(
            checkpoint_uri(checkpoint_root, name, options.seed),
            suite.checkpoint(config, name),
        )
        validation[name] = {
            "checkpoint": checkpoint_uri(checkpoint_root, name, options.seed)
        }
    return validation


def checkpoint_uri(root, track, seed):
    return f"{root.rstrip('/')}/{track}/seed-{seed}.pt"


def evaluate_real_seeds(data, config, device, seeds, checkpoint_root, pooled):
    t_start = perf_counter()
    suites_by_seed = {}
    for seed in seeds:
        options = FitOptions(seed=seed)
        suites = {
            name: FittedSuite(
                config.split.features(track.schema), config, device, options
            )
            for name, track in data.tracks.items()
        }
        for name, suite in suites.items():
            suite.restore(
                load_checkpoint(checkpoint_uri(checkpoint_root, name, seed)),
                config,
                name,
            )
        suites_by_seed[seed] = suites
    print(
        f"[eval] restored {len(seeds) * len(data.tracks)} checkpoints in {perf_counter() - t_start:.1f}s",
        flush=True,
    )

    factual_by_seed = {seed: defaultdict(SliceMetrics) for seed in seeds}
    ips_by_seed = {seed: {} for seed in seeds}
    latency_by_seed = {seed: {} for seed in seeds}
    replay_by_seed = {
        seed: defaultdict(lambda: {name: Replay() for name in POLICY_MODELS})
        for seed in seeds
    }
    replay_state_by_seed = {seed: defaultdict(dict) for seed in seeds}

    last_ladders_id = None
    last_packed = None

    for name, cohort, frame, ladders in data.batches({"blind_test", "ips_eval"}):
        day = frame["day"].iloc[0]
        t_batch = perf_counter()
        if id(ladders) != last_ladders_id:
            last_packed = pack_ladders(ladders)
            last_ladders_id = id(ladders)
        packed = last_packed

        if cohort == "ips_eval":
            prepaired_ips = packed.pair_frame(frame)
            for seed in seeds:
                suite = suites_by_seed[seed][name]
                ips_by_seed[seed][day] = ips_day_fast(
                    suite,
                    frame,
                    packed,
                    config.policy,
                    prepaired=prepaired_ips,
                )
                ips_by_seed[seed][day]["paired_checkpoint"] = checkpoint_uri(
                    checkpoint_root, name, seed
                )
                ips_by_seed[seed][day]["other_commit_rows"] = data.ips_excluded[day]
        else:
            regime = f"{name}/{day[:4]}" if name == "R3-full" else name
            first_suite = suites_by_seed[seeds[0]][name]
            has_slow = name == "R1" or name.startswith("R3")
            prepaired_acked = _prepare_acked_day(
                frame,
                packed,
                first_suite.features,
                slow_threshold=config.split.slow_threshold if has_slow else None,
            )
            has_replay = "buffer" in first_suite.features
            prepared_replay = (
                _prepare_replay_day(frame, packed, first_suite.features)
                if has_replay
                else None
            )
            for seed in seeds:
                suite = suites_by_seed[seed][name]
                evaluate_factual_fast(
                    suite,
                    frame,
                    packed,
                    factual_by_seed[seed][regime],
                    slow_metrics=factual_by_seed[seed][f"R4/{regime}"]
                    if has_slow
                    else None,
                    slow_threshold=config.split.slow_threshold,
                    prepaired=prepaired_acked,
                )
                if has_replay:
                    replay_day_batched(
                        suite,
                        frame,
                        packed,
                        config.policy,
                        replay_state_by_seed[seed][regime],
                        replay_by_seed[seed][regime],
                        prepared=prepared_replay,
                    )
                    if not latency_by_seed[seed].get(regime):
                        latency_by_seed[seed][regime] = latency_suite(
                            suite, frame, packed, config
                        )
        print(
            f"[eval] day={day} track={name} cohort={cohort} rows={len(frame):,} "
            f"seeds={len(seeds)} dt={perf_counter() - t_batch:.1f}s total={perf_counter() - t_start:.1f}s",
            flush=True,
        )

    runs = []
    for seed in seeds:
        table_one = collect_table_one(
            factual_by_seed[seed], config.prereg.bootstrap, seed
        )
        for regime, metrics in factual_by_seed[seed].items():
            for model, clusters in metrics.differences.items():
                merge_clusters(pooled[regime, model], clusters)
        runs.append(
            {
                "seed": seed,
                "entry_audit": dict(data.audit),
                "table_1": table_one,
                "table_2_ablations": ablation_table(table_one),
                "table_3": {
                    "L2": ips_by_seed[seed],
                    "L3": {
                        regime: {
                            name: report.summary() for name, report in items.items()
                        }
                        for regime, items in replay_by_seed[seed].items()
                    },
                    "latency": latency_by_seed[seed],
                },
                "gates": aggregate_gates(
                    data.audit, latency_by_seed[seed], table_one, config
                ),
            }
        )
    return runs


def evaluate_real(data, config, device, options, checkpoint_root, pooled):
    return evaluate_real_seeds(
        data, config, device, [options.seed], checkpoint_root, pooled
    )[0]


def pooled_bootstrap(pooled, config, seeds):
    tests = {
        key: session_bootstrap(clusters, config.prereg.bootstrap, seeds[0])
        for key, clusters in pooled.items()
        if clusters
    }
    adjusted = holm({key: value["p_value"] for key, value in tests.items()})
    return {
        "seeds": list(seeds),
        "method": "Resample sessions with all their seed replicates",
        "contrasts": [
            {
                "regime": key[0],
                "comparator": key[1],
                **value,
                "holm_p_value": adjusted[key],
            }
            for key, value in tests.items()
        ],
    }


def output_directory(destination):
    dest = Path(destination).expanduser().resolve()
    if dest.is_relative_to(ROOT.resolve()):
        raise ValueError("Experiment outputs must be outside the Paper 4 workspace")
    return dest


def write_summary(destination, summary):
    destination.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(summary, indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=destination, delete=False
    ) as handle:
        path = Path(handle.name)
        handle.write(payload + "\n")
    path.replace(destination / "summary.json")
