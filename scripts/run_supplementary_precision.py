#!/usr/bin/env python3
"""Pre-specified supplementary precision analysis for Paper 4 (MonoTCP-TTP v2).

Strictly preserves the original pre-registered B=2,000, m=300 table without
post-hoc family shrinking. Replays frozen checkpoints on identical common
samples (zero retraining) using the unified left-continuous discrete generalized
inverse rule (tol=1e-12 across Python and C/CUDA), persists deduplicable
per-(track, day) session sufficient statistics for checkpointed resume and
offline CPU resampling, and runs high-resolution session-cluster bootstrap
(default B=10,000 >= 5,999 resolution threshold for m=300) with separate
full-family Holm-Bonferroni adjustment (m=300) for both CRPS and pinball_q95.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import queue
import sys
import tempfile
import threading
import zipfile
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from monotcp_ttp._accel import project_eval_fast
from monotcp_ttp.baselines import (
    ABLATIONS,
    COMPARATORS,
    PRIMARY,
    PROJECTIONS,
    VARIANT,
    project_ladder,
)
from monotcp_ttp.config import (
    COHORTS,
    FULL,
    PROJECTION_BASE,
    ExperimentConfig,
)
from monotcp_ttp.data_puffer import (
    CausalFeatures,
    CohortAssigner,
    PackedLadders,
    complete_ladders,
    locked_tracks,
    pack_ladders,
    synthetic_stream,
)
from monotcp_ttp.evaluation import (
    QUANTILE_TIE_TOL,
    SCORE_NAMES,
    holm,
    quantile_measure,
    quantiles_at,
    score_quantiles,
)
from monotcp_ttp.experiment import (
    METRIC_LEVELS,
    FitOptions,
    FittedSuite,
    RealData,
    _gcs_storage_options,
    _prepare_acked_day,
    checkpoint_uri,
    load_checkpoint,
    output_directory,
)

CRPS_IDX = SCORE_NAMES.index("CRPS")
Q95_IDX = SCORE_NAMES.index("pinball_q95")
INTERNAL_ABLATIONS = set(ABLATIONS)
QUANTILE_TIE_RULE = f"left_continuous_generalized_inverse_tol_{QUANTILE_TIE_TOL:g}"
LOCKED_SEEDS = (42, 43, 44, 45, 46)
TOTAL_LOCKED_PUFFER_DAYS = 53
TOTAL_LOCKED_BLIND_LADDER_DAYS = 19

EXPECTED_REGIMES = (
    "R1",
    "R4/R1",
    "R2-bbr->cubic",
    "R2-cubic->bbr",
    "R3-full/2025",
    "R4/R3-full/2025",
    "R3-full/2026",
    "R4/R3-full/2026",
    "R3-shared",
    "R4/R3-shared",
    "R3-shared-sensitivity",
    "R4/R3-shared-sensitivity",
)
EXPECTED_COMPARATORS = (VARIANT, *COMPARATORS, *ABLATIONS)
EXPECTED_FULL_KEYS = tuple(
    (regime, comparator)
    for regime in EXPECTED_REGIMES
    for comparator in EXPECTED_COMPARATORS
)
assert len(EXPECTED_FULL_KEYS) == 300

# Frozen single-seed denominators across all 12 regimes from Stage 3 eval_summary.json /
# paper4_frozen_tables.json: regime -> (observed_acked_rows, complete_ladder_common_rows).
FROZEN_REGIME_DENOMINATORS: dict[str, tuple[int, int]] = {
    "R2-bbr->cubic": (997_602, 997_187),
    "R2-cubic->bbr": (846_379, 846_113),
    "R1": (15_631_117, 15_160_616),
    "R4/R1": (1_580_513, 1_531_687),
    "R3-full/2025": (24_900_068, 23_802_330),
    "R4/R3-full/2025": (2_476_081, 2_372_809),
    "R3-full/2026": (42_861_692, 42_830_115),
    "R4/R3-full/2026": (4_527_603, 4_518_196),
    "R3-shared": (42_861_692, 42_830_115),
    "R4/R3-shared": (4_527_603, 4_518_196),
    "R3-shared-sensitivity": (42_861_692, 42_830_115),
    "R4/R3-shared-sensitivity": (4_527_603, 4_518_196),
}
assert set(FROZEN_REGIME_DENOMINATORS) == set(EXPECTED_REGIMES)

# Frozen single-seed per-(track, blind_day) ACKed & slow-ACKed counts across all 43 locked
# (track, blind_test day) pairs from Stage 3 entry_audit_seed42.
FROZEN_TRACK_DAY_COUNTS: dict[tuple[str, str], tuple[int, int]] = {
    ("R1", "2025-06-10"): (1_604_456, 150_837),
    ("R1", "2025-06-11"): (2_462_472, 231_318),
    ("R1", "2025-06-12"): (1_522_187, 137_353),
    ("R1", "2025-06-13"): (2_342_099, 246_237),
    ("R1", "2025-06-14"): (2_508_590, 268_994),
    ("R1", "2025-06-15"): (2_765_275, 293_977),
    ("R1", "2025-06-16"): (2_426_038, 251_797),
    ("R2-bbr->cubic", "2019-03-10"): (207_252, 49_574),
    ("R2-bbr->cubic", "2019-03-11"): (148_278, 26_626),
    ("R2-bbr->cubic", "2019-03-12"): (298_634, 87_141),
    ("R2-bbr->cubic", "2019-03-13"): (172_056, 41_805),
    ("R2-bbr->cubic", "2019-03-14"): (171_382, 34_099),
    ("R2-cubic->bbr", "2019-03-10"): (244_410, 27_859),
    ("R2-cubic->bbr", "2019-03-11"): (110_974, 16_592),
    ("R2-cubic->bbr", "2019-03-12"): (155_296, 49_016),
    ("R2-cubic->bbr", "2019-03-13"): (160_870, 27_848),
    ("R2-cubic->bbr", "2019-03-14"): (174_829, 23_319),
    ("R3-full", "2025-06-10"): (3_832_418, 422_764),
    ("R3-full", "2025-06-11"): (5_647_258, 528_604),
    ("R3-full", "2025-06-12"): (3_872_703, 379_798),
    ("R3-full", "2025-06-13"): (5_507_104, 551_372),
    ("R3-full", "2025-06-14"): (6_040_585, 593_543),
    ("R3-full", "2026-01-01"): (4_387_857, 419_676),
    ("R3-full", "2026-01-02"): (4_065_819, 346_769),
    ("R3-full", "2026-01-03"): (11_061_772, 1_091_476),
    ("R3-full", "2026-01-04"): (13_158_510, 1_697_905),
    ("R3-full", "2026-01-05"): (3_325_387, 298_462),
    ("R3-full", "2026-01-06"): (3_293_084, 324_048),
    ("R3-full", "2026-01-07"): (3_569_263, 349_267),
    ("R3-shared", "2026-01-01"): (4_387_857, 419_676),
    ("R3-shared", "2026-01-02"): (4_065_819, 346_769),
    ("R3-shared", "2026-01-03"): (11_061_772, 1_091_476),
    ("R3-shared", "2026-01-04"): (13_158_510, 1_697_905),
    ("R3-shared", "2026-01-05"): (3_325_387, 298_462),
    ("R3-shared", "2026-01-06"): (3_293_084, 324_048),
    ("R3-shared", "2026-01-07"): (3_569_263, 349_267),
    ("R3-shared-sensitivity", "2026-01-01"): (4_387_857, 419_676),
    ("R3-shared-sensitivity", "2026-01-02"): (4_065_819, 346_769),
    ("R3-shared-sensitivity", "2026-01-03"): (11_061_772, 1_091_476),
    ("R3-shared-sensitivity", "2026-01-04"): (13_158_510, 1_697_905),
    ("R3-shared-sensitivity", "2026-01-05"): (3_325_387, 298_462),
    ("R3-shared-sensitivity", "2026-01-06"): (3_293_084, 324_048),
    ("R3-shared-sensitivity", "2026-01-07"): (3_569_263, 349_267),
}
assert len(FROZEN_TRACK_DAY_COUNTS) == 43

# Exact frozen single-seed parent non-slow ACKed row-visits across 6 tracks
# (R1 + R2-bbr->cubic + R2-cubic->bbr + R3-full/2025 + R3-full/2026 + R3-shared + R3-shared-sensitivity)
# Note: includes cross-track day reuse (e.g. 2026-01-01..07 evaluated under 3 tracks), not independent rows.
REAL_PARENT_ACKED_ROWS_PER_SEED = sum(v[0] for v in FROZEN_TRACK_DAY_COUNTS.values())
assert REAL_PARENT_ACKED_ROWS_PER_SEED == 170_960_242
REAL_PARENT_ACKED_ROWS_5_SEEDS = 5 * REAL_PARENT_ACKED_ROWS_PER_SEED


def expected_locked_blind_track_days(config=None) -> frozenset[tuple[str, str]]:
    """Return the exact 43 locked (track, blind_test day) pairs from locked_tracks."""
    if config is None:
        config = ExperimentConfig.load(device="cpu", smoke=False)
    tracks = locked_tracks(config.split)
    td = frozenset(
        (name, day) for name, tr in tracks.items() for day in tr.days["blind_test"]
    )
    if td != frozenset(FROZEN_TRACK_DAY_COUNTS.keys()):
        raise RuntimeError(
            "locked_tracks blind_test set diverged from FROZEN_TRACK_DAY_COUNTS: "
            f"diff={td ^ frozenset(FROZEN_TRACK_DAY_COUNTS.keys())}"
        )
    return td


def validate_unique_seeds(
    seeds: list[int],
    require_five: bool = True,
    *,
    require_locked_seeds: bool = False,
) -> list[int]:
    if not seeds:
        raise ValueError("At least one seed is required")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate seeds are forbidden: {seeds}")
    if require_five and len(seeds) != 5:
        raise ValueError(
            f"Real/full mode requires exactly 5 unique seeds, got {len(seeds)}: {seeds}"
        )
    if require_locked_seeds and tuple(sorted(int(s) for s in seeds)) != LOCKED_SEEDS:
        raise ValueError(
            f"Formal mode requires exact locked seeds {list(LOCKED_SEEDS)}, got {sorted(int(s) for s in seeds)}"
        )
    return list(seeds)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prepared_day_cache_paths(
    cache_dir: Path, track: str, day: str
) -> tuple[Path, Path]:
    stem = f"{_safe_slug(track)}__{day}__prepared"
    return cache_dir / f"{stem}.npz", cache_dir / f"{stem}.json"


def save_prepared_day_cache(
    cache_dir: Path,
    track: str,
    day: str,
    schema: str,
    features: tuple[str, ...],
    prepaired: dict,
    packed: PackedLadders,
    io_meta: dict,
) -> tuple[Path, Path]:
    """Atomically persist a CPU-prepared frozen-day input bundle for zero-waste GPU replay."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path, meta_path = prepared_day_cache_paths(cache_dir, track, day)
    regime = f"{track}/{day[:4]}" if track == "R3-full" else track
    has_slow = prepaired["slow_mask"] is not None
    arrays = {
        "h": prepaired["h"],
        "sizes": prepaired["sizes"],
        "y": prepaired["y"],
        "paired_pos": prepaired["paired_pos"],
        "paired_lidx": prepaired["paired_lidx"],
        "paired_act": prepaired["paired_act"],
        "pos_to_pair": prepaired["pos_to_pair"],
        "unique_sids": np.asarray([str(s) for s in prepaired["unique_sids"]], dtype=str),
        "inv_sids": prepaired["inv_sids"],
        "ladder_sizes": np.asarray(packed.sizes, dtype=np.float64),
    }
    if has_slow:
        arrays["slow_mask"] = np.asarray(prepaired["slow_mask"], dtype=np.bool_)

    with tempfile.NamedTemporaryFile(
        dir=cache_dir, suffix=".npz", delete=False
    ) as tmp_npz:
        tmp_npz_path = Path(tmp_npz.name)
    np.savez_compressed(tmp_npz_path, **arrays)
    tmp_npz_path.replace(npz_path)
    digest = _sha256_file(npz_path)

    payload = {
        "format_version": 1,
        "track": track,
        "regime": regime,
        "day": day,
        "schema": schema,
        "features": list(features),
        "has_slow": has_slow,
        "acked_rows": int(prepaired["n"]),
        "complete_ladder_rows": len(prepaired["paired_pos"]),
        "slow_rows": int(prepaired["slow_mask"].sum()) if has_slow else 0,
        "n_sessions": len(prepaired["unique_sids"]),
        "npz_sha256": digest,
        **io_meta,
    }
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=cache_dir, suffix=".json", delete=False
    ) as tmp_js:
        tmp_js_path = Path(tmp_js.name)
        json.dump(payload, tmp_js, indent=2, allow_nan=False)
        tmp_js.write("\n")
    tmp_js_path.replace(meta_path)
    return npz_path, meta_path


def load_prepared_day_cache(
    cache_dir: Path,
    track: str,
    day: str,
    expected_features: tuple[str, ...] | None = None,
    *,
    verify_frozen_counts: bool = False,
) -> tuple[dict, PackedLadders, dict]:
    """Load and verify a CPU-prepared frozen-day input cache."""
    npz_path, meta_path = prepared_day_cache_paths(cache_dir, track, day)
    if not (npz_path.exists() and meta_path.exists()):
        raise FileNotFoundError(
            f"Prepared day cache missing for ({track!r}, {day!r}) in {cache_dir}"
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("track") != track or meta.get("day") != day:
        raise RuntimeError(
            f"Prepared day cache mismatch: expected ({track}, {day}), got ({meta.get('track')}, {meta.get('day')})"
        )
    if expected_features is not None and tuple(meta.get("features", [])) != tuple(
        expected_features
    ):
        raise RuntimeError(
            f"Prepared day cache feature mismatch for ({track}, {day}): "
            f"expected {list(expected_features)}, got {meta.get('features')}"
        )
    actual_sha = _sha256_file(npz_path)
    if actual_sha != meta.get("npz_sha256"):
        raise RuntimeError(
            f"Prepared day cache SHA-256 mismatch for {npz_path}: "
            f"expected {meta.get('npz_sha256')}, got {actual_sha}"
        )
    if verify_frozen_counts and (track, day) in FROZEN_TRACK_DAY_COUNTS:
        exp_acked, exp_slow = FROZEN_TRACK_DAY_COUNTS[(track, day)]
        if int(meta["acked_rows"]) != exp_acked:
            raise RuntimeError(
                f"Prepared day cache acked_rows mismatch for ({track}, {day}): "
                f"expected frozen {exp_acked:,}, got {meta['acked_rows']:,}"
            )
        has_slow = track == "R1" or track.startswith("R3")
        if has_slow and int(meta["slow_rows"]) != exp_slow:
            raise RuntimeError(
                f"Prepared day cache slow_rows mismatch for ({track}, {day}): "
                f"expected frozen {exp_slow:,}, got {meta['slow_rows']:,}"
            )

    with np.load(npz_path, allow_pickle=False) as zf:
        prepaired = {
            "n": len(zf["y"]),
            "h": np.ascontiguousarray(zf["h"], dtype=np.float32),
            "sizes": np.ascontiguousarray(zf["sizes"], dtype=np.float32),
            "y": np.ascontiguousarray(zf["y"], dtype=np.float32),
            "paired_pos": np.asarray(zf["paired_pos"], dtype=np.int64),
            "paired_lidx": np.asarray(zf["paired_lidx"], dtype=np.int64),
            "paired_act": np.asarray(zf["paired_act"], dtype=np.int64),
            "pos_to_pair": np.asarray(zf["pos_to_pair"], dtype=np.int64),
            "unique_sids": np.asarray(zf["unique_sids"], dtype=str),
            "inv_sids": np.asarray(zf["inv_sids"], dtype=np.int64),
            "slow_mask": (
                np.asarray(zf["slow_mask"], dtype=np.bool_)
                if "slow_mask" in zf.files
                else None
            ),
        }
        ladder_sizes = np.asarray(zf["ladder_sizes"], dtype=np.float64)

    packed = PackedLadders(
        channels={},
        formats={},
        keys=np.empty(0, dtype=np.int64),
        format_codes=np.empty((0, 10), dtype=np.int16),
        sizes=ladder_sizes,
        ssims=np.empty((0, 10), dtype=np.float64),
        raw={},
    )
    return prepaired, packed, meta


def merge_dual_clusters(target: dict, updates: dict) -> None:
    """Merge per-session (count, sum_crps_diff, sum_q95_diff) tuples in place."""
    for sid, (n, s_crps, s_q95) in updates.items():
        prev = target.get(sid)
        if prev is None:
            target[sid] = (int(n), float(s_crps), float(s_q95))
        else:
            target[sid] = (
                prev[0] + int(n),
                prev[1] + float(s_crps),
                prev[2] + float(s_q95),
            )


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _safe_slug(name: str) -> str:
    return name.replace("/", "_").replace("->", "_to_")


def day_stats_paths(stats_dir: Path, track: str, day: str) -> tuple[Path, Path]:
    stem = f"{_safe_slug(track)}__{day}"
    return stats_dir / f"{stem}.npz", stats_dir / f"{stem}.json"


def save_day_session_stats(
    stats_dir: Path,
    track: str,
    regime: str,
    day: str,
    seeds: list[int],
    regime_clusters: dict[str, dict],
    slow_clusters: dict[str, dict] | None,
    meta: dict,
) -> tuple[Path, Path]:
    """Atomically persist deduplicable per-(track, day) session sufficient statistics."""
    stats_dir.mkdir(parents=True, exist_ok=True)
    npz_path, meta_path = day_stats_paths(stats_dir, track, day)

    arrays = {}
    entries_index = []
    for sub_regime, comp_map in (
        [(regime, regime_clusters)]
        + ([(f"R4/{regime}", slow_clusters)] if slow_clusters is not None else [])
    ):
        for comp, clusters in sorted(comp_map.items()):
            idx = len(entries_index)
            entries_index.append({"idx": idx, "regime": sub_regime, "comparator": comp})
            if clusters:
                sids = np.asarray(list(clusters.keys()), dtype=object)
                vals = np.asarray(list(clusters.values()), dtype=np.float64)
                arrays[f"sids_{idx}"] = np.asarray([str(s) for s in sids], dtype=str)
                arrays[f"counts_{idx}"] = vals[:, 0].astype(np.int64)
                arrays[f"crps_{idx}"] = vals[:, 1]
                arrays[f"q95_{idx}"] = vals[:, 2]
            else:
                arrays[f"sids_{idx}"] = np.asarray([], dtype=str)
                arrays[f"counts_{idx}"] = np.asarray([], dtype=np.int64)
                arrays[f"crps_{idx}"] = np.asarray([], dtype=np.float64)
                arrays[f"q95_{idx}"] = np.asarray([], dtype=np.float64)

    with tempfile.NamedTemporaryFile(
        dir=stats_dir, suffix=".npz", delete=False
    ) as tmp_npz:
        tmp_npz_path = Path(tmp_npz.name)
    np.savez_compressed(tmp_npz_path, **arrays)
    tmp_npz_path.replace(npz_path)
    npz_sha256 = _file_sha256(npz_path)

    payload = {
        "track": track,
        "regime": regime,
        "day": day,
        "seeds": sorted(int(s) for s in seeds),
        "tie_rule": QUANTILE_TIE_RULE,
        "code_version": "paper4_supp_v2",
        "npz_sha256": npz_sha256,
        "entries": entries_index,
        **meta,
    }
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=stats_dir, suffix=".json", delete=False
    ) as tmp_js:
        tmp_js_path = Path(tmp_js.name)
        json.dump(payload, tmp_js, indent=2, allow_nan=False)
        tmp_js.write("\n")
    tmp_js_path.replace(meta_path)
    return npz_path, meta_path


EXPECTED_STATS_CODE_VERSION = "paper4_supp_v2"


def _validate_stats_metadata(
    meta: dict,
    track: str,
    day: str,
    expected_seeds: list[int],
    *,
    allow_legacy_metadata: bool = False,
) -> bool:
    if meta.get("tie_rule") != QUANTILE_TIE_RULE:
        return False
    if sorted(int(s) for s in meta.get("seeds", [])) != sorted(
        int(s) for s in expected_seeds
    ):
        return False
    if meta.get("track") != track or meta.get("day") != day:
        return False
    entries = meta.get("entries")
    if not isinstance(entries, list) or not entries:
        return False
    code_ver = meta.get("code_version")
    if code_ver is not None and code_ver != EXPECTED_STATS_CODE_VERSION:
        return False
    if not allow_legacy_metadata:
        if code_ver != EXPECTED_STATS_CODE_VERSION:
            return False
        exp_sha = meta.get("npz_sha256")
        if not isinstance(exp_sha, str) or len(exp_sha) != 64:
            return False
    return True


def _validate_npz_entries(zf, entries: list[dict]) -> bool:
    for entry in entries:
        idx = entry["idx"]
        sids = zf[f"sids_{idx}"]
        counts = zf[f"counts_{idx}"]
        crps = zf[f"crps_{idx}"]
        q95 = zf[f"q95_{idx}"]
        if not (
            sids.ndim == 1
            and counts.ndim == 1
            and crps.ndim == 1
            and q95.ndim == 1
            and len(sids) == len(counts) == len(crps) == len(q95)
        ):
            return False
        if not (np.all(np.isfinite(crps)) and np.all(np.isfinite(q95))):
            return False
    return True


def load_day_session_stats(
    stats_dir: Path,
    track: str,
    day: str,
    expected_seeds: list[int],
    *,
    allow_legacy_metadata: bool = False,
) -> tuple[dict, dict] | None:
    """Load persisted (track, day) session stats iff schema, code_version, seeds, tie rule, SHA-256, and all 4 arrays match."""
    npz_path, meta_path = day_stats_paths(stats_dir, track, day)
    if not (npz_path.exists() and meta_path.exists()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not _validate_stats_metadata(
        meta,
        track,
        day,
        expected_seeds,
        allow_legacy_metadata=allow_legacy_metadata,
    ):
        return None
    exp_sha = meta.get("npz_sha256")
    if exp_sha and _file_sha256(npz_path) != exp_sha:
        return None
    loaded = {}
    try:
        with np.load(npz_path, allow_pickle=False) as zf:
            if not _validate_npz_entries(zf, meta["entries"]):
                return None
            for entry in meta["entries"]:
                idx = entry["idx"]
                key = (entry["regime"], entry["comparator"])
                sids = zf[f"sids_{idx}"]
                counts = zf[f"counts_{idx}"]
                crps = zf[f"crps_{idx}"]
                q95 = zf[f"q95_{idx}"]
                loaded[key] = {
                    str(sid): (int(c), float(sc), float(sq))
                    for sid, c, sc, sq in zip(sids, counts, crps, q95, strict=True)
                }
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return None
    return loaded, meta


def aggregate_session_stats_dir(
    stats_dir: Path,
    expected_seeds: list[int],
    *,
    require_full_locked: bool = False,
    config=None,
    allow_legacy_metadata: bool = True,
) -> tuple[dict, dict]:
    """Load and deduplicate all persisted per-(track, day) session stats files.

    When `require_full_locked=True` (formal `--mode resample_from_stats`), enforces:
      1. Exact locked seeds `[42, 43, 44, 45, 46]`.
      2. Exact 43/43 locked `(track, blind_test day)` pairs from `locked_tracks`
         (rejects partial caches with missing days or unexpected extra pairs).
      3. Exact per-(track, day) frozen ACKed and slow-ACKed row counts matching
         Stage 3 `entry_audit_seed42` (totaling 170,960,242 single-seed rows).
    """
    if require_full_locked:
        validate_unique_seeds(
            expected_seeds, require_five=True, require_locked_seeds=True
        )
    if not stats_dir.exists():
        raise FileNotFoundError(f"Session stats directory does not exist: {stats_dir}")
    pooled = defaultdict(dict)
    seen_track_days = set()
    day_metas = []
    for meta_path in sorted(stats_dir.glob("*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if "entries" not in meta or "track" not in meta or "day" not in meta:
            continue
        track, day = meta["track"], meta["day"]
        td_key = (track, day)
        if td_key in seen_track_days:
            raise RuntimeError(f"Duplicate persisted session stats for {td_key}")
        res = load_day_session_stats(
            stats_dir,
            track,
            day,
            expected_seeds,
            allow_legacy_metadata=allow_legacy_metadata,
        )
        if res is None:
            raise RuntimeError(
                f"Incompatible or corrupted persisted stats for {td_key} "
                f"(expected seeds={sorted(expected_seeds)}, tie_rule={QUANTILE_TIE_RULE})"
            )
        loaded_map, loaded_meta = res
        seen_track_days.add(td_key)
        day_metas.append(loaded_meta)
        for (regime, comp), clusters in loaded_map.items():
            merge_dual_clusters(pooled[(regime, comp)], clusters)

    reconciliation = {
        "require_full_locked": bool(require_full_locked),
        "locked_seeds_verified": False,
        "locked_track_days_verified": False,
        "per_track_day_counts_verified": False,
    }
    if require_full_locked:
        expected_td = expected_locked_blind_track_days(config)
        missing_td = sorted(expected_td - seen_track_days)
        extra_td = sorted(seen_track_days - expected_td)
        if missing_td or extra_td:
            raise RuntimeError(
                "Partial or mismatched session stats cache rejected for formal summary: "
                f"found {len(seen_track_days)}/{len(expected_td)} locked (track, day) pairs; "
                f"missing={len(missing_td)} (sample={missing_td[:5]}), "
                f"extra={len(extra_td)} (sample={extra_td[:5]})"
            )
        for m in day_metas:
            td = (m["track"], m["day"])
            exp_acked, exp_slow = FROZEN_TRACK_DAY_COUNTS[td]
            got_acked = int(m.get("acked_rows", -1))
            if got_acked != exp_acked:
                raise RuntimeError(
                    f"Frozen per-day ACKed row mismatch for {td}: "
                    f"expected {exp_acked:,}, got {got_acked:,}"
                )
            has_slow = td[0] == "R1" or td[0].startswith("R3")
            if has_slow:
                got_slow = int(m.get("slow_rows", -1))
                if got_slow != exp_slow:
                    raise RuntimeError(
                        f"Frozen per-day slow ACKed row mismatch for {td}: "
                        f"expected {exp_slow:,}, got {got_slow:,}"
                    )
        total_single = sum(int(m.get("acked_rows", 0)) for m in day_metas)
        if total_single != REAL_PARENT_ACKED_ROWS_PER_SEED:
            raise RuntimeError(
                f"Total parent single-seed ACKed rows mismatch: "
                f"expected {REAL_PARENT_ACKED_ROWS_PER_SEED:,}, got {total_single:,}"
            )
        reconciliation["locked_seeds_verified"] = True
        reconciliation["locked_track_days_verified"] = True
        reconciliation["per_track_day_counts_verified"] = True

    agg_meta = {
        "n_track_days": len(seen_track_days),
        "expected_locked_track_days": len(FROZEN_TRACK_DAY_COUNTS),
        "track_days": sorted(f"{t}:{d}" for t, d in seen_track_days),
        "total_parent_acked_rows_single_seed": sum(
            int(m.get("acked_rows", 0)) for m in day_metas
        ),
        "total_complete_ladder_rows_single_seed": sum(
            int(m.get("complete_ladder_rows", 0)) for m in day_metas
        ),
        "total_inference_wall_seconds": sum(
            float(m.get("wall_seconds", 0.0)) for m in day_metas
        ),
        "reconciliation": reconciliation,
    }
    return pooled, agg_meta


def session_bootstrap_dual(
    clusters: dict, replicates: int = 10000, seed: int = 42, chunk_size: int = 500
) -> dict:
    """Jointly resample sessions across all seeds for paired CRPS and q95 diffs."""
    if not clusters:
        raise ValueError("Cannot run session bootstrap on empty cluster dictionary")
    arr = np.asarray(list(clusters.values()), dtype=np.float64)
    counts = arr[:, 0]
    sums_crps = arr[:, 1]
    sums_q95 = arr[:, 2]
    n_sessions = len(counts)
    total_rows = int(counts.sum())
    if total_rows <= 0:
        raise ValueError("Cluster counts sum to zero")
    est_crps = float(sums_crps.sum() / counts.sum())
    est_q95 = float(sums_q95.sum() / counts.sum())

    rng = np.random.default_rng(seed)
    draws_crps = np.empty(replicates, dtype=np.float64)
    draws_q95 = np.empty(replicates, dtype=np.float64)

    offset = 0
    while offset < replicates:
        step = min(chunk_size, replicates - offset)
        chosen = rng.integers(0, n_sessions, size=(step, n_sessions))
        denom = counts[chosen].sum(axis=1)
        draws_crps[offset : offset + step] = sums_crps[chosen].sum(axis=1) / denom
        draws_q95[offset : offset + step] = sums_q95[chosen].sum(axis=1) / denom
        offset += step

    p_crps = (1 + int(np.sum(np.abs(draws_crps - est_crps) >= abs(est_crps)))) / (
        replicates + 1
    )
    p_q95 = (1 + int(np.sum(np.abs(draws_q95 - est_q95) >= abs(est_q95)))) / (
        replicates + 1
    )
    return {
        "sessions": n_sessions,
        "paired_rows_total_across_seeds": total_rows,
        "B": int(replicates),
        "CRPS": {
            "delta_primary_minus_comparator": est_crps,
            "ci95": np.quantile(draws_crps, [0.025, 0.975]).tolist(),
            "p_value": float(p_crps),
        },
        "pinball_q95": {
            "delta_primary_minus_comparator": est_q95,
            "ci95": np.quantile(draws_q95, [0.025, 0.975]).tolist(),
            "p_value": float(p_q95),
        },
    }


@torch.inference_mode()
def accumulate_factual_dual(
    suite: FittedSuite,
    frame,
    ladders,
    clusters_by_comp: dict,
    slow_clusters_by_comp: dict | None = None,
    slow_threshold: float | None = None,
    prepaired: dict | None = None,
) -> dict:
    """Factual-only single-format forward pass collecting paired CRPS & q95 diffs.

    Skips ladder_structure, L2 IPS, and L3 replay; computes 10-format ladders
    strictly for PROJECTION_BASE -> PROJECTIONS on complete-ladder common rows
    under the unified left-continuous generalized inverse rule (tol=1e-12).
    """
    packed = pack_ladders(ladders)
    if prepaired is None:
        prepaired = _prepare_acked_day(
            frame,
            packed,
            suite.features,
            slow_threshold=slow_threshold if slow_clusters_by_comp is not None else None,
        )
    if prepaired is None:
        return {"acked_rows": 0, "complete_ladder_rows": 0, "slow_rows": 0}

    n_total = prepaired["n"]
    h_all = prepaired["h"]
    sizes_all = prepaired["sizes"]
    y_all = prepaired["y"]
    paired_lidx = prepaired["paired_lidx"]
    paired_act = prepaired["paired_act"]
    pos_to_pair = prepaired["pos_to_pair"]
    unique_sids = prepaired["unique_sids"]
    inv_sids = prepaired["inv_sids"]
    slow_mask_all = (
        prepaired["slow_mask"] if slow_clusters_by_comp is not None else None
    )

    n_sids = len(unique_sids)
    day_cnt = defaultdict(lambda: np.zeros(n_sids, dtype=np.int64))
    day_crps = defaultdict(lambda: np.zeros(n_sids, dtype=np.float64))
    day_q95 = defaultdict(lambda: np.zeros(n_sids, dtype=np.float64))

    slow_cnt = (
        defaultdict(lambda: np.zeros(n_sids, dtype=np.int64))
        if slow_clusters_by_comp is not None
        else None
    )
    slow_crps = (
        defaultdict(lambda: np.zeros(n_sids, dtype=np.float64))
        if slow_clusters_by_comp is not None
        else None
    )
    slow_q95 = (
        defaultdict(lambda: np.zeros(n_sids, dtype=np.float64))
        if slow_clusters_by_comp is not None
        else None
    )

    device = suite.device
    batch_size = (
        65536 if device.type == "cuda" else min(1024, suite.options.batch_size)
    )
    ml_gpu = torch.as_tensor(METRIC_LEVELS, dtype=torch.float32, device=device)
    levels_cache = {}
    complete_rows_total = 0

    def _accum(c_map, crps_map, q95_map, name, scores_np, inv_b, ref_crps, ref_q95):
        if name == PRIMARY or not len(scores_np):
            return
        c_map[name] += np.bincount(inv_b, minlength=n_sids)
        crps_map[name] += np.bincount(
            inv_b, weights=ref_crps - scores_np[:, CRPS_IDX], minlength=n_sids
        )
        q95_map[name] += np.bincount(
            inv_b, weights=ref_q95 - scores_np[:, Q95_IDX], minlength=n_sids
        )

    for start in range(0, n_total, batch_size):
        end = min(start + batch_size, n_total)
        h = torch.as_tensor(h_all[start:end], dtype=torch.float32, device=device)
        sizes = torch.as_tensor(
            sizes_all[start:end], dtype=torch.float32, device=device
        )
        y = torch.as_tensor(y_all[start:end], dtype=torch.float32, device=device)
        inv_b = inv_sids[start:end]
        slow_b = slow_mask_all[start:end] if slow_mask_all is not None else None
        has_slow = bool(slow_b is not None and slow_b.any())

        bp = pos_to_pair[start:end]
        loc_idx_np = np.flatnonzero(bp >= 0)
        n_paired = len(loc_idx_np)
        complete_rows_total += n_paired

        ref_crps = ref_q95 = None
        ref_slow_crps = ref_slow_q95 = None
        base_medians_t = None

        for name, model in suite.models.items():
            q_f, u_f = model.distribution_knots(h, sizes[:, None])
            q_f = q_f[:, 0]
            u_f = u_f[:, 0] if u_f.ndim == 3 else u_f
            if name == PROJECTION_BASE:
                base_medians_t = quantiles_at(q_f, u_f, [0.5])[:, 0]
            scores_np = score_quantiles(q_f, u_f, y).cpu().numpy()
            if name == PRIMARY:
                ref_crps = scores_np[:, CRPS_IDX]
                ref_q95 = scores_np[:, Q95_IDX]
                if has_slow:
                    ref_slow_crps = ref_crps[slow_b]
                    ref_slow_q95 = ref_q95[slow_b]
            _accum(
                day_cnt, day_crps, day_q95, name, scores_np, inv_b, ref_crps, ref_q95
            )
            if has_slow:
                _accum(
                    slow_cnt,
                    slow_crps,
                    slow_q95,
                    name,
                    scores_np[slow_b],
                    inv_b[slow_b],
                    ref_slow_crps,
                    ref_slow_q95,
                )

        for name, idr in suite.idr.items():
            scores_tab, q_table_f32, _q64, disc_q, disc_u = idr.device_tables(
                METRIC_LEVELS, device
            )
            idx_t = (
                torch.searchsorted(scores_tab, base_medians_t.double(), right=True) - 1
            ).clamp_min(0)
            if idr.smooth:
                scores_t = score_quantiles(q_table_f32[idx_t], ml_gpu, y)
            else:
                scores_t = score_quantiles(disc_q[idx_t], disc_u[idx_t], y)
            scores_np = scores_t.cpu().numpy()
            _accum(
                day_cnt, day_crps, day_q95, name, scores_np, inv_b, ref_crps, ref_q95
            )
            if has_slow:
                _accum(
                    slow_cnt,
                    slow_crps,
                    slow_q95,
                    name,
                    scores_np[slow_b],
                    inv_b[slow_b],
                    ref_slow_crps,
                    ref_slow_q95,
                )

        if n_paired:
            pair_ids = bp[loc_idx_np]
            loc_idx_t = torch.as_tensor(loc_idx_np, dtype=torch.long, device=device)
            hl = h[loc_idx_t]
            sl_np = packed.sizes[paired_lidx[pair_ids]]
            sl_f64 = torch.as_tensor(sl_np, dtype=torch.float64, device=device)
            sl = sl_f64.to(dtype=torch.float32)
            act_t = torch.as_tensor(
                paired_act[pair_ids], dtype=torch.long, device=device
            )
            floors_t = hl[:, 0].clamp_min(0.0)
            inv_p = inv_b[loc_idx_np]
            slow_p = slow_b[loc_idx_np] if slow_b is not None else None
            has_slow_p = bool(slow_p is not None and slow_p.any())

            base = suite.models[PROJECTION_BASE]
            q_raw_l = base.quantile_knots(hl, sl)
            proj_inputs_t = 0.5 * (q_raw_l[..., :-1] + q_raw_l[..., 1:])
            ref_p_crps = ref_crps[loc_idx_np]
            ref_p_q95 = ref_q95[loc_idx_np]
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
                    scores_p_np = fast[0]
                else:
                    inputs_cpu = proj_inputs_t.cpu().numpy()
                    floors_cpu = floors_t.cpu().numpy()
                    labels_cpu = y[loc_idx_t].cpu().numpy()
                    act_cpu = paired_act[pair_ids]
                    values = []
                    for i, (raw, candidates, floor) in enumerate(
                        zip(inputs_cpu, sl_np, floors_cpu, strict=True)
                    ):
                        q_p, u_p = project_ladder(raw, candidates, floor, space)
                        u_p = np.broadcast_to(u_p, q_p.shape)
                        values.append(
                            quantile_measure(
                                q_p[act_cpu[i]], u_p[act_cpu[i]], labels_cpu[i]
                            )
                        )
                    scores_p_np = np.asarray(values, dtype=np.float64).reshape(
                        -1, len(SCORE_NAMES)
                    )
                _accum(
                    day_cnt,
                    day_crps,
                    day_q95,
                    name,
                    scores_p_np,
                    inv_p,
                    ref_p_crps,
                    ref_p_q95,
                )
                if has_slow_p:
                    _accum(
                        slow_cnt,
                        slow_crps,
                        slow_q95,
                        name,
                        scores_p_np[slow_p],
                        inv_p[slow_p],
                        ref_p_crps[slow_p],
                        ref_p_q95[slow_p],
                    )

    for name, c_arr in day_cnt.items():
        nz = np.flatnonzero(c_arr)
        if len(nz):
            sc_arr, sq_arr = day_crps[name], day_q95[name]
            merge_dual_clusters(
                clusters_by_comp[name],
                {
                    unique_sids[i]: (int(c_arr[i]), float(sc_arr[i]), float(sq_arr[i]))
                    for i in nz
                },
            )
    if slow_clusters_by_comp is not None:
        for name, c_arr in slow_cnt.items():
            nz = np.flatnonzero(c_arr)
            if len(nz):
                sc_arr, sq_arr = slow_crps[name], slow_q95[name]
                merge_dual_clusters(
                    slow_clusters_by_comp[name],
                    {
                        unique_sids[i]: (
                            int(c_arr[i]),
                            float(sc_arr[i]),
                            float(sq_arr[i]),
                        )
                        for i in nz
                    },
                )
    return {
        "acked_rows": int(n_total),
        "complete_ladder_rows": int(complete_rows_total),
        "slow_rows": int(slow_mask_all.sum()) if slow_mask_all is not None else 0,
    }


def summarize_supplementary_precision(
    pooled_dual: dict,
    replicates: int,
    seed: int,
    seeds: list[int],
    expected_keys: tuple[tuple[str, str], ...] | None = None,
    strict_completeness: bool = False,
    frozen_regime_denominators: dict[str, tuple[int, int]] | None = None,
) -> dict:
    """Compute joint multi-seed paired CRPS & q95 CIs and full-family Holm adjustments."""
    t_boot = perf_counter()
    keys_to_eval = (
        list(expected_keys) if expected_keys is not None else sorted(pooled_dual.keys())
    )
    if strict_completeness:
        missing = [k for k in keys_to_eval if k not in pooled_dual]
        empty = [
            k
            for k in keys_to_eval
            if k in pooled_dual
            and (
                not pooled_dual[k]
                or sum(v[0] for v in pooled_dual[k].values()) <= 0
            )
        ]
        if missing or empty:
            raise RuntimeError(
                f"Strict completeness check failed: missing_keys={len(missing)} "
                f"(sample={missing[:5]}), empty_clusters={len(empty)} (sample={empty[:5]})"
            )

    denom_verified_count = 0
    if frozen_regime_denominators is not None:
        mismatches = []
        n_seeds = len(seeds)
        for regime, comparator in keys_to_eval:
            if regime not in frozen_regime_denominators:
                raise RuntimeError(
                    f"No frozen denominator manifest entry for regime {regime!r}"
                )
            obs_single, comp_single = frozen_regime_denominators[regime]
            expected_rows = (
                n_seeds * comp_single
                if comparator in PROJECTIONS
                else n_seeds * obs_single
            )
            clusters = pooled_dual.get((regime, comparator), {})
            actual_rows = sum(int(v[0]) for v in clusters.values())
            if actual_rows != expected_rows:
                mismatches.append(
                    (regime, comparator, expected_rows, actual_rows)
                )
            else:
                denom_verified_count += 1
        if mismatches:
            raise RuntimeError(
                "Frozen per-regime row-count / projection common-denominator reconciliation "
                f"failed on {len(mismatches)}/{len(keys_to_eval)} contrasts "
                f"(sample [(regime, comp, expected, actual)]: {mismatches[:5]})"
            )

    tests = {}
    for regime, comparator in keys_to_eval:
        clusters = pooled_dual.get((regime, comparator), {})
        if not clusters:
            if strict_completeness:
                raise RuntimeError(f"Empty cluster for {(regime, comparator)}")
            continue
        tests[(regime, comparator)] = session_bootstrap_dual(
            clusters, replicates=replicates, seed=seed
        )

    m_total = len(tests)
    if expected_keys is not None and strict_completeness and m_total != len(expected_keys):
        raise RuntimeError(
            f"Expected exact m_total={len(expected_keys)}, got {m_total}"
        )

    holm_crps = holm({k: v["CRPS"]["p_value"] for k, v in tests.items()})
    holm_q95 = holm({k: v["pinball_q95"]["p_value"] for k, v in tests.items()})

    contrasts = []
    for (regime, comparator), res in tests.items():
        is_ablation = comparator in INTERNAL_ABLATIONS
        group = (
            "internal_ablation"
            if is_ablation
            else (
                "variant_3b"
                if comparator.startswith("MonoTCP-TTP")
                else "external_20"
            )
        )
        crps_d = res["CRPS"]["delta_primary_minus_comparator"]
        q95_d = res["pinball_q95"]["delta_primary_minus_comparator"]
        contrasts.append(
            {
                "regime": regime,
                "comparator": comparator,
                "group": group,
                "denominator_scope": "complete_ladder_common"
                if comparator in PROJECTIONS
                else "all_acked_common",
                "sessions": res["sessions"],
                "paired_rows_total_across_seeds": res[
                    "paired_rows_total_across_seeds"
                ],
                "B": res["B"],
                "CRPS": {
                    **res["CRPS"],
                    "holm_p_value": holm_crps[(regime, comparator)],
                    "favorable": crps_d < 0.0,
                },
                "pinball_q95": {
                    **res["pinball_q95"],
                    "holm_p_value": holm_q95[(regime, comparator)],
                    "favorable": q95_d < 0.0,
                },
            }
        )

    ext20 = [c for c in contrasts if c["group"] == "external_20"]
    cpu_boot_seconds = perf_counter() - t_boot
    return {
        "protocol_status": "pre_specified_supplementary_precision_analysis",
        "quantile_tie_rule": QUANTILE_TIE_RULE,
        "frozen_denominator_reconciliation": {
            "enforced": frozen_regime_denominators is not None,
            "verified_contrasts": denom_verified_count,
            "total_contrasts": m_total,
        },
        "original_prereg_reference": {
            "B": 2000,
            "m_total": 300,
            "holm_significant_005": 0,
            "min_holm_p_floor": 300 / 2001,
            "note": (
                "Original pre-registered table preserved untouched; "
                "test family m=300 is never shrunk post-hoc."
            ),
        },
        "resolution_note": (
            f"For fixed m={m_total}, B>={20 * m_total - 1} is only the mathematical resolution "
            "threshold for Holm p<=0.05 to become reachable, not a significance guarantee."
        ),
        "weak_projection_supplier_note": (
            "Ladder-Isotonic-Projection (Quantile/CDF) conclusions are scoped strictly to the "
            "locked DeepQuantile-Unconstrained supplier."
        ),
        "seeds": list(seeds),
        "unique_seed_count": len(set(seeds)),
        "bootstrap_replicates": int(replicates),
        "bootstrap_seed": int(seed),
        "m_total": m_total,
        "cpu_bootstrap_wall_seconds": float(cpu_boot_seconds),
        "summary_counts": {
            "all_m_crps_holm_sig_005": sum(
                1 for c in contrasts if c["CRPS"]["holm_p_value"] <= 0.05
            ),
            "all_m_q95_holm_sig_005": sum(
                1 for c in contrasts if c["pinball_q95"]["holm_p_value"] <= 0.05
            ),
            "ext20_total": len(ext20),
            "ext20_crps_favorable": sum(1 for c in ext20 if c["CRPS"]["favorable"]),
            "ext20_crps_holm_sig_005": sum(
                1
                for c in ext20
                if c["CRPS"]["favorable"] and c["CRPS"]["holm_p_value"] <= 0.05
            ),
            "ext20_q95_favorable": sum(
                1 for c in ext20 if c["pinball_q95"]["favorable"]
            ),
            "ext20_q95_holm_sig_005": sum(
                1
                for c in ext20
                if c["pinball_q95"]["favorable"]
                and c["pinball_q95"]["holm_p_value"] <= 0.05
            ),
            "ext20_unfavorable_crps": [
                (
                    c["regime"],
                    c["comparator"],
                    c["CRPS"]["delta_primary_minus_comparator"],
                )
                for c in ext20
                if not c["CRPS"]["favorable"]
            ],
            "ext20_unfavorable_q95": [
                (
                    c["regime"],
                    c["comparator"],
                    c["pinball_q95"]["delta_primary_minus_comparator"],
                )
                for c in ext20
                if not c["pinball_q95"]["favorable"]
            ],
        },
        "contrasts": contrasts,
    }


def prepare_frozen_day_cache(
    config,
    only_track: str,
    only_day: str,
    cache_dir: Path,
    mss_root: str | None = None,
    *,
    verify_frozen_counts: bool = True,
) -> dict:
    """Run on free CPU to build a cohort-reconciled frozen-day input cache via RealData.batches."""
    t0 = perf_counter()
    data = RealData(config, mss_root)
    if only_track not in data.tracks:
        raise ValueError(
            f"Unknown track {only_track!r}; expected one of {sorted(data.tracks)}"
        )
    track_obj = data.tracks[only_track]
    if only_day not in track_obj.days["blind_test"]:
        raise ValueError(
            f"Day {only_day!r} is not a locked blind_test day for track {only_track!r}: "
            f"{track_obj.days['blind_test']}"
        )

    features = config.split.features(track_obj.schema)
    has_slow = only_track == "R1" or only_track.startswith("R3")
    matched_batch = None
    for name, _cohort, frame, ladders in data.batches(
        {"blind_test"}, tracks=[only_track], only_day=only_day
    ):
        day = frame["day"].iloc[0]
        if name == only_track and day == only_day:
            matched_batch = (frame, ladders)
            break
    if matched_batch is None:
        raise RuntimeError(
            f"Target ({only_track!r}, {only_day!r}) yielded zero blind_test rows"
        )
    frame, ladders = matched_batch
    bt = dict(data.last_batch_timing)
    if bt.get("days_read_after_target", 0) != 0:
        raise RuntimeError(
            f"Expected 0 post-target days read, got {bt.get('days_read_after_target')}"
        )
    if bt.get("ladders_days_read") != [only_day]:
        raise RuntimeError(
            f"Expected ladders read strictly for [{only_day!r}], got {bt.get('ladders_days_read')}"
        )

    t_prep0 = perf_counter()
    packed = pack_ladders(ladders)
    prepaired = _prepare_acked_day(
        frame,
        packed,
        features,
        slow_threshold=config.split.slow_threshold if has_slow else None,
    )
    prep_pack_sec = perf_counter() - t_prep0
    if prepaired is None:
        raise RuntimeError(f"No ACKed rows found for ({only_track!r}, {only_day!r})")

    acked_rows = int(prepaired["n"])
    slow_rows = int(prepaired["slow_mask"].sum()) if has_slow else 0
    reconciled = False
    if verify_frozen_counts and (only_track, only_day) in FROZEN_TRACK_DAY_COUNTS:
        exp_acked, exp_slow = FROZEN_TRACK_DAY_COUNTS[(only_track, only_day)]
        if acked_rows != exp_acked:
            raise RuntimeError(
                f"Frozen cohort reconciliation failed for ({only_track}, {only_day}): "
                f"expected acked_rows={exp_acked:,}, got {acked_rows:,}"
            )
        if has_slow and slow_rows != exp_slow:
            raise RuntimeError(
                f"Frozen cohort reconciliation failed for ({only_track}, {only_day}): "
                f"expected slow_rows={exp_slow:,}, got {slow_rows:,}"
            )
        reconciled = True

    io_meta = {
        "target_day_real_io_wall_seconds": float(
            bt.get("target_day_io_wall_seconds", 0.0) + prep_pack_sec
        ),
        "target_day_stream_io_wall_seconds": float(
            bt.get("target_day_io_wall_seconds", 0.0)
        ),
        "target_day_pack_prepare_wall_seconds": float(prep_pack_sec),
        "prefix_io_wall_seconds": float(bt.get("prefix_io_wall_seconds", 0.0)),
        "days_read_before_target": int(bt.get("days_read_before_target", 0)),
        "days_read_after_target": int(bt.get("days_read_after_target", 0)),
        "ladders_days_read": list(bt.get("ladders_days_read", [])),
        "frozen_cohort_reconciled": reconciled,
    }
    npz_path, meta_path = save_prepared_day_cache(
        cache_dir,
        only_track,
        only_day,
        track_obj.schema,
        features,
        prepaired,
        packed,
        io_meta,
    )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return {
        "mode": "prepare_day_cache",
        "wall_seconds": perf_counter() - t0,
        "cache_npz": str(npz_path),
        "cache_meta": str(meta_path),
        **meta,
    }


def _build_timing_projection(
    *,
    measured_row_visits: int,
    compute_wall_seconds: float,
    target_day_io_wall_seconds: float,
    prefix_io_wall_seconds: float,
    days_read_before_target: int,
    restore_seconds: float,
    cpu_bootstrap_seconds: float,
) -> dict | None:
    if measured_row_visits <= 0 or compute_wall_seconds <= 0:
        return None
    compute_rows_per_sec = measured_row_visits / compute_wall_seconds
    proj_compute_hours = (REAL_PARENT_ACKED_ROWS_5_SEEDS / compute_rows_per_sec) / 3600.0
    proj_io_conservative_hours = (
        (TOTAL_LOCKED_PUFFER_DAYS * target_day_io_wall_seconds) / 3600.0
        if target_day_io_wall_seconds > 0
        else None
    )
    proj_io_stratified_hours = (
        (
            prefix_io_wall_seconds
            + max(0, TOTAL_LOCKED_PUFFER_DAYS - days_read_before_target)
            * target_day_io_wall_seconds
        )
        / 3600.0
        if target_day_io_wall_seconds > 0 and days_read_before_target > 0
        else None
    )
    proj_total_hours = (
        proj_compute_hours + proj_io_conservative_hours
        if proj_io_conservative_hours is not None
        else None
    )
    return {
        "measured_row_visits": int(measured_row_visits),
        "measured_compute_wall_seconds": float(compute_wall_seconds),
        "effective_compute_row_visits_per_second": float(compute_rows_per_sec),
        "target_day_real_io_wall_seconds": float(target_day_io_wall_seconds),
        "prefix_io_wall_seconds": float(prefix_io_wall_seconds),
        "checkpoint_restore_wall_seconds": float(restore_seconds),
        "cpu_bootstrap_wall_seconds": float(cpu_bootstrap_seconds),
        "full_5seed_parent_row_visits": REAL_PARENT_ACKED_ROWS_5_SEEDS,
        "full_locked_puffer_days": TOTAL_LOCKED_PUFFER_DAYS,
        "full_locked_blind_ladder_days": TOTAL_LOCKED_BLIND_LADDER_DAYS,
        "projected_full_compute_gpu_hours": float(proj_compute_hours),
        "projected_full_io_hours_conservative_53d": (
            float(proj_io_conservative_hours)
            if proj_io_conservative_hours is not None
            else None
        ),
        "projected_full_io_hours_stratified": (
            float(proj_io_stratified_hours)
            if proj_io_stratified_hours is not None
            else None
        ),
        "projected_full_total_gpu_hours": (
            float(proj_total_hours) if proj_total_hours is not None else None
        ),
        "note": (
            "Separates pure GPU compute scaling (to 854,801,210 5-seed parent non-slow ACKed "
            "row-visits) from real-stream I/O across 53 unique locked Puffer UTC days "
            "(19 unique blind ladder days shared sequentially across tracks and seeds)."
        ),
    }


def run_real_supplementary(
    config,
    device: torch.device,
    seeds: list[int],
    checkpoint_root: str,
    replicates: int,
    bootstrap_seed: int,
    stats_dir: Path,
    mss_root: str | None = None,
    only_track: str | None = None,
    only_day: str | None = None,
    benchmark_mode: bool = False,
    prepared_day_cache: Path | None = None,
    max_gpu_minutes: float | None = None,
    verify_frozen_counts: bool = True,
) -> dict:
    validate_unique_seeds(
        seeds, require_five=not benchmark_mode, require_locked_seeds=not benchmark_mode
    )
    t0 = perf_counter()
    tracks_all = locked_tracks(config.split)
    if benchmark_mode:
        if only_track not in tracks_all:
            raise ValueError(
                f"Unknown track {only_track!r}; expected one of {sorted(tracks_all)}"
            )
        if only_day not in tracks_all[only_track].days["blind_test"]:
            raise ValueError(
                f"Day {only_day!r} is not a locked blind_test day for {only_track!r}"
            )
        tracks_to_load = {only_track: tracks_all[only_track]}
    else:
        if only_track or only_day or prepared_day_cache is not None:
            raise ValueError(
                "--only-track, --only-day, and --prepared-day-cache are forbidden in --mode real"
            )
        tracks_to_load = tracks_all

    suites_by_seed = {}
    for seed in seeds:
        options = FitOptions(seed=seed)
        suites = {
            name: FittedSuite(
                config.split.features(track.schema), config, device, options
            )
            for name, track in tracks_to_load.items()
        }
        for name, suite in suites.items():
            suite.restore(
                load_checkpoint(checkpoint_uri(checkpoint_root, name, seed)),
                config,
                name,
            )
        suites_by_seed[seed] = suites
    restore_seconds = perf_counter() - t0
    print(
        f"[supp] restored {len(seeds) * len(tracks_to_load)} checkpoints in {restore_seconds:.1f}s",
        flush=True,
    )

    pooled_dual = defaultdict(dict)
    seen_track_days = set()
    day_timings = []
    cache_load_seconds = 0.0
    stream_timing = {
        "source": "prepared_day_cache" if prepared_day_cache is not None else "real_stream",
        "days_read_before_target": 0,
        "days_read_after_target": 0,
        "ladders_days_read": [],
        "prefix_io_wall_seconds": 0.0,
        "target_day_io_wall_seconds": 0.0,
        "total_io_wall_seconds": 0.0,
    }

    if benchmark_mode and prepared_day_cache is not None:
        first_suite = suites_by_seed[seeds[0]][only_track]
        t_cl0 = perf_counter()
        prepaired, packed, cache_meta = load_prepared_day_cache(
            prepared_day_cache,
            only_track,
            only_day,
            expected_features=first_suite.features,
            verify_frozen_counts=verify_frozen_counts,
        )
        cache_load_seconds = perf_counter() - t_cl0
        stream_timing.update(
            {
                "prepared_day_cache": str(prepared_day_cache),
                "days_read_on_gpu": 0,
                "ladders_read_on_gpu": 0,
                "days_read_before_target": int(
                    cache_meta.get("days_read_before_target", 0)
                ),
                "days_read_after_target": int(
                    cache_meta.get("days_read_after_target", 0)
                ),
                "ladders_days_read": list(cache_meta.get("ladders_days_read", [])),
                "prefix_io_wall_seconds": float(
                    cache_meta.get("prefix_io_wall_seconds", 0.0)
                ),
                "target_day_io_wall_seconds": float(
                    cache_meta.get("target_day_real_io_wall_seconds", 0.0)
                ),
                "total_io_wall_seconds": float(
                    cache_meta.get("target_day_real_io_wall_seconds", 0.0)
                ),
                "frozen_cohort_reconciled": bool(
                    cache_meta.get("frozen_cohort_reconciled", False)
                ),
            }
        )
        regime = f"{only_track}/{only_day[:4]}" if only_track == "R3-full" else only_track
        has_slow = only_track == "R1" or only_track.startswith("R3")
        day_regime_clusters = defaultdict(dict)
        day_slow_clusters = defaultdict(dict) if has_slow else None
        day_counts = {"acked_rows": 0, "complete_ladder_rows": 0, "slow_rows": 0}

        tb = perf_counter()
        for seed in seeds:
            suite = suites_by_seed[seed][only_track]
            day_counts = accumulate_factual_dual(
                suite,
                None,
                packed,
                day_regime_clusters,
                slow_clusters_by_comp=day_slow_clusters,
                slow_threshold=config.split.slow_threshold,
                prepaired=prepaired,
            )
        dt_compute = perf_counter() - tb
        day_meta = {
            "acked_rows": day_counts["acked_rows"],
            "complete_ladder_rows": day_counts["complete_ladder_rows"],
            "slow_rows": day_counts["slow_rows"],
            "n_models_evaluated": len(first_suite.models)
            + len(first_suite.idr)
            + len(PROJECTIONS),
            "n_seeds": len(seeds),
            "wall_seconds": float(dt_compute),
            "compute_wall_seconds": float(dt_compute),
            "io_wall_seconds": float(stream_timing["target_day_io_wall_seconds"]),
            "cache_load_wall_seconds": float(cache_load_seconds),
            "device": str(device),
        }
        save_day_session_stats(
            stats_dir,
            only_track,
            regime,
            only_day,
            seeds,
            day_regime_clusters,
            day_slow_clusters,
            day_meta,
        )
        seen_track_days.add((only_track, only_day))
        for comp, clusters in day_regime_clusters.items():
            merge_dual_clusters(pooled_dual[(regime, comp)], clusters)
        if day_slow_clusters is not None:
            for comp, clusters in day_slow_clusters.items():
                merge_dual_clusters(pooled_dual[(f"R4/{regime}", comp)], clusters)
        day_timings.append(
            {
                **day_meta,
                "track": only_track,
                "day": only_day,
                "resumed_from_cache": False,
            }
        )
        print(
            f"[supp] CACHED-PILOT day={only_day} track={only_track} acked={day_counts['acked_rows']:,} "
            f"complete={day_counts['complete_ladder_rows']:,} compute={dt_compute:.1f}s "
            f"cache_load={cache_load_seconds:.2f}s real_io={stream_timing['target_day_io_wall_seconds']:.1f}s",
            flush=True,
        )
    else:
        data = RealData(config, mss_root)
        last_ladders_id = None
        last_packed = None
        batch_iter = (
            data.batches({"blind_test"}, tracks=[only_track], only_day=only_day)
            if benchmark_mode
            else data.batches({"blind_test"}, skip_audit_on_prefix=True)
        )
        for name, _cohort, frame, ladders in batch_iter:
            day = frame["day"].iloc[0]
            if only_track and name != only_track:
                continue
            if only_day and day != only_day:
                continue
            regime = f"{name}/{day[:4]}" if name == "R3-full" else name
            seen_track_days.add((name, day))
            cached = (
                None
                if benchmark_mode
                else load_day_session_stats(stats_dir, name, day, seeds)
            )
            if cached is not None:
                loaded_map, loaded_meta = cached
                for (sub_reg, comp), clusters in loaded_map.items():
                    merge_dual_clusters(pooled_dual[(sub_reg, comp)], clusters)
                day_timings.append({**loaded_meta, "resumed_from_cache": True})
                print(
                    f"[supp] RESUMED day={day} track={name} regime={regime} acked={loaded_meta['acked_rows']:,}",
                    flush=True,
                )
                continue

            t_prep0 = perf_counter()
            if id(ladders) != last_ladders_id:
                last_packed = pack_ladders(ladders)
                last_ladders_id = id(ladders)
            packed = last_packed

            first_suite = suites_by_seed[seeds[0]][name]
            has_slow = name == "R1" or name.startswith("R3")
            prepaired = _prepare_acked_day(
                frame,
                packed,
                first_suite.features,
                slow_threshold=config.split.slow_threshold if has_slow else None,
            )
            dt_prep = perf_counter() - t_prep0

            if (
                verify_frozen_counts
                and (name, day) in FROZEN_TRACK_DAY_COUNTS
                and prepaired is not None
            ):
                exp_acked, exp_slow = FROZEN_TRACK_DAY_COUNTS[(name, day)]
                if int(prepaired["n"]) != exp_acked:
                    raise RuntimeError(
                        f"Frozen cohort reconciliation failed for ({name}, {day}): "
                        f"expected acked_rows={exp_acked:,}, got {int(prepaired['n']):,}"
                    )
                if has_slow and int(prepaired["slow_mask"].sum()) != exp_slow:
                    raise RuntimeError(
                        f"Frozen cohort reconciliation failed for ({name}, {day}): "
                        f"expected slow_rows={exp_slow:,}, got {int(prepaired['slow_mask'].sum()):,}"
                    )

            day_regime_clusters = defaultdict(dict)
            day_slow_clusters = defaultdict(dict) if has_slow else None
            day_counts = {"acked_rows": 0, "complete_ladder_rows": 0, "slow_rows": 0}
            tb = perf_counter()
            for seed in seeds:
                suite = suites_by_seed[seed][name]
                day_counts = accumulate_factual_dual(
                    suite,
                    frame,
                    packed,
                    day_regime_clusters,
                    slow_clusters_by_comp=day_slow_clusters,
                    slow_threshold=config.split.slow_threshold,
                    prepaired=prepaired,
                )
            dt_compute = perf_counter() - tb
            day_io_sec = float(
                data.last_batch_timing.get("per_day_io_wall_seconds", {}).get(day, 0.0)
                + dt_prep
            )
            day_meta = {
                "acked_rows": day_counts["acked_rows"],
                "complete_ladder_rows": day_counts["complete_ladder_rows"],
                "slow_rows": day_counts["slow_rows"],
                "n_models_evaluated": len(first_suite.models)
                + len(first_suite.idr)
                + len(PROJECTIONS),
                "n_seeds": len(seeds),
                "wall_seconds": float(dt_compute),
                "compute_wall_seconds": float(dt_compute),
                "io_wall_seconds": day_io_sec,
                "pack_prepare_wall_seconds": float(dt_prep),
                "device": str(device),
            }
            save_day_session_stats(
                stats_dir,
                name,
                regime,
                day,
                seeds,
                day_regime_clusters,
                day_slow_clusters,
                day_meta,
            )
            for comp, clusters in day_regime_clusters.items():
                merge_dual_clusters(pooled_dual[(regime, comp)], clusters)
            if day_slow_clusters is not None:
                for comp, clusters in day_slow_clusters.items():
                    merge_dual_clusters(pooled_dual[(f"R4/{regime}", comp)], clusters)
            day_timings.append(
                {**day_meta, "track": name, "day": day, "resumed_from_cache": False}
            )
            print(
                f"[supp] day={day} track={name} regime={regime} acked={day_counts['acked_rows']:,} "
                f"complete={day_counts['complete_ladder_rows']:,} compute={dt_compute:.1f}s "
                f"io={day_io_sec:.1f}s total={perf_counter() - t0:.1f}s",
                flush=True,
            )
        bt = getattr(data, "last_batch_timing", {})
        stream_timing.update(
            {
                "days_read": list(bt.get("days_read", [])),
                "days_read_before_target": int(bt.get("days_read_before_target", 0)),
                "days_read_after_target": int(bt.get("days_read_after_target", 0)),
                "ladders_days_read": list(bt.get("ladders_days_read", [])),
                "prefix_io_wall_seconds": float(bt.get("prefix_io_wall_seconds", 0.0)),
                "target_day_io_wall_seconds": float(
                    bt.get("target_day_io_wall_seconds", 0.0)
                    + sum(float(m.get("pack_prepare_wall_seconds", 0.0)) for m in day_timings)
                ),
                "total_io_wall_seconds": float(bt.get("total_io_wall_seconds", 0.0)),
            }
        )

    if not benchmark_mode:
        expected_td = expected_locked_blind_track_days(config)
        missing_td = sorted(expected_td - seen_track_days)
        extra_td = sorted(seen_track_days - expected_td)
        if missing_td or extra_td:
            raise RuntimeError(
                f"Formal --mode real completeness failure: observed {len(seen_track_days)}/{len(expected_td)} "
                f"locked (track, day) pairs; missing={missing_td[:5]}, extra={extra_td[:5]}"
            )

    result = summarize_supplementary_precision(
        pooled_dual,
        replicates=replicates,
        seed=bootstrap_seed,
        seeds=seeds,
        expected_keys=None if benchmark_mode else EXPECTED_FULL_KEYS,
        strict_completeness=not benchmark_mode,
        frozen_regime_denominators=(
            FROZEN_REGIME_DENOMINATORS
            if (not benchmark_mode and verify_frozen_counts)
            else None
        ),
    )
    gpu_total_sec = perf_counter() - t0
    compute_wall_sec = sum(
        float(m.get("compute_wall_seconds", m.get("wall_seconds", 0.0)))
        for m in day_timings
        if not m.get("resumed_from_cache")
    )
    measured_rows = sum(
        int(m["acked_rows"]) * int(m["n_seeds"])
        for m in day_timings
        if not m.get("resumed_from_cache")
    )

    result["mode"] = "benchmark_day" if benchmark_mode else "real"
    result["wall_seconds"] = gpu_total_sec
    result["gpu_allocation_wall_seconds"] = gpu_total_sec
    result["restore_seconds"] = restore_seconds
    result["cache_load_wall_seconds"] = cache_load_seconds
    result["compute_wall_seconds"] = compute_wall_sec
    result["stream_timing"] = stream_timing
    result["device"] = str(device)
    result["session_stats_dir"] = str(stats_dir)
    result["day_timings"] = day_timings
    if max_gpu_minutes is not None:
        result["pilot_budget"] = {
            "max_gpu_minutes": float(max_gpu_minutes),
            "gpu_allocation_wall_minutes": gpu_total_sec / 60.0,
            "within_pilot_budget": gpu_total_sec <= float(max_gpu_minutes) * 60.0,
        }
    proj = _build_timing_projection(
        measured_row_visits=measured_rows,
        compute_wall_seconds=compute_wall_sec,
        target_day_io_wall_seconds=float(
            stream_timing.get("target_day_io_wall_seconds", 0.0)
        ),
        prefix_io_wall_seconds=float(stream_timing.get("prefix_io_wall_seconds", 0.0)),
        days_read_before_target=int(stream_timing.get("days_read_before_target", 0)),
        restore_seconds=restore_seconds,
        cpu_bootstrap_seconds=float(result["cpu_bootstrap_wall_seconds"]),
    )
    if proj is not None:
        result["timing_projection"] = proj
    return result


def _gcs_stat_exists(
    gcs_stats_root: str | None,
    track: str,
    day: str,
    expected_seeds: list[int],
    *,
    verify_npz_readable: bool = True,
    allow_legacy_metadata: bool = False,
) -> bool:
    if not gcs_stats_root:
        return False
    import fsspec

    stem = f"{_safe_slug(track)}__{day}"
    base = gcs_stats_root.rstrip("/")
    npz_uri = f"{base}/{stem}.npz"
    meta_uri = f"{base}/{stem}.json"
    opts = _gcs_storage_options(meta_uri)
    fs, meta_key = fsspec.core.url_to_fs(meta_uri, **opts)
    _, npz_key = fsspec.core.url_to_fs(npz_uri, **opts)
    if not (fs.exists(meta_key) and fs.exists(npz_key)):
        return False
    try:
        with fs.open(meta_key, "rb") as fh:
            meta = json.loads(fh.read().decode("utf-8"))
    except (OSError, ValueError):
        return False
    if not _validate_stats_metadata(
        meta,
        track,
        day,
        expected_seeds,
        allow_legacy_metadata=allow_legacy_metadata,
    ):
        return False
    if verify_npz_readable:
        try:
            with fs.open(npz_key, "rb") as fh:
                raw_npz = fh.read()
            exp_sha = meta.get("npz_sha256")
            if exp_sha and hashlib.sha256(raw_npz).hexdigest() != exp_sha:
                return False
            with np.load(io.BytesIO(raw_npz), allow_pickle=False) as zf:
                if not _validate_npz_entries(zf, meta["entries"]):
                    return False
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            return False
    return True


def _upload_day_stats_to_gcs(
    gcs_stats_root: str | None, npz_path: Path, meta_path: Path
) -> list[str]:
    """Upload .npz FIRST, bind its GCS generation/sha256 into .json, THEN publish .json."""
    if not gcs_stats_root:
        return []
    import fsspec

    base = gcs_stats_root.rstrip("/")
    npz_uri = f"{base}/{npz_path.name}"
    meta_uri = f"{base}/{meta_path.name}"
    fs_npz, npz_key = fsspec.core.url_to_fs(npz_uri, **_gcs_storage_options(npz_uri))
    with npz_path.open("rb") as src, fs_npz.open(npz_key, "wb") as dst:
        dst.write(src.read())

    # Bind npz_sha256 & remote object generation (when supported by backend) into metadata before publishing .json
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.setdefault("npz_sha256", _file_sha256(npz_path))
    meta.setdefault("code_version", "paper4_supp_v2")
    try:
        info = fs_npz.info(npz_key)
    except OSError:
        info = None
    if isinstance(info, dict) and info.get("generation") is not None:
        meta["gcs_npz_generation"] = str(info["generation"])
    meta_bytes = (json.dumps(meta, indent=2, allow_nan=False) + "\n").encode("utf-8")
    meta_path.write_bytes(meta_bytes)

    fs_meta, meta_key = fsspec.core.url_to_fs(
        meta_uri, **_gcs_storage_options(meta_uri)
    )
    with fs_meta.open(meta_key, "wb") as dst:
        dst.write(meta_bytes)
    return [npz_uri, meta_uri]


def verify_against_frozen_eval_summary(
    pooled_dual: dict, eval_summary_path: Path, *, max_tol: float = 1e-6
) -> dict:
    """Verify all 300 CRPS paired deltas and session counts against Stage 3 eval_summary.json."""
    ev = json.loads(eval_summary_path.read_text(encoding="utf-8"))
    contrasts = ev["table_1_pooled"]["contrasts"]
    by_rc = {(c["regime"], c["comparator"]): c for c in contrasts}
    if len(by_rc) != len(EXPECTED_FULL_KEYS):
        raise ValueError(
            f"Reference eval_summary has {len(by_rc)} contrasts, expected {len(EXPECTED_FULL_KEYS)}"
        )
    max_abs_diff = 0.0
    worst_case = None
    sess_mismatches = []
    for reg, comp in sorted(EXPECTED_FULL_KEYS):
        ref = by_rc[(reg, comp)]
        clusters = pooled_dual.get((reg, comp))
        if not clusters:
            raise ValueError(f"Missing contrast ({reg}, {comp}) during Stage 3 reconciliation")
        n_sess = len(clusters)
        tot_rows = sum(v[0] for v in clusters.values())
        est_crps = sum(v[1] for v in clusters.values()) / tot_rows
        ref_est = float(ref["delta_crps"])
        ref_sess = int(ref["sessions"])
        if n_sess != ref_sess:
            sess_mismatches.append((reg, comp, n_sess, ref_sess))
        diff = abs(est_crps - ref_est)
        if diff > max_abs_diff:
            max_abs_diff = diff
            worst_case = {
                "regime": reg,
                "comparator": comp,
                "supplementary_delta_crps": est_crps,
                "frozen_stage3_delta_crps": ref_est,
                "abs_diff": diff,
            }
    if sess_mismatches:
        raise ValueError(
            f"Session count mismatch vs frozen Stage 3 eval_summary.json: {sess_mismatches[:5]}"
        )
    if max_abs_diff > max_tol:
        raise ValueError(
            f"CRPS point-estimate mismatch vs frozen Stage 3 eval_summary.json: "
            f"max_abs_diff={max_abs_diff:.3e} > {max_tol:.1e} at {worst_case}"
        )
    return {
        "enforced": True,
        "reference_eval_summary": str(eval_summary_path),
        "verified_contrasts": len(EXPECTED_FULL_KEYS),
        "session_mismatches": 0,
        "max_abs_crps_diff": max_abs_diff,
        "worst_case": worst_case,
    }


def run_shard_supplementary(
    config,
    device: torch.device,
    seeds: list[int],
    checkpoint_root: str,
    stats_dir: Path,
    *,
    tracks: list[str] | None,
    day_min: str | None = None,
    day_max: str | None = None,
    gcs_stats_root: str | None = None,
    mss_root: str | None = None,
    verify_frozen_counts: bool = True,
) -> dict:
    """Compute & persist per-(track, day) session stats for a shard of locked tracks/days.

    Always walks full-track CohortAssigner & CausalFeatures via RealData.batches(skip_audit_on_prefix=True)
    so cross-day history is 100% track-filter invariant; backfills Hot GCS on local cache hits;
    publishes .npz before .json with SHA-256 verification. Does NOT emit a formal m=300 summary.
    """
    validate_unique_seeds(seeds, require_five=True, require_locked_seeds=True)
    t0 = perf_counter()
    tracks_all = locked_tracks(config.split)
    if not tracks or tracks == ["ALL"]:
        tracks = list(tracks_all.keys())
    unknown = [t for t in tracks if t not in tracks_all]
    if unknown:
        raise ValueError(
            f"Unknown track(s) {unknown}; expected subset of {sorted(tracks_all)}"
        )
    tracks_to_load = {t: tracks_all[t] for t in tracks}

    suites_by_seed = {}
    for seed in seeds:
        options = FitOptions(seed=seed)
        suites = {
            name: FittedSuite(
                config.split.features(track.schema), config, device, options
            )
            for name, track in tracks_to_load.items()
        }
        for name, suite in suites.items():
            suite.restore(
                load_checkpoint(checkpoint_uri(checkpoint_root, name, seed)),
                config,
                name,
            )
        suites_by_seed[seed] = suites
    restore_seconds = perf_counter() - t0
    print(
        f"[shard] restored {len(seeds) * len(tracks_to_load)} checkpoints "
        f"for tracks={tracks} in {restore_seconds:.1f}s",
        flush=True,
    )

    data = RealData(config, mss_root)
    stop_day = day_max
    if stop_day is None:
        stop_day = max(
            d for t in tracks_to_load.values() for d in t.days["blind_test"]
        )

    item_q: queue.Queue = queue.Queue(maxsize=1)
    producer_err: list[BaseException] = []

    def _producer() -> None:
        last_ladders_id = None
        last_packed = None
        try:
            for name, _cohort, frame, ladders in data.batches(
                {"blind_test"},
                tracks=tracks,
                stop_after_day=stop_day,
                skip_audit_on_prefix=True,
            ):
                day = frame["day"].iloc[0]
                if day_min is not None and day < day_min:
                    continue
                if day_max is not None and day > day_max:
                    continue
                if load_day_session_stats(stats_dir, name, day, seeds) is not None:
                    if gcs_stats_root and not _gcs_stat_exists(
                        gcs_stats_root, name, day, seeds, verify_npz_readable=True
                    ):
                        npz_p, meta_p = day_stats_paths(stats_dir, name, day)
                        _upload_day_stats_to_gcs(gcs_stats_root, npz_p, meta_p)
                        item_q.put(("skip_local_backfilled_gcs", name, day, None, None, 0.0))
                    else:
                        item_q.put(("skip_local", name, day, None, None, 0.0))
                    continue
                if _gcs_stat_exists(
                    gcs_stats_root, name, day, seeds, verify_npz_readable=True
                ):
                    item_q.put(("skip_gcs", name, day, None, None, 0.0))
                    continue
                t_prep0 = perf_counter()
                if id(ladders) != last_ladders_id:
                    last_packed = pack_ladders(ladders)
                    last_ladders_id = id(ladders)
                packed = last_packed
                first_suite = suites_by_seed[seeds[0]][name]
                has_slow = name == "R1" or name.startswith("R3")
                prepaired = _prepare_acked_day(
                    frame,
                    packed,
                    first_suite.features,
                    slow_threshold=config.split.slow_threshold if has_slow else None,
                )
                dt_prep = perf_counter() - t_prep0
                item_q.put(("run", name, day, prepaired, packed, dt_prep))
        except BaseException as exc:  # noqa: BLE001
            producer_err.append(exc)
        finally:
            item_q.put(None)

    prod_thread = threading.Thread(target=_producer, name="puffer-prefetch", daemon=True)
    prod_thread.start()

    day_timings = []
    while True:
        item = item_q.get()
        if item is None:
            break
        kind, name, day, prepaired, packed, dt_prep = item
        regime = f"{name}/{day[:4]}" if name == "R3-full" else name
        if kind in ("skip_local", "skip_local_backfilled_gcs", "skip_gcs"):
            day_timings.append(
                {
                    "track": name,
                    "day": day,
                    "regime": regime,
                    "resumed_from": kind,
                }
            )
            print(
                f"[shard] SKIP({kind}) day={day} track={name} total={perf_counter() - t0:.1f}s",
                flush=True,
            )
            continue

        has_slow = name == "R1" or name.startswith("R3")
        if (
            verify_frozen_counts
            and (name, day) in FROZEN_TRACK_DAY_COUNTS
            and prepaired is not None
        ):
            exp_acked, exp_slow = FROZEN_TRACK_DAY_COUNTS[(name, day)]
            if int(prepaired["n"]) != exp_acked:
                raise RuntimeError(
                    f"Frozen cohort reconciliation failed for ({name}, {day}): "
                    f"expected acked_rows={exp_acked:,}, got {int(prepaired['n']):,}"
                )
            if has_slow and int(prepaired["slow_mask"].sum()) != exp_slow:
                raise RuntimeError(
                    f"Frozen cohort reconciliation failed for ({name}, {day}): "
                    f"expected slow_rows={exp_slow:,}, got {int(prepaired['slow_mask'].sum()):,}"
                )

        first_suite = suites_by_seed[seeds[0]][name]
        day_regime_clusters = defaultdict(dict)
        day_slow_clusters = defaultdict(dict) if has_slow else None
        day_counts = {"acked_rows": 0, "complete_ladder_rows": 0, "slow_rows": 0}
        tb = perf_counter()
        for seed in seeds:
            suite = suites_by_seed[seed][name]
            day_counts = accumulate_factual_dual(
                suite,
                None,
                packed,
                day_regime_clusters,
                slow_clusters_by_comp=day_slow_clusters,
                slow_threshold=config.split.slow_threshold,
                prepaired=prepaired,
            )
        dt_compute = perf_counter() - tb
        day_io_sec = float(
            data.last_batch_timing.get("per_day_io_wall_seconds", {}).get(day, 0.0)
            + dt_prep
        )
        day_meta = {
            "acked_rows": day_counts["acked_rows"],
            "complete_ladder_rows": day_counts["complete_ladder_rows"],
            "slow_rows": day_counts["slow_rows"],
            "n_models_evaluated": len(first_suite.models)
            + len(first_suite.idr)
            + len(PROJECTIONS),
            "n_seeds": len(seeds),
            "wall_seconds": float(dt_compute),
            "compute_wall_seconds": float(dt_compute),
            "io_wall_seconds": day_io_sec,
            "pack_prepare_wall_seconds": float(dt_prep),
            "device": str(device),
        }
        npz_path, meta_path = save_day_session_stats(
            stats_dir,
            name,
            regime,
            day,
            seeds,
            day_regime_clusters,
            day_slow_clusters,
            day_meta,
        )
        uploaded = _upload_day_stats_to_gcs(gcs_stats_root, npz_path, meta_path)
        day_timings.append(
            {
                **day_meta,
                "track": name,
                "day": day,
                "regime": regime,
                "uploaded_gcs": uploaded,
            }
        )
        print(
            f"[shard] DONE day={day} track={name} acked={day_counts['acked_rows']:,} "
            f"complete={day_counts['complete_ladder_rows']:,} compute={dt_compute:.1f}s "
            f"io={day_io_sec:.1f}s uploaded={len(uploaded)} total={perf_counter() - t0:.1f}s",
            flush=True,
        )

    prod_thread.join()
    if producer_err:
        raise producer_err[0]

    return {
        "mode": "run_shard",
        "tracks": list(tracks),
        "day_min": day_min,
        "day_max": day_max,
        "seeds": list(seeds),
        "gcs_stats_root": gcs_stats_root,
        "device": str(device),
        "restore_seconds": restore_seconds,
        "wall_seconds": perf_counter() - t0,
        "n_track_days_processed": len(day_timings),
        "day_timings": day_timings,
        "stream_timing": getattr(data, "last_batch_timing", {}),
    }


def run_synthetic_supplementary(
    config,
    device: torch.device,
    seeds: list[int],
    replicates: int,
    stats_dir: Path,
) -> dict:
    validate_unique_seeds(seeds, require_five=False)
    t0 = perf_counter()
    features = config.split.features(FULL)
    day_regime_clusters = defaultdict(dict)
    day_slow_clusters = defaultdict(dict)
    day_counts = {"acked_rows": 0, "complete_ladder_rows": 0, "slow_rows": 0}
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
        blind, ladders = synthetic_stream("2025-06-10", seed + 2, sessions=6, chunks=8)
        assigner = CohortAssigner()
        processed = {}
        for role, raw in zip(COHORTS[:3], (train, val, blind), strict=True):
            masks = {key: np.full(len(raw), key == role) for key in COHORTS}
            assigned = assigner.assign(raw["session_id"], raw["sent_time_ns"], masks)
            processed[role] = CausalFeatures().transform(
                raw[assigned[role]], FULL, config.split
            )
        assigner.assert_disjoint()
        suite.train_day(processed["train"], collect=True)
        suite.collect(processed["val"], "val")
        suite.calibrate()
        blind_df, ladders_c = processed["blind_test"], complete_ladders(ladders)
        day_counts = accumulate_factual_dual(
            suite,
            blind_df,
            ladders_c,
            day_regime_clusters,
            slow_clusters_by_comp=day_slow_clusters,
            slow_threshold=config.split.slow_threshold,
        )
    save_day_session_stats(
        stats_dir,
        "R1",
        "R1",
        "2025-06-10",
        seeds,
        day_regime_clusters,
        day_slow_clusters,
        {**day_counts, "n_seeds": len(seeds), "wall_seconds": perf_counter() - t0},
    )
    pooled_dual, agg_meta = aggregate_session_stats_dir(
        stats_dir, seeds, require_full_locked=False
    )
    res = summarize_supplementary_precision(
        pooled_dual,
        replicates=replicates,
        seed=seeds[0],
        seeds=seeds,
        strict_completeness=False,
    )
    res["mode"] = "dry_run_synthetic"
    res["wall_seconds"] = perf_counter() - t0
    res["stats_aggregation"] = agg_meta
    return res


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Paper 4 pre-specified supplementary precision replay (per-session CRPS & q95)"
    )
    p.add_argument(
        "--mode",
        choices=(
            "dry_run_synthetic",
            "prepare_day_cache",
            "benchmark_day",
            "run_shard",
            "real",
            "resample_from_stats",
        ),
        default="dry_run_synthetic",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    p.add_argument("--replicates", type=int, default=10000)
    p.add_argument("--bootstrap-seed", type=int, default=42)
    p.add_argument("--checkpoint-root", type=str, default=None)
    p.add_argument("--mss-root", type=str, default=None)
    p.add_argument("--stats-dir", type=str, default=None)
    p.add_argument("--gcs-stats-root", type=str, default=None)
    p.add_argument("--reference-eval-summary", type=str, default=None)
    p.add_argument("--prepared-day-cache", type=str, default=None)
    p.add_argument("--tracks", type=str, nargs="+", default=None)
    p.add_argument("--day-min", type=str, default=None)
    p.add_argument("--day-max", type=str, default=None)
    p.add_argument("--only-track", type=str, default=None)
    p.add_argument("--only-day", type=str, default=None)
    p.add_argument("--max-gpu-minutes", type=float, default=20.0)
    p.add_argument(
        "--allow-live-prefix-scan-on-gpu",
        action="store_true",
        help="Explicitly allow live prefix-day streaming on CUDA GPU in --mode benchmark_day (off by default to prevent wasted GPU billing).",
    )
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    dest = output_directory(args.output_dir)
    stats_dir = Path(args.stats_dir) if args.stats_dir else dest / "session_stats"

    if args.mode == "dry_run_synthetic":
        config = ExperimentConfig.load(device=str(device), smoke=True)
        summary = run_synthetic_supplementary(
            config, device, args.seeds, args.replicates, stats_dir
        )
    elif args.mode == "prepare_day_cache":
        if not (args.only_track and args.only_day):
            raise SystemExit(
                "--only-track and --only-day are required for --mode prepare_day_cache"
            )
        config = ExperimentConfig.load(device="cpu", smoke=False)
        cache_dir = (
            Path(args.prepared_day_cache)
            if args.prepared_day_cache
            else dest / "prepared_day_cache"
        )
        summary = prepare_frozen_day_cache(
            config,
            args.only_track,
            args.only_day,
            cache_dir,
            mss_root=args.mss_root,
            verify_frozen_counts=True,
        )
    elif args.mode == "resample_from_stats":
        validate_unique_seeds(args.seeds, require_five=True, require_locked_seeds=True)
        if args.replicates < 5999:
            raise SystemExit(
                f"--replicates={args.replicates} is below the 5,999 resolution threshold for m=300"
            )
        t0 = perf_counter()
        config = ExperimentConfig.load(device="cpu", smoke=False)
        pooled_dual, agg_meta = aggregate_session_stats_dir(
            stats_dir, args.seeds, require_full_locked=True, config=config
        )
        summary = summarize_supplementary_precision(
            pooled_dual,
            replicates=args.replicates,
            seed=args.bootstrap_seed,
            seeds=args.seeds,
            expected_keys=EXPECTED_FULL_KEYS,
            strict_completeness=True,
            frozen_regime_denominators=FROZEN_REGIME_DENOMINATORS,
        )
        summary["mode"] = "resample_from_stats"
        summary["wall_seconds"] = perf_counter() - t0
        summary["stats_aggregation"] = agg_meta
        if args.reference_eval_summary:
            summary["stage3_crps_reconciliation"] = verify_against_frozen_eval_summary(
                pooled_dual, Path(args.reference_eval_summary)
            )
    elif args.mode == "benchmark_day":
        if not args.checkpoint_root:
            raise SystemExit("--checkpoint-root is required for --mode benchmark_day")
        if not (args.only_track and args.only_day):
            raise SystemExit(
                "--only-track and --only-day are required for --mode benchmark_day"
            )
        if (
            device.type == "cuda"
            and not args.prepared_day_cache
            and not args.allow_live_prefix_scan_on_gpu
        ):
            raise SystemExit(
                "Refusing to scan prefix days on paid CUDA GPU without --prepared-day-cache. "
                "Run --mode prepare_day_cache on free CPU first, or pass --allow-live-prefix-scan-on-gpu explicitly."
            )
        config = ExperimentConfig.load(device=str(device), smoke=False)
        summary = run_real_supplementary(
            config,
            device,
            args.seeds,
            args.checkpoint_root,
            args.replicates,
            args.bootstrap_seed,
            stats_dir,
            mss_root=args.mss_root,
            only_track=args.only_track,
            only_day=args.only_day,
            benchmark_mode=True,
            prepared_day_cache=(
                Path(args.prepared_day_cache) if args.prepared_day_cache else None
            ),
            max_gpu_minutes=args.max_gpu_minutes,
            verify_frozen_counts=True,
        )
    elif args.mode == "run_shard":
        if not args.checkpoint_root:
            raise SystemExit("--checkpoint-root is required for --mode run_shard")
        validate_unique_seeds(args.seeds, require_five=True, require_locked_seeds=True)
        config = ExperimentConfig.load(device=str(device), smoke=False)
        summary = run_shard_supplementary(
            config,
            device,
            args.seeds,
            args.checkpoint_root,
            stats_dir,
            tracks=args.tracks,
            day_min=args.day_min,
            day_max=args.day_max,
            gcs_stats_root=args.gcs_stats_root,
            mss_root=args.mss_root,
            verify_frozen_counts=True,
        )
    else:
        if not args.checkpoint_root:
            raise SystemExit("--checkpoint-root is required for --mode real")
        if args.only_track or args.only_day or args.prepared_day_cache:
            raise SystemExit(
                "--only-track/--only-day/--prepared-day-cache are forbidden in --mode real; use --mode benchmark_day"
            )
        validate_unique_seeds(args.seeds, require_five=True, require_locked_seeds=True)
        if args.replicates < 5999:
            raise SystemExit(
                f"--replicates={args.replicates} is below the 5,999 resolution threshold for m=300"
            )
        config = ExperimentConfig.load(device=str(device), smoke=False)
        summary = run_real_supplementary(
            config,
            device,
            args.seeds,
            args.checkpoint_root,
            args.replicates,
            args.bootstrap_seed,
            stats_dir,
            mss_root=args.mss_root,
            benchmark_mode=False,
            verify_frozen_counts=True,
        )

    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=dest, delete=False
    ) as fh:
        tmp = Path(fh.name)
        json.dump(summary, fh, indent=2, allow_nan=False)
        fh.write("\n")
    if args.mode == "prepare_day_cache":
        out_name = "prepared_day_cache_summary.json"
    elif args.mode == "run_shard":
        out_name = "shard_summary.json"
    else:
        out_name = "supplementary_precision_summary.json"
    out_path = dest / out_name
    tmp.replace(out_path)
    if args.mode == "prepare_day_cache":
        print(
            f"WROTE {out_path} mode=prepare_day_cache track={summary['track']} "
            f"day={summary['day']} acked={summary['acked_rows']:,} "
            f"real_io_s={summary['target_day_real_io_wall_seconds']:.2f}"
        )
    elif args.mode == "run_shard":
        print(
            f"WROTE {out_path} mode=run_shard tracks={summary['tracks']} "
            f"processed={summary['n_track_days_processed']} wall_s={summary['wall_seconds']:.1f}"
        )
    else:
        print(
            f"WROTE {out_path} mode={summary['mode']} m_total={summary['m_total']} "
            f"B={summary['bootstrap_replicates']} cpu_boot_s={summary['cpu_bootstrap_wall_seconds']:.2f}"
        )


if __name__ == "__main__":
    main()
