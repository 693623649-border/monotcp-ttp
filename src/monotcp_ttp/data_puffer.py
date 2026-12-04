import gzip
import io
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import combinations

import numpy as np
import pandas as pd

from .config import ACK_KEY, COHORTS, FULL, SHARED

VIDEO_STEP = 180_180
BBA_SOURCE = "cd20d7f25d358f88255753773cfddc70c0245465"
PUFFER_IPS_COMMIT = "91d93f4a01646bc17f1c8c61e5a9bd29269011f2"
LAG_FIELDS = (
    "lagged_tau_1",
    "lagged_size_1",
    "lagged_size_over_dr",
    "lagged_size_over_cwnd",
    "lagged_valid",
)


def validate_source(source):
    canonical = "".join(c.lower() for c in source if c.isalnum())
    if "youtubeandroidquic" in canonical or "14724247" in canonical:
        raise ValueError(
            "YouTube_Android_QUIC / Zenodo 14724247 is permanently retired"
        )
    if source != "gs://puffer-data-release":
        raise ValueError("The locked corpus is Stanford Puffer")


def day_folder(day):
    start = date.fromisoformat(day)
    return f"{start}T11_{start + timedelta(days=1)}T11"


def day_boundary(day):
    return pd.Timestamp(f"{day}T11:00:00Z").value


class PufferStream:
    def __init__(self, bucket, mss_root=None, chunk_rows=250_000):
        import fsspec

        validate_source(bucket)
        self.fs = fsspec.filesystem(
            "gcs", token="anon", session_kwargs={"auto_decompress": False}
        )
        self.bucket, self.mss_root, self.chunk_rows = bucket, mss_root, chunk_rows

    def _new_fs(self):
        import fsspec

        return fsspec.filesystem(
            "gcs",
            token="anon",
            session_kwargs={"auto_decompress": False},
            skip_instance_cache=True,
        )

    @contextmanager
    def open_binary(self, url, fs=None):
        fs = self.fs if fs is None else fs
        with fs.open(url, "rb", block_size=8 * 1024 * 1024) as raw:
            compressed = raw.read(2) == bytes((31, 139))
            raw.seek(0)
            if compressed:
                with gzip.GzipFile(fileobj=raw) as source:
                    yield source
            else:
                yield raw

    def tables(self, day, measurement, usecols=None, fs=None):
        folder = day_folder(day)
        url = f"{self.bucket}/{folder}/{measurement}_{folder}.csv"
        with self.open_binary(url, fs=fs) as stream:
            for frame in pd.read_csv(
                stream, chunksize=self.chunk_rows, usecols=usecols
            ):
                frame = frame.rename(columns={"time (ns GMT)": "time"})
                yield frame

    def settings(self, day, fs=None):
        path = f"{self.bucket}/{day_folder(day)}/logs/expt_settings"
        with (
            self.open_binary(path, fs=fs) as raw,
            io.TextIOWrapper(raw, encoding="utf-8") as source,
        ):
            result = {}
            for line in source:
                eid, payload = line.split(maxsplit=1)
                row = json.loads(payload)
                result[int(eid)] = {
                    "abr": row.get("abr_name")
                    or row.get("abr")
                    or row.get("abr_algorithm")
                    or "",
                    "cc": str(
                        row.get("cc") or row.get("congestion_control") or ""
                    ).lower(),
                    "commit": row.get("git_commit") or row.get("git_commit_hash") or "",
                }
        return pd.DataFrame.from_dict(result, orient="index").rename_axis("expt_id")

    def day_for_assignment(self, day):
        """Fast prefix-day read for CohortAssigner without downloading video_acked."""
        cols = ["time (ns GMT)", *ACK_KEY]

        def _read_sent():
            fs = self._new_fs()
            return pd.concat(
                self.tables(day, "video_sent", usecols=cols, fs=fs), ignore_index=True
            ).rename(columns={"time": "sent_time_ns"})

        def _read_settings():
            return self.settings(day, fs=self._new_fs())

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_sent = pool.submit(_read_sent)
            f_cfg = pool.submit(_read_settings)
            sent = f_sent.result()
            cfg = f_cfg.result()

        sent = sent.reset_index(drop=True)
        sent_work, sent_valid, sent_ts = _canonicalize_ack_keys(sent, "sent_time_ns")
        valid_sent = sent_work.loc[sent_valid].copy()
        invalid_sent = sent_work.loc[~sent_valid].copy()
        valid_sent["sent_time_ns"] = sent_ts.loc[sent_valid].astype("int64")
        for col in INT_ACK_KEYS:
            valid_sent[col] = pd.to_numeric(valid_sent[col]).astype("int64")
        for col in STR_ACK_KEYS:
            valid_sent[col] = valid_sent[col].astype(str)
        valid_sent = valid_sent.sort_values("sent_time_ns", kind="stable").reset_index(
            drop=True
        )
        if len(invalid_sent):
            ordered = pd.concat([valid_sent, invalid_sent], ignore_index=True)
        else:
            ordered = valid_sent
        matched = ordered.join(cfg, on="expt_id", validate="many_to_one")
        if matched["cc"].isna().any():
            raise ValueError(f"{day}: missing experiment settings")
        matched["day"] = day
        return matched

    def day(self, day, features=False):
        import fsspec

        next_day = str(date.fromisoformat(day) + timedelta(days=1))
        ack_cols = ["time (ns GMT)", *ACK_KEY]

        def _read_sent():
            return pd.concat(
                self.tables(day, "video_sent", fs=self._new_fs()), ignore_index=True
            ).rename(columns={"time": "sent_time_ns"})

        def _read_acks(target_day):
            return pd.concat(
                self.tables(target_day, "video_acked", usecols=ack_cols, fs=self._new_fs()),
                ignore_index=True,
            )[["time", *ACK_KEY]]

        def _read_settings():
            return self.settings(day, fs=self._new_fs())

        with ThreadPoolExecutor(max_workers=4) as pool:
            f_sent = pool.submit(_read_sent)
            f_ack0 = pool.submit(_read_acks, day)
            f_ack1 = pool.submit(_read_acks, next_day)
            f_cfg = pool.submit(_read_settings)
            sent = f_sent.result()
            ack0 = f_ack0.result()
            ack1 = f_ack1.result()
            cfg = f_cfg.result()

        sessions = sent["session_id"].unique()
        spill = ack1.loc[ack1["session_id"].isin(sessions)]
        acks = pd.concat([ack0, spill], ignore_index=True).rename(
            columns={"time": "ack_time_ns"}
        )
        matched = match_acks(sent, acks).join(cfg, on="expt_id", validate="many_to_one")
        if matched["cc"].isna().any():
            raise ValueError(f"{day}: missing experiment settings")
        matched["day"] = day
        if (
            features
            and day[:4] != "2019"
            and "snd_mss" not in matched
            and self.mss_root
        ):
            path = f"{self.mss_root.rstrip('/')}/{day_folder(day)}/snd_mss.csv"
            with fsspec.open(path, "rb") as source:
                mss = pd.read_csv(source, usecols=[*ACK_KEY, "sent_time_ns", "snd_mss"])
            matched = matched.merge(
                mss, on=[*ACK_KEY, "sent_time_ns"], how="left", validate="one_to_one"
            )
        return matched

    def ladders(self, day):
        keys = ["channel", "video_ts", "format"]

        def _load_one(measurement, value):
            table = pd.concat(
                self.tables(day, measurement, fs=self._new_fs()), ignore_index=True
            )
            vts = pd.to_numeric(table["video_ts"], errors="coerce")
            valid_key = (
                table["channel"].notna()
                & table["format"].notna()
                & vts.notna()
                & np.isfinite(vts)
                & (np.floor(vts) == vts)
            )
            table = table.loc[valid_key, [*keys, value]].copy()
            table["channel"] = table["channel"].astype(str)
            table["format"] = table["format"].astype(str)
            table["video_ts"] = vts.loc[valid_key].astype("int64")
            dedup = table.drop_duplicates()
            dups = dedup.duplicated(keys, keep=False)
            n_conf_keys = (
                int(dedup.loc[dups, keys].drop_duplicates().shape[0])
                if dups.any()
                else 0
            )
            bad = set()
            if dups.any():
                bad_pairs = dedup.loc[dups, ["channel", "video_ts"]].drop_duplicates()
                bad.update(
                    zip(
                        bad_pairs["channel"].tolist(),
                        bad_pairs["video_ts"].tolist(),
                        strict=True,
                    )
                )
                dedup = dedup.loc[~dups]
            return dedup, n_conf_keys, bad

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_sz = pool.submit(_load_one, "video_size", "size")
            f_ss = pool.submit(_load_one, "ssim", "ssim_index")
            t_sz, c_sz, b_sz = f_sz.result()
            t_ss, c_ss, b_ss = f_ss.result()

        conflict_counts = {
            "conflicting_video_size_keys": c_sz,
            "conflicting_ssim_keys": c_ss,
        }
        conflicting_ladders = b_sz | b_ss
        merged = t_sz.merge(t_ss, on=keys, validate="one_to_one")
        if conflicting_ladders:
            bad_index = pd.MultiIndex.from_tuples(
                sorted(conflicting_ladders), names=["channel", "video_ts"]
            )
            mask = ~pd.MultiIndex.from_frame(merged[["channel", "video_ts"]]).isin(
                bad_index
            )
            merged = merged.loc[mask].reset_index(drop=True)
        merged.attrs["ladder_conflicts"] = {
            **conflict_counts,
            "excluded_conflicting_ladders": len(conflicting_ladders),
        }
        return merged


INT_ACK_KEYS = ("index", "expt_id", "video_ts")
STR_ACK_KEYS = ("session_id", "channel")


def _canonicalize_ack_keys(frame, time_col):
    out = frame.copy()
    valid = pd.Series(True, index=out.index)
    ts = pd.to_numeric(out[time_col], errors="coerce")
    valid &= ts.notna() & np.isfinite(ts) & (np.floor(ts) == ts)
    for col in INT_ACK_KEYS:
        num = pd.to_numeric(out[col], errors="coerce")
        valid &= num.notna() & np.isfinite(num) & (np.floor(num) == num)
    for col in STR_ACK_KEYS:
        valid &= out[col].notna() & out[col].astype(str).str.len().gt(0)
    return out, valid, ts


def match_acks(sent, acks):
    sent = sent.reset_index(drop=True)
    sent_work, sent_valid, sent_ts = _canonicalize_ack_keys(sent, "sent_time_ns")
    acks_work, acks_valid, acks_ts = _canonicalize_ack_keys(acks, "ack_time_ns")

    invalid_sent_count = int((~sent_valid).sum())
    dropped_ack_count = int((~acks_valid).sum())

    # Sort valid sent rows chronologically; place invalid-key sent rows at end preserving denominator
    valid_sent = sent_work.loc[sent_valid].copy()
    invalid_sent = sent_work.loc[~sent_valid].copy()
    valid_sent["sent_time_ns"] = sent_ts.loc[sent_valid].astype("int64")
    for col in INT_ACK_KEYS:
        valid_sent[col] = pd.to_numeric(valid_sent[col]).astype("int64")
    for col in STR_ACK_KEYS:
        valid_sent[col] = valid_sent[col].astype(str)
    valid_sent = valid_sent.sort_values("sent_time_ns", kind="stable").reset_index(
        drop=True
    )

    valid_acks = acks_work.loc[acks_valid, ["ack_time_ns", *ACK_KEY]].copy()
    valid_acks["ack_time_ns"] = acks_ts.loc[acks_valid].astype("int64")
    for col in INT_ACK_KEYS:
        valid_acks[col] = pd.to_numeric(valid_acks[col]).astype("int64")
    for col in STR_ACK_KEYS:
        valid_acks[col] = valid_acks[col].astype(str)
    valid_acks = valid_acks.drop_duplicates().sort_values("ack_time_ns", kind="stable")

    origin = int(valid_sent["sent_time_ns"].min()) if len(valid_sent) else 0
    right = valid_acks[list(ACK_KEY)].assign(
        ack_offset=(valid_acks["ack_time_ns"] - origin).astype("int64")
    )
    valid_sent["send_offset"] = (valid_sent["sent_time_ns"] - origin).astype("int64")
    joined = pd.merge_asof(
        valid_sent,
        right,
        left_on="send_offset",
        right_on="ack_offset",
        by=list(ACK_KEY),
        direction="forward",
        allow_exact_matches=False,
    )
    collisions = valid_sent.duplicated(list(ACK_KEY), keep=False)
    if collisions.any():
        keys = valid_sent.loc[collisions, list(ACK_KEY)].drop_duplicates()
        repeated_acks = right.merge(keys, on=list(ACK_KEY), validate="many_to_one")
        by_key = {
            k: g["ack_offset"].to_numpy()
            for k, g in repeated_acks.groupby(list(ACK_KEY), sort=False)
        }
        for key, group in valid_sent[collisions].groupby(list(ACK_KEY), sort=False):
            chunks = group["send_offset"].to_numpy()
            offsets = np.full(len(chunks), np.nan)
            consumed = set()
            available = by_key.get(key, ())
            for i in reversed(range(len(chunks))):
                j = np.searchsorted(available, chunks[i], side="right")
                while j in consumed:
                    j += 1
                if j < len(available):
                    offsets[i] = available[j]
                    consumed.add(j)
            joined.loc[group.index, "ack_offset"] = offsets
    joined["tau"] = (joined["ack_offset"] - joined["send_offset"]) / 1e9
    joined["ack_time_ns"] = joined["ack_offset"].astype("Int64") + origin
    joined = joined.drop(columns=["ack_offset", "send_offset"])
    joined["invalid_ack_key"] = False

    if len(invalid_sent):
        invalid_sent["tau"] = np.nan
        invalid_sent["ack_time_ns"] = pd.Series(
            [pd.NA] * len(invalid_sent), index=invalid_sent.index, dtype="Int64"
        )
        invalid_sent["invalid_ack_key"] = True
        joined = pd.concat([joined, invalid_sent], ignore_index=True)

    joined.attrs["invalid_sent_key_rows"] = invalid_sent_count
    joined.attrs["dropped_invalid_ack_rows"] = dropped_ack_count
    return joined


def audit_day(frame, slow_threshold=750_000):
    acked = frame["tau"].notna()
    base = frame["min_rtt"] / 1e6
    rate = frame["delivery_rate"].clip(lower=1e-6)
    groups = frame.groupby("session_id", sort=False)
    previous_index = groups["index"].shift()
    reset = previous_index.notna() & (
        (frame["index"] != previous_index)
        | (frame["video_ts"] <= groups["video_ts"].shift())
    )
    below_floor = int((frame["tau"] < base).sum())
    below_rate = int((frame["tau"] < base + frame["size"] / rate).sum())
    n_acked, n = int(acked.sum()), len(frame)
    invalid_sent = int(
        frame["invalid_ack_key"].sum()
        if "invalid_ack_key" in frame
        else frame.attrs.get("invalid_sent_key_rows", 0)
    )
    dropped_acks = int(frame.attrs.get("dropped_invalid_ack_rows", 0))
    snd_mss_rows = int(frame["snd_mss"].notna().sum()) if "snd_mss" in frame else 0
    return {
        "sends": n,
        "valid_key_sends": n - invalid_sent,
        "invalid_sent_key_rows": invalid_sent,
        "dropped_invalid_ack_rows": dropped_acks,
        "session_id_count": frame["session_id"].nunique(),
        "ack_key": list(ACK_KEY),
        "matched": n_acked,
        "unacked": n - n_acked,
        "matched_fraction": n_acked / n if n else None,
        "unacked_fraction": (n - n_acked) / n if n else None,
        "video_ts_resets": int(reset.sum()),
        "slow_path_sends": int((frame["delivery_rate"] < slow_threshold).sum()),
        "slow_path_acked": int(
            (acked & (frame["delivery_rate"] < slow_threshold)).sum()
        ),
        "tau_below_min_rtt": below_floor,
        "tau_below_min_rtt_pct": 100 * below_floor / n_acked if n_acked else None,
        "tau_below_rate_floor": below_rate,
        "tau_below_rate_floor_pct": 100 * below_rate / n_acked if n_acked else None,
        "snd_mss_rows": snd_mss_rows,
        "snd_mss_missing_rows": n - snd_mss_rows,
        "estimand": "conditional duration among application-ACKed selections",
    }


class CausalFeatures:
    def __init__(self):
        self.previous = pd.DataFrame()

    def transform(self, frame, schema, split):
        frame = frame.copy()

        key = ["session_id", "channel"]
        sources = ["index", "video_ts", "ack_time_ns", "tau", "size", "sent_time_ns"]
        current = frame[key + sources]
        history = pd.concat([self.previous, current], ignore_index=True).sort_values(
            "sent_time_ns", kind="stable"
        )
        prev = history.groupby(key, sort=False)[sources].shift()
        offset = len(self.previous)
        prev = prev.reindex(range(offset, offset + len(frame))).set_axis(frame.index)
        valid = (
            (prev["ack_time_ns"] <= frame["sent_time_ns"])
            & (prev["tau"] > 0)
            & (prev["index"] == frame["index"])
            & (prev["video_ts"] < frame["video_ts"])
        ).fillna(False)
        self.previous = history.drop_duplicates(key, keep="last").reset_index(drop=True)
        frame["lagged_valid"] = valid.astype(int)
        frame["lagged_tau_1"] = prev["tau"].where(valid, 0.0)
        frame["lagged_size_1"] = prev["size"].where(valid, 0.0)
        frame["lagged_size_over_dr"] = frame["lagged_size_1"] / frame[
            "delivery_rate"
        ].clip(lower=1e-6)
        frame["lagged_size_over_cwnd"] = frame["lagged_size_1"] / frame["cwnd"].clip(
            lower=1e-6
        )
        frame["min_rtt"] /= 1e6
        frame["rtt"] /= 1e6
        frame["rtt_minus_min_rtt"] = frame["rtt"] - frame["min_rtt"]
        fields = split.features(schema)
        if not np.isfinite(frame[list(fields)].to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite pre-send inputs for {schema}")
        return frame


@dataclass(frozen=True)
class Track:
    schema: str
    days: dict[str, tuple[str, ...]]
    cc: dict[str, tuple[str, ...]]
    abrs: dict[str, tuple[str, ...]]

    def mask(self, frame, cohort):
        accepted = frame["day"].isin(self.days[cohort]) & frame["cc"].isin(
            self.cc[cohort]
        )
        if cohort in self.abrs:
            accepted &= frame["abr"].isin(self.abrs[cohort])
        else:
            accepted &= frame["abr"] != "epsilon_greedy_bba"
        return accepted


def locked_tracks(split):
    a = split.axes
    r1, r2, r3 = (
        a[key] for key in a if key.startswith(("regime_1", "regime_2", "regime_3"))
    )
    partitions = COHORTS[:3]

    def daymap(regime, suffix=""):
        return {
            cohort: tuple(regime[f"{cohort}_days{suffix}"]) for cohort in partitions
        }

    def ccmap(source, target):
        return {"train": source, "val": source, "blind_test": target}

    bbr = (r1["congestion_control_filter"],)
    train_abrs = tuple(r1["train_val_abrs"])
    result = {
        "R1": Track(
            FULL,
            daymap(r1),
            ccmap(bbr, bbr),
            {
                "train": train_abrs,
                "val": train_abrs,
                "blind_test": tuple(r1["unseen_blind_test_abrs"]),
            },
        ),
    }
    for direction in r2["directions"]:
        source, target = direction.split("->")
        result[f"R2-{direction}"] = Track(
            SHARED,
            daymap(r2),
            ccmap((source,), (target,)),
            dict.fromkeys(partitions, tuple(r2["paired_abrs"])),
        )
    for identifier, schema, suffix, cc in (
        ("R3-full", FULL, "_full", bbr),
        ("R3-shared", SHARED, "_shared", bbr),
        ("R3-shared-sensitivity", SHARED, "_shared", ("bbr", "cubic")),
    ):
        blind = tuple(r3["blind_test_days_2026"])
        if schema == FULL:
            blind = tuple(r3["blind_test_days_2025"]) + blind
        days = {
            "train": tuple(r3[f"train_days{suffix}"]),
            "val": tuple(r3[f"val_days{suffix}"]),
            "blind_test": blind,
        }
        result[identifier] = Track(schema, days, ccmap(cc, cc), {})
    return result


def assert_cohort_disjoint(session_sets):
    for a, b in combinations(COHORTS, 2):
        assert len(session_sets[a] & session_sets[b]) == 0, (
            f"session_id overlap: {a}, {b}"
        )


class CohortAssigner:
    def __init__(self):
        self.sessions = {}
        self.last_time = None

    def assign(self, session_ids, times, candidates):
        if len(times) and (
            not times.is_monotonic_increasing
            or (self.last_time is not None and times.iloc[0] < self.last_time)
        ):
            raise ValueError("Cohort assignment requires chronological sends")
        accepted = {}
        for cohort in COHORTS:
            accepted[cohort] = np.zeros(len(session_ids), dtype=bool)
        eligible = np.column_stack([candidates[cohort] for cohort in COHORTS])
        if (eligible.sum(axis=1) > 1).any():
            raise ValueError("A send qualifies for multiple cohort types")
        ids = session_ids.to_numpy()
        positions = np.flatnonzero(eligible.any(axis=1))
        for i, label in zip(positions, eligible[positions].argmax(axis=1), strict=True):
            cohort = COHORTS[label]
            if self.sessions.setdefault(ids[i], cohort) == cohort:
                accepted[cohort][i] = True
        if len(times):
            self.last_time = times.iloc[-1]
        return accepted

    def assert_disjoint(self):
        session_sets = {cohort: set() for cohort in COHORTS}
        for session, cohort in self.sessions.items():
            session_sets[cohort].add(session)
        assert_cohort_disjoint(session_sets)


def format_key(name):
    if name.isdigit():
        return (int(name),)
    resolution, crf = name.split("-")
    width, height = map(int, resolution.split("x"))
    return width, height, -int(crf)


def complete_ladders(ladders):
    columns = ["channel", "video_ts"]
    valid = np.isfinite(ladders[["size", "ssim_index"]]).all(axis=1) & (
        ladders["size"] > 0
    )
    data = ladders.loc[valid].drop_duplicates([*columns, "format"], keep=False)
    counts = data.groupby(columns, sort=False)["format"].transform("size")
    ranks = {
        name: i
        for i, name in enumerate(sorted(data["format"].unique(), key=format_key))
    }
    data = data[counts == 10].assign(rank=data.loc[counts == 10, "format"].map(ranks))
    data = data.sort_values([*columns, "rank"])
    keys = zip(
        data["channel"].to_numpy()[::10], data["video_ts"].to_numpy()[::10], strict=True
    )
    arrays = [
        data[name].to_numpy().reshape(-1, 10)
        for name in ("format", "size", "ssim_index")
    ]
    return dict(zip(keys, zip(*arrays, strict=True), strict=True))


def selected_action(ladder, chunk_format, chunk_size):
    formats, sizes, _ = ladder
    found = np.flatnonzero(formats == chunk_format)
    if found.size != 1 or sizes[found[0]] != chunk_size:
        return None
    return int(found[0])


@dataclass(frozen=True)
class PackedLadders:
    channels: dict[str, int]
    formats: dict[str, int]
    keys: np.ndarray
    format_codes: np.ndarray
    sizes: np.ndarray
    ssims: np.ndarray
    raw: dict

    def pair_frame(self, frame):
        """Vectorized equivalent of pair_contexts(frame, raw).

        Returns (positions, ladder_indices, actions) where positions are 0-based
        positional indices into `frame`.
        """
        n = len(frame)
        if n == 0 or len(self.keys) == 0:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty, empty
        vts = frame["video_ts"].to_numpy()
        if (
            vts.dtype.kind not in ("i", "u")
            or int(vts.min()) < 0
            or int(vts.max()) >= (1 << 48)
        ):
            pos_list, lidx_list, act_list = [], [], []
            raw = self.raw
            key_to_idx = getattr(self, "_key_to_idx", None)
            if key_to_idx is None:
                ch_inv = {v: k for k, v in self.channels.items()}
                key_to_idx = {
                    (ch_inv[int(k >> 48)], int(k & ((1 << 48) - 1))): i
                    for i, k in enumerate(self.keys)
                }
            for pos, row in enumerate(frame.itertuples(index=False)):
                key = (row.channel, row.video_ts)
                ladder = raw.get(key)
                if ladder is not None:
                    act = selected_action(ladder, row.format, row.size)
                    if act is not None:
                        pos_list.append(pos)
                        lidx_list.append(key_to_idx[key])
                        act_list.append(act)
            return (
                np.asarray(pos_list, dtype=np.int64),
                np.asarray(lidx_list, dtype=np.int64),
                np.asarray(act_list, dtype=np.int64),
            )

        ch_codes = frame["channel"].map(self.channels).fillna(-1).to_numpy(dtype=np.int64)
        fmt_codes = frame["format"].map(self.formats).fillna(-1).to_numpy(dtype=np.int16)
        row_sizes = frame["size"].to_numpy()
        valid_ch = (ch_codes >= 0) & (fmt_codes >= 0)
        if not valid_ch.any():
            empty = np.empty(0, dtype=np.int64)
            return empty, empty, empty
        cand_pos = np.flatnonzero(valid_ch)
        row_keys = (ch_codes[cand_pos] << 48) | vts[cand_pos].astype(np.int64)
        idx = np.searchsorted(self.keys, row_keys)
        in_range = idx < len(self.keys)
        hit = np.zeros(len(cand_pos), dtype=bool)
        if in_range.any():
            hit[in_range] = self.keys[idx[in_range]] == row_keys[in_range]
        if not hit.any():
            empty = np.empty(0, dtype=np.int64)
            return empty, empty, empty
        pos_hit = cand_pos[hit]
        lidx_hit = idx[hit]
        matches = self.format_codes[lidx_hit] == fmt_codes[pos_hit][:, None]
        found_cnt = matches.sum(axis=1)
        exact_one = found_cnt == 1
        if not exact_one.any():
            empty = np.empty(0, dtype=np.int64)
            return empty, empty, empty
        pos_hit = pos_hit[exact_one]
        lidx_hit = lidx_hit[exact_one]
        actions = matches[exact_one].argmax(axis=1)
        size_ok = self.sizes[lidx_hit, actions] == row_sizes[pos_hit]
        return pos_hit[size_ok], lidx_hit[size_ok], actions[size_ok].astype(np.int64)


def pack_ladders(ladders):
    if isinstance(ladders, PackedLadders):
        return ladders
    if not ladders:
        return PackedLadders(
            channels={},
            formats={},
            keys=np.empty(0, dtype=np.int64),
            format_codes=np.empty((0, 10), dtype=np.int16),
            sizes=np.empty((0, 10), dtype=np.float64),
            ssims=np.empty((0, 10), dtype=np.float64),
            raw=ladders,
        )
    channels = {}
    formats = {}
    m = len(ladders)
    keys = np.empty(m, dtype=np.int64)
    fmt_codes = np.empty((m, 10), dtype=np.int16)
    sizes = np.empty((m, 10), dtype=np.float64)
    ssims = np.empty((m, 10), dtype=np.float64)
    for i, ((ch, vts), (fmts, sz, q)) in enumerate(ladders.items()):
        ch_id = channels.setdefault(ch, len(channels))
        vts_int = int(vts)
        if vts_int < 0 or vts_int >= (1 << 48):
            raise ValueError(f"video_ts out of 48-bit packing range: {vts_int}")
        keys[i] = (ch_id << 48) | vts_int
        for j, name in enumerate(fmts):
            fmt_codes[i, j] = formats.setdefault(name, len(formats))
        sizes[i] = sz
        ssims[i] = q
    order = np.argsort(keys)
    return PackedLadders(
        channels=channels,
        formats=formats,
        keys=keys[order],
        format_codes=fmt_codes[order],
        sizes=sizes[order],
        ssims=ssims[order],
        raw=ladders,
    )


def epsilon_greedy_propensities(sizes, quality, buffer, epsilon=0.01, video_ts=None):
    sizes_mb = sizes / 1e6
    valid = ~((np.abs(sizes_mb - 3) < 1e-6) & (np.abs(quality - 0.85) < 1e-6))
    if len(sizes) != 10 or not valid.all():
        raise ValueError("IPS requires ten positive, available logger actions")
    lo, hi = int(sizes.argmin()), int(sizes.argmax())
    if buffer < 3.0:
        greedy = lo
    elif buffer >= 13.5:
        greedy = hi
    else:
        budget = sizes_mb[lo] + ((buffer - 3.0) / 10.5) * (sizes_mb[hi] - sizes_mb[lo])
        greedy = int(np.where(sizes_mb <= budget, quality, -np.inf).argmax())
    if video_ts is None:
        p = np.full(10, epsilon / 10)
        p[greedy] += 1 - epsilon
    elif np.random.default_rng(int(video_ts)).random() < epsilon:
        p = np.full(10, 0.1)
    else:
        p = np.eye(10)[greedy]
    return p, greedy


def synthetic_stream(day="2025-06-01", seed=42, sessions=12, chunks=12):
    rng = np.random.default_rng(seed)
    observations, acks, ladder_rows = [], [], {}
    epoch = day_boundary(day)
    for j in range(sessions):
        rate = rng.uniform(200_000, 2_000_000)
        rtt = rng.uniform(0.02, 0.15)
        for k in range(chunks):
            channel, index = ("a", 0) if k < chunks // 2 else ("b", 1)
            video_ts = VIDEO_STEP * (k if index == 0 else k - chunks // 2)
            key = (f"{day}-{j}", index, 2223, channel, video_ts)
            sent = epoch + (j * chunks + k) * 1_000_000_000
            sizes = np.arange(1, 11) * (65_000 + 750 * k)
            qualities = 0.75 + np.arange(1, 11) * 0.018
            action = rng.integers(10)
            size = int(sizes[action])
            tau = rtt + 0.25 * np.log1p(size / 180_000) + rng.uniform(0, 0.12)
            row = dict(zip(ACK_KEY, key, strict=True))
            observations.append(
                row
                | {
                    "sent_time_ns": sent,
                    "cwnd": 32 + k,
                    "in_flight": k % 6,
                    "min_rtt": rtt * 1e6,
                    "rtt": (rtt + 0.01) * 1e6,
                    "delivery_rate": rate,
                    "size": size,
                    "format": f"{action:02d}",
                    "ssim_index": qualities[action],
                    "buffer": 0.3 + k / 8,
                    "cum_rebuf": 0.0,
                    "cc": "bbr",
                    "abr": "epsilon_greedy_bba",
                    "day": day,
                    "commit": BBA_SOURCE,
                }
            )
            if (j + k) % 31:
                acks.append(row | {"ack_time_ns": sent + round(tau * 1e9)})
            ladder_rows[channel, video_ts] = [
                (channel, video_ts, f"{m:02d}", sizes[m], qualities[m])
                for m in range(10)
            ]
    sent = pd.DataFrame(observations)
    if day.startswith("2019"):
        sent = sent.drop(columns=["buffer", "cum_rebuf"])
    ladders = pd.DataFrame(
        [r for group in ladder_rows.values() for r in group],
        columns=["channel", "video_ts", "format", "size", "ssim_index"],
    )
    return match_acks(sent, pd.DataFrame(acks)), ladders
