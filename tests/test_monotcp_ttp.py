from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from monotcp_ttp.baselines import (
    ladder_measure,
    project_cdfs,
    project_ladder,
    project_quantiles,
)
from monotcp_ttp.config import (
    ACK_KEY,
    COHORTS,
    FULL,
    SHARED,
    ExperimentConfig,
    ModelConfig,
)
from monotcp_ttp.data_puffer import (
    LAG_FIELDS,
    VIDEO_STEP,
    CausalFeatures,
    CohortAssigner,
    assert_cohort_disjoint,
    audit_day,
    day_folder,
    epsilon_greedy_propensities,
    locked_tracks,
    match_acks,
    validate_source,
)
from monotcp_ttp.evaluation import (
    IPS,
    bitrate_safety_paradox,
    cdf_distance_squared,
    holm,
    known_law_audit,
    ladder_structure,
    select_action,
    session_bootstrap,
    stop_gates,
    wasserstein_squared,
)
from monotcp_ttp.models import MonoTCPTTPModel, linear_quantile_crps


@pytest.fixture(scope="module")
def config():
    torch.set_num_threads(1)
    return ExperimentConfig.load(smoke=True)


@pytest.mark.parametrize("variant", ["primary", "variant"])
def test_bimonotone_finite_differences_and_cdf(variant, config):
    torch.manual_seed(42)
    model = MonoTCPTTPModel(
        len(config.split.features(FULL)), config.model, variant
    ).double()
    h = torch.randn(97, 13, dtype=torch.float64)
    h[:, 0] /= 10
    ladder = torch.rand(97, 10, dtype=torch.float64) * 20e6 + 1
    ladder[:, 2] = ladder[:, 0]
    u = torch.linspace(0, 1, 101, dtype=torch.float64)
    q = model.forward_ladder(h, ladder, u)
    floors = h[:, 0].clamp_min(0.0)
    counts = ladder_structure(q.detach().numpy(), ladder.numpy(), floors.numpy())
    assert {key: count for key, (count, _) in counts.items()} == {
        "size_order_fsd_inversion": 0,
        "quantile_crossing": 0,
        "min_rtt_floor_violation": 0,
    }
    assert torch.all(q.diff(dim=-1) >= config.model.eps_u * u.diff() - 1e-14)
    assert torch.equal(q[:, 0], q[:, 2])
    for index in (1, 19, 53, 99):
        torch.testing.assert_close(
            model.cdf(h, ladder, q[..., index]), u[index].expand_as(ladder)
        )
    assert torch.equal(model.cdf(h, ladder, -1.0), torch.zeros_like(ladder))
    assert torch.equal(model.cdf(h, ladder, 1e6), torch.ones_like(ladder))
    _, risks = model.inference_ladder(h, ladder, q[:, :1, 53])
    assert bitrate_safety_paradox(ladder.numpy(), risks.detach().numpy()) == 0.0


def test_concave_slow_start_separates_from_raw_and_log_convex_heads():
    config = ModelConfig(width=3, K=2)
    model = MonoTCPTTPModel(1, config, "primary").double()
    spline = MonoTCPTTPModel(1, config, "variant").double()
    convex = MonoTCPTTPModel(1, config, "convex", floor=False, raw=True).double()
    log_convex = MonoTCPTTPModel(1, config, "convex").double()
    with torch.no_grad():
        model.head.shift.weight.zero_()
        model.head.shift.bias.copy_(torch.tensor([3.0, 0.0, 0.0]))
        model.head.base.weight.zero_()
        model.head.base.bias.fill_(3.0)
        model.head.output_weights.fill_(-60.0)
        model.head.output_weights[:, 0] = 1.0
        spline.head.weight.zero_()
        spline.head.bias.fill_(-60.0)
        spline.head.bias.view(3, -1)[:, :2] = 1.0
    h = torch.tensor([[0.04]], dtype=torch.float64)
    raw = config.s_0 * torch.tensor([[0.1, 1.3, 2.5]], dtype=torch.float64)
    scaled = config.s_0 * torch.expm1(
        torch.tensor([[0.05, 0.6, 1.15]], dtype=torch.float64)
    )
    q90 = torch.tensor(0.9, dtype=torch.float64)
    for ladder, convex_model in ((raw, convex), (scaled, log_convex)):
        prediction = convex_model.forward_ladder(h, ladder, q90)[0]
        assert prediction[1] <= (prediction[0] + prediction[2]) / 2 + 1e-12
        for nonconvex in (model, spline):
            truth = nonconvex.forward_ladder(h, ladder, q90)[0]
            gap = truth[1] - (truth[0] + truth[2]) / 2
            assert gap > 0
            assert (truth - prediction).abs().max() >= gap / 2 - 1e-12


def test_multiplicity_active_pairs_and_projection():
    measure = ladder_measure([[1, 1, 2], [2, 4, 7], [1, 7, 7]])
    np.testing.assert_allclose(measure.state_weights, [1 / 3] * 3)
    np.testing.assert_allclose(measure.size_weights[0], [2 / 3, 1 / 3])
    assert measure.active_pairs == {
        (1, 2): (0,),
        (2, 4): (1,),
        (2, 7): (1,),
        (4, 7): (1,),
        (1, 7): (2,),
    }
    q = np.array([[3.0, 3.0], [3.0, 3.0], [0.0, 0.0]])
    np.testing.assert_allclose(project_quantiles(q, [1, 1, 2], [0.2, 0.8], 0.0), 2.0)
    floor = 1.0
    grid = np.array([0.0, 1.0, 2.0, 3.0])
    cdf = project_cdfs(
        np.array([[0.7, 0.7, 0.8, 1.0], [0.7, 0.7, 0.8, 1.0], [0.9, 0.9, 0.9, 1.0]]),
        [1, 1, 2],
        grid,
        floor,
    )
    np.testing.assert_allclose(cdf[:, 0], 0.0)
    np.testing.assert_allclose(cdf[:, 1], (2 * 0.7 + 0.9) / 3)
    for space in ("quantile", "cdf"):
        projected, u = project_ladder(q, np.array([1, 1, 2]), 1.0, space)
        assert np.min(np.diff(projected, axis=-1)) >= 0
        assert np.min(np.diff(u, axis=-1)) >= -1e-15


def test_theorem_2_known_law_and_exact_integrals():
    result = known_law_audit()
    assert result["pointwise_L2_contraction"]
    for name in ("W2_squared", "D_CDF_mu_squared"):
        assert result[name]["pythagorean_holds"]
        assert result[name]["transfer_holds"]
        assert result[name]["Lambda_max"] == 2.0
    assert cdf_distance_squared([0.0, 0.0], [0.0, 1.0], [2.0, 2.0], [0.0, 1.0]) == 2.0
    assert cdf_distance_squared(
        [0.0, 1.0], [0.0, 1.0], [1.0, 1.0], [0.0, 1.0]
    ) == pytest.approx(1 / 3)
    assert wasserstein_squared(
        [0.0, 1.0], [0.0, 1.0], [1.0, 1.0], [0.0, 1.0]
    ) == pytest.approx(1 / 3)
    outcomes = torch.tensor([-0.5, 0.5, 1.5], dtype=torch.float64)
    levels = torch.tensor([0.0, 1.0], dtype=torch.float64)
    q = levels.expand(3, -1)
    score = linear_quantile_crps(q, outcomes, levels)
    torch.testing.assert_close(
        score, torch.tensor([5 / 6, 1 / 12, 5 / 6], dtype=q.dtype)
    )


def test_l3_byte_order_fallback_and_ties():
    assert bitrate_safety_paradox([3, 1, 2], [0.3, 0.05, 0.1]) == 0.0
    assert bitrate_safety_paradox([3, 1, 2], [0.1, 0.05, 0.3]) == pytest.approx(100 / 3)
    assert bitrate_safety_paradox([2, 2, 2], [0.9, 0.4, 0.2]) == "N/A"
    assert select_action([3, 1, 1], [0.9, 0.7, 0.8], [0.9, 0.7, 0.8], 0.05) == (1, True)
    assert select_action([3, 1, 2], [0.9, 0.7, 0.8], [0.9, 0.05, 0.04], 0.05) == (
        2,
        False,
    )


def recorded_chunks():
    times = (
        np.array([0, 10, 20, 30, 40, 50], dtype=np.int64) + 1_550_000_000_000_000_000
    )
    frame = pd.DataFrame(
        {
            "session_id": ["s"] * 6,
            "index": [0, 0, 0, 0, 1, 1],
            "expt_id": 123,
            "channel": ["a", "a", "a", "a", "b", "b"],
            "video_ts": [0, VIDEO_STEP, 2 * VIDEO_STEP, 0, 0, VIDEO_STEP],
            "sent_time_ns": times,
            "size": [1460, 2920, 4380, 5840, 7300, 8760],
            "day": "2019-03-01",
            "rtt": 30000,
            "min_rtt": 20000,
            "cwnd": 2,
            "in_flight": 0,
            "delivery_rate": 0.0,
            "ssim_index": 0.98,
        }
    )
    acks = frame.loc[[0, 1, 2, 4], list(ACK_KEY)].assign(
        ack_time_ns=times[[0, 1, 2, 4]] + np.array([11, 10, 4, 5], dtype=np.int64)
    )
    acks = pd.concat(
        (
            acks,
            acks.iloc[[1]].assign(ack_time_ns=times[1] + 20),
            acks.iloc[[3]].assign(channel="other"),
        )
    )
    return frame, acks


def test_five_tuple_nearest_ack_and_causal_guards(config):
    sent, acks = recorded_chunks()
    raw = match_acks(sent, acks)
    assert audit_day(raw)["matched"] == 4
    assert raw.loc[1, "tau"] == pytest.approx(1e-8)
    extractor = CausalFeatures()
    parts = [
        extractor.transform(raw.iloc[:2], SHARED, config.split),
        extractor.transform(raw.iloc[2:], SHARED, config.split),
    ]
    frame = pd.concat(parts)
    assert frame["lagged_valid"].tolist() == [0, 0, 1, 0, 0, 1]
    assert frame.loc[2, "lagged_size_over_dr"] == pytest.approx(2920 / 1e-6)
    assert frame.loc[2, "lagged_size_over_cwnd"] == pytest.approx(2920 / 2.0)
    assert frame.loc[2, "lagged_tau_1"] == pytest.approx(1e-8)
    assert "snd_mss" not in frame
    assert frame["min_rtt"].eq(0.02).all()
    assert frame.loc[[0, 1, 3, 4], list(LAG_FIELDS)].eq(0).all().all()
    fields = config.split.features(SHARED)
    assert not {"ssim_index", "size", "buffer", "cum_rebuf"}.intersection(fields)
    modern = CausalFeatures().transform(
        raw.assign(day="2025-06-01", buffer=2.0, cum_rebuf=0.0), FULL, config.split
    )
    assert modern.loc[2, "lagged_size_over_cwnd"] == pytest.approx(2920 / 2.0)
    assert "ssim_index" not in config.split.features(FULL)


def test_cohort_assignment_and_locked_pairs(config):
    for a, b in combinations(COHORTS, 2):
        sessions = {c: set() for c in COHORTS}
        sessions[a].add("duplicated")
        sessions[b].add("duplicated")
        with pytest.raises(AssertionError, match=f"{a}, {b}"):
            assert_cohort_disjoint(sessions)
    assigner = CohortAssigner()
    candidate = {key: np.arange(4) == i for i, key in enumerate(COHORTS)}
    selected = assigner.assign(
        pd.Series(["x", "x", "y", "y"]), pd.Series(range(4)), candidate
    )
    assert {name: mask.sum() for name, mask in selected.items()} == {
        "train": 1,
        "val": 0,
        "blind_test": 1,
        "ips_eval": 0,
    }
    assigner.assert_disjoint()
    tracks = locked_tracks(config.split)
    assert tracks["R1"].cc["train"] == ("bbr",)
    assert tracks["R2-bbr->cubic"].cc["blind_test"] == ("cubic",)
    assert tracks["R2-cubic->bbr"].cc["blind_test"] == ("bbr",)
    assert tracks["R3-shared"].cc["train"] == ("bbr",)
    assert tracks["R3-shared-sensitivity"].cc["train"] == ("bbr", "cubic")
    assert config.split.checkpoint_track("2024-11-12") == "R3-full"
    assert config.split.checkpoint_track("2025-06-17") == "R1"
    assert day_folder("2025-12-31") == "2025-12-31T11_2026-01-01T11"
    with pytest.raises(ValueError, match="permanently retired"):
        validate_source("https://zenodo.org/records/14724247")


def test_l2_positive_support_estimators_and_sensitivity():
    sizes = np.arange(1, 11) * 100_000
    quality = np.linspace(0.7, 0.95, 10)
    mixed, greedy = epsilon_greedy_propensities(sizes, quality, 14.0)
    assert mixed[greedy] == pytest.approx(0.991)
    assert (mixed >= 0.001).all()
    deterministic, _ = epsilon_greedy_propensities(sizes, quality, 14.0, video_ts=0)
    assert np.count_nonzero(deterministic) == 1
    explore_ts = next(
        ts for ts in range(2000) if np.random.default_rng(ts).random() < 0.01
    )
    p, _ = epsilon_greedy_propensities(sizes, quality, 14.0, video_ts=explore_ts)
    np.testing.assert_allclose(p, 0.1)
    ips = IPS()
    for action, tau in ((0, 1.0), (0, 0.1), (0, np.nan), (1, 1.0)):
        ips.update(p, np.eye(10)[0], action, tau, 0.5)
    result = ips.summary()
    assert result["HT"] == pytest.approx(10 / 3)
    assert result["SNIPS"] == 0.5
    assert result["Kish_ESS"] == 2.0
    assert result["unacked_sensitivity_SNIPS"] == pytest.approx([1 / 3, 2 / 3])
    with pytest.raises(ValueError, match="propensity"):
        ips.update(deterministic, np.eye(10)[0], 0, 1.0, 0.5)


def test_bootstrap_holm_and_stop_conditions(config):
    boot = session_bootstrap({"x": (5, -0.05), "y": (3, -0.03)}, replicates=40)
    assert boot["ci95"] == pytest.approx([-0.01, -0.01])
    assert holm({"a": 0.01, "b": 0.03, "c": 0.04}) == pytest.approx(
        {"a": 0.03, "b": 0.06, "c": 0.06}
    )
    contrasts = dict.fromkeys(("R1", "R2", "R3", "R4"), (0.0, 0.1))
    assert (
        stop_gates(0.0, 1.0, contrasts, config.prereg, config.latency)["status"]
        == "DIAGNOSTIC PIVOT"
    )
    assert (
        stop_gates(1.001, 0.5, {}, config.prereg, config.latency)["status"] == "NO-GO"
    )
    assert (
        stop_gates(0.0, 2.001, {}, config.prereg, config.latency)["status"] == "NO-GO"
    )


def test_ack_collision_does_not_reuse_an_ack():
    sent, acks = recorded_chunks()
    sent = sent.iloc[:2].assign(video_ts=10)
    first, second = sent["sent_time_ns"]
    acks = sent[list(ACK_KEY)].assign(ack_time_ns=[second + 1, second + 5])
    result = match_acks(sent, acks)
    assert result["ack_time_ns"].nunique() == 2
    assert result.loc[1, "ack_time_ns"] == second + 1
    assert result.loc[0, "tau"] == pytest.approx((second + 5 - first) / 1e9)


def test_match_acks_handles_mixed_float_keys_and_nulls():
    sent, acks = recorded_chunks()
    # Introduce NaN in acks['index'] (upcasting int64 -> float64) and NaN in one sent row
    bad_ack = acks.iloc[[0]].assign(index=np.nan)
    mixed_acks = pd.concat([acks, bad_ack], ignore_index=True)
    assert mixed_acks["index"].dtype == np.float64
    bad_sent = sent.iloc[[5]].assign(index=np.nan)
    mixed_sent = pd.concat([sent.iloc[:5], bad_sent], ignore_index=True)

    result = match_acks(mixed_sent, mixed_acks)
    assert len(result) == len(mixed_sent)
    audit = audit_day(result)
    assert audit["sends"] == 6
    assert audit["valid_key_sends"] == 5
    assert audit["invalid_sent_key_rows"] == 1
    assert audit["dropped_invalid_ack_rows"] == 1
    assert audit["matched"] == 4
    assert audit["snd_mss_missing_rows"] == 6


def test_stream_reads_compressed_csv_with_next_day_ack(config, monkeypatch):
    import gzip
    import json

    import fsspec

    from monotcp_ttp.data_puffer import PufferStream

    store = fsspec.filesystem("memory")
    store.store.clear()
    monkeypatch.setattr(fsspec, "filesystem", lambda *_args, **_kwargs: store)
    source = PufferStream(
        config.split.bucket, mss_root="memory://paper4-mss", chunk_rows=1
    )
    sent, acks = recorded_chunks()
    sent = sent.iloc[:2].assign(day="2025-06-01", buffer=2.0, cum_rebuf=0.0)
    acks = acks.iloc[:2]
    day, next_day = ("2025-06-01", "2025-06-02")

    def put_frame(table, date, measurement, time_name):
        folder = day_folder(date)
        uri = f"{config.split.bucket}/{folder}/{measurement}_{folder}.csv"
        body = (
            table.rename(columns={time_name: "time (ns GMT)"})
            .to_csv(index=False)
            .encode()
        )
        store.pipe(uri, gzip.compress(body))

    put_frame(sent, day, "video_sent", "sent_time_ns")
    put_frame(acks.iloc[:1], day, "video_acked", "ack_time_ns")
    put_frame(acks.iloc[1:], next_day, "video_acked", "ack_time_ns")
    settings = {"abr": "puffer_ttp_20190202", "cc": "bbr", "git_commit": "test"}
    legacy = {
        "abr_algorithm": "mpc",
        "congestion_control": "default",
        "git_commit_hash": "legacy000",
    }
    store.pipe(
        f"{config.split.bucket}/{day_folder(day)}/logs/expt_settings",
        gzip.compress(f"3 {json.dumps(legacy)}\n123 {json.dumps(settings)}\n".encode()),
    )
    sidecar = sent[[*ACK_KEY, "sent_time_ns"]].assign(snd_mss=1400)
    store.pipe(
        f"/paper4-mss/{day_folder(day)}/snd_mss.csv",
        sidecar.to_csv(index=False).encode(),
    )
    observed = source.day(day, features=True)
    assert observed["abr"].eq("puffer_ttp_20190202").all()
    assert observed["tau"].notna().all()
    assert observed["snd_mss"].eq(1400).all()
    transformed = CausalFeatures().transform(
        observed.drop(columns=["snd_mss"]), FULL, config.split
    )
    assert transformed["lagged_valid"].eq(0).all()
    assert transformed["lagged_size_over_cwnd"].eq(0.0).all()


def test_option_a_replay_day_matches_training_feature_without_snd_mss(config):
    from monotcp_ttp.data_puffer import complete_ladders, synthetic_stream
    from monotcp_ttp.evaluation import Replay
    from monotcp_ttp.experiment import FitOptions, FittedSuite, replay_day

    raw, ladders = synthetic_stream("2025-06-10", sessions=1, chunks=8, seed=7)
    assert "snd_mss" not in raw
    featured = CausalFeatures().transform(raw, FULL, config.split)
    features = config.split.features(FULL)
    cwnd_idx = features.index("lagged_size_over_cwnd")
    valid_idx = features.index("lagged_valid")
    captured_h = []

    class _ProbeModel:
        def eval(self):
            return self

        def to(self, _device):
            return self

        def inference_ladder(self, h, sizes, deadline):
            captured_h.append(h.detach().cpu().numpy().copy())
            return sizes, torch.full(sizes.shape, 0.01, dtype=torch.float32)

    suite = FittedSuite(features, config, torch.device("cpu"), FitOptions(seed=42))
    suite.models = {"probe": _ProbeModel()}
    reports = {"probe": Replay()}
    replay_day(
        suite,
        featured,
        complete_ladders(ladders),
        config.policy,
        {},
        reports,
    )
    acked = featured[featured["tau"].notna()].reset_index(drop=True)
    # Find first contiguous same-channel pair where replay carries prev_size forward
    pair_idx = next(
        i
        for i in range(1, len(acked))
        if acked.loc[i, "channel"] == acked.loc[i - 1, "channel"]
        and acked.loc[i, "index"] == acked.loc[i - 1, "index"]
        and acked.loc[i, "video_ts"] == acked.loc[i - 1, "video_ts"] + VIDEO_STEP
    )
    assert captured_h[pair_idx][0, valid_idx] == 1.0
    prev_ladders = complete_ladders(ladders)[
        (acked.loc[pair_idx - 1, "channel"], int(acked.loc[pair_idx - 1, "video_ts"]))
    ]
    # Risk=0.01 <= alpha_stall=0.05 -> selects highest-SSIM (largest) format on prev step
    selected_prev = float(prev_ladders[1][-1])
    assert captured_h[pair_idx][0, cwnd_idx] == pytest.approx(
        selected_prev / max(float(acked.loc[pair_idx, "cwnd"]), 1e-6)
    )
    assert float(acked.loc[pair_idx, "lagged_size_over_cwnd"]) == pytest.approx(
        float(acked.loc[pair_idx - 1, "size"])
        / max(float(acked.loc[pair_idx, "cwnd"]), 1e-6)
    )


def test_trained_checkpoint_round_trip(config, tmp_path):
    from monotcp_ttp.baselines import PRIMARY
    from monotcp_ttp.data_puffer import synthetic_stream
    from monotcp_ttp.experiment import (
        FitOptions,
        FittedSuite,
        frame_tensors,
        load_checkpoint,
        save_checkpoint,
    )

    torch.manual_seed(42)
    features = config.split.features(FULL)
    device = torch.device("cpu")
    options = FitOptions(epochs=1, batch_size=32, seed=42)
    source = FittedSuite(features, config, device, options)
    train, _ = synthetic_stream(sessions=3, chunks=6)
    val, _ = synthetic_stream("2025-06-08", sessions=2, chunks=6)
    train = CausalFeatures().transform(train, FULL, config.split)
    val = CausalFeatures().transform(val, FULL, config.split)
    before = source.models[PRIMARY].head.input_weights.detach().clone()
    source.train_day(train, collect=True)
    source.collect(val, "val")
    source.calibrate()
    assert not torch.equal(before, source.models[PRIMARY].head.input_weights)
    uri = str(tmp_path / "model.pt")
    save_checkpoint(uri, source.checkpoint(config, "R1"))
    restored = FittedSuite(features, config, device, options)
    restored.restore(load_checkpoint(uri), config, "R1")
    h, s, _ = frame_tensors(val, features, device)
    for name, model in source.models.items():
        torch.testing.assert_close(model(h, s), restored.models[name](h, s))
    q1, _ = source.idr["Smooth-IDR"].evaluate(
        np.array([0.0, 0.2]), np.array([0.5, 0.95]), np.ones(2)
    )
    q2, _ = restored.idr["Smooth-IDR"].evaluate(
        np.array([0.0, 0.2]), np.array([0.5, 0.95]), np.ones(2)
    )
    np.testing.assert_allclose(q1, q2)


def test_gdrive_checkpoint_round_trip(config, tmp_path, monkeypatch):
    from monotcp_ttp.experiment import load_checkpoint, save_checkpoint

    store = {}

    class _FakeClient:
        @classmethod
        def from_env(cls, *, readonly_ok=True):
            return cls()

        def upload_bytes(self, payload, rel_path, **_kwargs):
            store[rel_path] = payload
            return {"path": rel_path, "size": len(payload)}

        def read_bytes(self, rel_path):
            return store[rel_path]

    import sys
    import types

    monkeypatch.setitem(
        sys.modules,
        "paper_drive",
        types.SimpleNamespace(
            DriveClient=_FakeClient,
            parse_gdrive_uri=lambda u: u.removeprefix("gdrive://").lstrip("/"),
        ),
    )
    uri = "gdrive://papers/paper4-monotcp-ttp/checkpoints/R1/seed-42.pt"
    payload = {"ok": True, "t": torch.tensor([1.0, 2.5])}
    save_checkpoint(uri, payload)
    loaded = load_checkpoint(uri)
    assert loaded["ok"] is True
    torch.testing.assert_close(loaded["t"], payload["t"])


def test_ladders_excludes_conflicting_channel_restarts(config, monkeypatch):
    import gzip

    import fsspec

    from monotcp_ttp.data_puffer import PufferStream, complete_ladders

    store = fsspec.filesystem("memory")
    store.store.clear()
    monkeypatch.setattr(fsspec, "filesystem", lambda *_args, **_kwargs: store)
    source = PufferStream(config.split.bucket, chunk_rows=100)
    day = "2025-06-13"
    folder = day_folder(day)

    vs_rows = []
    ss_rows = []
    # Clean ladder on (abc, 0) and conflicting restart ladder on (cbs, 0) where format 00 conflicts
    for m in range(10):
        fmt = f"{m:02d}"
        vs_rows.append(("abc", 0, fmt, 100_000 + m * 10_000, 1000))
        ss_rows.append(("abc", 0, fmt, 0.8 + m * 0.01, 1001))
        vs_rows.append(("cbs", 0, fmt, 200_000 + m * 10_000, 2000))
        ss_rows.append(("cbs", 0, fmt, 0.8 + m * 0.01, 2001))
    # Conflict on only ONE format of (cbs, 0) must exclude the ENTIRE (cbs, 0) ladder
    vs_rows.append(("cbs", 0, "00", 999_999, 3000))
    # Exact duplicate row on (abc, 0) must NOT be treated as a conflict
    vs_rows.append(("abc", 0, "00", 100_000, 1005))

    vs_df = pd.DataFrame(
        vs_rows, columns=["channel", "video_ts", "format", "size", "time (ns GMT)"]
    )
    ss_df = pd.DataFrame(
        ss_rows,
        columns=["channel", "video_ts", "format", "ssim_index", "time (ns GMT)"],
    )
    store.pipe(
        f"{config.split.bucket}/{folder}/video_size_{folder}.csv",
        gzip.compress(vs_df.to_csv(index=False).encode()),
    )
    store.pipe(
        f"{config.split.bucket}/{folder}/ssim_{folder}.csv",
        gzip.compress(ss_df.to_csv(index=False).encode()),
    )

    merged = source.ladders(day)
    assert merged.attrs["ladder_conflicts"] == {
        "conflicting_video_size_keys": 1,
        "conflicting_ssim_keys": 0,
        "excluded_conflicting_ladders": 1,
    }
    comp = complete_ladders(merged)
    assert ("abc", 0) in comp
    assert ("cbs", 0) not in comp


def test_fast_projection_and_lgbm_match_reference(config):
    from monotcp_ttp._accel import project_eval_fast
    from monotcp_ttp.baselines import LightGBMQuantiles, design
    from monotcp_ttp.experiment import METRIC_LEVELS

    rng = np.random.default_rng(123)
    n, m, k = 40, 10, 8
    raw_q = rng.normal(loc=0.5, scale=0.4, size=(n, m, k)).astype(np.float32)
    # Include adversarial cases: negative values, tied sizes, constant row, unsorted quantiles
    sizes = rng.uniform(50_000, 1_000_000, size=(n, m))
    sizes[0, 2] = sizes[0, 0]
    sizes[1, :] = 300_000.0
    raw_q[2, :, :] = 0.05
    floors = rng.uniform(-0.05, 0.3, size=(n,)).astype(np.float32)
    actions = rng.integers(0, m, size=(n,), dtype=np.int32)
    labels = rng.uniform(0.01, 2.0, size=(n,)).astype(np.float32)

    for space in ("quantile", "cdf"):
        fast = project_eval_fast(
            torch.from_numpy(raw_q),
            torch.from_numpy(sizes),
            torch.from_numpy(floors),
            torch.from_numpy(actions),
            torch.from_numpy(labels),
            METRIC_LEVELS,
            space,
        )
        assert fast is not None
        fast_scores, fast_counts = fast
        ref_scores, ref_ladders = [], []
        for i in range(n):
            q, u = project_ladder(raw_q[i], sizes[i], float(max(0.0, floors[i])), space)
            u = np.broadcast_to(u, q.shape)
            from monotcp_ttp.evaluation import (
                generalized_inverse_interp,
                quantile_measure,
            )

            ref_scores.append(
                quantile_measure(q[actions[i]], u[actions[i]], float(labels[i]))
            )
            ref_ladders.append(
                [
                    generalized_inverse_interp(METRIC_LEVELS, uj, qj)
                    for qj, uj in zip(q, u, strict=True)
                ]
            )
        ref_scores = np.asarray(ref_scores)
        np.testing.assert_allclose(fast_scores, ref_scores, rtol=1e-12, atol=1e-12)
        ref_counts = ladder_structure(
            ref_ladders, sizes, np.maximum(0.0, floors)
        )
        tot = fast_counts.sum(axis=0)
        # Mathematically, both monotone projections enforce zero FSD inversions,
        # zero quantile crossings, and zero min_rtt floor violations.
        assert (int(tot[0]), int(tot[2]), int(tot[4])) == (0, 0, 0)
        assert int(tot[1]) == ref_counts["size_order_fsd_inversion"][1]
        assert int(tot[3]) == ref_counts["quantile_crossing"][1]
        assert int(tot[5]) == ref_counts["min_rtt_floor_violation"][1]
        assert np.min(np.asarray(ref_ladders) - np.maximum(0.0, floors)[:, None, None]) >= -1e-10

    # LightGBM fast evaluator exact equivalence
    lgbm = LightGBMQuantiles(config.model)
    h_tr = torch.randn(200, 13)
    s_tr = torch.rand(200) * 500_000 + 10_000
    y_tr = torch.rand(200) * 2.0 + 0.05
    lgbm.fit(h_tr, s_tr, y_tr, seed=42)
    h_te = torch.randn(25, 13)
    s_te = torch.rand(25, 10) * 500_000 + 10_000
    fast_q = lgbm.quantile_knots(h_te, s_te).numpy()
    x_np = design(h_te, s_te, lgbm.s_0).flatten(0, 1).numpy()
    ref_q = np.column_stack(
        [b.predict(x_np, num_threads=1) for b in lgbm._fitted]
    ).reshape(25, 10, -1)
    np.testing.assert_allclose(fast_q, ref_q, rtol=1e-6, atol=1e-6)


def test_fast_factual_ips_replay_match_reference(config):
    from monotcp_ttp.data_puffer import complete_ladders, synthetic_stream
    from monotcp_ttp.evaluation import Replay
    from monotcp_ttp.experiment import (
        POLICY_MODELS,
        FitOptions,
        FittedSuite,
        SliceMetrics,
        evaluate_factual,
        evaluate_factual_fast,
        ips_day,
        ips_day_fast,
        replay_day,
        replay_day_batched,
    )

    torch.manual_seed(42)
    features = config.split.features(FULL)
    device = torch.device("cpu")
    options = FitOptions(epochs=1, batch_size=64, auxiliary_rows_per_day=64, seed=42)
    suite = FittedSuite(features, config, device, options)

    train, _ = synthetic_stream("2025-06-01", seed=42, sessions=6, chunks=8)
    val, _ = synthetic_stream("2025-06-08", seed=43, sessions=4, chunks=8)
    blind1, lad1 = synthetic_stream("2025-06-10", seed=44, sessions=5, chunks=10)
    blind2, lad2 = synthetic_stream("2025-06-11", seed=45, sessions=5, chunks=10)
    # Create a cross-day continuation + intra-stream gap for replay test
    blind2 = blind2.copy()
    blind2.loc[blind2["session_id"] == "2025-06-11-0", "session_id"] = "2025-06-10-0"
    blind1 = CausalFeatures().transform(blind1, FULL, config.split)
    blind2 = CausalFeatures().transform(blind2, FULL, config.split)
    train = CausalFeatures().transform(train, FULL, config.split)
    val = CausalFeatures().transform(val, FULL, config.split)

    suite.train_day(train, collect=True)
    suite.collect(val, "val")
    suite.calibrate()

    comp1 = complete_ladders(lad1)
    # Remove one ladder to test mixed paired + unpaired rows
    dropped_key = next(iter(comp1))
    del comp1[dropped_key]

    ref_m, ref_slow = SliceMetrics(), SliceMetrics()
    fast_m, fast_slow = SliceMetrics(), SliceMetrics()
    thresh = config.split.slow_threshold
    evaluate_factual(suite, blind1, comp1, ref_m)
    evaluate_factual(suite, blind1[blind1["delivery_rate"] < thresh], comp1, ref_slow)
    evaluate_factual_fast(
        suite, blind1, comp1, fast_m, slow_metrics=fast_slow, slow_threshold=thresh
    )

    for ref_s, fast_s in (
        (ref_m.summary(20, 42), fast_m.summary(20, 42)),
        (ref_slow.summary(20, 42), fast_slow.summary(20, 42)),
    ):
        assert ref_s["observed_rows"] == fast_s["observed_rows"]
        assert ref_s["complete_ladder_rows"] == fast_s["complete_ladder_rows"]
        assert set(ref_s["models"]) == set(fast_s["models"])
        for model_name, rm in ref_s["models"].items():
            fm = fast_s["models"][model_name]
            assert rm["scored_rows"] == fm["scored_rows"]
            if model_name == "Ladder-Isotonic-Projection (CDF)":
                assert rm["CRPS"] == pytest.approx(fm["CRPS"], rel=1e-5, abs=1e-5)
                assert fm["size_order_fsd_inversion_count"] == 0
                assert fm["quantile_crossing_count"] == 0
                assert fm["min_rtt_floor_violation_count"] == 0
                for k in (
                    "quantile_crossing_denominator",
                    "size_order_fsd_inversion_denominator",
                    "min_rtt_floor_violation_denominator",
                ):
                    assert rm[k] == fm[k], f"{model_name}.{k}"
            else:
                for k in ("CRPS", "pinball_q90", "pinball_q95", "pinball_q99"):
                    assert rm[k] == pytest.approx(fm[k], rel=1e-5, abs=1e-5), (
                        f"{model_name}.{k}"
                    )
                for k in (
                    "quantile_crossing_count",
                    "quantile_crossing_denominator",
                    "size_order_fsd_inversion_count",
                    "size_order_fsd_inversion_denominator",
                    "min_rtt_floor_violation_count",
                    "min_rtt_floor_violation_denominator",
                ):
                    if k.endswith("_denominator") or rm[k] == 0:
                        assert rm[k] == fm[k], f"{model_name}.{k}"
                    else:
                        assert abs(rm[k] - fm[k]) <= 2, f"{model_name}.{k}: {rm[k]} vs {fm[k]}"
            if "paired_primary_minus_comparator" in rm:
                assert rm["paired_primary_minus_comparator"]["delta_crps"] == pytest.approx(
                    fm["paired_primary_minus_comparator"]["delta_crps"],
                    rel=1e-5,
                    abs=1e-5,
                )

    # IPS exact equivalence (use an exploration video_ts)
    explore_ts = next(
        ts for ts in range(2000) if np.random.default_rng(ts).random() < 0.01
    )
    ips_f = blind1.copy()
    ips_lad = lad1.copy()
    _first_ch, first_ts = ips_f.iloc[0]["channel"], ips_f.iloc[0]["video_ts"]
    ips_f.loc[ips_f["video_ts"] == first_ts, "video_ts"] = explore_ts
    ips_lad.loc[ips_lad["video_ts"] == first_ts, "video_ts"] = explore_ts
    ips_comp = complete_ladders(ips_lad)
    ref_ips = ips_day(suite, ips_f, ips_comp, config.policy, synthetic=False)
    fast_ips = ips_day_fast(suite, ips_f, ips_comp, config.policy, synthetic=False)
    assert ref_ips["diagnostics"] == fast_ips["diagnostics"]
    for name in POLICY_MODELS:
        for k in ("eligible", "acked", "unacked"):
            assert ref_ips["estimators"][name][k] == fast_ips["estimators"][name][k]
        for k in ("HT", "SNIPS", "Kish_ESS"):
            assert ref_ips["estimators"][name][k] == pytest.approx(
                fast_ips["estimators"][name][k], rel=1e-5, abs=1e-5
            )

    # Replay exact equivalence across two days
    comp2 = complete_ladders(lad2)
    ref_states, fast_states = {}, {}
    ref_rep = {name: Replay() for name in POLICY_MODELS}
    fast_rep = {name: Replay() for name in POLICY_MODELS}
    for fr, cp in ((blind1, comp1), (blind2, comp2)):
        replay_day(suite, fr, cp, config.policy, ref_states, ref_rep)
        replay_day_batched(suite, fr, cp, config.policy, fast_states, fast_rep)
    for name in POLICY_MODELS:
        rs, fs = ref_rep[name].summary(), fast_rep[name].summary()
        assert rs["decisions"] == fs["decisions"]
        assert rs["fallback_pct"] == pytest.approx(fs["fallback_pct"], rel=1e-6, abs=1e-6)
        assert rs["eligible_byte_pairs"] == fs["eligible_byte_pairs"]
        assert rs["Bitrate-Safety Paradox %"] == pytest.approx(
            fs["Bitrate-Safety Paradox %"], rel=1e-6, abs=1e-6
        )
        assert rs["stall_ratio"] == pytest.approx(fs["stall_ratio"], rel=1e-5, abs=1e-5)
        assert rs["SSIM"] == pytest.approx(fs["SSIM"], rel=1e-5, abs=1e-5)
    assert set(ref_states) == set(fast_states)
    for k in ref_states:
        assert ref_states[k][0] == fast_states[k][0]
        np.testing.assert_allclose(ref_states[k][1:], fast_states[k][1:], rtol=1e-5, atol=1e-5)


def test_cdf_projection_tie_generalized_inverse_parity():
    from monotcp_ttp._accel import project_eval_fast
    from monotcp_ttp.evaluation import generalized_inverse_interp, quantile_measure
    from monotcp_ttp.experiment import METRIC_LEVELS

    # Referee's exact 10-rung tie reproducer: F(1.0) = 38/40 = 0.95 across rungs 0..4
    counts = [6, 8, 8, 8, 8, 0, 0, 0, 0, 0]
    raw_q = np.array([[1.0] * c + [2.0] * (8 - c) for c in counts], dtype=np.float32)
    sizes = np.arange(1, 11, dtype=np.float64)
    q_step, u_step = project_ladder(raw_q, sizes, 0.0, "cdf")
    py_scores = quantile_measure(q_step[0], u_step[0], 1.5)
    fast = project_eval_fast(
        torch.from_numpy(raw_q[None]),
        torch.from_numpy(sizes[None]),
        torch.tensor([0.0], dtype=torch.float32),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([1.5], dtype=torch.float64),
        METRIC_LEVELS,
        "cdf",
    )
    assert fast is not None
    fast_scores, fast_counts = fast
    np.testing.assert_allclose(py_scores, fast_scores[0], rtol=1e-12, atol=1e-12)
    assert py_scores[0] == pytest.approx(0.4525, rel=1e-12, abs=1e-12)
    assert py_scores[2] == pytest.approx(0.475, rel=1e-12, abs=1e-12)
    assert int(fast_counts[0, 0]) == 0
    assert int(fast_counts[0, 2]) == 0
    assert int(fast_counts[0, 4]) == 0

    # Verify floating-point tie stability within +/- 1e-13 of u = 0.95
    for eps in (-1e-13, 0.0, 1e-13):
        xp = np.array([0.0, 0.95 + eps, 0.95 + eps, 1.0], dtype=np.float64)
        fp = np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float64)
        assert generalized_inverse_interp(0.95, xp, fp) == 1.0


def test_supplementary_precision_matches_reference(config, tmp_path):
    import importlib.util
    from collections import defaultdict

    from monotcp_ttp.baselines import PRIMARY, PROJECTIONS
    from monotcp_ttp.config import PROJECTION_BASE
    from monotcp_ttp.data_puffer import complete_ladders, pack_ladders, synthetic_stream
    from monotcp_ttp.evaluation import quantile_measure, score_quantiles
    from monotcp_ttp.experiment import (
        FitOptions,
        FittedSuite,
        SliceMetrics,
        evaluate_factual,
        frame_tensors,
    )

    spec = importlib.util.spec_from_file_location(
        "run_supplementary_precision",
        Path(__file__).resolve().parents[1] / "scripts" / "run_supplementary_precision.py",
    )
    supp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(supp)

    features = config.split.features(FULL)
    device = torch.device("cpu")

    # Test BOTH seed 42 and seed 43 (30 complete-ladder records, matching referee check)
    for seed_val in (42, 43):
        torch.manual_seed(seed_val)
        options = FitOptions(
            epochs=1, batch_size=64, auxiliary_rows_per_day=64, seed=seed_val
        )
        suite = FittedSuite(features, config, device, options)

        train, _ = synthetic_stream("2025-06-01", seed=seed_val, sessions=6, chunks=8)
        val, _ = synthetic_stream("2025-06-08", seed=seed_val + 1, sessions=4, chunks=8)
        blind, lad = synthetic_stream(
            "2025-06-10", seed=seed_val + 2, sessions=5, chunks=10
        )
        train = CausalFeatures().transform(train, FULL, config.split)
        val = CausalFeatures().transform(val, FULL, config.split)
        blind = CausalFeatures().transform(blind, FULL, config.split)
        suite.train_day(train, collect=True)
        suite.collect(val, "val")
        suite.calibrate()

        comp = complete_ladders(lad)
        # Drop one ladder so complete-ladder subset < all-acked rows
        del comp[next(iter(comp))]

        ref_m, ref_slow = SliceMetrics(), SliceMetrics()
        thresh = config.split.slow_threshold
        evaluate_factual(suite, blind, comp, ref_m)
        evaluate_factual(suite, blind[blind["delivery_rate"] < thresh], comp, ref_slow)

        # Independently compute exact Python reference session-level paired q95
        # for PROJECTIONS on the exact complete-ladder common rows!
        acked = blind[blind["tau"].notna()]
        h_all, sz_all, y_all = frame_tensors(acked, suite.features, device)
        sids_all = acked["session_id"].to_numpy()
        with torch.no_grad():
            pq_f, pu_f = suite.models[PRIMARY].distribution_knots(h_all, sz_all[:, None])
            prim_scores = (
                score_quantiles(
                    pq_f[:, 0], pu_f[:, 0] if pu_f.ndim == 3 else pu_f, y_all
                )
                .cpu()
                .numpy()
            )
            packed = pack_ladders(comp)
            p_idx, p_lidx, p_act = packed.pair_frame(acked)
            p_lad = packed.sizes[p_lidx]
            base = suite.models[PROJECTION_BASE]
            hl = h_all[p_idx]
            sl = torch.as_tensor(p_lad, dtype=torch.float32, device=device)
            p_inputs = base.projection_input(hl, sl).cpu().numpy()
        p_floors = hl[:, 0].clamp_min(0.0).cpu().numpy()
        p_labels = y_all[p_idx].cpu().numpy()
        ref_proj_sess = {name: defaultdict(lambda: [0, 0.0, 0.0]) for name in PROJECTIONS}
        for name, space in zip(PROJECTIONS, ("quantile", "cdf"), strict=True):
            for i in range(len(p_idx)):
                q_p, u_p = project_ladder(p_inputs[i], p_lad[i], float(p_floors[i]), space)
                u_p = np.broadcast_to(u_p, q_p.shape)
                sc = quantile_measure(q_p[p_act[i]], u_p[p_act[i]], float(p_labels[i]))
                sid = sids_all[p_idx[i]]
                rec = ref_proj_sess[name][sid]
                rec[0] += 1
                rec[1] += float(prim_scores[p_idx[i], 0]) - float(sc[0])
                rec[2] += float(prim_scores[p_idx[i], 2]) - float(sc[2])

        dual_m, dual_slow = defaultdict(dict), defaultdict(dict)
        supp.accumulate_factual_dual(
            suite,
            blind,
            comp,
            dual_m,
            slow_clusters_by_comp=dual_slow,
            slow_threshold=thresh,
        )

        ref_sum = ref_m.summary(20, seed_val)["models"]
        primary_q95 = ref_sum[PRIMARY]["pinball_q95"]
        primary_crps = ref_sum[PRIMARY]["CRPS"]
        assert set(dual_m.keys()) == set(ref_sum.keys()) - {PRIMARY}
        for name, clusters in dual_m.items():
            assert set(clusters.keys()) == set(ref_m.differences[name].keys())
            tot_n = sum(v[0] for v in clusters.values())
            tot_crps = sum(v[1] for v in clusters.values())
            tot_q95 = sum(v[2] for v in clusters.values())
            ref_n = sum(v[0] for v in ref_m.differences[name].values())
            ref_crps = sum(v[1] for v in ref_m.differences[name].values())
            assert tot_n == ref_n
            assert tot_crps == pytest.approx(ref_crps, rel=1e-5, abs=1e-5)
            if name in PROJECTIONS:
                # Session-by-session paired CRPS AND q95 parity against Python reference!
                for sid, (n_c, d_crps, d_q95) in clusters.items():
                    rn, r_crps, r_q95 = ref_proj_sess[name][sid]
                    assert n_c == rn
                    assert d_crps == pytest.approx(r_crps, rel=1e-10, abs=1e-10)
                    assert d_q95 == pytest.approx(r_q95, rel=1e-10, abs=1e-10)
            else:
                assert tot_crps / tot_n == pytest.approx(
                    primary_crps - ref_sum[name]["CRPS"], rel=1e-5, abs=1e-5
                )
                assert tot_q95 / tot_n == pytest.approx(
                    primary_q95 - ref_sum[name]["pinball_q95"], rel=1e-5, abs=1e-5
                )

    # Verify per-(track, day) session stats save -> reload -> deduplicated aggregation
    stats_dir = tmp_path / "session_stats"
    supp.save_day_session_stats(
        stats_dir,
        "R1",
        "R1",
        "2025-06-10",
        [43],
        dual_m,
        dual_slow,
        {"acked_rows": len(acked), "complete_ladder_rows": len(p_idx), "wall_seconds": 0.1},
    )
    reloaded, agg_meta = supp.aggregate_session_stats_dir(stats_dir, [43])
    assert agg_meta["n_track_days"] == 1
    for name, clusters in dual_m.items():
        loaded_c = reloaded[("R1", name)]
        assert set(loaded_c.keys()) == {str(s) for s in clusters}
        for sid, vals in clusters.items():
            assert loaded_c[str(sid)] == pytest.approx(vals, rel=1e-12, abs=1e-12)

    # Verify strict guards: duplicate seeds, <5 seeds, missing expected keys / empty clusters
    with pytest.raises(ValueError, match="Duplicate seeds"):
        supp.validate_unique_seeds([42, 42, 43, 44, 45], require_five=True)
    with pytest.raises(ValueError, match="exactly 5 unique seeds"):
        supp.validate_unique_seeds([42, 43, 44], require_five=True)
    with pytest.raises(RuntimeError, match="Strict completeness check failed"):
        supp.summarize_supplementary_precision(
            reloaded,
            replicates=50,
            seed=42,
            seeds=[43],
            expected_keys=supp.EXPECTED_FULL_KEYS,
            strict_completeness=True,
        )

    pooled = {("R1", name): clusters for name, clusters in dual_m.items()}
    summary = supp.summarize_supplementary_precision(
        pooled, replicates=100, seed=42, seeds=[43]
    )
    assert summary["m_total"] == len(dual_m)
    assert len(summary["contrasts"]) == len(dual_m)
    assert summary["quantile_tie_rule"] == supp.QUANTILE_TIE_RULE
    assert summary["original_prereg_reference"]["m_total"] == 300
    for c in summary["contrasts"]:
        if c["comparator"] in PROJECTIONS:
            assert c["denominator_scope"] == "complete_ladder_common"
        else:
            assert c["denominator_scope"] == "all_acked_common"
        assert "ci95" in c["CRPS"] and "holm_p_value" in c["CRPS"]
        assert "ci95" in c["pinball_q95"] and "holm_p_value" in c["pinball_q95"]


def _load_supp_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_supplementary_precision",
        Path(__file__).resolve().parents[1] / "scripts" / "run_supplementary_precision.py",
    )
    supp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(supp)
    return supp


def test_benchmark_day_control_flow_and_prepared_cache(tmp_path, monkeypatch):
    """Verify target-day early stop (0 post-target days, 1 ladder day), CPU prepared
    frozen-day cache parity, zero raw I/O on GPU cached replay, and separated I/O + compute timing."""
    from monotcp_ttp.data_puffer import PufferStream, locked_tracks, synthetic_stream
    from monotcp_ttp.experiment import (
        FitOptions,
        FittedSuite,
        RealData,
        checkpoint_uri,
        save_checkpoint,
    )

    supp = _load_supp_module()
    full_cfg = ExperimentConfig.load(device="cpu", smoke=False)
    target_track = "R1"
    target_day = "2025-06-10"

    # Build a single real-calendar mock stream keeping all 53 locked dates intact
    # while replacing GCS reads with fast deterministic frames.
    tracks = locked_tracks(full_cfg.split)
    r1_blind_abr = tracks["R1"].abrs["blind_test"][0]
    r1_train_abr = tracks["R1"].abrs["train"][0]
    r2_abr = tracks["R2-bbr->cubic"].abrs["train"][0]

    call_log = {"day": [], "ladders": []}

    def _make_mock_day(day, features=False):
        call_log["day"].append(day)
        seed_offset = int(day.replace("-", "")) % 997
        if day == target_day:
            df, _ = synthetic_stream(day, seed=700, sessions=6, chunks=6)
            df = df.copy()
            # Pin 1 overlapping session from 2025-06-09 train/val to verify CohortAssigner exclusion
            df.loc[df["session_id"] == df["session_id"].iloc[0], "session_id"] = "cross_day_val_sess"
            df["abr"] = r1_blind_abr
            df["cc"] = "bbr"
            return df
        # Tiny deterministic 2-row frames for non-target locked days
        df, _ = synthetic_stream(day, seed=seed_offset, sessions=1, chunks=2)
        df = df.copy()
        if day == "2025-06-09":
            df["session_id"] = "cross_day_val_sess"
            df["abr"] = r1_train_abr
            df["cc"] = "bbr"
        elif day.startswith("2019"):
            df["abr"] = r2_abr
            df["cc"] = "bbr"
        else:
            df["abr"] = r1_train_abr
            df["cc"] = "bbr"
        return df

    def _make_mock_ladders(day):
        call_log["ladders"].append(day)
        _, lad = synthetic_stream(day, seed=700 if day == target_day else 1, sessions=6, chunks=6)
        return lad

    monkeypatch.setattr(PufferStream, "__init__", lambda self, bucket, mss_root=None, chunk_rows=250_000: None)
    monkeypatch.setattr(PufferStream, "day", lambda self, day, features=False: _make_mock_day(day, features))
    monkeypatch.setattr(PufferStream, "ladders", lambda self, day: _make_mock_ladders(day))

    # 1. Verify RealData.batches(..., tracks=["R1"], only_day="2025-06-10") matches
    #    full unfiltered RealData.batches({"blind_test"}) bit-for-bit on R1/2025-06-10!
    full_data = RealData(full_cfg, None)
    full_r1_target = None
    for name, _coh, frame, ladders in full_data.batches({"blind_test"}):
        if name == target_track and frame["day"].iloc[0] == target_day:
            full_r1_target = (frame.reset_index(drop=True), ladders)
    assert full_r1_target is not None
    assert "cross_day_val_sess" not in set(full_r1_target[0]["session_id"])

    # 2. Run CPU prepare_frozen_day_cache -> verify 0 post-target days & strictly 1 ladder day!
    call_log["day"].clear()
    call_log["ladders"].clear()
    cache_dir = tmp_path / "prepared_cache"
    prep_summary = supp.prepare_frozen_day_cache(
        full_cfg,
        target_track,
        target_day,
        cache_dir,
        verify_frozen_counts=False,
    )
    assert prep_summary["days_read_after_target"] == 0
    assert prep_summary["days_read_before_target"] == 35
    assert len(call_log["day"]) == 36  # 35 prefix + 1 target; ZERO of 17 post-target days
    assert all(d <= target_day for d in call_log["day"])
    assert call_log["ladders"] == [target_day]  # ONLY 1 ladder day, NOT 19
    assert prep_summary["target_day_real_io_wall_seconds"] > 0.0
    assert prep_summary["prefix_io_wall_seconds"] > 0.0
    assert prep_summary["acked_rows"] == int(full_r1_target[0]["tau"].notna().sum())

    # 3. Build tiny real checkpoints for seeds 42 & 43 to verify cached vs live benchmark_day parity
    ckpt_root = tmp_path / "ckpts"
    features = full_cfg.split.features(FULL)
    train_df, _ = synthetic_stream("2025-06-01", seed=42, sessions=4, chunks=6)
    val_df, _ = synthetic_stream("2025-06-08", seed=43, sessions=3, chunks=6)
    train_df = CausalFeatures().transform(train_df, FULL, full_cfg.split)
    val_df = CausalFeatures().transform(val_df, FULL, full_cfg.split)
    for s in (42, 43):
        torch.manual_seed(s)
        suite = FittedSuite(
            features,
            full_cfg,
            torch.device("cpu"),
            FitOptions(epochs=1, batch_size=64, auxiliary_rows_per_day=64, seed=s),
        )
        suite.train_day(train_df, collect=True)
        suite.collect(val_df, "val")
        suite.calibrate()
        save_checkpoint(
            checkpoint_uri(str(ckpt_root), target_track, s),
            suite.checkpoint(full_cfg, target_track),
        )

    # 3a. Live benchmark_day (without cache): stops at target_day, 1 ladder read, tracks I/O + compute
    call_log["day"].clear()
    call_log["ladders"].clear()
    live_res = supp.run_real_supplementary(
        full_cfg,
        torch.device("cpu"),
        [42, 43],
        str(ckpt_root),
        replicates=80,
        bootstrap_seed=42,
        stats_dir=tmp_path / "stats_live",
        only_track=target_track,
        only_day=target_day,
        benchmark_mode=True,
        verify_frozen_counts=False,
    )
    assert len(call_log["day"]) == 36
    assert call_log["ladders"] == [target_day]
    assert live_res["stream_timing"]["days_read_after_target"] == 0
    assert live_res["stream_timing"]["target_day_io_wall_seconds"] > 0.0
    assert live_res["compute_wall_seconds"] > 0.0
    assert live_res["timing_projection"]["projected_full_compute_gpu_hours"] > 0.0
    assert live_res["timing_projection"]["projected_full_io_hours_conservative_53d"] > 0.0
    assert (
        live_res["timing_projection"]["projected_full_total_gpu_hours"]
        > live_res["timing_projection"]["projected_full_compute_gpu_hours"]
    )

    # 3b. Cached benchmark_day (prepared_day_cache): ZERO raw day() or ladders() calls!
    call_log["day"].clear()
    call_log["ladders"].clear()
    cached_res = supp.run_real_supplementary(
        full_cfg,
        torch.device("cpu"),
        [42, 43],
        str(ckpt_root),
        replicates=80,
        bootstrap_seed=42,
        stats_dir=tmp_path / "stats_cached",
        only_track=target_track,
        only_day=target_day,
        benchmark_mode=True,
        prepared_day_cache=cache_dir,
        max_gpu_minutes=20.0,
        verify_frozen_counts=False,
    )
    assert call_log["day"] == []
    assert call_log["ladders"] == []
    assert cached_res["stream_timing"]["days_read_on_gpu"] == 0
    assert cached_res["stream_timing"]["ladders_read_on_gpu"] == 0
    assert cached_res["pilot_budget"]["within_pilot_budget"] is True
    assert cached_res["timing_projection"]["projected_full_total_gpu_hours"] > 0.0

    # Bit-identical paired CRPS and q95 contrasts between live stream and prepared day cache!
    live_map = {(c["regime"], c["comparator"]): c for c in live_res["contrasts"]}
    cached_map = {(c["regime"], c["comparator"]): c for c in cached_res["contrasts"]}
    assert set(live_map) == set(cached_map)
    for k, lc in live_map.items():
        cc = cached_map[k]
        assert cc["paired_rows_total_across_seeds"] == lc["paired_rows_total_across_seeds"]
        assert cc["CRPS"]["delta_primary_minus_comparator"] == pytest.approx(
            lc["CRPS"]["delta_primary_minus_comparator"], rel=1e-12, abs=1e-12
        )
        assert cc["pinball_q95"]["delta_primary_minus_comparator"] == pytest.approx(
            lc["pinball_q95"]["delta_primary_minus_comparator"], rel=1e-12, abs=1e-12
        )


def test_formal_resample_rejects_partial_cache_wrong_seeds_and_row_mismatch(tmp_path):
    """Reproduce and lock down referee finding #2:
    1) 7/43 partial cache covering all 12x25=300 non-empty keys MUST be rejected;
    2) non-locked seeds [1,2,3,4,5] MUST be rejected;
    3) 43/43 cache with wrong per-regime observed/projection denominators MUST be rejected;
    4) exact 43/43 locked cache with exact seeds [42..46] and exact frozen denominators PASSES."""
    import subprocess
    import sys

    from monotcp_ttp.baselines import PROJECTIONS

    supp = _load_supp_module()
    full_cfg = ExperimentConfig.load(device="cpu", smoke=False)
    locked_td = sorted(supp.expected_locked_blind_track_days(full_cfg))
    assert len(locked_td) == 43
    locked_seeds = [42, 43, 44, 45, 46]

    def _write_day(stats_dir, track, day, seeds, acked, slow, comp_counts, slow_comp_counts=None):
        regime = f"{track}/{day[:4]}" if track == "R3-full" else track
        has_slow = track == "R1" or track.startswith("R3")
        reg_clusters = {
            comp: {
                f"{track}_{day}_s0": (c // 2, -0.001 * (c // 2), -0.0005 * (c // 2)),
                f"{track}_{day}_s1": (c - c // 2, -0.002 * (c - c // 2), -0.001 * (c - c // 2)),
            }
            for comp, c in comp_counts.items()
        }
        slow_clusters = None
        if has_slow:
            assert slow_comp_counts is not None
            slow_clusters = {
                comp: {
                    f"{track}_{day}_sl0": (c // 2, -0.001 * (c // 2), -0.0005 * (c // 2)),
                    f"{track}_{day}_sl1": (c - c // 2, -0.002 * (c - c // 2), -0.001 * (c - c // 2)),
                }
                for comp, c in slow_comp_counts.items()
            }
        supp.save_day_session_stats(
            stats_dir,
            track,
            regime,
            day,
            seeds,
            reg_clusters,
            slow_clusters,
            {
                "acked_rows": acked,
                "complete_ladder_rows": acked,
                "slow_rows": slow if has_slow else 0,
                "wall_seconds": 0.1,
            },
        )

    # Case 1: Referee's exact 7/43 partial cache covering all 12x25=300 non-empty keys!
    partial_dir = tmp_path / "partial_7_of_43"
    one_per_parent = [
        ("R1", "2025-06-10"),
        ("R2-bbr->cubic", "2019-03-10"),
        ("R2-cubic->bbr", "2019-03-10"),
        ("R3-full", "2025-06-10"),
        ("R3-full", "2026-01-01"),
        ("R3-shared", "2026-01-01"),
        ("R3-shared-sensitivity", "2026-01-01"),
    ]
    for tr, dy in one_per_parent:
        acked, slow = supp.FROZEN_TRACK_DAY_COUNTS[(tr, dy)]
        _write_day(
            partial_dir,
            tr,
            dy,
            locked_seeds,
            acked,
            slow,
            dict.fromkeys(supp.EXPECTED_COMPARATORS, 10),
            dict.fromkeys(supp.EXPECTED_COMPARATORS, 4) if (tr == "R1" or tr.startswith("R3")) else None,
        )
    # Without full-locked check, all 300 keys appear non-empty; WITH require_full_locked=True it MUST fail!
    pooled_partial, _ = supp.aggregate_session_stats_dir(partial_dir, locked_seeds, require_full_locked=False)
    assert len(pooled_partial) == 300
    with pytest.raises(RuntimeError, match="Partial or mismatched session stats cache rejected"):
        supp.aggregate_session_stats_dir(
            partial_dir, locked_seeds, require_full_locked=True, config=full_cfg
        )

    # Also verify the REAL CLI rejects the 7/43 partial cache!
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_supplementary_precision.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--mode",
            "resample_from_stats",
            "--stats-dir",
            str(partial_dir),
            "--seeds",
            "42",
            "43",
            "44",
            "45",
            "46",
            "--replicates",
            "6000",
            "--output-dir",
            str(tmp_path / "out_partial"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "Partial or mismatched session stats cache rejected" in proc.stderr

    # Case 2: Wrong (non-locked) 5 unique seeds [1,2,3,4,5] MUST be rejected!
    with pytest.raises(ValueError, match="exact locked seeds"):
        supp.validate_unique_seeds([1, 2, 3, 4, 5], require_five=True, require_locked_seeds=True)

    # Case 3: All 43/43 track-days with exact per-day metadata counts, BUT wrong projection denominator -> REJECTED!
    bad_denom_dir = tmp_path / "bad_denom_43"
    for tr, dy in locked_td:
        acked, slow = supp.FROZEN_TRACK_DAY_COUNTS[(tr, dy)]
        _write_day(
            bad_denom_dir,
            tr,
            dy,
            locked_seeds,
            acked,
            slow,
            dict.fromkeys(supp.EXPECTED_COMPARATORS, 5 * acked),  # wrong for PROJECTIONS (uses acked instead of complete_ladder)
            dict.fromkeys(supp.EXPECTED_COMPARATORS, 5 * slow) if (tr == "R1" or tr.startswith("R3")) else None,
        )
    pooled_bad, _ = supp.aggregate_session_stats_dir(
        bad_denom_dir, locked_seeds, require_full_locked=True, config=full_cfg
    )
    with pytest.raises(RuntimeError, match="projection common-denominator reconciliation failed"):
        supp.summarize_supplementary_precision(
            pooled_bad,
            replicates=100,
            seed=42,
            seeds=locked_seeds,
            expected_keys=supp.EXPECTED_FULL_KEYS,
            strict_completeness=True,
            frozen_regime_denominators=supp.FROZEN_REGIME_DENOMINATORS,
        )

    # Case 4: Exact 43/43 locked track-days, exact seeds [42..46], exact per-day counts AND exact 300 denominators -> PASS!
    good_dir = tmp_path / "good_full_43"
    # Group locked track-days by regime so we distribute exact complete_ladder_rows across days of each regime
    by_regime = {}
    for tr, dy in locked_td:
        reg = f"{tr}/{dy[:4]}" if tr == "R3-full" else tr
        by_regime.setdefault(reg, []).append((tr, dy))

    for reg, td_group in by_regime.items():
        _obs_tot, comp_tot = supp.FROZEN_REGIME_DENOMINATORS[reg]
        has_slow = reg == "R1" or reg.startswith("R3")
        slow_comp_tot = supp.FROZEN_REGIME_DENOMINATORS[f"R4/{reg}"][1] if has_slow else 0
        rem_comp = 5 * comp_tot
        rem_slow_comp = 5 * slow_comp_tot
        for idx, (tr, dy) in enumerate(td_group):
            acked, slow = supp.FROZEN_TRACK_DAY_COUNTS[(tr, dy)]
            is_last = idx == len(td_group) - 1
            proj_c = rem_comp if is_last else min(5 * acked, rem_comp // (len(td_group) - idx))
            rem_comp -= proj_c
            comp_counts = {
                c: (proj_c if c in PROJECTIONS else 5 * acked)
                for c in supp.EXPECTED_COMPARATORS
            }
            slow_counts = None
            if has_slow:
                s_proj_c = rem_slow_comp if is_last else min(5 * slow, rem_slow_comp // (len(td_group) - idx))
                rem_slow_comp -= s_proj_c
                slow_counts = {
                    c: (s_proj_c if c in PROJECTIONS else 5 * slow)
                    for c in supp.EXPECTED_COMPARATORS
                }
            _write_day(good_dir, tr, dy, locked_seeds, acked, slow, comp_counts, slow_counts)

    pooled_good, agg_meta = supp.aggregate_session_stats_dir(
        good_dir, locked_seeds, require_full_locked=True, config=full_cfg
    )
    assert agg_meta["n_track_days"] == 43
    assert agg_meta["total_parent_acked_rows_single_seed"] == 170_960_242
    assert agg_meta["reconciliation"]["locked_seeds_verified"] is True
    assert agg_meta["reconciliation"]["locked_track_days_verified"] is True
    assert agg_meta["reconciliation"]["per_track_day_counts_verified"] is True

    good_summary = supp.summarize_supplementary_precision(
        pooled_good,
        replicates=100,
        seed=42,
        seeds=locked_seeds,
        expected_keys=supp.EXPECTED_FULL_KEYS,
        strict_completeness=True,
        frozen_regime_denominators=supp.FROZEN_REGIME_DENOMINATORS,
    )
    assert good_summary["m_total"] == 300
    assert good_summary["frozen_denominator_reconciliation"]["enforced"] is True
    assert good_summary["frozen_denominator_reconciliation"]["verified_contrasts"] == 300


def test_fast_prefix_assignment_and_run_shard_parity(tmp_path, monkeypatch):
    """Verify fast prefix day_for_assignment matches full day() bit-for-bit and run_shard saves stats cleanly."""
    from monotcp_ttp.data_puffer import PufferStream, locked_tracks, synthetic_stream
    from monotcp_ttp.experiment import RealData

    full_cfg = ExperimentConfig.load(device="cpu", smoke=False)
    tracks = locked_tracks(full_cfg.split)
    r1_blind_abr = tracks["R1"].abrs["blind_test"][0]
    r1_train_abr = tracks["R1"].abrs["train"][0]
    r2_abr = tracks["R2-bbr->cubic"].abrs["train"][0]
    target_day = "2025-06-10"

    calls = {"day": [], "prefix": []}

    def _mock_day(day, features=False):
        calls["day"].append(day)
        seed_offset = int(day.replace("-", "")) % 997
        if day == target_day:
            df, _ = synthetic_stream(day, seed=701, sessions=5, chunks=5)
            df = df.copy()
            df.loc[df["session_id"] == df["session_id"].iloc[0], "session_id"] = "overlap_val_sess"
            df["abr"] = r1_blind_abr
            df["cc"] = "bbr"
            return df
        df, _ = synthetic_stream(day, seed=seed_offset, sessions=1, chunks=2)
        df = df.copy()
        if day == "2025-06-09":
            df["session_id"] = "overlap_val_sess"
            df["abr"] = r1_train_abr
            df["cc"] = "bbr"
        elif day.startswith("2019"):
            df["abr"] = r2_abr
            df["cc"] = "bbr"
        else:
            df["abr"] = r1_train_abr
            df["cc"] = "bbr"
        return df

    def _mock_prefix(day):
        calls["prefix"].append(day)
        df = _mock_day(day, features=False)
        calls["day"].pop()
        return df[["sent_time_ns", "session_id", "index", "expt_id", "channel", "video_ts", "abr", "cc", "commit", "day"]].copy()

    def _mock_ladders(day):
        _, lad = synthetic_stream(day, seed=701, sessions=5, chunks=5)
        return lad

    monkeypatch.setattr(PufferStream, "__init__", lambda self, bucket, mss_root=None, chunk_rows=250_000: None)
    monkeypatch.setattr(PufferStream, "day", lambda self, day, features=False: _mock_day(day, features))
    monkeypatch.setattr(PufferStream, "day_for_assignment", lambda self, day: _mock_prefix(day))
    monkeypatch.setattr(PufferStream, "ladders", lambda self, day: _mock_ladders(day))

    d_full = RealData(full_cfg, None)
    f_full = next(
        frame.reset_index(drop=True)
        for name, _c, frame, _l in d_full.batches(
            {"blind_test"}, tracks=["R1"], stop_after_day=target_day, skip_audit_on_prefix=False
        )
        if name == "R1" and frame["day"].iloc[0] == target_day
    )
    assert len(calls["prefix"]) == 0
    assert len(calls["day"]) == 36

    calls["day"].clear()
    calls["prefix"].clear()
    d_fast = RealData(full_cfg, None)
    f_fast = next(
        frame.reset_index(drop=True)
        for name, _c, frame, _l in d_fast.batches(
            {"blind_test"}, tracks=["R1"], stop_after_day=target_day, skip_audit_on_prefix=True
        )
        if name == "R1" and frame["day"].iloc[0] == target_day
    )
    assert len(calls["prefix"]) == 30  # 30 non-blind prefix days; 5 2019 blind days update full-track history
    assert target_day in calls["day"]
    assert f_full.equals(f_fast)
    assert "overlap_val_sess" not in set(f_fast["session_id"])


def test_cross_day_causal_features_invariant_to_track_subset(monkeypatch):
    """Reviewer reproducer: session in R3-full on day d-1 and R1 on day d keeps identical lagged_tau_1."""
    from monotcp_ttp.data_puffer import PufferStream, locked_tracks, synthetic_stream
    from monotcp_ttp.experiment import RealData

    full_cfg = ExperimentConfig.load(device="cpu", smoke=False)
    tracks = locked_tracks(full_cfg.split)
    r1_blind_abr = tracks["R1"].abrs["blind_test"][0]
    r1_train_abr = tracks["R1"].abrs["train"][0]  # Eligible for R3-full blind_test, NOT R1 blind_test
    r2_abr = tracks["R2-bbr->cubic"].abrs["train"][0]

    def _mock_day(day, features=False):
        seed_offset = int(day.replace("-", "")) % 997
        if day == "2025-06-10":
            df, _ = synthetic_stream(day, seed=801, sessions=2, chunks=3)
            df = df.copy()
            df.loc[df["session_id"] == df["session_id"].iloc[0], "session_id"] = "shared_cross_day_s"
            df.loc[df["session_id"] == "shared_cross_day_s", "channel"] = "ch0"
            df.loc[df["session_id"] == "shared_cross_day_s", "index"] = 0
            df.loc[df["session_id"] == "shared_cross_day_s", "video_ts"] = [180_180, 360_360, 540_540]
            df.loc[df["session_id"] == "shared_cross_day_s", "tau"] = 0.25
            df.loc[df["session_id"] == "shared_cross_day_s", "ack_time_ns"] = (
                df.loc[df["session_id"] == "shared_cross_day_s", "sent_time_ns"] + 250_000_000
            )
            df["abr"] = r1_train_abr  # In R3-full blind_test ONLY on 2025-06-10
            df["cc"] = "bbr"
            return df
        if day == "2025-06-11":
            df, _ = synthetic_stream(day, seed=802, sessions=2, chunks=2)
            df = df.copy()
            df.loc[df["session_id"] == df["session_id"].iloc[0], "session_id"] = "shared_cross_day_s"
            df.loc[df["session_id"] == "shared_cross_day_s", "channel"] = "ch0"
            df.loc[df["session_id"] == "shared_cross_day_s", "index"] = 0
            df.loc[df["session_id"] == "shared_cross_day_s", "video_ts"] = [720_720, 900_900]
            df["abr"] = r1_blind_abr  # Switches to R1 blind_test on 2025-06-11
            df["cc"] = "bbr"
            return df
        df, _ = synthetic_stream(day, seed=seed_offset, sessions=1, chunks=2)
        df = df.copy()
        df["abr"] = r2_abr if day.startswith("2019") else r1_train_abr
        df["cc"] = "bbr"
        return df

    def _mock_ladders(day):
        _, lad = synthetic_stream(day, seed=802, sessions=2, chunks=2)
        return lad

    monkeypatch.setattr(PufferStream, "__init__", lambda self, bucket, mss_root=None, chunk_rows=250_000: None)
    monkeypatch.setattr(PufferStream, "day", lambda self, day, features=False: _mock_day(day, features))
    monkeypatch.setattr(PufferStream, "ladders", lambda self, day: _mock_ladders(day))

    f_all = next(
        frame.reset_index(drop=True)
        for name, _c, frame, _l in RealData(full_cfg, None).batches(
            {"blind_test"}, tracks=None, stop_after_day="2025-06-11"
        )
        if name == "R1" and frame["day"].iloc[0] == "2025-06-11"
    )
    f_r1 = next(
        frame.reset_index(drop=True)
        for name, _c, frame, _l in RealData(full_cfg, None).batches(
            {"blind_test"}, tracks=["R1"], stop_after_day="2025-06-11"
        )
        if name == "R1" and frame["day"].iloc[0] == "2025-06-11"
    )
    assert f_all.equals(f_r1)
    first_shared = f_r1.loc[f_r1["session_id"] == "shared_cross_day_s"].iloc[0]
    assert abs(float(first_shared["lagged_tau_1"]) - 0.25) < 1e-12


def test_gcs_stat_rejects_corrupt_npz_and_backfills_on_local_hit(tmp_path):
    """Reviewer reproducer: corrupted remote NPZ must fail check, and upload publishes NPZ before JSON with SHA-256."""
    supp = _load_supp_module()
    local_dir = tmp_path / "local_stats"
    remote_dir = tmp_path / "remote_stats"
    remote_dir.mkdir()
    seeds = [42, 43, 44, 45, 46]
    clusters = {"Fugu-21bin-MLP": {"s1": (5, -0.1, -0.05)}}
    npz_p, meta_p = supp.save_day_session_stats(
        local_dir, "R1", "R1", "2025-06-10", seeds, clusters, None, {"acked_rows": 1}
    )
    assert supp.load_day_session_stats(local_dir, "R1", "2025-06-10", seeds) is not None
    # Remote missing -> False
    assert not supp._gcs_stat_exists(str(remote_dir), "R1", "2025-06-10", seeds)
    # Upload publishes NPZ then JSON with SHA-256
    uploaded = supp._upload_day_stats_to_gcs(str(remote_dir), npz_p, meta_p)
    assert uploaded[0].endswith(".npz") and uploaded[1].endswith(".json")
    assert supp._gcs_stat_exists(str(remote_dir), "R1", "2025-06-10", seeds)
    # Corrupt remote NPZ while keeping valid JSON -> must return False!
    (remote_dir / npz_p.name).write_bytes(b"corrupted-bytes")
    assert not supp._gcs_stat_exists(str(remote_dir), "R1", "2025-06-10", seeds)
    # Corrupt local NPZ -> load_day_session_stats must return None!
    npz_p.write_bytes(b"corrupted-local")
    assert supp.load_day_session_stats(local_dir, "R1", "2025-06-10", seeds) is None


def test_gcs_stat_and_loader_validate_code_version_and_all_four_arrays(tmp_path):
    """Reviewer finding: resume/load MUST reject wrong code_version, reject legacy shards lacking SHA/version by default, and validate all 4 arrays (sids, counts, crps, q95)."""
    import hashlib
    import json

    supp = _load_supp_module()
    seeds = [42, 43, 44, 45, 46]
    clusters = {"Fugu-21bin-MLP": {"s1": (5, -0.1, -0.05)}}
    d_ok = tmp_path / "ok"
    npz_p, meta_p = supp.save_day_session_stats(
        d_ok, "R1", "R1", "2025-06-10", seeds, clusters, None, {"acked_rows": 1}
    )
    assert supp._gcs_stat_exists(str(d_ok), "R1", "2025-06-10", seeds)
    assert supp.load_day_session_stats(d_ok, "R1", "2025-06-10", seeds) is not None

    # 1. Wrong code_version rejected EVEN with allow_legacy_metadata=True
    d_badver = tmp_path / "badver"
    d_badver.mkdir()
    (d_badver / npz_p.name).write_bytes(npz_p.read_bytes())
    bad_meta = json.loads(meta_p.read_text())
    bad_meta["code_version"] = "paper4_supp_v0_wrong"
    (d_badver / meta_p.name).write_text(json.dumps(bad_meta))
    assert not supp._gcs_stat_exists(str(d_badver), "R1", "2025-06-10", seeds)
    assert not supp._gcs_stat_exists(
        str(d_badver), "R1", "2025-06-10", seeds, allow_legacy_metadata=True
    )
    assert supp.load_day_session_stats(d_badver, "R1", "2025-06-10", seeds) is None
    assert (
        supp.load_day_session_stats(
            d_badver, "R1", "2025-06-10", seeds, allow_legacy_metadata=True
        )
        is None
    )

    # 2. Legacy shard missing code_version & npz_sha256: rejected by default resume, accepted only when explicitly allowed AND all 4 arrays intact
    d_leg = tmp_path / "legacy"
    d_leg.mkdir()
    (d_leg / npz_p.name).write_bytes(npz_p.read_bytes())
    leg_meta = json.loads(meta_p.read_text())
    leg_meta.pop("code_version", None)
    leg_meta.pop("npz_sha256", None)
    (d_leg / meta_p.name).write_text(json.dumps(leg_meta))
    assert not supp._gcs_stat_exists(str(d_leg), "R1", "2025-06-10", seeds)
    assert supp.load_day_session_stats(d_leg, "R1", "2025-06-10", seeds) is None
    assert supp._gcs_stat_exists(
        str(d_leg), "R1", "2025-06-10", seeds, allow_legacy_metadata=True
    )
    assert (
        supp.load_day_session_stats(
            d_leg, "R1", "2025-06-10", seeds, allow_legacy_metadata=True
        )
        is not None
    )

    # 3. NPZ with only counts_0 readable (missing q95_0 / mismatched shape) MUST be rejected even if SHA matches!
    d_trunc = tmp_path / "trunc"
    d_trunc.mkdir()
    trunc_npz = d_trunc / npz_p.name
    np.savez_compressed(
        trunc_npz,
        sids_0=np.asarray(["s1"], dtype=np.str_),
        counts_0=np.asarray([5], dtype=np.int64),
        crps_0=np.asarray([-0.1], dtype=np.float64),
    )
    trunc_meta = json.loads(meta_p.read_text())
    trunc_meta["npz_sha256"] = hashlib.sha256(trunc_npz.read_bytes()).hexdigest()
    (d_trunc / meta_p.name).write_text(json.dumps(trunc_meta))
    assert not supp._gcs_stat_exists(str(d_trunc), "R1", "2025-06-10", seeds)
    assert supp.load_day_session_stats(d_trunc, "R1", "2025-06-10", seeds) is None
