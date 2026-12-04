import json
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FULL = "full_schema_2024_2026"
SHARED = "shared_cross_era_schema_2019_2026"
COHORTS = ("train", "val", "blind_test", "ips_eval")
ACK_KEY = ("session_id", "index", "expt_id", "channel", "video_ts")
PROJECTION_BASE = "DeepQuantile-Unconstrained"


@dataclass(frozen=True)
class ModelConfig:
    K: int = 8
    s_0: float = 500_000.0
    eps_u: float = 1e-4
    width: int = 32
    size_knots: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)
    loss: str = "crps"

    def __post_init__(self):
        if self.K < 1 or self.width < 3 or self.s_0 <= 0 or self.eps_u <= 0:
            raise ValueError(
                "Require positive K, s_0, eps_u and at least 3 size-branch units"
            )
        if self.loss not in {"crps", "pinball"}:
            raise ValueError("Training loss must be crps or pinball")
        if len(self.size_knots) < 2 or any(
            a >= b for a, b in zip(self.size_knots, self.size_knots[1:])
        ):
            raise ValueError("Size spline knots must be strictly increasing")


@dataclass(frozen=True)
class PolicyConfig:
    alpha_stall: float = 0.05
    deadline: str = "max(buffer_sec, 0)"
    utility: str = "maximize ssim_index; ties use first action"
    replay: str = (
        "Within each stream and contiguous run of complete ACKed ladders, apply "
        "min_rtt + (size_action / size_logged) * max(tau_logged - min_rtt, 0); "
        "advance buffer, cumulative stall and lagged chunk features; replay exogenous TCP_INFO"
    )
    chunk_seconds: float = 2.002
    epsilon: float = 0.01
    propensity_floor: float = 0.001
    ips_estimators: str = "ACKed-row HT and SNIPS with Kish ESS"
    unacked_sensitivity: str = "All eligible sends with missing timeout set to 0 and 1"


@dataclass(frozen=True)
class LatencyConfig:
    device: str = "cpu"
    states: int = 1
    formats: int = 10
    dtype: str = "float32"
    operation: str = "eager inference including deadline CDF and quantile knots; synchronized wall clock"
    warmup: int = 25
    iterations: int = 250
    target_ms: float = 1.0
    stop_ms: float = 2.0


@dataclass(frozen=True)
class SplitLock:
    version: str
    bucket: str
    schemas: dict[str, list[str]]
    axes: dict
    ips: dict

    def features(self, schema: str) -> tuple[str, ...]:
        return tuple(name for name in self.schemas[schema] if name != "size")

    def checkpoint_track(self, day: str) -> str:
        if day not in self.ips["days"]:
            raise ValueError(f"{day} is outside the locked IPS days")
        prefix = "2024-11-10_to_12" if day.startswith("2024") else "2025-06-17_to_20"
        checkpoint = self.ips["checkpoint_pairing"][prefix]
        return {
            "R3_2024_11_full_schema_non_ips_checkpoint": "R3-full",
            "R1_2025_06_full_schema_non_ips_checkpoint": "R1",
        }[checkpoint]

    @property
    def slow_threshold(self) -> float:
        return self.axes["regime_4_slow_path_stratification"]["threshold_bytes_per_sec"]


@dataclass(frozen=True)
class Preregistration:
    seeds: tuple[int, ...]
    comparator_count: int
    ablations: tuple[str, ...]
    stop_conditions: tuple[str, ...]
    bootstrap: int = 2000
    rtt_target_pct: float = 0.05
    rtt_stop_pct: float = 1.0


@dataclass(frozen=True)
class ExperimentConfig:
    split: SplitLock
    prereg: Preregistration
    entity: str
    project: str
    spec_hashes: dict[str, str]
    model: ModelConfig = field(default_factory=ModelConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    latency: LatencyConfig = field(default_factory=LatencyConfig)

    @classmethod
    def load(cls, root=ROOT, device="cpu", smoke=False):
        root = Path(root)
        paths = (
            "configs/split_lock.json",
            "planning/PREREG.json",
            "planning/EXPERIMENT_PLAN.md",
            "planning/RESEARCH_PROPOSAL.md",
            "planning/THEORY_AUDIT.md",
            "reviews/_agy_gate2_review.md",
        )
        frozen = {name: (root / name).read_bytes() for name in paths}
        split, prereg = (json.loads(frozen[name]) for name in paths[:2])
        if tuple(split["primary_dataset"]["match_key"]) != ACK_KEY:
            raise ValueError("Puffer ACK key differs from the frozen key")
        if any(split[key] != prereg[key] for key in ("wandb_entity", "wandb_project")):
            raise ValueError(
                "The split lock and preregistration disagree on W&B identity"
            )
        ips = split["ips_and_emulated_separation"]["layer_2_commit_exact_1step_ips"]
        return cls(
            SplitLock(
                split["split_version"],
                split["primary_dataset"]["gcs_bucket"],
                split["schemas"],
                split["evaluation_axes_and_day_blocks"],
                ips,
            ),
            Preregistration(
                tuple(prereg["random_seeds"]),
                prereg["comparators_locked_count"],
                tuple(prereg["ablations_locked"]),
                tuple(prereg["statistical_tests_and_go_nogo"]["stop_conditions"]),
                bootstrap=40 if smoke else 2000,
            ),
            prereg["wandb_entity"],
            prereg["wandb_project"],
            {name: sha256(content).hexdigest() for name, content in frozen.items()},
            latency=LatencyConfig(device=device, warmup=4, iterations=25)
            if smoke
            else LatencyConfig(device=device),
        )

    def wandb_config(self) -> dict:
        return asdict(self) | {
            "model_roles": {
                "primary": "(3a) reflected/bounded CMNN",
                "variant": "(3b) monotone size spline",
            },
            "ladder_projection_supplier": {
                "q": PROJECTION_BASE,
                "F": f"pushforward of {PROJECTION_BASE}",
            },
        }
