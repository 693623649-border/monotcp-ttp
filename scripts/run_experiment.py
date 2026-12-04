import argparse
import os
import platform
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", required=True, choices=("dry_run_synthetic", "audit", "train", "eval")
    )
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--checkpoint-root", help="GCS prefix or mounted /content/drive destination"
    )
    parser.add_argument(
        "--mss-root", help="GCS prefix containing <day-folder>/snd_mss.csv"
    )
    parser.add_argument(
        "--device", default="cpu", help="cpu or explicit CUDA device, e.g. cuda:0"
    )
    return parser.parse_args()


def revision(root):
    git = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=False,
        text=True,
        capture_output=True,
    )
    return git.stdout.strip() if git.returncode == 0 else None


def hardware(device):
    if device.type == "cuda":
        gpu = torch.cuda.get_device_properties(device)
        return {
            "kind": "GPU",
            "name": gpu.name,
            "memory_bytes": gpu.total_memory,
            "cuda": torch.version.cuda,
            "device": str(device),
        }
    name = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        name = subprocess.check_output(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    elif platform.system() == "Linux":
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                name = line.split(":", 1)[1].strip()
                break
    return {
        "kind": "CPU",
        "name": name,
        "device": str(device),
        "torch_threads": torch.get_num_threads(),
    }


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from monotcp_ttp.config import ROOT, ExperimentConfig
    from monotcp_ttp.evaluation import known_law_audit, rate_pct, stop_gates
    from monotcp_ttp.experiment import (
        FitOptions,
        RealData,
        _import_paper_drive,
        evaluate_real_seeds,
        output_directory,
        pooled_bootstrap,
        synthetic_run,
        train_real,
        write_summary,
    )

    args = parse_args()
    destination = output_directory(args.out_dir)
    smoke = args.mode == "dry_run_synthetic"
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"} or (
        device.type == "cuda" and device.index is None
    ):
        raise SystemExit("Use cpu or an explicit CUDA device such as cuda:0")
    if not smoke and platform.system() != "Linux":
        raise SystemExit("Puffer audit, training and evaluation run on Colab/Linux")
    if args.mode in {"train", "eval"} and not args.checkpoint_root:
        raise SystemExit(
            "Train/eval require --checkpoint-root pointing to GCS or mounted Google Drive"
        )
    for prefix in (args.checkpoint_root, args.mss_root):
        if prefix is None:
            continue
        if prefix.startswith("gdrive://"):
            _import_paper_drive().parse_gdrive_uri(prefix)
        elif not (
            prefix.startswith("gs://")
            or (
                Path(prefix).is_absolute()
                and Path(prefix)
                .resolve()
                .is_relative_to(Path("/content/drive").resolve())
            )
        ):
            raise SystemExit(
                "Cloud inputs/checkpoints require gdrive://, gs://, or mounted /content/drive"
            )
    torch.set_num_threads(1)
    config = ExperimentConfig.load(device=str(device), smoke=smoke)
    seeds = args.seeds or config.prereg.seeds
    if len(set(seeds)) != len(seeds) or not set(seeds) <= set(config.prereg.seeds):
        raise SystemExit(f"Use unique pre-registered seeds from {config.prereg.seeds}")
    run_config = config.wandb_config() | {
        "seeds": list(seeds),
        "mode": args.mode,
        "hardware": hardware(device),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "git_commit": revision(ROOT),
        "fit": asdict(
            FitOptions(epochs=1, batch_size=128, auxiliary_rows_per_day=128)
            if smoke
            else FitOptions()
        ),
        "mss": "Option A (pre-blind): lagged_size_over_cwnd in bytes/segment (cwnd in TCP segments); native snd_mss absent across all 53 public Puffer days and not required",
        "Fugu": "21 atoms at .125 s, .5 s through 9.5 s in .5 s increments, overflow at 20 s",
        "model_adapter_notes": {
            "Xatu-TTFB-Style": "pre-send min_rtt, rtt, lagged throughput and size; native server-wait TTFB unavailable",
            "T3P": "pre-send feature tokens from the frozen schema and validation-only residual calibration for MSE",
            "IDR": "validation-only isotonic distributions on scalar supplier medians, up to 256 pooled score bins",
            "CausalSim-Style": "adversarial domain head trained on logged ABR/CC labels",
            "Veritas-HMM-Style": "eight-state transition and Gaussian log-throughput emission adapter",
            "MCQRNN-Convex": "positive affine rescaling of raw bytes; convex in bytes",
            "Kairos-Percentile-MPC": "empirical conditional throughput percentiles mapped to duration by size/rate",
            "Ladder-Isotonic-Projection": "exact CDF step-law projection and weighted quantile step-law projection "
            "to solver tolerance on midpoint forecasts",
        },
    }
    run = None
    started = perf_counter()
    if not args.no_wandb:
        import wandb

        destination.mkdir(parents=True, exist_ok=True)
        os.environ["WANDB_DIR"] = str(destination)
        run = wandb.init(
            entity=config.entity, project=config.project, config=run_config
        )
    log = run.log if run is not None else lambda data: None
    try:
        if smoke:
            summary = synthetic_run(config, seeds, device)
        else:
            data = RealData(config, mss_root=args.mss_root)
            summary = {"mode": args.mode, "seeds": list(seeds)}
            if args.mode == "audit":
                audit = data.full_audit()
                total = sum(a["matched"] for a in audit.values())
                floor = rate_pct(
                    sum(a["tau_below_min_rtt"] for a in audit.values()), total
                )
                gates = stop_gates(floor, None, {}, config.prereg, config.latency)
                if total == 0:
                    gates["status"] = "NO-GO"
                    gates["no_go_reasons"].append("zero matched ACK rows in audit")
                missing_modern_mss = sorted(
                    day
                    for day, entry in audit.items()
                    if not day.startswith("2019")
                    and entry.get("snd_mss_missing_rows", entry["sends"]) > 0
                )
                summary.update(
                    entry_audit=audit,
                    missing_modern_snd_mss_days=missing_modern_mss,
                    mss_protocol="option_a_lagged_size_over_cwnd_bytes_per_segment",
                    gates=gates,
                )
            elif args.mode == "train":
                summary["checkpoints"] = {
                    seed: train_real(
                        data,
                        config,
                        device,
                        FitOptions(seed=seed),
                        args.checkpoint_root,
                        log,
                    )
                    for seed in seeds
                }
                summary["entry_audit"] = data.audit
            else:
                pooled = defaultdict(dict)
                summary["runs"] = evaluate_real_seeds(
                    data,
                    config,
                    device,
                    seeds,
                    args.checkpoint_root,
                    pooled,
                )
                summary["table_1_pooled"] = pooled_bootstrap(pooled, config, seeds)
                summary["table_2_known_law"] = known_law_audit()
        summary["config"] = run_config
        summary["wall_seconds"] = perf_counter() - started
        summary["allocated_gpu_hours"] = (
            summary["wall_seconds"] / 3600 if device.type == "cuda" else 0.0
        )
        write_summary(destination, summary)
        if run is not None:
            run.log(
                {
                    "wall_seconds": summary["wall_seconds"],
                    "allocated_gpu_hours": summary["allocated_gpu_hours"],
                }
            )
            run.summary["report"] = str(destination / "summary.json")
            artifact = wandb.Artifact(
                f"{args.mode}-summary-{run.id}", type="evaluation"
            )
            artifact.add_file(str(destination / "summary.json"))
            run.log_artifact(artifact)
        print(destination / "summary.json")
    finally:
        if run is not None:
            run.finish()


if __name__ == "__main__":
    main()
