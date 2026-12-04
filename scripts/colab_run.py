import argparse
import csv
import subprocess
import sys
from pathlib import Path

import torch


def verify_gpu(min_free_gib):
    print(subprocess.check_output(["nvidia-smi"], text=True), flush=True)
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable in the current Colab runtime")
    detected = [(name.strip(), int(mib)) for name, mib in csv.reader(rows.splitlines())]
    gib = 1024**3
    approved = []
    for index in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(index)
        free, total = torch.cuda.mem_get_info(index)
        a100 = "A100" in name and "80GB" in name
        g4 = "RTX PRO 6000" in name
        minimum = 76 if a100 else 85
        if (
            (a100 or g4)
            and total >= minimum * gib
            and free >= min_free_gib * gib
            and any(
                reported == name and mib >= minimum * 1024 for reported, mib in detected
            )
        ):
            approved.append((not a100, index, name, free, total))
    if not approved:
        raise SystemExit(
            f"Require A100 80GB or G4 RTX PRO 6000 with at least {min_free_gib} GiB CUDA memory free"
        )
    _, index, name, free, total = min(approved)
    print(
        f"Verified cuda:{index} {name}, {total / gib:.1f} GiB total, {free / gib:.1f} GiB free",
        flush=True,
    )
    return f"cuda:{index}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("audit", "train", "eval"))
    parser.add_argument("--checkpoint-root")
    parser.add_argument("--mss-root")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--min-free-gib", type=float, default=12.0)
    args = parser.parse_args()
    if args.mode != "audit" and not args.checkpoint_root:
        parser.error("--checkpoint-root is required for train/eval")
    device = verify_gpu(args.min_free_gib)
    runner = Path(__file__).with_name("run_experiment.py")
    command = [
        sys.executable,
        str(runner),
        "--mode",
        args.mode,
        "--device",
        device,
        "--out-dir",
        args.out_dir,
        "--seeds",
        *map(str, args.seeds),
    ]
    for option, value in (
        ("--checkpoint-root", args.checkpoint_root),
        ("--mss-root", args.mss_root),
    ):
        if value is not None:
            command.extend((option, value))
    uses_drive = any(
        path and Path(path).is_relative_to("/content/drive")
        for path in (args.checkpoint_root, args.mss_root, args.out_dir)
    )
    if uses_drive and not Path("/content/drive/MyDrive").is_dir():
        from google.colab import drive

        drive.mount("/content/drive")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
