from __future__ import annotations

import argparse
import json
from pathlib import Path

from moderation_lab.config import load_config
from moderation_lab.training.device import resolve_device
from moderation_lab.training.runner import run_training
from moderation_lab.training.sweep import run_sweep


def main() -> None:
    parser = argparse.ArgumentParser(description="Content Moderation Lab commands.")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Report available CPU/CUDA training devices.")
    doctor.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    train = commands.add_parser("train", help="Run one configured training experiment.")
    train.add_argument("--config", type=Path, required=True)
    sweep = commands.add_parser("sweep", help="Run a configured grid search sequentially.")
    sweep.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "doctor":
        print(json.dumps(resolve_device(args.device).as_dict(), indent=2))
    elif args.command == "train":
        print(run_training(load_config(args.config)))
    elif args.command == "sweep":
        for result in run_sweep(load_config(args.config)):
            print(result)