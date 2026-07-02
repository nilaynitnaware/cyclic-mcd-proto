#!/usr/bin/env python
"""Parse benchmark log and print a compact JSON summary."""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse cyclic_mcd_proto benchmark log")
    parser.add_argument("--log", type=Path, required=True, help="Path to train.log")
    args = parser.parse_args()

    text = args.log.read_text(encoding="utf-8")

    elapsed_match = re.findall(r"ELAPSED_SEC=([0-9]+(?:\.[0-9]+)?)", text)
    elapsed_sec = float(elapsed_match[-1]) if elapsed_match else float("nan")

    timestep_matches = re.findall(r"total_timesteps\s*\|\s*([0-9]+)", text)
    total_timesteps = int(timestep_matches[-1]) if timestep_matches else 0

    eval_metrics = {}
    eval_match = re.findall(r"Eval metrics:\s*(\{.*\})", text)
    if eval_match:
        try:
            eval_metrics = ast.literal_eval(eval_match[-1])
        except (ValueError, SyntaxError):
            eval_metrics = {}

    steps_per_sec = (total_timesteps / elapsed_sec) if elapsed_sec > 0 else float("nan")
    summary = {
        "log_path": str(args.log),
        "elapsed_sec": elapsed_sec,
        "total_timesteps": total_timesteps,
        "steps_per_sec": steps_per_sec,
        "eval_metrics": eval_metrics,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

