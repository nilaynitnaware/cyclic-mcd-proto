"""Aggregate local cyclic MCD experiment metrics."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any


def aggregate_campaign(campaign_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    metrics_summary_dir = campaign_root / "metrics" / "summary"
    metrics_raw_dir = campaign_root / "metrics" / "raw"
    metrics_summary_dir.mkdir(parents=True, exist_ok=True)
    metrics_raw_dir.mkdir(parents=True, exist_ok=True)

    for sem_dir in sorted(p for p in campaign_root.iterdir() if p.is_dir() and p.name.startswith("SEM")):
        for condition_dir in sorted(p for p in sem_dir.iterdir() if p.is_dir()):
            eval_path = condition_dir / "eval_metrics.json"
            config_path = condition_dir / "run_config.json"
            raw_path = condition_dir / "eval_episode_metrics.npz"
            if not eval_path.exists() or not config_path.exists():
                continue

            with open(eval_path, "r", encoding="utf-8") as f:
                eval_metrics = json.load(f)
            with open(config_path, "r", encoding="utf-8") as f:
                run_config = json.load(f)

            row = {
                "sem_type": sem_dir.name,
                "condition": condition_dir.name,
                "save_dir": str(condition_dir),
                "encoder_type": run_config.get("encoder_type", "gnn"),
                "belief_state_type": run_config.get("belief_state_type", "weighted"),
                "randomize_intervention_targets": bool(run_config.get("randomize_intervention_targets", False)),
                "max_intervention_size": run_config.get("max_intervention_size"),
            }
            row.update(eval_metrics)
            rows.append(row)

            if raw_path.exists():
                raw_copy = metrics_raw_dir / f"{sem_dir.name}__{condition_dir.name}.npz"
                shutil.copyfile(raw_path, raw_copy)

    summary_json = metrics_summary_dir / "campaign_summary.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, sort_keys=True)

    summary_csv = metrics_summary_dir / "campaign_summary.csv"
    fieldnames = sorted({key for row in rows for key in row.keys()}) if rows else []
    with open(summary_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate cyclic_mcd_proto experiment metrics.")
    parser.add_argument(
        "--campaign-root",
        type=Path,
        default=Path("cyclic_mcd_proto/experiments/internal_ablations_10node"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = aggregate_campaign(args.campaign_root)
    print(f"Aggregated {len(rows)} runs into {args.campaign_root / 'metrics' / 'summary'}")


if __name__ == "__main__":
    main()
