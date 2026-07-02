"""Launch the local 10-node internal ablation campaign."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from cyclic_mcd_proto.experiments.aggregate_metrics import aggregate_campaign


def build_run_specs(
    total_steps: int,
    n_eval_episodes: int,
    eval_frequency: int,
    early_stop_patience_steps: int,
    early_stop_min_steps: int,
    seed: int,
) -> list[dict]:
    common = {
        "n_nodes": 10,
        "seed": seed,
        "total_steps": total_steps,
        "n_eval_episodes": n_eval_episodes,
        "eval_frequency": eval_frequency,
        "early_stop_patience_steps": early_stop_patience_steps,
        "early_stop_min_steps": early_stop_min_steps,
        "n_eval_envs": 8,
        "n_envs": 1,
        "batch_size_per_context": 128,
        "episode_horizon": 20,
        "vec_env_backend": "torch_batched",
        "graph_state_backend": "batched",
        "env_device": "cuda",
        "require_cuda": True,
        "auto_gpu_scale": True,
    }

    condition_overrides = [
        ("baseline_k2", {"max_intervention_size": 2}),
        ("random_intervention_k2", {"max_intervention_size": 2, "randomize_intervention_targets": True}),
        ("max_k_0", {"max_intervention_size": 0}),
        ("max_k_4", {"max_intervention_size": 4}),
        ("max_k_6", {"max_intervention_size": 6}),
        ("max_k_8", {"max_intervention_size": 8}),
        ("max_k_10", {"max_intervention_size": 10}),
        ("flat_encoder_k2", {"max_intervention_size": 2, "encoder_type": "flat"}),
        ("adjacency_only_k2", {"max_intervention_size": 2, "belief_state_type": "adjacency_only"}),
    ]

    runs: list[dict] = []
    for sem_type in ("SEM1", "SEM2"):
        for condition_name, overrides in condition_overrides:
            spec = dict(common)
            spec.update(overrides)
            spec["sem_type"] = sem_type
            spec["campaign_name"] = "internal_ablations_10node"
            spec["condition_name"] = condition_name
            spec["run_name"] = f"{sem_type.lower()}_seed{seed}"
            runs.append(spec)
    return runs


def build_command(python_bin: str, save_dir: Path, spec: dict) -> list[str]:
    cmd = [
        python_bin,
        "-m",
        "cyclic_mcd_proto.train_cyclic_mcd",
        "--save-dir",
        str(save_dir),
        "--campaign-name",
        str(spec["campaign_name"]),
        "--condition-name",
        str(spec["condition_name"]),
        "--run-name",
        str(spec["run_name"]),
        "--sem-type",
        str(spec["sem_type"]),
        "--n-nodes",
        str(spec["n_nodes"]),
        "--batch-size-per-context",
        str(spec["batch_size_per_context"]),
        "--episode-horizon",
        str(spec["episode_horizon"]),
        "--max-intervention-size",
        str(spec["max_intervention_size"]),
        "--env-device",
        str(spec["env_device"]),
        "--graph-state-backend",
        str(spec["graph_state_backend"]),
        "--vec-env-backend",
        str(spec["vec_env_backend"]),
        "--total-steps",
        str(spec["total_steps"]),
        "--n-envs",
        str(spec["n_envs"]),
        "--n-eval-episodes",
        str(spec["n_eval_episodes"]),
        "--eval-frequency",
        str(spec["eval_frequency"]),
        "--early-stop-patience-steps",
        str(spec["early_stop_patience_steps"]),
        "--early-stop-min-steps",
        str(spec["early_stop_min_steps"]),
        "--n-eval-envs",
        str(spec["n_eval_envs"]),
        "--seed",
        str(spec["seed"]),
    ]
    if spec.get("encoder_type") == "flat":
        cmd.extend(["--encoder-type", "flat"])
    if spec.get("belief_state_type") == "adjacency_only":
        cmd.extend(["--belief-state-type", "adjacency_only"])
    if spec.get("randomize_intervention_targets"):
        cmd.append("--randomize-intervention-targets")
    if spec.get("require_cuda"):
        cmd.append("--require-cuda")
    if spec.get("auto_gpu_scale"):
        cmd.append("--auto-gpu-scale")
    return cmd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run internal 10-node cyclic MCD ablations.")
    parser.add_argument("--python-bin", type=str, default=sys.executable)
    parser.add_argument("--total-steps", type=int, default=20_000_000)
    parser.add_argument("--n-eval-episodes", type=int, default=20)
    parser.add_argument("--eval-frequency", type=int, default=500_000)
    parser.add_argument("--early-stop-patience-steps", type=int, default=1_500_000)
    parser.add_argument("--early-stop-min-steps", type=int, default=5_000_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--print-only", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--campaign-root",
        type=Path,
        default=Path("cyclic_mcd_proto/experiments/internal_ablations_10node"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    campaign_root = args.campaign_root
    (campaign_root / "metrics" / "summary").mkdir(parents=True, exist_ok=True)
    (campaign_root / "metrics" / "raw").mkdir(parents=True, exist_ok=True)

    manifest_path = campaign_root / "manifest.json"
    specs = build_run_specs(
        total_steps=args.total_steps,
        n_eval_episodes=args.n_eval_episodes,
        eval_frequency=args.eval_frequency,
        early_stop_patience_steps=args.early_stop_patience_steps,
        early_stop_min_steps=args.early_stop_min_steps,
        seed=args.seed,
    )
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(specs, f, indent=2, sort_keys=True)

    for spec in specs:
        save_dir = campaign_root / spec["sem_type"] / spec["condition_name"]
        cmd = build_command(args.python_bin, save_dir=save_dir, spec=spec)
        if args.print_only:
            print(" ".join(cmd))
            continue
        if args.skip_existing and (save_dir / "eval_metrics.json").exists():
            print(f"Skipping existing run: {save_dir}")
            continue
        print(f"Running: {save_dir}")
        subprocess.run(cmd, check=True)

    if not args.print_only:
        aggregate_campaign(campaign_root)


if __name__ == "__main__":
    main()
