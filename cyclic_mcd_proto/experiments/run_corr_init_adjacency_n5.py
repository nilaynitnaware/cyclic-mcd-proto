"""Launch adjacency-only correlation-topK initialized n=5 experiments."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from cyclic_mcd_proto.experiments.aggregate_metrics import aggregate_campaign


def build_run_specs(seed: int) -> list[dict]:
    common = {
        "n_nodes": 5,
        "seed": seed,
        "total_steps": 33_408_000,
        "n_eval_episodes": 20,
        "eval_frequency": 167_040,
        "early_stop_patience_steps": 6_681_600,
        "early_stop_min_steps": 6_681_601,
        "n_eval_envs": 8,
        "n_envs": 8,
        "batch_size_per_context": 128,
        "episode_horizon": 30,
        "max_intervention_size": 2,
        "support_threshold_tau": 0.1,
        "randomize_intervention_targets": False,
        "vec_env_backend": "torch_batched",
        "graph_state_backend": "batched",
        "env_device": "cuda",
        "require_cuda": True,
        "belief_state_type": "adjacency_only",
        "initial_belief_mode": "sem_corr_topk",
        "init_corr_eps": 1e-8,
        "init_orientation_probs": (0.45, 0.45, 0.10),
        "obs_corr_clip": 1.0,
        "obs_corr_tiny_threshold": 0.001,
        "n_steps": 120,
        "batch_size": 480,
        "lambda_dshd_progress": 0.005,
        "intervention_reward_zero_after_step": 60,
    }

    runs: list[dict] = []
    for sem_type in ("SEM1", "SEM2"):
        spec = dict(common)
        spec["sem_type"] = sem_type
        spec["campaign_name"] = "corr_init_adjacency_h30_n5_b480"
        spec["condition_name"] = "adjacency_corr_topk_init_n5_h30_k2_b480"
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
        "--support-threshold-tau",
        str(spec["support_threshold_tau"]),
        "--env-device",
        str(spec["env_device"]),
        "--graph-state-backend",
        str(spec["graph_state_backend"]),
        "--vec-env-backend",
        str(spec["vec_env_backend"]),
        "--belief-state-type",
        str(spec["belief_state_type"]),
        "--initial-belief-mode",
        str(spec["initial_belief_mode"]),
        "--init-corr-eps",
        str(spec["init_corr_eps"]),
        "--init-orientation-probs",
        str(spec["init_orientation_probs"][0]),
        str(spec["init_orientation_probs"][1]),
        str(spec["init_orientation_probs"][2]),
        "--obs-corr-clip",
        str(spec["obs_corr_clip"]),
        "--obs-corr-tiny-threshold",
        str(spec["obs_corr_tiny_threshold"]),
        "--total-steps",
        str(spec["total_steps"]),
        "--n-envs",
        str(spec["n_envs"]),
        "--n-steps",
        str(spec["n_steps"]),
        "--batch-size",
        str(spec["batch_size"]),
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
        "--lambda-dshd-progress",
        str(spec["lambda_dshd_progress"]),
        "--intervention-reward-zero-after-step",
        str(spec["intervention_reward_zero_after_step"]),
        "--seed",
        str(spec["seed"]),
    ]
    if spec.get("randomize_intervention_targets"):
        cmd.append("--randomize-intervention-targets")
    if spec.get("require_cuda"):
        cmd.append("--require-cuda")
    return cmd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run corr-topK-init adjacency-only n=5 cyclic MCD experiments.")
    parser.add_argument("--python-bin", type=str, default=sys.executable)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--print-only", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument(
        "--campaign-root",
        type=Path,
        default=Path("cyclic_mcd_proto/experiments/corr_init_adjacency_h30_n5_b480"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    campaign_root = args.campaign_root
    (campaign_root / "metrics" / "summary").mkdir(parents=True, exist_ok=True)
    (campaign_root / "metrics" / "raw").mkdir(parents=True, exist_ok=True)

    specs = build_run_specs(seed=args.seed)
    with open(campaign_root / "manifest.json", "w", encoding="utf-8") as f:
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
