"""Train/evaluate cyclic MCD-style meta-RL prototype with RecurrentPPO."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
from dataclasses import asdict

import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from sb3_contrib.ppo_recurrent.policies import MlpLstmPolicy
from stable_baselines3.common.vec_env import DummyVecEnv

from cyclic_mcd_proto.callbacks import PeriodicTorchEvalCallback
from cyclic_mcd_proto.config import (
    BELIEF_STATE_TYPES,
    ENCODER_TYPES,
    GRAPH_STATE_BACKENDS,
    INITIAL_BELIEF_MODES,
    PrototypeConfig,
)
from cyclic_mcd_proto.encoder import get_feature_extractor_class, get_feature_extractor_kwargs
from cyclic_mcd_proto.env import CyclicMetaDiscoveryEnv
from cyclic_mcd_proto.runtime.eval_torch import evaluate_frozen_policy_torch, evaluate_single_episode_torch
from cyclic_mcd_proto.runtime.trainer_torch import train_torch_batched_recurrent
from cyclic_mcd_proto.runtime.vec_env_torch import TorchBatchedVecEnv


def get_git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.dirname(__file__)),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


def has_tensorboard() -> bool:
    return importlib.util.find_spec("tensorboard") is not None


def write_run_metadata(save_dir: str, args: argparse.Namespace, cfg: PrototypeConfig) -> None:
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, sort_keys=True)
    with open(os.path.join(save_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2, sort_keys=True)
    with open(os.path.join(save_dir, "git_sha.txt"), "w", encoding="utf-8") as f:
        f.write(get_git_sha() + "\n")


def make_env(cfg: PrototypeConfig, seed: int, split: str):
    def _thunk():
        return CyclicMetaDiscoveryEnv(config=cfg, seed=seed, split=split)

    return _thunk


def make_vec_env(cfg: PrototypeConfig, seed: int, split: str, n_envs: int, backend: str):
    if backend == "dummy":
        return DummyVecEnv([make_env(cfg, seed=seed + i, split=split) for i in range(n_envs)])
    if backend == "torch_batched":
        return TorchBatchedVecEnv(config=cfg, n_envs=n_envs, seed=seed, split=split)
    raise ValueError(f"Unknown vec env backend: {backend}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cyclic MCD meta-RL prototype")
    parser.add_argument("--save-dir", type=str, default="cyclic_mcd_proto/experiments/dev_run")
    parser.add_argument("--load-model-path", type=str, default=None)
    parser.add_argument("--campaign-name", type=str, default="dev_run")
    parser.add_argument("--condition-name", type=str, default="baseline")
    parser.add_argument("--run-name", type=str, default="seed42")
    parser.add_argument("--tensorboard-log-dir", type=str, default=None)
    parser.add_argument("--eval-frequency", type=int, default=500_000)
    parser.add_argument("--early-stop-patience-steps", type=int, default=1_500_000)
    parser.add_argument("--early-stop-min-steps", type=int, default=5_000_000)
    parser.add_argument("--require-cuda", action="store_true", help="Fail fast if CUDA is not available.")
    parser.add_argument(
        "--auto-gpu-scale",
        action="store_true",
        help="Auto-increase n-envs for torch_batched CUDA runs to improve GPU utilization.",
    )

    parser.add_argument("--n-nodes", type=int, default=10)
    parser.add_argument("--sem-type", type=str, default="SEM1", choices=["SEM1", "SEM2"])
    parser.add_argument("--batch-size-per-context", type=int, default=256)
    parser.add_argument("--episode-horizon", type=int, default=20)
    parser.add_argument("--max-intervention-size", type=int, default=2)
    parser.add_argument("--support-threshold-tau", type=float, default=0.1)
    parser.add_argument("--env-device", type=str, default="cuda")
    parser.add_argument("--encoder-type", type=str, default="gnn", choices=list(ENCODER_TYPES))
    parser.add_argument("--belief-state-type", type=str, default="adjacency_only", choices=list(BELIEF_STATE_TYPES))
    parser.add_argument("--randomize-intervention-targets", action="store_true")
    parser.add_argument("--initial-belief-mode", type=str, default="sem_corr_topk", choices=list(INITIAL_BELIEF_MODES))
    parser.add_argument("--init-corr-eps", type=float, default=1e-8)
    parser.add_argument("--init-orientation-probs", type=float, nargs=3, default=(0.45, 0.45, 0.10))
    parser.add_argument(
        "--obs-use-covariance-instead-of-corr",
        action="store_false",
        dest="obs_use_corr_instead_of_cov",
        help="Legacy no-op; observations now always use clipped correlation baseline/delta edge blocks.",
    )
    parser.set_defaults(obs_use_corr_instead_of_cov=True)
    parser.add_argument("--obs-corr-clip", type=float, default=1.0)
    parser.add_argument("--obs-corr-tiny-threshold", type=float, default=0.001)
    parser.add_argument(
        "--graph-state-backend",
        type=str,
        default="batched",
        choices=list(GRAPH_STATE_BACKENDS),
    )

    parser.add_argument("--lambda-shd", type=float, default=1.0)
    parser.add_argument("--lambda-beta", type=float, default=0.1)
    parser.add_argument("--lambda-stab", type=float, default=0.1)
    parser.add_argument("--lambda-intervention", type=float, default=0.01)
    parser.add_argument(
        "--lambda-dshd-progress",
        type=float,
        default=None,
        help="Override the SHD progress coefficient. Defaults to 0.1 / episode_horizon.",
    )
    parser.add_argument("--intervention-reward-zero-after-step", type=int, default=60)
    parser.add_argument("--disable-terminal-shd-reward", action="store_true")

    parser.add_argument("--total-steps", type=int, default=100_000)
    parser.add_argument("--learning-rate", type=float, default=2.5e-4)
    parser.add_argument("--n-steps", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--n-epochs", type=int, default=8)
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-envs", type=int, default=1)
    parser.add_argument(
        "--vec-env-backend",
        type=str,
        default="torch_batched",
        choices=["dummy", "torch_batched"],
    )

    parser.add_argument("--gnn-hidden-dim", type=int, default=64)
    parser.add_argument("--gnn-message-dim", type=int, default=64)
    parser.add_argument("--gnn-layers", type=int, default=2)
    parser.add_argument("--flat-hidden-dim", type=int, default=128)

    parser.add_argument("--n-eval-episodes", type=int, default=20)
    parser.add_argument("--n-eval-envs", type=int, default=8)
    return parser.parse_args()


def apply_runtime_overrides(args: argparse.Namespace) -> argparse.Namespace:
    if args.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by --require-cuda but no CUDA device is available.")

    if (
        args.auto_gpu_scale
        and args.vec_env_backend == "torch_batched"
        and args.env_device.startswith("cuda")
        and torch.cuda.is_available()
        and args.n_envs == 1
    ):
        args.n_envs = 8
        if args.n_eval_envs < args.n_envs:
            args.n_eval_envs = args.n_envs
        print(f"[auto-gpu-scale] Enabled: n_envs={args.n_envs}, n_eval_envs={args.n_eval_envs}")

    return args


def validate_runtime_hyperparams(args: argparse.Namespace) -> None:
    rollout_size = int(args.n_steps) * int(args.n_envs)
    if int(args.batch_size) > rollout_size:
        raise ValueError(
            "Invalid PPO/RecurrentPPO config: batch_size must be <= n_steps * n_envs. "
            f"Got batch_size={args.batch_size}, n_steps={args.n_steps}, "
            f"n_envs={args.n_envs}, rollout_size={rollout_size}."
        )


def build_config(args: argparse.Namespace) -> PrototypeConfig:
    cfg = PrototypeConfig(
        campaign_name=args.campaign_name,
        condition_name=args.condition_name,
        run_name=args.run_name,
        n_nodes=args.n_nodes,
        sem_type=args.sem_type,
        batch_size_per_context=args.batch_size_per_context,
        episode_horizon=args.episode_horizon,
        max_intervention_size=args.max_intervention_size,
        intervention_value=5.0,
        env_device=args.env_device,
        encoder_type=args.encoder_type,
        belief_state_type=args.belief_state_type,
        randomize_intervention_targets=args.randomize_intervention_targets,
        initial_belief_mode=args.initial_belief_mode,
        init_corr_eps=args.init_corr_eps,
        init_orientation_probs=tuple(float(prob) for prob in args.init_orientation_probs),
        obs_use_corr_instead_of_cov=args.obs_use_corr_instead_of_cov,
        obs_corr_clip=args.obs_corr_clip,
        obs_corr_tiny_threshold=args.obs_corr_tiny_threshold,
        support_threshold_tau=args.support_threshold_tau,
        graph_state_backend=args.graph_state_backend,
        lambda_shd=args.lambda_shd,
        lambda_beta=args.lambda_beta,
        lambda_stab=args.lambda_stab,
        lambda_intervention=args.lambda_intervention,
        lambda_dshd_progress=args.lambda_dshd_progress,
        include_terminal_shd_reward=not args.disable_terminal_shd_reward,
        intervention_reward_zero_after_step=args.intervention_reward_zero_after_step,
        total_steps=args.total_steps,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        ent_coef=args.ent_coef,
        vf_coef=args.vf_coef,
        max_grad_norm=args.max_grad_norm,
        seed=args.seed,
        gnn_hidden_dim=args.gnn_hidden_dim,
        gnn_message_dim=args.gnn_message_dim,
        gnn_layers=args.gnn_layers,
        flat_hidden_dim=args.flat_hidden_dim,
    )
    cfg.validate()
    return cfg


def main() -> None:
    args = apply_runtime_overrides(parse_args())
    validate_runtime_hyperparams(args)
    cfg = build_config(args)
    write_run_metadata(save_dir=args.save_dir, args=args, cfg=cfg)
    tensorboard_log_dir = args.tensorboard_log_dir or os.path.join(args.save_dir, "tensorboard")
    if has_tensorboard():
        os.makedirs(tensorboard_log_dir, exist_ok=True)
    else:
        print("[logging] tensorboard package not installed; writing learning_curve CSV/NPZ only.")
        tensorboard_log_dir = None

    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    env = make_vec_env(
        cfg=cfg,
        seed=cfg.seed,
        split="train",
        n_envs=args.n_envs,
        backend=args.vec_env_backend,
    )

    policy_kwargs = dict(
        features_extractor_class=get_feature_extractor_class(cfg),
        features_extractor_kwargs=get_feature_extractor_kwargs(cfg),
        net_arch={"pi": [64], "vf": [64]},
        lstm_hidden_size=64,
        n_lstm_layers=1,
    )

    if args.load_model_path:
        model = RecurrentPPO.load(args.load_model_path, env=env, device="auto")
    else:
        model = RecurrentPPO(
            policy=MlpLstmPolicy,
            env=env,
            policy_kwargs=policy_kwargs,
            learning_rate=cfg.learning_rate,
            n_steps=cfg.n_steps,
            batch_size=cfg.batch_size,
            n_epochs=cfg.n_epochs,
            ent_coef=cfg.ent_coef,
            vf_coef=cfg.vf_coef,
            max_grad_norm=cfg.max_grad_norm,
            seed=cfg.seed,
            device="auto",
            verbose=1,
            tensorboard_log=tensorboard_log_dir,
        )

    eval_callback = PeriodicTorchEvalCallback(
        cfg=cfg,
        save_dir=args.save_dir,
        eval_frequency=args.eval_frequency,
        n_eval_episodes=args.n_eval_episodes,
        n_eval_envs=args.n_eval_envs,
        eval_seed=cfg.seed + 50_000,
        early_stop_patience_steps=args.early_stop_patience_steps,
        early_stop_min_steps=args.early_stop_min_steps,
    )
    if args.vec_env_backend == "torch_batched":
        train_torch_batched_recurrent(
            model=model,
            cfg=cfg,
            total_timesteps=cfg.total_steps,
            callback=eval_callback,
            tb_log_name=cfg.run_name,
            log_interval=1,
        )
    else:
        model.learn(
            total_timesteps=cfg.total_steps,
            callback=eval_callback,
            tb_log_name=cfg.run_name,
            log_interval=1,
        )
    final_path = os.path.join(args.save_dir, "final_model")
    model.save(final_path)

    best_model_path = os.path.join(args.save_dir, "best_model.zip")
    eval_model = model
    eval_model_source = "final_model"
    if os.path.exists(best_model_path):
        eval_model = RecurrentPPO.load(best_model_path, env=env, device="auto")
        eval_model_source = "best_model"

    eval_summary, eval_raw = evaluate_frozen_policy_torch(
        model=eval_model,
        cfg=cfg,
        n_eval_episodes=args.n_eval_episodes,
        seed=cfg.seed + 99_999,
        n_eval_envs=args.n_eval_envs,
    )
    single_episode_summary = evaluate_single_episode_torch(
        model=eval_model,
        cfg=cfg,
        seed=cfg.seed + 99_999,
    )
    eval_summary.update(single_episode_summary)
    eval_summary["eval_model_source"] = eval_model_source
    eval_summary["stopped_early"] = bool(eval_callback.stopped_early)
    eval_summary["best_model_timesteps"] = int(eval_callback.best_timestep)
    with open(os.path.join(args.save_dir, "eval_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2, sort_keys=True)
    np.savez(os.path.join(args.save_dir, "eval_episode_metrics.npz"), **eval_raw)
    with open(os.path.join(args.save_dir, "single_episode_eval_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(single_episode_summary, f, indent=2, sort_keys=True)

    print("Saved model to:", final_path + ".zip")
    print("Eval metrics:", eval_summary)


if __name__ == "__main__":
    main()
