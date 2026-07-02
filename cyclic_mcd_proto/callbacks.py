"""Training callbacks for cyclic MCD experiments."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from cyclic_mcd_proto.config import PrototypeConfig
from cyclic_mcd_proto.runtime.eval_torch import evaluate_frozen_policy_torch, evaluate_single_episode_torch


class PeriodicTorchEvalCallback(BaseCallback):
    """Run batched torch evaluation during training, save best model, and early stop."""

    def __init__(
        self,
        cfg: PrototypeConfig,
        save_dir: str,
        eval_frequency: int,
        n_eval_episodes: int,
        n_eval_envs: int,
        eval_seed: int,
        early_stop_patience_steps: int,
        early_stop_min_steps: int,
    ):
        super().__init__(verbose=0)
        self.cfg = cfg
        self.save_dir = Path(save_dir)
        self.eval_frequency = max(1, int(eval_frequency))
        self.n_eval_episodes = int(n_eval_episodes)
        self.n_eval_envs = int(n_eval_envs)
        self.eval_seed = int(eval_seed)
        self.early_stop_patience_steps = max(0, int(early_stop_patience_steps))
        self.early_stop_min_steps = max(0, int(early_stop_min_steps))

        self.curve_dir = self.save_dir / "learning_curve"
        self.csv_path = self.curve_dir / "learning_curve.csv"
        self.latest_json_path = self.curve_dir / "latest_eval_metrics.json"
        self.latest_single_episode_path = self.curve_dir / "latest_single_episode_metrics.json"
        self.status_path = self.save_dir / "training_status.json"
        self.best_model_path = self.save_dir / "best_model"
        self.best_metrics_path = self.save_dir / "best_eval_metrics.json"

        self.best_eval_reward_mean = float("-inf")
        self.best_timestep = 0
        self.no_improve_evals = 0
        self.stopped_early = False
        self.stop_reason = ""
        self.stop_timestep = 0

    @property
    def patience_evals(self) -> int:
        if self.early_stop_patience_steps <= 0:
            return 0
        return max(1, int(math.ceil(self.early_stop_patience_steps / float(self.eval_frequency))))

    def _status_payload(self) -> dict:
        return {
            "best_eval_reward_mean": self.best_eval_reward_mean,
            "best_model_timesteps": self.best_timestep,
            "no_improve_evals": self.no_improve_evals,
            "early_stop_patience_steps": self.early_stop_patience_steps,
            "early_stop_min_steps": self.early_stop_min_steps,
            "early_stop_patience_evals": self.patience_evals,
            "stopped_early": self.stopped_early,
            "stop_reason": self.stop_reason,
            "stop_timestep": self.stop_timestep,
        }

    def _write_status(self) -> None:
        with open(self.status_path, "w", encoding="utf-8") as f:
            json.dump(self._status_payload(), f, indent=2, sort_keys=True)

    def _record_train_episode_terminal_rewards(self) -> None:
        train_step_stats = self.locals.get("train_step_stats")
        if isinstance(train_step_stats, dict):
            terminal_rewards_t = train_step_stats.get("terminal_reward_values")
            terminated_mask_t = train_step_stats.get("terminated_mask")
            if isinstance(terminal_rewards_t, torch.Tensor) and isinstance(terminated_mask_t, torch.Tensor):
                if bool(terminated_mask_t.any().item()):
                    reward_vals = terminal_rewards_t[terminated_mask_t].detach().cpu().numpy().astype(np.float32, copy=False)
                    if reward_vals.size > 0:
                        self.logger.record("train/episode_reward_terminal_mean", float(np.mean(reward_vals)))
                        self.logger.record("train/episode_reward_terminal_min", float(np.min(reward_vals)))
                        self.logger.record("train/episode_reward_terminal_max", float(np.max(reward_vals)))
                return

        infos = self.locals.get("infos")
        dones = self.locals.get("dones")
        if infos is None or dones is None:
            return

        done_arr = np.asarray(dones, dtype=bool).reshape(-1)
        if done_arr.size == 0 or not bool(done_arr.any()):
            return

        infos_list = list(infos)
        terminal_rewards: list[float] = []
        for i, done in enumerate(done_arr.tolist()):
            if not done or i >= len(infos_list):
                continue
            reward_terminal = infos_list[i].get("reward_terminal")
            if isinstance(reward_terminal, (float, int)):
                terminal_rewards.append(float(reward_terminal))

        if not terminal_rewards:
            return

        reward_vals = np.asarray(terminal_rewards, dtype=np.float32)
        self.logger.record("train/episode_reward_terminal_mean", float(np.mean(reward_vals)))
        self.logger.record("train/episode_reward_terminal_min", float(np.min(reward_vals)))
        self.logger.record("train/episode_reward_terminal_max", float(np.max(reward_vals)))

    def _on_training_start(self) -> None:
        self.curve_dir.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            with open(self.csv_path, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "timesteps",
                        "eval_reward_mean",
                        "eval_d_shd_mean",
                        "eval_normalized_d_shd_mean",
                        "eval_precision_mean",
                        "eval_recall_mean",
                        "eval_f1_mean",
                        "eval_auroc_mean",
                        "eval_auprc_mean",
                        "eval_l1_beta_mean",
                        "eval_stability_mean",
                        "eval_intervention_actions_mean",
                        "eval_structure_actions_mean",
                        "single_episode_normalized_d_shd",
                        "n_eval_episodes",
                        "is_best",
                        "best_eval_reward_mean",
                        "best_model_timesteps",
                        "no_improve_evals",
                        "early_stop_active",
                        "stopped_early",
                    ],
                )
                writer.writeheader()
        self._write_status()

    def _on_step(self) -> bool:
        self._record_train_episode_terminal_rewards()
        if self.num_timesteps % self.eval_frequency != 0:
            return True

        eval_summary, eval_raw = evaluate_frozen_policy_torch(
            model=self.model,
            cfg=self.cfg,
            n_eval_episodes=self.n_eval_episodes,
            seed=self.eval_seed + self.num_timesteps,
            n_eval_envs=self.n_eval_envs,
        )
        single_episode_summary = evaluate_single_episode_torch(
            model=self.model,
            cfg=self.cfg,
            seed=self.eval_seed + self.num_timesteps,
        )
        eval_summary["single_episode_normalized_d_shd"] = single_episode_summary["single_episode_normalized_d_shd"]

        reward_mean = float(eval_summary.get("eval_reward_mean", float("nan")))
        improved = bool(np.isfinite(reward_mean) and reward_mean > self.best_eval_reward_mean)
        if improved:
            self.best_eval_reward_mean = reward_mean
            self.best_timestep = int(self.num_timesteps)
            self.no_improve_evals = 0
            self.model.save(str(self.best_model_path))
            best_payload = {"timesteps": self.best_timestep}
            best_payload.update(eval_summary)
            with open(self.best_metrics_path, "w", encoding="utf-8") as f:
                json.dump(best_payload, f, indent=2, sort_keys=True)
        elif self.num_timesteps >= self.early_stop_min_steps:
            self.no_improve_evals += 1

        early_stop_active = self.num_timesteps >= self.early_stop_min_steps
        row = {"timesteps": int(self.num_timesteps)}
        row.update(eval_summary)
        row.update(
            {
                "is_best": int(improved),
                "best_eval_reward_mean": self.best_eval_reward_mean,
                "best_model_timesteps": self.best_timestep,
                "no_improve_evals": self.no_improve_evals,
                "early_stop_active": int(early_stop_active),
                "stopped_early": 0,
            }
        )
        with open(self.csv_path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writerow(row)

        with open(self.latest_json_path, "w", encoding="utf-8") as f:
            json.dump(row, f, indent=2, sort_keys=True)
        with open(self.latest_single_episode_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "timesteps": int(self.num_timesteps),
                    **single_episode_summary,
                },
                f,
                indent=2,
                sort_keys=True,
            )
        np.savez(self.curve_dir / f"eval_step_{self.num_timesteps}.npz", **eval_raw)
        with open(self.curve_dir / f"single_episode_eval_step_{self.num_timesteps}.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "timesteps": int(self.num_timesteps),
                    **single_episode_summary,
                },
                f,
                indent=2,
                sort_keys=True,
            )

        for key, value in eval_summary.items():
            self.logger.record(f"eval/{key}", float(value))
        self.logger.record("eval/timesteps", float(self.num_timesteps))
        self.logger.record("eval/is_best", float(int(improved)))
        self.logger.record("eval/best_eval_reward_mean", float(self.best_eval_reward_mean))
        self.logger.record("eval/best_model_timesteps", float(self.best_timestep))
        self.logger.record("eval/no_improve_evals", float(self.no_improve_evals))
        self.logger.record("eval/early_stop_active", float(int(early_stop_active)))

        if early_stop_active and self.patience_evals > 0 and self.no_improve_evals >= self.patience_evals:
            self.stopped_early = True
            self.stop_reason = (
                f"No eval_reward_mean improvement for {self.no_improve_evals} evals "
                f"({self.early_stop_patience_steps} steps of patience)."
            )
            self.stop_timestep = int(self.num_timesteps)
            row["stopped_early"] = 1
            with open(self.latest_json_path, "w", encoding="utf-8") as f:
                json.dump(row, f, indent=2, sort_keys=True)
            self.logger.record("train/stopped_early", 1.0)
            self._write_status()
            return False

        self._write_status()
        return True

    def _on_training_end(self) -> None:
        self._write_status()
