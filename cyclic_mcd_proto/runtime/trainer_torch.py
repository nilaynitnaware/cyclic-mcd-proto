"""Torch-native recurrent PPO training loop for the active batched runtime path."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from gymnasium import spaces
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from stable_baselines3.common import utils
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import explained_variance

from cyclic_mcd_proto.config import PrototypeConfig
from cyclic_mcd_proto.runtime.rollout_buffer_torch import TorchRecurrentRolloutBuffer
from cyclic_mcd_proto.runtime.torch_env_batch import BatchedCyclicMetaDiscoveryTorchEnv


@dataclass
class TorchTrainResult:
    final_obs: torch.Tensor
    final_episode_starts: torch.Tensor
    final_lstm_states: RNNStates
    stopped_early: bool


def init_lstm_states(model: RecurrentPPO, n_envs: int) -> RNNStates:
    lstm = model.policy.lstm_actor
    shape = (lstm.num_layers, n_envs, lstm.hidden_size)
    device = model.device
    return RNNStates(
        (
            torch.zeros(shape, device=device),
            torch.zeros(shape, device=device),
        ),
        (
            torch.zeros(shape, device=device),
            torch.zeros(shape, device=device),
        ),
    )


def _setup_training_state(
    model: RecurrentPPO,
    total_timesteps: int,
    callback: BaseCallback | None,
    tb_log_name: str,
    reset_num_timesteps: bool = True,
) -> BaseCallback:
    model.start_time = time.time_ns()
    if reset_num_timesteps:
        model.num_timesteps = 0
        model._episode_num = 0
    else:
        total_timesteps += model.num_timesteps
    model._total_timesteps = int(total_timesteps)
    model._num_timesteps_at_start = int(model.num_timesteps)
    model._current_progress_remaining = 1.0
    if not model._custom_logger:
        model._logger = utils.configure_logger(model.verbose, model.tensorboard_log, tb_log_name, reset_num_timesteps)
    return model._init_callback(callback, progress_bar=False)


def _collect_rollout(
    model: RecurrentPPO,
    cfg: PrototypeConfig,
    env: BatchedCyclicMetaDiscoveryTorchEnv,
    rollout_steps: int,
    callback: BaseCallback,
    obs: torch.Tensor,
    episode_starts: torch.Tensor,
    lstm_states: RNNStates,
) -> tuple[TorchRecurrentRolloutBuffer, TorchTrainResult]:
    hidden_shape = tuple(lstm_states.pi[0].shape)
    buffer = TorchRecurrentRolloutBuffer(
        horizon=rollout_steps,
        n_envs=env.n_envs,
        obs_dim=env.obs_dim,
        hidden_state_shape=hidden_shape,
        device=str(model.device),
    )
    buffer.reset(initial_obs=obs, initial_episode_starts=episode_starts)

    continue_training = True
    with torch.no_grad():
        for _ in range(rollout_steps):
            current_states = RNNStates(
                (lstm_states.pi[0].clone(), lstm_states.pi[1].clone()),
                (lstm_states.vf[0].clone(), lstm_states.vf[1].clone()),
            )
            actions, values, log_probs, lstm_states = model.policy.forward(
                obs=obs,
                lstm_states=lstm_states,
                episode_starts=episode_starts,
                deterministic=False,
            )
            next_obs, rewards, terminated, truncated, _ = env.step_torch(actions=actions, materialize_infos=False)
            dones = terminated | truncated

            reset_obs = None
            next_episode_starts = dones.to(torch.float32)
            if bool(dones.all().item()):
                reset_obs, _ = env.reset_torch(seed=None)
                next_obs = reset_obs
                next_episode_starts = torch.ones_like(next_episode_starts)

            buffer.add_step(
                actions=actions,
                rewards=rewards,
                dones=dones,
                next_obs=next_obs,
                next_episode_starts=next_episode_starts,
                values=values.flatten(),
                log_probs=log_probs.flatten(),
                lstm_states=current_states,
            )

            model.num_timesteps += env.n_envs
            callback.update_locals(
                {
                    "train_step_stats": env.last_step_stats,
                }
            )
            if not callback.on_step():
                continue_training = False

            obs = next_obs
            episode_starts = next_episode_starts
            if not continue_training:
                break

        with torch.no_grad():
            last_values = model.policy.predict_values(obs, lstm_states.vf, episode_starts).flatten()
        buffer.compute_returns_and_advantages(last_values=last_values, gamma=model.gamma, gae_lambda=model.gae_lambda)

    return buffer, TorchTrainResult(
        final_obs=obs,
        final_episode_starts=episode_starts,
        final_lstm_states=lstm_states,
        stopped_early=not continue_training,
    )


def _train_from_buffer(model: RecurrentPPO, buffer: TorchRecurrentRolloutBuffer) -> Dict[str, float]:
    model.policy.set_training_mode(True)
    model._update_learning_rate(model.policy.optimizer)
    clip_range = model.clip_range(model._current_progress_remaining)
    clip_range_vf = model.clip_range_vf(model._current_progress_remaining) if model.clip_range_vf is not None else None

    entropy_losses: List[float] = []
    pg_losses: List[float] = []
    value_losses: List[float] = []
    clip_fractions: List[float] = []
    approx_kl_divs: List[float] = []
    last_loss = torch.zeros((), device=model.device)
    continue_training = True
    epochs_run = 0
    batch_size = int(model.batch_size or (buffer.filled_steps * buffer.n_envs))

    for _epoch in range(model.n_epochs):
        epochs_run += 1
        for rollout_data in buffer.iter_minibatches(batch_size=batch_size):
            actions = rollout_data.actions
            if isinstance(model.action_space, spaces.Discrete):
                actions = actions.long().flatten()

            mask = rollout_data.mask
            if not bool(mask.any().item()):
                continue

            values, log_prob, entropy = model.policy.evaluate_actions(
                rollout_data.observations,
                actions,
                rollout_data.lstm_states,
                rollout_data.episode_starts,
            )
            values = values.flatten()

            advantages = rollout_data.advantages
            if model.normalize_advantage:
                valid_advantages = advantages[mask]
                advantages = advantages.clone()
                advantages[mask] = (valid_advantages - valid_advantages.mean()) / (valid_advantages.std() + 1e-8)

            ratio = torch.exp(log_prob - rollout_data.old_log_prob)
            policy_loss_1 = advantages * ratio
            policy_loss_2 = advantages * torch.clamp(ratio, 1 - clip_range, 1 + clip_range)
            policy_loss = -torch.mean(torch.min(policy_loss_1, policy_loss_2)[mask])
            pg_losses.append(float(policy_loss.item()))

            clip_fraction = torch.mean((torch.abs(ratio - 1) > clip_range).float()[mask])
            clip_fractions.append(float(clip_fraction.item()))

            if clip_range_vf is None:
                values_pred = values
            else:
                values_pred = rollout_data.old_values + torch.clamp(
                    values - rollout_data.old_values,
                    -clip_range_vf,
                    clip_range_vf,
                )
            value_loss = torch.mean(((rollout_data.returns - values_pred) ** 2)[mask])
            value_losses.append(float(value_loss.item()))

            if entropy is None:
                entropy_loss = -torch.mean(-log_prob[mask])
            else:
                entropy_loss = -torch.mean(entropy[mask])
            entropy_losses.append(float(entropy_loss.item()))

            loss = policy_loss + model.ent_coef * entropy_loss + model.vf_coef * value_loss
            last_loss = loss.detach()

            with torch.no_grad():
                log_ratio = log_prob - rollout_data.old_log_prob
                approx_kl_div = torch.mean(((torch.exp(log_ratio) - 1) - log_ratio)[mask])
                approx_kl_divs.append(float(approx_kl_div.item()))
            if model.target_kl is not None and float(approx_kl_div.item()) > 1.5 * model.target_kl:
                continue_training = False
                break

            model.policy.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), model.max_grad_norm)
            model.policy.optimizer.step()
        if not continue_training:
            break

    model._n_updates += epochs_run

    values_np = buffer.values[: buffer.filled_steps].reshape(-1).detach().cpu().numpy()
    returns_np = buffer.returns[: buffer.filled_steps].reshape(-1).detach().cpu().numpy()
    explained_var = explained_variance(values_np, returns_np)
    metrics = {
        "train/entropy_loss": float(np.mean(entropy_losses)) if entropy_losses else 0.0,
        "train/policy_gradient_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
        "train/value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
        "train/approx_kl": float(np.mean(approx_kl_divs)) if approx_kl_divs else 0.0,
        "train/clip_fraction": float(np.mean(clip_fractions)) if clip_fractions else 0.0,
        "train/loss": float(last_loss.item()),
        "train/explained_variance": float(explained_var),
        "train/n_updates": float(model._n_updates),
        "train/clip_range": float(clip_range),
    }
    if clip_range_vf is not None:
        metrics["train/clip_range_vf"] = float(clip_range_vf)
    return metrics


def _log_iteration(model: RecurrentPPO, iteration: int, train_metrics: Dict[str, float]) -> None:
    time_elapsed = max((time.time_ns() - model.start_time) / 1e9, 1e-9)
    fps = int((model.num_timesteps - model._num_timesteps_at_start) / time_elapsed)
    model.logger.record("time/iterations", iteration, exclude="tensorboard")
    model.logger.record("time/fps", fps)
    model.logger.record("time/time_elapsed", int(time_elapsed), exclude="tensorboard")
    model.logger.record("time/total_timesteps", model.num_timesteps, exclude="tensorboard")
    for key, value in train_metrics.items():
        exclude = "tensorboard" if key == "train/n_updates" else None
        model.logger.record(key, value, exclude=exclude)
    model.logger.dump(step=model.num_timesteps)


def train_torch_batched_recurrent(
    model: RecurrentPPO,
    cfg: PrototypeConfig,
    total_timesteps: int,
    callback: BaseCallback | None,
    tb_log_name: str,
    log_interval: int = 1,
) -> RecurrentPPO:
    callback = _setup_training_state(
        model=model,
        total_timesteps=total_timesteps,
        callback=callback,
        tb_log_name=tb_log_name,
        reset_num_timesteps=True,
    )
    callback.on_training_start({}, {})

    env = BatchedCyclicMetaDiscoveryTorchEnv(
        config=cfg,
        n_envs=int(model.n_envs),
        seed=cfg.seed,
        split="train",
        include_edge_payload=False,
    )
    obs, _ = env.reset_torch(seed=cfg.seed)
    obs = obs.to(model.device)
    episode_starts = torch.ones((env.n_envs,), dtype=torch.float32, device=model.device)
    lstm_states = init_lstm_states(model=model, n_envs=env.n_envs)

    iteration = 0
    continue_training = True
    while model.num_timesteps < total_timesteps and continue_training:
        rollout_steps = min(
            cfg.n_steps,
            max(1, int(np.ceil((total_timesteps - model.num_timesteps) / float(env.n_envs)))),
        )
        callback.on_rollout_start()
        rollout_buffer, result = _collect_rollout(
            model=model,
            cfg=cfg,
            env=env,
            rollout_steps=rollout_steps,
            callback=callback,
            obs=obs,
            episode_starts=episode_starts,
            lstm_states=lstm_states,
        )
        callback.on_rollout_end()

        if rollout_buffer.filled_steps == 0:
            break

        obs = result.final_obs
        episode_starts = result.final_episode_starts
        lstm_states = result.final_lstm_states

        model._update_current_progress_remaining(model.num_timesteps, total_timesteps)
        train_metrics = _train_from_buffer(model=model, buffer=rollout_buffer)
        iteration += 1
        if log_interval > 0 and iteration % log_interval == 0:
            _log_iteration(model=model, iteration=iteration, train_metrics=train_metrics)

        continue_training = not result.stopped_early

    callback.on_training_end()
    return model
