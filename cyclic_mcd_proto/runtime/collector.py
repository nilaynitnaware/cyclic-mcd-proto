"""Custom torch rollout collector for cyclic MCD prototype."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
from sb3_contrib import RecurrentPPO
from sb3_contrib.common.recurrent.type_aliases import RNNStates

from cyclic_mcd_proto.config import PrototypeConfig
from cyclic_mcd_proto.runtime.rollout_buffer_torch import RolloutTensorBuffer
from cyclic_mcd_proto.runtime.torch_env_batch import BatchedCyclicMetaDiscoveryTorchEnv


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


@dataclass
class RolloutCollectResult:
    buffer: RolloutTensorBuffer
    final_infos: List[Dict]
    done_mask: torch.Tensor


def collect_fixed_horizon_rollout(
    model: RecurrentPPO,
    cfg: PrototypeConfig,
    n_envs: int,
    seed: int,
    deterministic: bool = True,
) -> RolloutCollectResult:
    """Collect one fixed-horizon rollout using a batched torch env."""
    device = model.device
    env = BatchedCyclicMetaDiscoveryTorchEnv(config=cfg, n_envs=n_envs, seed=seed, split="test")
    obs, _ = env.reset_torch(seed=seed)
    obs = obs.to(device)

    buf = RolloutTensorBuffer(
        horizon=cfg.episode_horizon,
        n_envs=n_envs,
        obs_dim=obs.shape[1],
        device=device,
    )
    episode_starts = torch.ones((n_envs,), dtype=torch.float32, device=device)
    buf.reset(initial_obs=obs, initial_episode_starts=episode_starts)

    lstm_states = init_lstm_states(model=model, n_envs=n_envs)
    done_mask = torch.zeros((n_envs,), dtype=torch.bool, device=device)
    final_infos: List[Dict] = [{} for _ in range(n_envs)]

    with torch.no_grad():
        for _t in range(cfg.episode_horizon):
            actions, _, _, lstm_states = model.policy.forward(
                obs=obs,
                lstm_states=lstm_states,
                episode_starts=episode_starts,
                deterministic=deterministic,
            )
            next_obs, rewards, terminated, truncated, infos = env.step_torch(actions=actions)
            next_obs = next_obs.to(device)
            rewards = rewards.to(device)
            done = (terminated | truncated).to(device)
            next_episode_starts = done.to(torch.float32)

            buf.add_step(
                actions=actions,
                rewards=rewards,
                dones=done,
                next_obs=next_obs,
                next_episode_starts=next_episode_starts,
            )

            newly_done = done & (~done_mask)
            if bool(newly_done.any().item()):
                idxs = torch.where(newly_done)[0].tolist()
                for i in idxs:
                    final_infos[i] = infos[i]
            done_mask |= done

            obs = next_obs
            episode_starts = next_episode_starts

    return RolloutCollectResult(
        buffer=buf,
        final_infos=final_infos,
        done_mask=done_mask,
    )

