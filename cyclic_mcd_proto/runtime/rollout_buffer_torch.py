"""Torch tensor rollout buffer for recurrent policy collection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import torch
from sb3_contrib.common.recurrent.type_aliases import RNNStates


@dataclass
class RolloutTensorBuffer:
    """Simple fixed-horizon rollout buffer kept on torch tensors."""

    horizon: int
    n_envs: int
    obs_dim: int
    device: str = "cpu"

    def __post_init__(self) -> None:
        self.obs = torch.zeros((self.horizon + 1, self.n_envs, self.obs_dim), dtype=torch.float32, device=self.device)
        self.actions = torch.zeros((self.horizon, self.n_envs), dtype=torch.long, device=self.device)
        self.rewards = torch.zeros((self.horizon, self.n_envs), dtype=torch.float32, device=self.device)
        self.dones = torch.zeros((self.horizon, self.n_envs), dtype=torch.bool, device=self.device)
        self.episode_starts = torch.zeros((self.horizon + 1, self.n_envs), dtype=torch.float32, device=self.device)
        self._next = 0

    def reset(self, initial_obs: torch.Tensor, initial_episode_starts: torch.Tensor) -> None:
        self.obs.zero_()
        self.actions.zero_()
        self.rewards.zero_()
        self.dones.zero_()
        self.episode_starts.zero_()
        self._next = 0
        self.obs[0].copy_(initial_obs)
        self.episode_starts[0].copy_(initial_episode_starts)

    def add_step(
        self,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        next_obs: torch.Tensor,
        next_episode_starts: torch.Tensor,
    ) -> None:
        if self._next >= self.horizon:
            raise RuntimeError("Rollout buffer is full")
        t = self._next
        self.actions[t].copy_(actions.to(dtype=torch.long))
        self.rewards[t].copy_(rewards.to(dtype=torch.float32))
        self.dones[t].copy_(dones.to(dtype=torch.bool))
        self.obs[t + 1].copy_(next_obs.to(dtype=torch.float32))
        self.episode_starts[t + 1].copy_(next_episode_starts.to(dtype=torch.float32))
        self._next += 1

    @property
    def filled_steps(self) -> int:
        return self._next


@dataclass
class TorchRecurrentRolloutBatch:
    observations: torch.Tensor
    actions: torch.Tensor
    old_values: torch.Tensor
    old_log_prob: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    episode_starts: torch.Tensor
    mask: torch.Tensor
    lstm_states: RNNStates


class TorchRecurrentRolloutBuffer:
    """Recurrent PPO rollout buffer that stays on device for the active batched runtime path."""

    def __init__(
        self,
        horizon: int,
        n_envs: int,
        obs_dim: int,
        hidden_state_shape: tuple[int, int, int],
        device: str = "cpu",
    ):
        self.horizon = int(horizon)
        self.n_envs = int(n_envs)
        self.obs_dim = int(obs_dim)
        self.device = device
        self.hidden_state_shape = hidden_state_shape
        self.obs = torch.zeros((self.horizon + 1, self.n_envs, self.obs_dim), dtype=torch.float32, device=self.device)
        self.actions = torch.zeros((self.horizon, self.n_envs), dtype=torch.long, device=self.device)
        self.rewards = torch.zeros((self.horizon, self.n_envs), dtype=torch.float32, device=self.device)
        self.dones = torch.zeros((self.horizon, self.n_envs), dtype=torch.bool, device=self.device)
        self.episode_starts = torch.zeros((self.horizon + 1, self.n_envs), dtype=torch.float32, device=self.device)
        self.values = torch.zeros((self.horizon, self.n_envs), dtype=torch.float32, device=self.device)
        self.log_probs = torch.zeros((self.horizon, self.n_envs), dtype=torch.float32, device=self.device)
        self.advantages = torch.zeros((self.horizon, self.n_envs), dtype=torch.float32, device=self.device)
        self.returns = torch.zeros((self.horizon, self.n_envs), dtype=torch.float32, device=self.device)

        hidden_shape = (self.horizon,) + self.hidden_state_shape
        self.hidden_states_pi = torch.zeros(hidden_shape, dtype=torch.float32, device=self.device)
        self.cell_states_pi = torch.zeros(hidden_shape, dtype=torch.float32, device=self.device)
        self.hidden_states_vf = torch.zeros(hidden_shape, dtype=torch.float32, device=self.device)
        self.cell_states_vf = torch.zeros(hidden_shape, dtype=torch.float32, device=self.device)
        self._next = 0

    def reset(self, initial_obs: torch.Tensor, initial_episode_starts: torch.Tensor) -> None:
        self.obs.zero_()
        self.actions.zero_()
        self.rewards.zero_()
        self.dones.zero_()
        self.episode_starts.zero_()
        self.values.zero_()
        self.log_probs.zero_()
        self.advantages.zero_()
        self.returns.zero_()
        self.hidden_states_pi.zero_()
        self.cell_states_pi.zero_()
        self.hidden_states_vf.zero_()
        self.cell_states_vf.zero_()
        self._next = 0
        self.obs[0].copy_(initial_obs)
        self.episode_starts[0].copy_(initial_episode_starts)

    def add_step(
        self,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        next_obs: torch.Tensor,
        next_episode_starts: torch.Tensor,
        values: torch.Tensor,
        log_probs: torch.Tensor,
        lstm_states: RNNStates,
    ) -> None:
        if self._next >= self.horizon:
            raise RuntimeError("Rollout buffer is full")
        t = self._next
        self.actions[t].copy_(actions.to(dtype=torch.long))
        self.rewards[t].copy_(rewards.to(dtype=torch.float32))
        self.dones[t].copy_(dones.to(dtype=torch.bool))
        self.obs[t + 1].copy_(next_obs.to(dtype=torch.float32))
        self.episode_starts[t + 1].copy_(next_episode_starts.to(dtype=torch.float32))
        self.values[t].copy_(values.to(dtype=torch.float32).reshape(-1))
        self.log_probs[t].copy_(log_probs.to(dtype=torch.float32).reshape(-1))
        self.hidden_states_pi[t].copy_(lstm_states.pi[0].to(dtype=torch.float32))
        self.cell_states_pi[t].copy_(lstm_states.pi[1].to(dtype=torch.float32))
        self.hidden_states_vf[t].copy_(lstm_states.vf[0].to(dtype=torch.float32))
        self.cell_states_vf[t].copy_(lstm_states.vf[1].to(dtype=torch.float32))
        self._next += 1

    @property
    def filled_steps(self) -> int:
        return self._next

    def compute_returns_and_advantages(
        self,
        last_values: torch.Tensor,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        if self._next == 0:
            return
        last_gae = torch.zeros((self.n_envs,), dtype=torch.float32, device=self.device)
        steps = self._next
        for step in range(steps - 1, -1, -1):
            next_values = last_values if step == steps - 1 else self.values[step + 1]
            next_non_terminal = 1.0 - self.dones[step].to(torch.float32)
            delta = self.rewards[step] + float(gamma) * next_values * next_non_terminal - self.values[step]
            last_gae = delta + float(gamma) * float(gae_lambda) * next_non_terminal * last_gae
            self.advantages[step] = last_gae
        self.returns[:steps] = self.advantages[:steps] + self.values[:steps]

    def iter_minibatches(self, batch_size: int) -> Iterator[TorchRecurrentRolloutBatch]:
        steps = self._next
        if steps <= 0:
            return

        if self._is_synchronized_episode_layout(steps):
            yield from self._iter_minibatches_synchronized(batch_size=batch_size, steps=steps)
            return

        sequences: list[tuple[int, int, int]] = []
        for env_idx in range(self.n_envs):
            start = 0
            while start < steps:
                end = start + 1
                while end < steps and float(self.episode_starts[end, env_idx].item()) < 0.5:
                    end += 1
                sequences.append((env_idx, start, end - start))
                start = end

        order = torch.randperm(len(sequences)).tolist()
        seq_batch: list[tuple[int, int, int]] = []
        token_count = 0
        for order_idx in order:
            spec = sequences[order_idx]
            seq_batch.append(spec)
            token_count += spec[2]
            if token_count >= batch_size:
                yield self._build_batch(seq_batch)
                seq_batch = []
                token_count = 0
        if seq_batch:
            yield self._build_batch(seq_batch)

    def _is_synchronized_episode_layout(self, steps: int) -> bool:
        if steps <= 0:
            return False
        episode_starts = self.episode_starts[:steps]
        return bool(torch.all(episode_starts == episode_starts[:, :1]).item())

    def _iter_minibatches_synchronized(self, batch_size: int, steps: int) -> Iterator[TorchRecurrentRolloutBatch]:
        starts = torch.nonzero(self.episode_starts[:steps, 0] > 0.5, as_tuple=False).flatten()
        if starts.numel() == 0:
            starts = torch.tensor([0], dtype=torch.long, device=self.device)
        if int(starts[0].item()) != 0:
            starts = torch.cat([torch.tensor([0], dtype=torch.long, device=self.device), starts], dim=0)

        end_points = torch.cat(
            [
                starts[1:],
                torch.tensor([steps], dtype=torch.long, device=self.device),
            ],
            dim=0,
        )
        lengths = end_points - starts
        max_len = int(lengths.max().item())
        offsets = torch.arange(max_len, dtype=torch.long, device=self.device)
        time_idx = starts[:, None] + offsets[None, :]
        time_idx = torch.minimum(time_idx, torch.full_like(time_idx, steps - 1))
        valid = offsets[None, :] < lengths[:, None]
        n_groups = int(starts.shape[0])

        obs = self.obs[time_idx].permute(0, 2, 1, 3).reshape(n_groups * self.n_envs, max_len, self.obs_dim)
        actions = self.actions[time_idx].permute(0, 2, 1).reshape(n_groups * self.n_envs, max_len)
        old_values = self.values[time_idx].permute(0, 2, 1).reshape(n_groups * self.n_envs, max_len)
        old_log_prob = self.log_probs[time_idx].permute(0, 2, 1).reshape(n_groups * self.n_envs, max_len)
        advantages = self.advantages[time_idx].permute(0, 2, 1).reshape(n_groups * self.n_envs, max_len)
        returns = self.returns[time_idx].permute(0, 2, 1).reshape(n_groups * self.n_envs, max_len)
        episode_starts = self.episode_starts[time_idx].permute(0, 2, 1).reshape(n_groups * self.n_envs, max_len)
        mask = valid[:, None, :].expand(n_groups, self.n_envs, max_len).reshape(n_groups * self.n_envs, max_len)

        hidden_pi = self.hidden_states_pi[starts].permute(1, 0, 2, 3).reshape(
            self.hidden_state_shape[0],
            n_groups * self.n_envs,
            self.hidden_state_shape[2],
        )
        cell_pi = self.cell_states_pi[starts].permute(1, 0, 2, 3).reshape(
            self.hidden_state_shape[0],
            n_groups * self.n_envs,
            self.hidden_state_shape[2],
        )
        hidden_vf = self.hidden_states_vf[starts].permute(1, 0, 2, 3).reshape(
            self.hidden_state_shape[0],
            n_groups * self.n_envs,
            self.hidden_state_shape[2],
        )
        cell_vf = self.cell_states_vf[starts].permute(1, 0, 2, 3).reshape(
            self.hidden_state_shape[0],
            n_groups * self.n_envs,
            self.hidden_state_shape[2],
        )

        n_sequences = n_groups * self.n_envs
        sequences_per_batch = max(1, int(batch_size) // max_len)
        order = torch.randperm(n_sequences, device=self.device)
        for batch_start in range(0, n_sequences, sequences_per_batch):
            seq_idx = order[batch_start : batch_start + sequences_per_batch]
            yield TorchRecurrentRolloutBatch(
                observations=obs[seq_idx].reshape(-1, self.obs_dim),
                actions=actions[seq_idx].reshape(-1),
                old_values=old_values[seq_idx].reshape(-1),
                old_log_prob=old_log_prob[seq_idx].reshape(-1),
                advantages=advantages[seq_idx].reshape(-1),
                returns=returns[seq_idx].reshape(-1),
                episode_starts=episode_starts[seq_idx].reshape(-1),
                mask=mask[seq_idx].reshape(-1),
                lstm_states=RNNStates(
                    (hidden_pi[:, seq_idx], cell_pi[:, seq_idx]),
                    (hidden_vf[:, seq_idx], cell_vf[:, seq_idx]),
                ),
            )

    def _build_batch(self, sequences: list[tuple[int, int, int]]) -> TorchRecurrentRolloutBatch:
        n_seq = len(sequences)
        max_len = max(length for _, _, length in sequences)
        obs = torch.zeros((n_seq, max_len, self.obs_dim), dtype=torch.float32, device=self.device)
        actions = torch.zeros((n_seq, max_len), dtype=torch.long, device=self.device)
        old_values = torch.zeros((n_seq, max_len), dtype=torch.float32, device=self.device)
        old_log_prob = torch.zeros((n_seq, max_len), dtype=torch.float32, device=self.device)
        advantages = torch.zeros((n_seq, max_len), dtype=torch.float32, device=self.device)
        returns = torch.zeros((n_seq, max_len), dtype=torch.float32, device=self.device)
        episode_starts = torch.ones((n_seq, max_len), dtype=torch.float32, device=self.device)
        mask = torch.zeros((n_seq, max_len), dtype=torch.bool, device=self.device)

        n_layers, _, hidden_size = self.hidden_state_shape
        hidden_pi = torch.zeros((n_layers, n_seq, hidden_size), dtype=torch.float32, device=self.device)
        cell_pi = torch.zeros((n_layers, n_seq, hidden_size), dtype=torch.float32, device=self.device)
        hidden_vf = torch.zeros((n_layers, n_seq, hidden_size), dtype=torch.float32, device=self.device)
        cell_vf = torch.zeros((n_layers, n_seq, hidden_size), dtype=torch.float32, device=self.device)

        for seq_idx, (env_idx, start, length) in enumerate(sequences):
            end = start + length
            obs[seq_idx, :length] = self.obs[start:end, env_idx]
            actions[seq_idx, :length] = self.actions[start:end, env_idx]
            old_values[seq_idx, :length] = self.values[start:end, env_idx]
            old_log_prob[seq_idx, :length] = self.log_probs[start:end, env_idx]
            advantages[seq_idx, :length] = self.advantages[start:end, env_idx]
            returns[seq_idx, :length] = self.returns[start:end, env_idx]
            episode_starts[seq_idx, :length] = self.episode_starts[start:end, env_idx]
            mask[seq_idx, :length] = True
            hidden_pi[:, seq_idx] = self.hidden_states_pi[start, :, env_idx, :]
            cell_pi[:, seq_idx] = self.cell_states_pi[start, :, env_idx, :]
            hidden_vf[:, seq_idx] = self.hidden_states_vf[start, :, env_idx, :]
            cell_vf[:, seq_idx] = self.cell_states_vf[start, :, env_idx, :]

        return TorchRecurrentRolloutBatch(
            observations=obs.reshape(n_seq * max_len, self.obs_dim),
            actions=actions.reshape(n_seq * max_len),
            old_values=old_values.reshape(n_seq * max_len),
            old_log_prob=old_log_prob.reshape(n_seq * max_len),
            advantages=advantages.reshape(n_seq * max_len),
            returns=returns.reshape(n_seq * max_len),
            episode_starts=episode_starts.reshape(n_seq * max_len),
            mask=mask.reshape(n_seq * max_len),
            lstm_states=RNNStates((hidden_pi, cell_pi), (hidden_vf, cell_vf)),
        )
