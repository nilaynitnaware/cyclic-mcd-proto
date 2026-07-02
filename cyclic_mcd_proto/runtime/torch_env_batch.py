"""Batched torch-native environment for cyclic MCD evaluation/runtime paths."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch

from cyclic_mcd_proto.belief_init import covariance_support_prior_torch, init_adjacency_from_corr_topk_torch
from cyclic_mcd_proto.correlation_utils import cov_to_corr_torch, make_corr_edge_features_torch
from cyclic_mcd_proto.config import PrototypeConfig
from cyclic_mcd_proto.graph_state import AdjacencyGraphState, WeightedGraphState
from cyclic_mcd_proto.reward import shd_progress_reward_torch, terminal_reward_torch, terminal_reward_torch_batch
from cyclic_mcd_proto.runtime.action_codec_torch import ActionCodecTorch
from cyclic_mcd_proto.runtime.graph_state_torch import BatchedAdjacencyGraphState, BatchedWeightedGraphState
from cyclic_mcd_proto.runtime.sem_sampler_torch import BatchedLinearCyclicSEMSampler
from cyclic_mcd_proto.runtime.sem_family_torch import (
    observational_covariance_batch,
    sample_random_prior_batch,
    sample_sem_batch,
)
from cyclic_mcd_proto.sem_specs import expected_density_for_sem_type


class _ClassicGraphStateBatch:
    """Batch adapter around per-env classic graph states."""

    def __init__(
        self,
        n_nodes: int,
        batch_size: int,
        edge_add_value: float,
        beta_clip_value: float,
        device: str,
        belief_state_type: str,
    ):
        self.n_nodes = int(n_nodes)
        self.batch_size = int(batch_size)
        state_cls = WeightedGraphState if belief_state_type == "weighted" else AdjacencyGraphState
        self.states = [
            state_cls(
                n_nodes=self.n_nodes,
                edge_add_value=edge_add_value,
                beta_clip_value=beta_clip_value,
                device=device,
            )
            for _ in range(self.batch_size)
        ]
        state_device = self.states[0].beta_hat.device
        self.beta_hat = torch.zeros(
            (self.batch_size, self.n_nodes, self.n_nodes),
            dtype=torch.float32,
            device=state_device,
        )
        self._refresh_beta_hat()

    def reset(self) -> None:
        for st in self.states:
            st.reset()
        self._refresh_beta_hat()

    def apply_structure_per_env(self, op_codes: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        success = torch.zeros((self.batch_size,), dtype=torch.bool, device=self.beta_hat.device)
        for i in range(self.batch_size):
            op = int(op_codes[i].item())
            if op < 0:
                continue
            s = int(src[i].item())
            d = int(dst[i].item())
            if op == BatchedWeightedGraphState.OP_ADD:
                ok = self.states[i].add_edge(s, d)
            elif op == BatchedWeightedGraphState.OP_DELETE:
                ok = self.states[i].delete_edge(s, d)
            elif op == BatchedWeightedGraphState.OP_REVERSE:
                ok = self.states[i].reverse_edge(s, d)
            else:
                ok = False
            success[i] = bool(ok)
        self._refresh_beta_hat()
        return success

    def observation_matrix(self, tau: float) -> torch.Tensor:
        return torch.stack([state.observation_matrix(tau) for state in self.states], dim=0)

    def score_matrix(self) -> torch.Tensor:
        return torch.stack([state.score_matrix() for state in self.states], dim=0)

    def reward_matrix(self) -> torch.Tensor:
        return torch.stack([state.reward_matrix() for state in self.states], dim=0)

    def _refresh_beta_hat(self) -> None:
        for i, st in enumerate(self.states):
            self.beta_hat[i].copy_(st.beta_hat)


class BatchedCyclicMetaDiscoveryTorchEnv:
    """Torch-first batched env."""

    def __init__(
        self,
        config: PrototypeConfig,
        n_envs: int,
        seed: int = 42,
        split: str = "test",
        include_edge_payload: bool = True,
    ):
        self.cfg = config
        self.cfg.validate()
        self.n_envs = int(n_envs)
        self.split = split
        self.include_edge_payload = bool(include_edge_payload)
        self._device = self._resolve_device(self.cfg.env_device)
        self.obs_dim = self.cfg.obs_dim

        self.codec = ActionCodecTorch(
            n_nodes=self.cfg.n_nodes,
            max_intervention_size=self.cfg.max_intervention_size,
            device=self._device,
        )
        self.graph_state = self._build_graph_state()

        self._base_seed = int(seed)
        self.sem_sampler: BatchedLinearCyclicSEMSampler | None = None
        self._reset_generator = torch.Generator(device=self._device)
        self._reset_generator.manual_seed(self._base_seed)

        self.beta_true = torch.zeros(
            (self.n_envs, self.cfg.n_nodes, self.cfg.n_nodes),
            dtype=torch.float32,
            device=self._device,
        )
        self.noise_scales = torch.zeros((self.n_envs,), dtype=torch.float32, device=self._device)
        self.current_intervention_mask = torch.zeros(
            (self.n_envs, self.cfg.n_nodes),
            dtype=torch.float32,
            device=self._device,
        )
        self.episode_intervention_value = float(self.cfg.episode_intervention_value())
        self.episode_intervention_count = torch.zeros((self.n_envs,), dtype=torch.long, device=self._device)
        self.node_intervention_counts = torch.zeros(
            (self.n_envs, self.cfg.n_nodes),
            dtype=torch.long,
            device=self._device,
        )
        self.steps = torch.zeros((self.n_envs,), dtype=torch.long, device=self._device)
        self.done = torch.zeros((self.n_envs,), dtype=torch.bool, device=self._device)
        self.last_batch = torch.zeros(
            (self.n_envs, self.cfg.batch_size_per_context, self.cfg.n_nodes),
            dtype=torch.float32,
            device=self._device,
        )
        self.last_obs = torch.zeros((self.n_envs, self.obs_dim), dtype=torch.float32, device=self._device)
        self.last_raw_cov_torch = torch.zeros(
            (self.n_envs, self.cfg.n_nodes, self.cfg.n_nodes),
            dtype=torch.float32,
            device=self._device,
        )
        self.last_raw_corr_torch = torch.zeros(
            (self.n_envs, self.cfg.n_nodes, self.cfg.n_nodes),
            dtype=torch.float32,
            device=self._device,
        )
        self.initial_mean_torch = torch.zeros(
            (self.n_envs, self.cfg.n_nodes),
            dtype=torch.float32,
            device=self._device,
        )
        self.initial_std_torch = torch.ones(
            (self.n_envs, self.cfg.n_nodes),
            dtype=torch.float32,
            device=self._device,
        )
        self.initial_corr_torch = torch.zeros(
            (self.n_envs, self.cfg.n_nodes, self.cfg.n_nodes),
            dtype=torch.float32,
            device=self._device,
        )
        self.initial_baseline_batch_size = 0
        self.last_step_stats: Dict[str, torch.Tensor] = {}

    def _build_graph_state(self):
        kwargs = dict(
            n_nodes=self.cfg.n_nodes,
            batch_size=self.n_envs,
            edge_add_value=self.cfg.edge_add_value,
            beta_clip_value=self.cfg.beta_clip_value,
            device=self._device,
        )
        if self.cfg.graph_state_backend == "classic":
            return _ClassicGraphStateBatch(
                n_nodes=self.cfg.n_nodes,
                batch_size=self.n_envs,
                edge_add_value=self.cfg.edge_add_value,
                beta_clip_value=self.cfg.beta_clip_value,
                device=self._device,
                belief_state_type=self.cfg.belief_state_type,
            )
        if self.cfg.belief_state_type == "weighted":
            return BatchedWeightedGraphState(**kwargs)
        if self.cfg.belief_state_type == "adjacency_only":
            return BatchedAdjacencyGraphState(**kwargs)
        raise ValueError(
            f"Unsupported graph state config: backend={self.cfg.graph_state_backend}, "
            f"belief_state_type={self.cfg.belief_state_type}."
        )

    def reset_torch(self, seed: int | None = None) -> Tuple[torch.Tensor, List[dict]]:
        if seed is not None:
            self._base_seed = int(seed)
            self._reset_generator.manual_seed(self._base_seed)

        self.graph_state.reset()
        self.current_intervention_mask.zero_()
        self.episode_intervention_value = float(self.cfg.episode_intervention_value())
        self.episode_intervention_count.zero_()
        self.node_intervention_counts.zero_()
        self.steps.zero_()
        self.done.zero_()

        beta_true, noise_scales = sample_sem_batch(
            batch_size=self.n_envs,
            n_nodes=self.cfg.n_nodes,
            sem_type=self.cfg.sem_type,
            generator=self._reset_generator,
            device=self._device,
        )
        self.beta_true.copy_(beta_true)
        self.noise_scales.copy_(noise_scales)
        self._initialize_belief_state()
        self.sem_sampler = BatchedLinearCyclicSEMSampler(
            weights=self.beta_true,
            noise_scales=self.noise_scales,
            device=self._device,
        )
        self._sample_initial_observation_baseline()
        self.last_batch = self.sem_sampler.sample_steady_state_batch(
            intervention_mask=self.current_intervention_mask,
            batch_size_per_context=self.cfg.batch_size_per_context,
            intervention_value=self.episode_intervention_value,
        )

        self.last_obs = self._build_observation_torch(self.last_batch, self.steps)
        return self.last_obs, [{} for _ in range(self.n_envs)]

    def step_torch(
        self,
        actions: torch.Tensor | Sequence[int],
        materialize_infos: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[Dict]]:
        if isinstance(actions, torch.Tensor):
            action_t = actions.to(device=self._device, dtype=torch.long).reshape(-1)
        else:
            action_t = torch.tensor(list(actions), device=self._device, dtype=torch.long).reshape(-1)
        if action_t.shape[0] != self.n_envs:
            raise ValueError("actions must have shape [n_envs]")

        alive = ~self.done
        prev_score_mats = self.graph_state.score_matrix().clone()
        action_success = torch.zeros((self.n_envs,), dtype=torch.bool, device=self._device)
        op_codes = torch.full((self.n_envs,), -1, dtype=torch.long, device=self._device)
        src = torch.zeros((self.n_envs,), dtype=torch.long, device=self._device)
        dst = torch.zeros((self.n_envs,), dtype=torch.long, device=self._device)
        intervention_size = torch.zeros((self.n_envs,), dtype=torch.long, device=self._device)
        intervention_reward = torch.zeros((self.n_envs,), dtype=torch.float32, device=self._device)
        intervention_reward_node_tier = torch.zeros((self.n_envs,), dtype=torch.float32, device=self._device)
        intervention_reward_total_penalty = torch.zeros((self.n_envs,), dtype=torch.float32, device=self._device)
        acted_node_intervention_count = torch.zeros((self.n_envs,), dtype=torch.long, device=self._device)

        effective_actions = action_t.clone()
        if self.cfg.randomize_intervention_targets:
            intervention_candidates = (effective_actions < self.codec.n_intervention_actions) & alive
            if bool(intervention_candidates.any().item()):
                sampled_idx = torch.randint(
                    low=0,
                    high=self.codec.n_intervention_actions,
                    size=(int(intervention_candidates.sum().item()),),
                    generator=self._reset_generator,
                    device=self._device,
                )
                effective_actions[intervention_candidates] = sampled_idx

        is_intervention = (effective_actions < self.codec.n_intervention_actions) & alive
        if bool(is_intervention.any().item()):
            chosen_masks = self.codec.intervention_masks(effective_actions[is_intervention])
            self.current_intervention_mask[is_intervention] = chosen_masks
            intervention_size[is_intervention] = chosen_masks.sum(dim=1).to(torch.long)
            nonempty_interventions = intervention_size[is_intervention] > 0
            self.episode_intervention_count[is_intervention] += nonempty_interventions.to(torch.long)
            intervention_env_idx = torch.nonzero(is_intervention, as_tuple=False).flatten()
            nonempty_env_idx_all = intervention_env_idx[nonempty_interventions]
            if nonempty_env_idx_all.numel() > 0:
                self.node_intervention_counts[nonempty_env_idx_all] += chosen_masks[nonempty_interventions].to(
                    torch.long
                )
            if self.cfg.max_intervention_size == 1:
                nonempty_env_idx = nonempty_env_idx_all
                if nonempty_env_idx.numel() > 0:
                    acted_nodes = chosen_masks[nonempty_interventions].argmax(dim=1).to(torch.long)
                    acted_counts = self.node_intervention_counts[nonempty_env_idx, acted_nodes]
                    acted_node_intervention_count[nonempty_env_idx] = acted_counts
                    node_reward_scale = float(self.cfg.k1_node_intervention_reward_scale)
                    total_penalty = float(self.cfg.k1_over_budget_intervention_penalty)
                    intervention_reward_node_tier[nonempty_env_idx] = torch.where(
                        acted_counts == 1,
                        torch.full_like(acted_counts, node_reward_scale, dtype=torch.float32),
                        torch.where(
                            acted_counts == 2,
                            torch.zeros_like(acted_counts, dtype=torch.float32),
                            torch.full_like(acted_counts, -node_reward_scale, dtype=torch.float32),
                        ),
                    )
                    intervention_reward_total_penalty[nonempty_env_idx] = torch.where(
                        self.episode_intervention_count[nonempty_env_idx] > 2 * self.cfg.n_nodes,
                        torch.full_like(acted_counts, total_penalty, dtype=torch.float32),
                        torch.zeros_like(acted_counts, dtype=torch.float32),
                    )
                    intervention_reward[nonempty_env_idx] = (
                        intervention_reward_node_tier[nonempty_env_idx]
                        + intervention_reward_total_penalty[nonempty_env_idx]
                    )
            else:
                next_steps = (self.steps[is_intervention] + 1).to(torch.long)
                reward_vals = self._intervention_rewards_for_steps(next_steps)
                intervention_reward[is_intervention] = torch.where(
                    nonempty_interventions,
                    reward_vals,
                    torch.zeros_like(reward_vals),
                )
            action_success[is_intervention] = True

        op_decoded, src_decoded, dst_decoded = self.codec.structure_spec_batch(effective_actions)
        is_structure = (~is_intervention) & alive
        if bool(is_structure.any().item()):
            self.current_intervention_mask[is_structure] = 0.0
        op_codes[is_structure] = op_decoded[is_structure]
        src[is_structure] = src_decoded[is_structure]
        dst[is_structure] = dst_decoded[is_structure]

        struct_success = self.graph_state.apply_structure_per_env(op_codes=op_codes, src=src, dst=dst)
        action_success[is_structure] = struct_success[is_structure]

        if self.sem_sampler is None:
            raise RuntimeError("SEM sampler not initialized. Call reset_torch() first.")
        sampled_batch = self.sem_sampler.sample_steady_state_batch(
            intervention_mask=self.current_intervention_mask,
            batch_size_per_context=self.cfg.batch_size_per_context,
            intervention_value=self.episode_intervention_value,
        )
        if bool(alive.all().item()):
            self.last_batch = sampled_batch
        else:
            self.last_batch[alive] = sampled_batch[alive]

        self.steps[alive] += 1
        terminated = alive & (self.steps >= self.cfg.episode_horizon)
        truncated = torch.zeros((self.n_envs,), dtype=torch.bool, device=self._device)
        self.done |= terminated

        score_mats = self.graph_state.score_matrix()
        progress_reward, d_shd_prev, d_shd_curr = shd_progress_reward_torch(
            prev_score_matrix=prev_score_mats,
            current_score_matrix=score_mats,
            beta_true=self.beta_true,
            tau=self.cfg.support_threshold_tau,
            lambda_dshd_progress=self.cfg.resolved_lambda_dshd_progress,
        )
        rewards = intervention_reward.clone() + progress_reward
        reward_mats = self.graph_state.reward_matrix()
        terminal_reward_values = torch.zeros((self.n_envs,), dtype=torch.float32, device=self._device)
        terminal_metric_tensors: Dict[str, torch.Tensor] = {}
        if bool(terminated.any().item()):
            terminated_idx = torch.nonzero(terminated, as_tuple=False).flatten()
            terminal_rewards_batch, terminal_metric_tensors = terminal_reward_torch_batch(
                state_matrix=reward_mats[terminated_idx],
                score_matrix=score_mats[terminated_idx],
                beta_true=self.beta_true[terminated_idx],
                tau=self.cfg.support_threshold_tau,
                lambda_shd=self.cfg.lambda_shd,
                lambda_beta=self.cfg.lambda_beta,
                lambda_stab=self.cfg.lambda_stab,
                penalize_weights=self.cfg.penalize_weight_mismatch,
                include_edge_payload=self.include_edge_payload,
                include_shd_term=self.cfg.include_terminal_shd_reward,
                include_curve_metrics=materialize_infos,
            )
            rewards[terminated_idx] += terminal_rewards_batch
            terminal_reward_values[terminated_idx] = terminal_rewards_batch

        self.last_step_stats = {
            "terminated_mask": terminated.clone(),
            "dones": (terminated | truncated).clone(),
            "terminal_reward_values": terminal_reward_values.clone(),
            "intervention_reward": intervention_reward.clone(),
            "intervention_reward_node_tier": intervention_reward_node_tier.clone(),
            "intervention_reward_total_penalty": intervention_reward_total_penalty.clone(),
            "progress_reward": progress_reward.clone(),
        }

        infos = self._materialize_infos(
            materialize_infos=materialize_infos,
            action_success=action_success,
            intervention_size=intervention_size,
            intervention_reward=intervention_reward,
            intervention_reward_node_tier=intervention_reward_node_tier,
            intervention_reward_total_penalty=intervention_reward_total_penalty,
            episode_intervention_count=self.episode_intervention_count,
            acted_node_intervention_count=acted_node_intervention_count,
            progress_reward=progress_reward,
            d_shd_prev=d_shd_prev,
            d_shd_curr=d_shd_curr,
            terminated=terminated,
            terminal_metric_tensors=terminal_metric_tensors,
        )

        self.last_obs = self._build_observation_torch(self.last_batch, self.steps)
        return self.last_obs, rewards, terminated, truncated, infos

    def _intervention_rewards_for_steps(self, step_indices: torch.Tensor) -> torch.Tensor:
        if step_indices.numel() == 0:
            return torch.zeros((0,), dtype=torch.float32, device=self._device)
        decay_horizon = max(1, int(2 * self.cfg.n_nodes))
        if decay_horizon == 1:
            return torch.where(
                step_indices <= 1,
                torch.full(step_indices.shape, 0.005, dtype=torch.float32, device=self._device),
                torch.zeros(step_indices.shape, dtype=torch.float32, device=self._device),
            )
        step_vals = step_indices.to(torch.float32)
        numer = torch.clamp(float(decay_horizon) - step_vals, min=0.0)
        return 0.005 * numer / float(decay_horizon - 1)

    def _materialize_infos(
        self,
        materialize_infos: bool,
        action_success: torch.Tensor,
        intervention_size: torch.Tensor,
        intervention_reward: torch.Tensor,
        intervention_reward_node_tier: torch.Tensor,
        intervention_reward_total_penalty: torch.Tensor,
        episode_intervention_count: torch.Tensor,
        acted_node_intervention_count: torch.Tensor,
        progress_reward: torch.Tensor,
        d_shd_prev: torch.Tensor,
        d_shd_curr: torch.Tensor,
        terminated: torch.Tensor,
        terminal_metric_tensors: Dict[str, torch.Tensor],
    ) -> List[Dict]:
        if not materialize_infos:
            return [{} for _ in range(self.n_envs)]

        infos: List[Dict] = [
            {
                "action_success": int(action_success[i].item()),
                "intervened": int(intervention_size[i].item() > 0),
                "intervention_size": int(intervention_size[i].item()),
                "intervention_reward": float(intervention_reward[i].item()),
                "intervention_reward_node_tier": float(intervention_reward_node_tier[i].item()),
                "intervention_reward_total_penalty": float(intervention_reward_total_penalty[i].item()),
                "episode_intervention_count": int(episode_intervention_count[i].item()),
                "acted_node_intervention_count": int(acted_node_intervention_count[i].item()),
                "reward_progress_shd": float(progress_reward[i].item()),
                "d_shd_prev": float(d_shd_prev[i].item()),
                "d_shd_curr": float(d_shd_curr[i].item()),
            }
            for i in range(self.n_envs)
        ]
        if not bool(terminated.any().item()):
            return infos

        terminated_order = torch.nonzero(terminated, as_tuple=False).flatten().tolist()
        for batch_idx, env_idx in enumerate(terminated_order):
            for key, value in terminal_metric_tensors.items():
                if not isinstance(value, torch.Tensor):
                    continue
                if value.ndim == 1:
                    infos[env_idx][key] = float(value[batch_idx].item())
                elif value.ndim == 2:
                    tensor_val = value[batch_idx].detach().cpu()
                    if value.dtype.is_floating_point:
                        infos[env_idx][key] = tensor_val.to(torch.float32).tolist()
                    else:
                        infos[env_idx][key] = tensor_val.to(torch.int32).tolist()
        return infos

    def _build_observation_torch(self, batch: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
        mu = batch.mean(dim=1)
        std = batch.std(dim=1, unbiased=False)
        raw_cov = self._sample_covariance_torch(batch)
        raw_corr = cov_to_corr_torch(cov=raw_cov, eps=self.cfg.init_corr_eps, zero_diagonal=False)
        self.last_raw_cov_torch = raw_cov.clone()
        self.last_raw_corr_torch = raw_corr.clone()
        step_corr = self._sanitize_observation_edge_stats(raw_cov)
        eps = float(self.cfg.init_corr_eps)
        delta_mean = (mu - self.initial_mean_torch) / (self.initial_std_torch + eps)
        log_std_ratio = torch.log((std + eps) / (self.initial_std_torch + eps))
        node_intervention_ratio = self.node_intervention_counts.to(torch.float32) / 2.0
        horizon = float(max(1, self.cfg.episode_horizon))
        t_norm = (steps.to(torch.float32) / horizon).unsqueeze(1)
        intervention_count_norm = (self.episode_intervention_count.to(torch.float32) / horizon).unsqueeze(1)

        node_features = torch.stack(
            [delta_mean, log_std_ratio, self.current_intervention_mask, node_intervention_ratio],
            dim=2,
        ).to(torch.float32)
        graph_matrix = self.graph_state.observation_matrix(self.cfg.support_threshold_tau).to(torch.float32)
        corr_delta = step_corr - self.initial_corr_torch
        return torch.cat(
            [
                node_features.reshape(self.n_envs, -1),
                graph_matrix.reshape(self.n_envs, -1),
                self.initial_corr_torch.reshape(self.n_envs, -1),
                corr_delta.reshape(self.n_envs, -1),
                t_norm,
                intervention_count_norm,
            ],
            dim=1,
        ).to(torch.float32)

    def _sample_covariance_torch(self, batch: torch.Tensor) -> torch.Tensor:
        batch_size = int(batch.shape[1])
        centered = batch - batch.mean(dim=1, keepdim=True)
        cov = (centered.transpose(1, 2) @ centered) / float(max(1, batch_size))
        return cov.to(torch.float32)

    def _sanitize_observation_edge_stats(self, raw_cov: torch.Tensor) -> torch.Tensor:
        return make_corr_edge_features_torch(
            cov=raw_cov,
            eps=self.cfg.init_corr_eps,
            clip_value=self.cfg.obs_corr_clip,
            tiny_threshold=self.cfg.obs_corr_tiny_threshold,
        )

    def _sample_initial_observation_baseline(self) -> None:
        if self.sem_sampler is None:
            raise RuntimeError("SEM sampler not initialized. Call reset_torch() first.")
        self.initial_baseline_batch_size = int(2 * self.cfg.batch_size_per_context)
        baseline_batch = self.sem_sampler.sample_steady_state_batch(
            intervention_mask=self.current_intervention_mask,
            batch_size_per_context=self.initial_baseline_batch_size,
            intervention_value=self.episode_intervention_value,
        )
        baseline_cov = self._sample_covariance_torch(baseline_batch)
        self.initial_mean_torch = baseline_batch.mean(dim=1).to(torch.float32)
        self.initial_std_torch = baseline_batch.std(dim=1, unbiased=False).to(torch.float32)
        self.initial_corr_torch = self._sanitize_observation_edge_stats(baseline_cov)

    def _initialize_belief_state(self) -> None:
        if self.cfg.initial_belief_mode == "empty":
            return
        if self.cfg.initial_belief_mode == "sem_corr_topk":
            if self.cfg.belief_state_type != "adjacency_only":
                raise ValueError("sem_corr_topk is only supported for adjacency_only belief state.")
            cov = observational_covariance_batch(self.beta_true, self.noise_scales)
            prior_t = init_adjacency_from_corr_topk_torch(
                cov=cov,
                expected_density=expected_density_for_sem_type(self.cfg.sem_type),
                orientation_probs=self.cfg.init_orientation_probs,
                corr_eps=self.cfg.init_corr_eps,
                generator=self._reset_generator,
            )
            if hasattr(self.graph_state, "set_state_batch"):
                self.graph_state.set_state_batch(prior_t)
                return
            if hasattr(self.graph_state, "states"):
                for i, state in enumerate(self.graph_state.states):
                    if not hasattr(state, "set_matrix"):
                        raise RuntimeError("Classic graph state does not support set_matrix initialization.")
                    state.set_matrix(prior_t[i])
                self.graph_state._refresh_beta_hat()
                return
            raise RuntimeError("Graph state does not support batched initialization.")
        if self.cfg.initial_belief_mode in {"sem_covariance_support", "sem_covariance_support_upper_tri"}:
            if self.cfg.belief_state_type != "adjacency_only":
                raise ValueError(
                    f"{self.cfg.initial_belief_mode} is only supported for adjacency_only belief state."
                )
            cov = observational_covariance_batch(self.beta_true, self.noise_scales)
            prior_t = covariance_support_prior_torch(
                cov,
                upper_triangular=self.cfg.initial_belief_mode == "sem_covariance_support_upper_tri",
            )
            if hasattr(self.graph_state, "set_state_batch"):
                self.graph_state.set_state_batch(prior_t)
                return
            if hasattr(self.graph_state, "states"):
                for i, state in enumerate(self.graph_state.states):
                    if not hasattr(state, "set_matrix"):
                        raise RuntimeError("Classic graph state does not support set_matrix initialization.")
                    state.set_matrix(prior_t[i])
                self.graph_state._refresh_beta_hat()
                return
            raise RuntimeError("Graph state does not support batched initialization.")
        prior_t = sample_random_prior_batch(
            beta_true=self.beta_true,
            belief_state_type=self.cfg.belief_state_type,
            sem_type=self.cfg.sem_type,
            generator=self._reset_generator,
        )
        if hasattr(self.graph_state, "set_state_batch"):
            self.graph_state.set_state_batch(prior_t)
            return
        if hasattr(self.graph_state, "states"):
            for i, state in enumerate(self.graph_state.states):
                if not hasattr(state, "set_matrix"):
                    raise RuntimeError("Classic graph state does not support set_matrix initialization.")
                state.set_matrix(prior_t[i])
            self.graph_state._refresh_beta_hat()
            return
        raise RuntimeError("Graph state does not support batched initialization.")

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device.startswith("cuda") and torch.cuda.is_available():
            return device
        return "cpu"
