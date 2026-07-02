"""Gymnasium environment for cyclic MCD-style meta-RL discovery."""

from __future__ import annotations

from dataclasses import asdict
from typing import Dict, Tuple

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

from cyclic_mcd_proto.belief_init import covariance_support_prior_numpy, init_adjacency_from_corr_topk_numpy
from cyclic_mcd_proto.correlation_utils import cov_to_corr_torch, make_corr_edge_features_torch
from cyclic_mcd_proto.config import PrototypeConfig
from cyclic_mcd_proto.graph_state import AdjacencyGraphState, WeightedGraphState
from cyclic_mcd_proto.reward import shd_progress_reward_torch, terminal_reward_torch
from cyclic_mcd_proto.runtime.action_codec_torch import ActionCodecTorch
from cyclic_mcd_proto.runtime.graph_state_torch import AdjacencyGraphStateTorch, WeightedGraphStateTorch
from cyclic_mcd_proto.sem_family import BicycleLinearSEMAdapter, BicycleSyntheticFamily
from cyclic_mcd_proto.sem_specs import expected_density_for_sem_type


class CyclicMetaDiscoveryEnv(gym.Env):
    """Meta-RL environment over a family of cyclic SEMs."""

    metadata = {"render_modes": []}

    def __init__(self, config: PrototypeConfig, seed: int = 42, split: str = "train"):
        super().__init__()
        self.cfg = config
        self.cfg.validate()
        self.split = split
        self._device = self._resolve_device(self.cfg.env_device)
        self._base_seed = int(seed if split == "train" else seed + 10_000)
        self.rng = np.random.default_rng(self._base_seed)

        self.codec = ActionCodecTorch(
            n_nodes=self.cfg.n_nodes,
            max_intervention_size=self.cfg.max_intervention_size,
            device=self._device,
        )
        self.graph_state = self._build_graph_state()
        self.family = self._build_family(seed=self._base_seed)

        self.action_space = spaces.Discrete(self.codec.size)
        self.obs_dim = self.cfg.obs_dim
        self.observation_space = spaces.Box(
            low=-1e6,
            high=1e6,
            shape=(self.obs_dim,),
            dtype=np.float32,
        )

        self.sem: BicycleLinearSEMAdapter | None = None
        self.beta_true: torch.Tensor | None = None
        self.current_intervention_mask = torch.zeros(self.cfg.n_nodes, dtype=torch.float32, device=self._device)
        self.current_intervention_nodes: list[int] = []
        self.episode_intervention_value = float(self.cfg.episode_intervention_value())
        self.episode_intervention_count = 0
        self.node_intervention_counts = torch.zeros(self.cfg.n_nodes, dtype=torch.long, device=self._device)
        self.steps = 0
        self.last_batch: torch.Tensor | None = None
        self.last_obs_torch: torch.Tensor | None = None
        self.last_raw_cov_torch: torch.Tensor | None = None
        self.last_raw_corr_torch: torch.Tensor | None = None
        self.initial_mean_torch = torch.zeros(self.cfg.n_nodes, dtype=torch.float32, device=self._device)
        self.initial_std_torch = torch.ones(self.cfg.n_nodes, dtype=torch.float32, device=self._device)
        self.initial_corr_torch = torch.zeros(
            (self.cfg.n_nodes, self.cfg.n_nodes),
            dtype=torch.float32,
            device=self._device,
        )
        self.initial_baseline_batch_size = 0

    def _build_family(self, seed: int) -> BicycleSyntheticFamily:
        return BicycleSyntheticFamily(
            n_nodes=self.cfg.n_nodes,
            sem_type=self.cfg.sem_type,
            seed=seed,
            device=self.cfg.env_device,
        )

    def _build_graph_state(self):
        kwargs = dict(
            n_nodes=self.cfg.n_nodes,
            edge_add_value=self.cfg.edge_add_value,
            beta_clip_value=self.cfg.beta_clip_value,
            device=self.cfg.env_device,
        )
        if self.cfg.belief_state_type == "weighted":
            if self.cfg.graph_state_backend == "classic":
                return WeightedGraphState(**kwargs)
            if self.cfg.graph_state_backend == "batched":
                return WeightedGraphStateTorch(**kwargs)
        elif self.cfg.belief_state_type == "adjacency_only":
            if self.cfg.graph_state_backend == "classic":
                return AdjacencyGraphState(**kwargs)
            if self.cfg.graph_state_backend == "batched":
                return AdjacencyGraphStateTorch(**kwargs)
        raise ValueError(
            f"Unsupported graph state config: backend={self.cfg.graph_state_backend}, "
            f"belief_state_type={self.cfg.belief_state_type}."
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        del options
        obs_t, info = self.reset_torch(seed=seed)
        return obs_t.detach().cpu().numpy(), info

    def reset_torch(self, seed: int | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._base_seed = int(seed)
            self.rng = np.random.default_rng(self._base_seed)
            self.family = self._build_family(seed=self._base_seed)

        self.sem, beta_true_np = self.family.sample_sem()
        self.beta_true = torch.tensor(beta_true_np, dtype=torch.float32, device=self._device)
        self.graph_state.reset()
        self._initialize_belief_state(beta_true=self.beta_true)
        self.current_intervention_mask.zero_()
        self.current_intervention_nodes = []
        self.episode_intervention_value = float(self.cfg.episode_intervention_value())
        self.episode_intervention_count = 0
        self.node_intervention_counts.zero_()
        self.steps = 0
        self._sample_initial_observation_baseline()

        batch = self.sem.sample_steady_state_batch(
            intervention_mask=self.current_intervention_mask,
            intervention_nodes=self.current_intervention_nodes,
            batch_size=self.cfg.batch_size_per_context,
            intervention_value=self.episode_intervention_value,
            rng=self.rng,
            return_torch=True,
        )
        self.last_batch = batch
        self.last_obs_torch = self._build_observation_torch(batch=batch, t=self.steps)
        return self.last_obs_torch, {}

    def step(self, action_idx: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        obs_t, reward, terminated, truncated, info = self.step_torch(action_idx)
        return obs_t.detach().cpu().numpy(), reward, terminated, truncated, info

    def step_torch(self, action_idx: int) -> Tuple[torch.Tensor, float, bool, bool, Dict]:
        action_id = int(action_idx)
        prev_score_matrix = self.graph_state.score_matrix().clone()

        action_success = True
        intervention_size = 0
        intervention_reward = 0.0
        intervention_reward_node_tier = 0.0
        intervention_reward_total_penalty = 0.0
        acted_node_intervention_count = 0
        if self.codec.is_intervention(action_id):
            mask, nodes = self._decode_intervention_action(action_id)
            self.current_intervention_mask = mask
            self.current_intervention_nodes = nodes
            intervention_size = len(nodes)
            if intervention_size > 0:
                self.episode_intervention_count += 1
                node_idx = torch.tensor(nodes, dtype=torch.long, device=self._device)
                self.node_intervention_counts[node_idx] += 1
                if self.cfg.max_intervention_size == 1:
                    acted_node = int(nodes[0])
                    acted_node_intervention_count = int(self.node_intervention_counts[acted_node].item())
                    intervention_reward_node_tier = self.cfg.k1_intervention_reward_for_count(
                        acted_node_intervention_count
                    )
                    intervention_reward_total_penalty = self.cfg.k1_total_intervention_penalty(
                        self.episode_intervention_count
                    )
                    intervention_reward = intervention_reward_node_tier + intervention_reward_total_penalty
                else:
                    intervention_reward = float(self.cfg.intervention_reward_for_step(self.steps + 1))
        else:
            self.current_intervention_mask.zero_()
            self.current_intervention_nodes = []
            op_code, src, dst = self.codec.structure_spec(action_id)
            if hasattr(self.graph_state, "apply_structure_op_code"):
                action_success = self.graph_state.apply_structure_op_code(op_code, src, dst)
            else:
                if op_code == ActionCodecTorch.OP_ADD:
                    action_success = self.graph_state.add_edge(src, dst)
                elif op_code == ActionCodecTorch.OP_DELETE:
                    action_success = self.graph_state.delete_edge(src, dst)
                elif op_code == ActionCodecTorch.OP_REVERSE:
                    action_success = self.graph_state.reverse_edge(src, dst)
                else:
                    raise ValueError(f"Unknown structure op code: {op_code}")

        if self.sem is None:
            raise RuntimeError("Environment must be reset before stepping.")
        batch = self.sem.sample_steady_state_batch(
            intervention_mask=self.current_intervention_mask,
            intervention_nodes=self.current_intervention_nodes,
            batch_size=self.cfg.batch_size_per_context,
            intervention_value=self.episode_intervention_value,
            rng=self.rng,
            return_torch=True,
        )
        self.last_batch = batch

        self.steps += 1
        terminated = self.steps >= self.cfg.episode_horizon
        truncated = False
        current_score_matrix = self.graph_state.score_matrix()
        progress_reward_t, d_shd_prev_t, d_shd_curr_t = shd_progress_reward_torch(
            prev_score_matrix=prev_score_matrix,
            current_score_matrix=current_score_matrix,
            beta_true=self.beta_true,
            tau=self.cfg.support_threshold_tau,
            lambda_dshd_progress=self.cfg.resolved_lambda_dshd_progress,
        )
        progress_reward = float(progress_reward_t.detach().cpu().item())
        reward = intervention_reward + progress_reward
        info: Dict[str, float | int | dict | list[float] | list[int]] = {
            "action_success": int(action_success),
            "intervened": int(intervention_size > 0),
            "intervention_size": int(intervention_size),
            "intervention_reward": float(intervention_reward),
            "intervention_reward_node_tier": float(intervention_reward_node_tier),
            "intervention_reward_total_penalty": float(intervention_reward_total_penalty),
            "episode_intervention_count": int(self.episode_intervention_count),
            "acted_node_intervention_count": int(acted_node_intervention_count),
            "reward_progress_shd": progress_reward,
            "d_shd_prev": float(d_shd_prev_t.detach().cpu().item()),
            "d_shd_curr": float(d_shd_curr_t.detach().cpu().item()),
        }
        if terminated:
            terminal_reward, metrics = terminal_reward_torch(
                state_matrix=self.graph_state.reward_matrix(),
                score_matrix=current_score_matrix,
                beta_true=self.beta_true,
                tau=self.cfg.support_threshold_tau,
                lambda_shd=self.cfg.lambda_shd,
                lambda_beta=self.cfg.lambda_beta,
                lambda_stab=self.cfg.lambda_stab,
                penalize_weights=self.cfg.penalize_weight_mismatch,
                include_edge_payload=True,
                include_shd_term=self.cfg.include_terminal_shd_reward,
            )
            reward += terminal_reward
            info.update(metrics)

        self.last_obs_torch = self._build_observation_torch(batch=batch, t=self.steps)
        return self.last_obs_torch, float(reward), terminated, truncated, info

    def _decode_intervention_action(self, action_id: int) -> tuple[torch.Tensor, list[int]]:
        if self.cfg.randomize_intervention_targets:
            sampled_idx = int(self.rng.integers(0, self.codec.n_intervention_actions))
            return (
                self.codec.intervention_mask(sampled_idx).clone(),
                list(self.codec.intervention_nodes(sampled_idx)),
            )
        return self.codec.intervention_mask(action_id).clone(), list(self.codec.intervention_nodes(action_id))

    def _build_observation_torch(self, batch: torch.Tensor, t: int) -> torch.Tensor:
        mu = batch.mean(dim=0)
        std = batch.std(dim=0, unbiased=False)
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
        t_norm = torch.tensor(
            [float(t) / horizon],
            dtype=torch.float32,
            device=self._device,
        )
        intervention_count_norm = torch.tensor(
            [float(self.episode_intervention_count) / horizon],
            dtype=torch.float32,
            device=self._device,
        )

        node_features = torch.stack(
            [delta_mean, log_std_ratio, self.current_intervention_mask, node_intervention_ratio],
            dim=1,
        ).to(torch.float32)
        graph_matrix = self.graph_state.observation_matrix(self.cfg.support_threshold_tau).to(torch.float32)
        corr_delta = step_corr - self.initial_corr_torch
        return torch.cat(
            [
                node_features.reshape(-1),
                graph_matrix.reshape(-1),
                self.initial_corr_torch.reshape(-1),
                corr_delta.reshape(-1),
                t_norm,
                intervention_count_norm,
            ],
            dim=0,
        ).to(torch.float32)

    def _sample_covariance_torch(self, batch: torch.Tensor) -> torch.Tensor:
        batch_size = int(batch.shape[0])
        centered = batch - batch.mean(dim=0, keepdim=True)
        cov = (centered.transpose(0, 1) @ centered) / float(max(1, batch_size))
        return cov.to(torch.float32)

    def _sanitize_observation_edge_stats(self, raw_cov: torch.Tensor) -> torch.Tensor:
        return make_corr_edge_features_torch(
            cov=raw_cov,
            eps=self.cfg.init_corr_eps,
            clip_value=self.cfg.obs_corr_clip,
            tiny_threshold=self.cfg.obs_corr_tiny_threshold,
        )

    def _sample_initial_observation_baseline(self) -> None:
        if self.sem is None:
            raise RuntimeError("SEM must be initialized before sampling observation baseline.")
        self.initial_baseline_batch_size = int(2 * self.cfg.batch_size_per_context)
        baseline_batch = self.sem.sample_steady_state_batch(
            intervention_mask=self.current_intervention_mask,
            intervention_nodes=self.current_intervention_nodes,
            batch_size=self.initial_baseline_batch_size,
            intervention_value=self.episode_intervention_value,
            rng=self.rng,
            return_torch=True,
        )
        baseline_cov = self._sample_covariance_torch(baseline_batch)
        self.initial_mean_torch = baseline_batch.mean(dim=0).to(torch.float32)
        self.initial_std_torch = baseline_batch.std(dim=0, unbiased=False).to(torch.float32)
        self.initial_corr_torch = self._sanitize_observation_edge_stats(baseline_cov)

    def _initialize_belief_state(self, beta_true: torch.Tensor) -> None:
        if self.cfg.initial_belief_mode == "empty":
            return
        if self.cfg.initial_belief_mode == "sem_corr_topk":
            if self.cfg.belief_state_type != "adjacency_only":
                raise ValueError("sem_corr_topk is only supported for adjacency_only belief state.")
            if self.sem is None:
                raise RuntimeError("SEM must be initialized before corr-topK belief initialization.")
            cov = self.sem.observational_covariance()
            prior_np = init_adjacency_from_corr_topk_numpy(
                cov=cov,
                expected_density=expected_density_for_sem_type(self.cfg.sem_type),
                orientation_probs=self.cfg.init_orientation_probs,
                corr_eps=self.cfg.init_corr_eps,
                rng=self.rng,
            )
            prior_t = torch.tensor(prior_np, dtype=torch.float32, device=self._device)
            if hasattr(self.graph_state, "set_matrix"):
                self.graph_state.set_matrix(prior_t)
                return
            raise RuntimeError("Graph state does not support set_matrix initialization.")
        if self.cfg.initial_belief_mode in {"sem_covariance_support", "sem_covariance_support_upper_tri"}:
            if self.cfg.belief_state_type != "adjacency_only":
                raise ValueError(
                    f"{self.cfg.initial_belief_mode} is only supported for adjacency_only belief state."
                )
            if self.sem is None:
                raise RuntimeError("SEM must be initialized before covariance-support belief initialization.")
            cov = self.sem.observational_covariance()
            prior_np = covariance_support_prior_numpy(
                cov,
                upper_triangular=self.cfg.initial_belief_mode == "sem_covariance_support_upper_tri",
            )
            prior_t = torch.tensor(prior_np, dtype=torch.float32, device=self._device)
            if hasattr(self.graph_state, "set_matrix"):
                self.graph_state.set_matrix(prior_t)
                return
            raise RuntimeError("Graph state does not support set_matrix initialization.")
        prior_np = self.family.sample_initial_belief_matrix(
            belief_state_type=self.cfg.belief_state_type,
            avoid_graph=beta_true.detach().cpu().numpy(),
        )
        prior_t = torch.tensor(prior_np, dtype=torch.float32, device=self._device)
        if hasattr(self.graph_state, "set_matrix"):
            self.graph_state.set_matrix(prior_t)
            return
        raise RuntimeError("Graph state does not support set_matrix initialization.")

    def get_config_dict(self) -> dict:
        return asdict(self.cfg)

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device.startswith("cuda") and torch.cuda.is_available():
            return device
        return "cpu"
