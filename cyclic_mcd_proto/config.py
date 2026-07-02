"""Configuration objects for the cyclic MCD prototype."""

from __future__ import annotations

from dataclasses import dataclass


ENCODER_TYPES = ("gnn", "flat")
BELIEF_STATE_TYPES = ("weighted", "adjacency_only")
GRAPH_STATE_BACKENDS = ("classic", "batched")
INITIAL_BELIEF_MODES = (
    "empty",
    "random_sem_density",
    "sem_covariance_support",
    "sem_covariance_support_upper_tri",
    "sem_corr_topk",
)


@dataclass
class PrototypeConfig:
    """Top-level experiment configuration."""

    # Experiment metadata
    campaign_name: str = "dev_run"
    condition_name: str = "baseline"
    run_name: str = "seed42"

    # Environment family
    n_nodes: int = 10
    sem_type: str = "SEM1"  # {"SEM1", "SEM2"}
    batch_size_per_context: int = 256  # m
    episode_horizon: int = 20  # H
    max_intervention_size: int = 2  # k
    intervention_value: float = 5.0
    env_device: str = "cuda"  # {"cuda", "cpu"}

    # Experiment ablations
    encoder_type: str = "gnn"  # {"gnn", "flat"}
    belief_state_type: str = "adjacency_only"  # {"weighted", "adjacency_only"}
    randomize_intervention_targets: bool = False
    initial_belief_mode: str = "sem_corr_topk"  # see INITIAL_BELIEF_MODES
    init_corr_eps: float = 1e-8
    init_orientation_probs: tuple[float, float, float] = (0.45, 0.45, 0.10)
    obs_use_corr_instead_of_cov: bool = True
    obs_corr_clip: float = 1.0
    obs_corr_tiny_threshold: float = 0.001

    # Graph support extraction
    support_threshold_tau: float = 0.1  # tau

    # Reward weights
    lambda_shd: float = 1.0
    lambda_beta: float = 0.1
    lambda_stab: float = 0.1
    lambda_intervention: float = 0.01
    lambda_dshd_progress: float | None = None
    include_terminal_shd_reward: bool = True
    intervention_reward_zero_after_step: int = 60

    # Beta-hat action semantics
    edge_add_value: float = 0.25
    beta_clip_value: float = 2.0
    graph_state_backend: str = "batched"  # {"classic", "batched"}

    # RL defaults
    total_steps: int = 100_000
    learning_rate: float = 2.5e-4
    n_steps: int = 128
    batch_size: int = 512
    n_epochs: int = 8
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    seed: int = 42

    # Encoder defaults
    gnn_hidden_dim: int = 64
    gnn_message_dim: int = 64
    gnn_layers: int = 2
    flat_hidden_dim: int = 128

    def validate(self) -> None:
        if self.encoder_type not in ENCODER_TYPES:
            raise ValueError(f"Unknown encoder_type={self.encoder_type!r}. Expected one of {ENCODER_TYPES}.")
        if self.belief_state_type not in BELIEF_STATE_TYPES:
            raise ValueError(
                f"Unknown belief_state_type={self.belief_state_type!r}. Expected one of {BELIEF_STATE_TYPES}."
            )
        if self.graph_state_backend not in GRAPH_STATE_BACKENDS:
            raise ValueError(
                f"Unknown graph_state_backend={self.graph_state_backend!r}. "
                f"Expected one of {GRAPH_STATE_BACKENDS}."
            )
        if self.initial_belief_mode not in INITIAL_BELIEF_MODES:
            raise ValueError(
                f"Unknown initial_belief_mode={self.initial_belief_mode!r}. "
                f"Expected one of {INITIAL_BELIEF_MODES}."
            )
        if len(self.init_orientation_probs) != 3:
            raise ValueError("init_orientation_probs must contain exactly three probabilities.")
        if any(prob < 0.0 for prob in self.init_orientation_probs):
            raise ValueError("init_orientation_probs entries must be non-negative.")
        total_prob = float(sum(self.init_orientation_probs))
        if abs(total_prob - 1.0) > 1e-6:
            raise ValueError("init_orientation_probs must sum to 1.0.")
        p_forward, p_backward, p_both = self.init_orientation_probs
        mu = float(p_forward) + float(p_backward) + 2.0 * float(p_both)
        if mu <= 0.0:
            raise ValueError("init_orientation_probs must imply positive expected directed edges per selected pair.")

    @property
    def obs_dim(self) -> int:
        return self.n_nodes * 4 + 3 * self.n_nodes * self.n_nodes + 2

    @property
    def uses_flat_observation(self) -> bool:
        return self.encoder_type == "flat"

    @property
    def penalize_weight_mismatch(self) -> bool:
        return self.belief_state_type == "weighted"

    def intervention_reward_for_step(self, step_index: int) -> float:
        """Return the non-empty intervention bonus for a 1-based episode step."""
        step = max(1, int(step_index))
        decay_horizon = max(1, int(2 * self.n_nodes))
        if step > decay_horizon:
            return 0.0
        if decay_horizon == 1:
            return 0.005
        return 0.005 * (float(decay_horizon) - float(step)) / float(decay_horizon - 1)

    @property
    def k1_node_intervention_reward_scale(self) -> float:
        return 0.1 / float(max(1, int(self.n_nodes)))

    @property
    def k1_over_budget_intervention_penalty(self) -> float:
        return -0.2 / float(max(1, int(self.n_nodes)))

    @property
    def resolved_lambda_dshd_progress(self) -> float:
        if self.lambda_dshd_progress is not None:
            return float(self.lambda_dshd_progress)
        return 0.1 / float(max(1, int(self.episode_horizon)))

    def k1_intervention_reward_for_count(self, node_intervention_count: int) -> float:
        count = int(node_intervention_count)
        if count == 1:
            return self.k1_node_intervention_reward_scale
        if count == 2:
            return 0.0
        return -self.k1_node_intervention_reward_scale

    def k1_total_intervention_penalty(self, episode_intervention_count: int) -> float:
        if int(episode_intervention_count) > 2 * int(self.n_nodes):
            return self.k1_over_budget_intervention_penalty
        return 0.0

    def episode_intervention_value(self) -> float:
        if self.sem_type == "SEM1":
            return 1.1
        if self.sem_type == "SEM2":
            return 0.5
        raise ValueError(f"Unknown sem_type={self.sem_type!r}. Expected 'SEM1' or 'SEM2'.")
