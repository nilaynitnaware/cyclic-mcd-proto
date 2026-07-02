"""Torch-first batched evaluation helpers."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from sb3_contrib import RecurrentPPO

from cyclic_mcd_proto.config import PrototypeConfig
from cyclic_mcd_proto.runtime.collector import collect_fixed_horizon_rollout


def _mean(vals: List[float]) -> float:
    return float(np.nanmean(vals)) if vals else float("nan")


def _collect_metric(per_episode: List[Dict[str, float | list[float] | list[int]]], key: str) -> List[float]:
    vals: List[float] = []
    for episode in per_episode:
        value = episode.get(key)
        if isinstance(value, (float, int)):
            vals.append(float(value))
    return vals


def _raw_metrics_to_arrays(per_episode: List[Dict[str, float | list[float] | list[int]]]) -> Dict[str, np.ndarray]:
    if not per_episode:
        return {}

    raw: Dict[str, np.ndarray] = {}
    scalar_keys = [
        "reward_terminal",
        "d_shd",
        "normalized_d_shd",
        "precision",
        "recall",
        "f1",
        "auroc",
        "auprc",
        "l1_beta",
        "stability_penalty",
        "intervention_action_count",
        "structure_action_count",
    ]
    for key in scalar_keys:
        raw[key] = np.asarray(_collect_metric(per_episode, key), dtype=np.float32)

    edge_keys = ["edge_scores", "edge_labels", "pred_support", "true_support"]
    for key in edge_keys:
        rows = [episode.get(key) for episode in per_episode if isinstance(episode.get(key), list)]
        if rows:
            raw[key] = np.asarray(rows, dtype=np.float32 if key == "edge_scores" else np.int32)
    return raw


def _n_intervention_actions(cfg: PrototypeConfig) -> int:
    return sum(math.comb(int(cfg.n_nodes), s) for s in range(int(cfg.max_intervention_size) + 1))


def _action_count_metrics(
    actions: np.ndarray,
    n_intervention_actions: int,
) -> List[Dict[str, float]]:
    if actions.ndim != 2:
        raise ValueError("Expected actions with shape [horizon, n_envs].")

    metrics: List[Dict[str, float]] = []
    for env_idx in range(actions.shape[1]):
        env_actions = actions[:, env_idx]
        intervention_count = int(np.sum(env_actions < n_intervention_actions))
        structure_count = int(env_actions.size - intervention_count)
        metrics.append(
            {
                "intervention_action_count": float(intervention_count),
                "structure_action_count": float(structure_count),
            }
        )
    return metrics


def evaluate_frozen_policy_torch(
    model: RecurrentPPO,
    cfg: PrototypeConfig,
    n_eval_episodes: int,
    seed: int,
    n_eval_envs: int = 8,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Evaluate a fixed policy with batched torch inference."""
    if n_eval_episodes <= 0:
        return (
            {
                "eval_reward_mean": float("nan"),
                "eval_d_shd_mean": float("nan"),
                "eval_normalized_d_shd_mean": float("nan"),
                "eval_precision_mean": float("nan"),
                "eval_recall_mean": float("nan"),
                "eval_f1_mean": float("nan"),
                "eval_auroc_mean": float("nan"),
                "eval_auprc_mean": float("nan"),
                "eval_l1_beta_mean": float("nan"),
                "eval_stability_mean": float("nan"),
            },
            {},
        )

    batch_envs = max(1, min(int(n_eval_envs), int(n_eval_episodes)))
    reward_sum = 0.0
    per_episode: List[Dict[str, float | list[float] | list[int]]] = []
    n_intervention_actions = _n_intervention_actions(cfg)
    for start_ep in range(0, n_eval_episodes, batch_envs):
        cur_batch = min(batch_envs, n_eval_episodes - start_ep)
        result = collect_fixed_horizon_rollout(
            model=model,
            cfg=cfg,
            n_envs=cur_batch,
            seed=seed + start_ep,
            deterministic=True,
        )
        reward_sum += float(result.buffer.rewards.sum().item())
        action_metrics = _action_count_metrics(
            actions=result.buffer.actions.detach().cpu().numpy(),
            n_intervention_actions=n_intervention_actions,
        )
        for i in range(cur_batch):
            info = dict(result.final_infos[i])
            if info:
                info.update(action_metrics[i])
                per_episode.append(info)

    summary = {
        "eval_reward_mean": reward_sum / max(1, n_eval_episodes),
        "eval_d_shd_mean": _mean(_collect_metric(per_episode, "d_shd")),
        "eval_normalized_d_shd_mean": _mean(_collect_metric(per_episode, "normalized_d_shd")),
        "eval_precision_mean": _mean(_collect_metric(per_episode, "precision")),
        "eval_recall_mean": _mean(_collect_metric(per_episode, "recall")),
        "eval_f1_mean": _mean(_collect_metric(per_episode, "f1")),
        "eval_auroc_mean": _mean(_collect_metric(per_episode, "auroc")),
        "eval_auprc_mean": _mean(_collect_metric(per_episode, "auprc")),
        "eval_l1_beta_mean": _mean(_collect_metric(per_episode, "l1_beta")),
        "eval_stability_mean": _mean(_collect_metric(per_episode, "stability_penalty")),
        "eval_intervention_actions_mean": _mean(_collect_metric(per_episode, "intervention_action_count")),
        "eval_structure_actions_mean": _mean(_collect_metric(per_episode, "structure_action_count")),
        "n_eval_episodes": float(n_eval_episodes),
    }
    return summary, _raw_metrics_to_arrays(per_episode)


def evaluate_single_episode_torch(
    model: RecurrentPPO,
    cfg: PrototypeConfig,
    seed: int,
) -> Dict[str, float]:
    result = collect_fixed_horizon_rollout(
        model=model,
        cfg=cfg,
        n_envs=1,
        seed=seed,
        deterministic=True,
    )
    info = dict(result.final_infos[0])
    return {
        "single_episode_d_shd": float(info.get("d_shd", float("nan"))),
        "single_episode_normalized_d_shd": float(info.get("normalized_d_shd", float("nan"))),
        "single_episode_reward_terminal": float(info.get("reward_terminal", float("nan"))),
    }
