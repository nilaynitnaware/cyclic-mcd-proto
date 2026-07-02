"""Terminal reward helpers for cyclic causal discovery."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch

from cyclic_mcd_proto.metrics import (
    auprc_from_scores_torch,
    auroc_from_scores_torch,
    directed_shd,
    directed_shd_torch,
    graph_metrics_from_matrices,
    graph_metrics_from_torch,
    support_from_beta,
    support_from_beta_torch,
)


def stability_penalty(beta_hat: np.ndarray) -> float:
    """Optional cyclic stability regularizer S(beta_hat)."""
    radius = float(np.max(np.abs(np.linalg.eigvals(np.abs(beta_hat)))))
    return float(max(0.0, radius - 1.0))


def stability_penalty_torch(beta_hat: torch.Tensor) -> torch.Tensor:
    eigvals = torch.linalg.eigvals(torch.abs(beta_hat))
    if beta_hat.ndim == 2:
        radius = torch.abs(eigvals).amax().real
    else:
        radius = torch.abs(eigvals).amax(dim=-1).values.real
    return torch.clamp(radius - 1.0, min=0.0)


def _support_from_score(score_matrix: np.ndarray, tau: float) -> np.ndarray:
    support = (score_matrix > tau).astype(np.int32)
    np.fill_diagonal(support, 0)
    return support


def _support_from_score_torch(score_matrix: torch.Tensor, tau: float) -> torch.Tensor:
    support = (score_matrix > tau).to(torch.int32)
    idx = torch.arange(score_matrix.shape[-1], device=score_matrix.device)
    if support.ndim == 2:
        support[idx, idx] = 0
    else:
        support[:, idx, idx] = 0
    return support


def shd_progress_reward(
    prev_score_matrix: np.ndarray,
    current_score_matrix: np.ndarray,
    beta_true: np.ndarray,
    tau: float,
    lambda_dshd_progress: float,
) -> Tuple[float, Dict[str, float]]:
    prev_support = _support_from_score(prev_score_matrix, tau)
    current_support = _support_from_score(current_score_matrix, tau)
    true_support = support_from_beta(beta_true, tau)

    d_shd_prev = directed_shd(prev_support, true_support)
    d_shd_curr = directed_shd(current_support, true_support)
    reward = float(lambda_dshd_progress) * float(d_shd_prev - d_shd_curr)
    return reward, {
        "d_shd_prev": float(d_shd_prev),
        "d_shd_curr": float(d_shd_curr),
        "reward_progress_shd": reward,
    }


def shd_progress_reward_torch(
    prev_score_matrix: torch.Tensor,
    current_score_matrix: torch.Tensor,
    beta_true: torch.Tensor,
    tau: float,
    lambda_dshd_progress: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    prev_support = _support_from_score_torch(prev_score_matrix, tau)
    current_support = _support_from_score_torch(current_score_matrix, tau)
    true_support = support_from_beta_torch(beta_true, tau)

    d_shd_prev = directed_shd_torch(prev_support, true_support)
    d_shd_curr = directed_shd_torch(current_support, true_support)
    reward = float(lambda_dshd_progress) * (d_shd_prev - d_shd_curr)
    return reward.to(torch.float32), d_shd_prev.to(torch.float32), d_shd_curr.to(torch.float32)


def _edge_arrays_from_torch_batch(
    score_matrix: torch.Tensor,
    true_beta: torch.Tensor,
    tau: float,
) -> Dict[str, torch.Tensor]:
    n_nodes = int(score_matrix.shape[-1])
    mask = ~torch.eye(n_nodes, dtype=torch.bool, device=score_matrix.device)
    true_support = support_from_beta_torch(true_beta, tau)
    pred_support = _support_from_score_torch(score_matrix, tau)
    return {
        "edge_scores": score_matrix[:, mask].to(torch.float32),
        "edge_labels": true_support[:, mask].to(torch.int32),
        "pred_support": pred_support[:, mask].to(torch.int32),
        "true_support": true_support[:, mask].to(torch.int32),
    }


def _binary_classification_metrics_torch_batch(
    pred_edges: torch.Tensor,
    true_edges: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    pred_bool = pred_edges.to(torch.bool)
    true_bool = true_edges.to(torch.bool)

    tp = torch.logical_and(pred_bool, true_bool).sum(dim=1).to(torch.float32)
    fp = torch.logical_and(pred_bool, ~true_bool).sum(dim=1).to(torch.float32)
    fn = torch.logical_and(~pred_bool, true_bool).sum(dim=1).to(torch.float32)

    precision = torch.where(tp + fp > 0, tp / (tp + fp), torch.zeros_like(tp))
    recall = torch.where(tp + fn > 0, tp / (tp + fn), torch.zeros_like(tp))
    f1 = torch.where(
        precision + recall > 0,
        (2.0 * precision * recall) / (precision + recall),
        torch.zeros_like(precision),
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _curve_metrics_torch_batch(edge_labels: torch.Tensor, edge_scores: torch.Tensor) -> Dict[str, torch.Tensor]:
    auroc_vals = []
    auprc_vals = []
    for idx in range(edge_scores.shape[0]):
        auroc_vals.append(auroc_from_scores_torch(edge_labels[idx], edge_scores[idx]))
        auprc_vals.append(auprc_from_scores_torch(edge_labels[idx], edge_scores[idx]))
    return {
        "auroc": torch.tensor(auroc_vals, dtype=torch.float32, device=edge_scores.device),
        "auprc": torch.tensor(auprc_vals, dtype=torch.float32, device=edge_scores.device),
    }


def terminal_reward_torch_batch(
    state_matrix: torch.Tensor,
    score_matrix: torch.Tensor,
    beta_true: torch.Tensor,
    tau: float,
    lambda_shd: float,
    lambda_beta: float,
    lambda_stab: float,
    penalize_weights: bool = True,
    include_edge_payload: bool = False,
    include_shd_term: bool = True,
    include_curve_metrics: bool = True,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    if state_matrix.ndim != 3 or score_matrix.ndim != 3 or beta_true.ndim != 3:
        raise ValueError("terminal_reward_torch_batch expects [B, N, N] tensors.")

    a_hat = _support_from_score_torch(score_matrix, tau)
    a_true = support_from_beta_torch(beta_true, tau)
    d_shd = directed_shd_torch(a_hat, a_true).to(torch.float32)

    if penalize_weights:
        l1_beta = torch.abs(state_matrix - beta_true).sum(dim=(-2, -1))
        stab = stability_penalty_torch(state_matrix).to(torch.float32)
    else:
        batch_size = int(state_matrix.shape[0])
        l1_beta = torch.zeros((batch_size,), dtype=torch.float32, device=state_matrix.device)
        stab = torch.zeros((batch_size,), dtype=torch.float32, device=state_matrix.device)

    normalized_d_shd = d_shd / float(max(1, score_matrix.shape[-1] * (score_matrix.shape[-1] - 1)))
    reward = -normalized_d_shd
    # Intentionally disabled for now so we can revisit the old terminal reward mix later.
    # reward = -float(lambda_beta) * l1_beta - float(lambda_stab) * stab
    # if include_shd_term:
    #     reward = reward - float(lambda_shd) * d_shd

    edge_payload = _edge_arrays_from_torch_batch(score_matrix=score_matrix, true_beta=beta_true, tau=tau)
    metrics: Dict[str, torch.Tensor] = {
        "d_shd": d_shd,
        "normalized_d_shd": normalized_d_shd,
        "l1_beta": l1_beta.to(torch.float32),
        "stability_penalty": stab.to(torch.float32),
        "reward_terminal": reward.to(torch.float32),
        **_binary_classification_metrics_torch_batch(
            pred_edges=edge_payload["pred_support"],
            true_edges=edge_payload["true_support"],
        ),
    }
    if include_curve_metrics:
        metrics.update(
            _curve_metrics_torch_batch(
                edge_labels=edge_payload["edge_labels"],
                edge_scores=edge_payload["edge_scores"],
            )
        )
    if include_edge_payload:
        metrics.update(edge_payload)
    return reward.to(torch.float32), metrics


def terminal_reward(
    state_matrix: np.ndarray,
    score_matrix: np.ndarray,
    beta_true: np.ndarray,
    tau: float,
    lambda_shd: float,
    lambda_beta: float,
    lambda_stab: float,
    penalize_weights: bool = True,
    include_edge_payload: bool = False,
    include_shd_term: bool = True,
) -> Tuple[float, Dict[str, float | list[float] | list[int]]]:
    a_hat = _support_from_score(score_matrix, tau)
    a_true = support_from_beta(beta_true, tau)

    d_shd = directed_shd(a_hat, a_true)
    if penalize_weights:
        l1_beta = float(np.abs(state_matrix - beta_true).sum())
        stab = stability_penalty(state_matrix)
    else:
        l1_beta = 0.0
        stab = 0.0

    normalized_d_shd = d_shd / float(max(1, score_matrix.shape[-1] * (score_matrix.shape[-1] - 1)))
    reward = -normalized_d_shd
    # Intentionally disabled for now so we can revisit the old terminal reward mix later.
    # reward = -lambda_beta * l1_beta - lambda_stab * stab
    # if include_shd_term:
    #     reward -= lambda_shd * d_shd
    metrics = graph_metrics_from_matrices(
        score_matrix=score_matrix,
        true_beta=beta_true,
        tau=tau,
        include_edge_payload=include_edge_payload,
    )
    metrics.update(
        {
            "l1_beta": l1_beta,
            "stability_penalty": stab,
            "reward_terminal": float(reward),
        }
    )
    return float(reward), metrics


def terminal_reward_torch(
    state_matrix: torch.Tensor,
    score_matrix: torch.Tensor,
    beta_true: torch.Tensor,
    tau: float,
    lambda_shd: float,
    lambda_beta: float,
    lambda_stab: float,
    penalize_weights: bool = True,
    include_edge_payload: bool = False,
    include_shd_term: bool = True,
) -> Tuple[float, Dict[str, float | list[float] | list[int]]]:
    a_hat = _support_from_score_torch(score_matrix, tau)
    a_true = support_from_beta_torch(beta_true, tau)

    d_shd = directed_shd_torch(a_hat, a_true)
    if penalize_weights:
        l1_beta = torch.abs(state_matrix - beta_true).sum()
        stab = stability_penalty_torch(state_matrix)
    else:
        l1_beta = torch.zeros((), dtype=torch.float32, device=state_matrix.device)
        stab = torch.zeros((), dtype=torch.float32, device=state_matrix.device)

    normalized_d_shd = d_shd / float(max(1, score_matrix.shape[-1] * (score_matrix.shape[-1] - 1)))
    reward = -normalized_d_shd
    # Intentionally disabled for now so we can revisit the old terminal reward mix later.
    # reward = -lambda_beta * l1_beta - lambda_stab * stab
    # if include_shd_term:
    #     reward = reward - lambda_shd * d_shd
    metrics = graph_metrics_from_torch(
        score_matrix=score_matrix,
        true_beta=beta_true,
        tau=tau,
        include_edge_payload=include_edge_payload,
    )
    metrics.update(
        {
            "l1_beta": float(l1_beta.detach().cpu().item()),
            "stability_penalty": float(stab.detach().cpu().item()),
            "reward_terminal": float(reward.detach().cpu().item()),
        }
    )
    return float(reward.detach().cpu().item()), metrics
