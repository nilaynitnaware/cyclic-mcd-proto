"""Shared graph metrics for cyclic MCD experiments."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch

_TRAPEZOID = getattr(np, "trapezoid", np.trapz)


def off_diag_mask(n_nodes: int) -> np.ndarray:
    mask = np.ones((n_nodes, n_nodes), dtype=bool)
    np.fill_diagonal(mask, False)
    return mask


def support_from_beta(beta: np.ndarray, tau: float) -> np.ndarray:
    adj = (np.abs(beta) > tau).astype(np.int32)
    np.fill_diagonal(adj, 0)
    return adj


def support_from_beta_torch(beta: torch.Tensor, tau: float) -> torch.Tensor:
    adj = (torch.abs(beta) > tau).to(torch.int32)
    idx = torch.arange(beta.shape[-1], device=beta.device)
    if beta.ndim == 2:
        adj[idx, idx] = 0
    else:
        adj[:, idx, idx] = 0
    return adj


def directed_shd(adj_pred: np.ndarray, adj_true: np.ndarray) -> int:
    diff = np.not_equal(adj_pred, adj_true).astype(np.int32)
    np.fill_diagonal(diff, 0)
    return int(diff.sum())


def directed_shd_torch(adj_pred: torch.Tensor, adj_true: torch.Tensor) -> torch.Tensor:
    diff = (adj_pred != adj_true).to(torch.int32)
    idx = torch.arange(diff.shape[-1], device=diff.device)
    if diff.ndim == 2:
        diff[idx, idx] = 0
        return diff.sum().to(torch.float32)
    diff[:, idx, idx] = 0
    return diff.sum(dim=(-2, -1)).to(torch.float32)


def normalized_directed_shd(d_shd: float, n_nodes: int) -> float:
    denom = max(1, n_nodes * (n_nodes - 1))
    return float(d_shd) / float(denom)


def _binary_classification_metrics(pred_edges: np.ndarray, true_edges: np.ndarray) -> Dict[str, float]:
    pred_bool = pred_edges.astype(bool)
    true_bool = true_edges.astype(bool)

    tp = int(np.logical_and(pred_bool, true_bool).sum())
    fp = int(np.logical_and(pred_bool, ~true_bool).sum())
    fn = int(np.logical_and(~pred_bool, true_bool).sum())

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float((2.0 * precision * recall) / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _binary_classification_metrics_torch(pred_edges: torch.Tensor, true_edges: torch.Tensor) -> Dict[str, float]:
    pred_bool = pred_edges.to(torch.bool)
    true_bool = true_edges.to(torch.bool)

    tp = torch.logical_and(pred_bool, true_bool).sum().to(torch.float64)
    fp = torch.logical_and(pred_bool, ~true_bool).sum().to(torch.float64)
    fn = torch.logical_and(~pred_bool, true_bool).sum().to(torch.float64)

    precision = tp / (tp + fp) if float((tp + fp).item()) > 0 else torch.zeros((), dtype=torch.float64, device=tp.device)
    recall = tp / (tp + fn) if float((tp + fn).item()) > 0 else torch.zeros((), dtype=torch.float64, device=tp.device)
    f1_denom = precision + recall
    f1 = (
        (2.0 * precision * recall) / f1_denom
        if float(f1_denom.item()) > 0
        else torch.zeros((), dtype=torch.float64, device=tp.device)
    )
    return {
        "precision": float(precision.item()),
        "recall": float(recall.item()),
        "f1": float(f1.item()),
    }


def _curve_from_scores(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(-scores, kind="mergesort")
    labels_sorted = labels[order].astype(np.int32)
    scores_sorted = scores[order]

    distinct = np.where(np.diff(scores_sorted))[0]
    threshold_idxs = np.r_[distinct, labels_sorted.size - 1]
    tps = np.cumsum(labels_sorted)[threshold_idxs].astype(np.float64)
    fps = (1 + threshold_idxs).astype(np.float64) - tps
    return threshold_idxs, tps, fps


def _curve_from_scores_torch(labels: torch.Tensor, scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    order = torch.argsort(scores, descending=True, stable=True)
    labels_sorted = labels[order].to(torch.int32)
    scores_sorted = scores[order]

    if scores_sorted.numel() == 0:
        empty = torch.zeros((0,), dtype=torch.float64, device=scores.device)
        return empty.to(torch.long), empty, empty

    distinct = torch.nonzero(torch.diff(scores_sorted) != 0, as_tuple=False).flatten()
    threshold_idxs = torch.cat(
        [
            distinct,
            torch.tensor([labels_sorted.numel() - 1], dtype=torch.long, device=scores.device),
        ]
    )
    tps = torch.cumsum(labels_sorted.to(torch.float64), dim=0)[threshold_idxs]
    fps = (1 + threshold_idxs).to(torch.float64) - tps
    return threshold_idxs, tps, fps


def auroc_from_scores(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(np.int32)
    n_pos = int(labels.sum())
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    _, tps, fps = _curve_from_scores(labels=labels, scores=scores)
    tpr = np.r_[0.0, tps / float(n_pos), 1.0]
    fpr = np.r_[0.0, fps / float(n_neg), 1.0]
    return float(_TRAPEZOID(tpr, fpr))


def auprc_from_scores(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(np.int32)
    n_pos = int(labels.sum())
    if n_pos == 0:
        return float("nan")

    _, tps, fps = _curve_from_scores(labels=labels, scores=scores)
    recall = tps / float(n_pos)
    precision = tps / np.maximum(tps + fps, 1.0)
    recall_curve = np.r_[0.0, recall, 1.0]
    precision_curve = np.r_[1.0, precision, precision[-1] if precision.size > 0 else 0.0]
    return float(_TRAPEZOID(precision_curve, recall_curve))


def auroc_from_scores_torch(labels: torch.Tensor, scores: torch.Tensor) -> float:
    labels = labels.to(torch.int32)
    n_pos = int(labels.sum().item())
    n_neg = int(labels.numel() - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    _, tps, fps = _curve_from_scores_torch(labels=labels, scores=scores)
    tpr = torch.cat(
        [
            torch.tensor([0.0], dtype=torch.float64, device=scores.device),
            tps / float(n_pos),
            torch.tensor([1.0], dtype=torch.float64, device=scores.device),
        ]
    )
    fpr = torch.cat(
        [
            torch.tensor([0.0], dtype=torch.float64, device=scores.device),
            fps / float(n_neg),
            torch.tensor([1.0], dtype=torch.float64, device=scores.device),
        ]
    )
    return float(torch.trapezoid(tpr, fpr).item())


def auprc_from_scores_torch(labels: torch.Tensor, scores: torch.Tensor) -> float:
    labels = labels.to(torch.int32)
    n_pos = int(labels.sum().item())
    if n_pos == 0:
        return float("nan")

    _, tps, fps = _curve_from_scores_torch(labels=labels, scores=scores)
    recall = tps / float(n_pos)
    precision = tps / torch.maximum(tps + fps, torch.ones_like(tps))
    precision_tail = precision[-1] if precision.numel() > 0 else torch.tensor(0.0, dtype=torch.float64, device=scores.device)
    recall_curve = torch.cat(
        [
            torch.tensor([0.0], dtype=torch.float64, device=scores.device),
            recall,
            torch.tensor([1.0], dtype=torch.float64, device=scores.device),
        ]
    )
    precision_curve = torch.cat(
        [
            torch.tensor([1.0], dtype=torch.float64, device=scores.device),
            precision,
            precision_tail.reshape(1),
        ]
    )
    return float(torch.trapezoid(precision_curve, recall_curve).item())


def edge_arrays_from_matrices(score_matrix: np.ndarray, true_beta: np.ndarray, tau: float) -> Dict[str, np.ndarray]:
    n_nodes = int(score_matrix.shape[0])
    mask = off_diag_mask(n_nodes)
    true_support = support_from_beta(true_beta, tau)
    pred_support = (score_matrix > tau).astype(np.int32)
    np.fill_diagonal(pred_support, 0)
    return {
        "edge_scores": score_matrix[mask].astype(np.float32),
        "edge_labels": true_support[mask].astype(np.int32),
        "pred_support": pred_support[mask].astype(np.int32),
        "true_support": true_support[mask].astype(np.int32),
    }


def edge_arrays_from_torch(score_matrix: torch.Tensor, true_beta: torch.Tensor, tau: float) -> Dict[str, torch.Tensor]:
    n_nodes = int(score_matrix.shape[0])
    mask = ~torch.eye(n_nodes, dtype=torch.bool, device=score_matrix.device)
    true_support = support_from_beta_torch(true_beta, tau)
    pred_support = (score_matrix > tau).to(torch.int32)
    idx = torch.arange(n_nodes, device=score_matrix.device)
    pred_support[idx, idx] = 0
    return {
        "edge_scores": score_matrix[mask].to(torch.float32),
        "edge_labels": true_support[mask].to(torch.int32),
        "pred_support": pred_support[mask].to(torch.int32),
        "true_support": true_support[mask].to(torch.int32),
    }


def graph_metrics_from_matrices(
    score_matrix: np.ndarray,
    true_beta: np.ndarray,
    tau: float,
    include_edge_payload: bool = False,
) -> Dict[str, float | list[float] | list[int]]:
    edge_payload = edge_arrays_from_matrices(score_matrix=score_matrix, true_beta=true_beta, tau=tau)
    d_shd = int(np.not_equal(edge_payload["pred_support"], edge_payload["true_support"]).sum())
    metrics: Dict[str, float | list[float] | list[int]] = {
        "d_shd": float(d_shd),
        "normalized_d_shd": normalized_directed_shd(d_shd=d_shd, n_nodes=int(score_matrix.shape[0])),
        **_binary_classification_metrics(
            pred_edges=edge_payload["pred_support"],
            true_edges=edge_payload["true_support"],
        ),
        "auroc": auroc_from_scores(labels=edge_payload["edge_labels"], scores=edge_payload["edge_scores"]),
        "auprc": auprc_from_scores(labels=edge_payload["edge_labels"], scores=edge_payload["edge_scores"]),
    }
    if include_edge_payload:
        metrics["edge_scores"] = edge_payload["edge_scores"].astype(float).tolist()
        metrics["edge_labels"] = edge_payload["edge_labels"].astype(int).tolist()
        metrics["pred_support"] = edge_payload["pred_support"].astype(int).tolist()
        metrics["true_support"] = edge_payload["true_support"].astype(int).tolist()
    return metrics


def graph_metrics_from_torch(
    score_matrix: torch.Tensor,
    true_beta: torch.Tensor,
    tau: float,
    include_edge_payload: bool = False,
) -> Dict[str, float | list[float] | list[int]]:
    edge_payload = edge_arrays_from_torch(score_matrix=score_matrix, true_beta=true_beta, tau=tau)
    d_shd = int(torch.not_equal(edge_payload["pred_support"], edge_payload["true_support"]).sum().item())
    metrics: Dict[str, float | list[float] | list[int]] = {
        "d_shd": float(d_shd),
        "normalized_d_shd": normalized_directed_shd(d_shd=d_shd, n_nodes=int(score_matrix.shape[0])),
        **_binary_classification_metrics_torch(
            pred_edges=edge_payload["pred_support"],
            true_edges=edge_payload["true_support"],
        ),
        "auroc": auroc_from_scores_torch(labels=edge_payload["edge_labels"], scores=edge_payload["edge_scores"]),
        "auprc": auprc_from_scores_torch(labels=edge_payload["edge_labels"], scores=edge_payload["edge_scores"]),
    }
    if include_edge_payload:
        metrics["edge_scores"] = edge_payload["edge_scores"].detach().cpu().to(torch.float32).tolist()
        metrics["edge_labels"] = edge_payload["edge_labels"].detach().cpu().to(torch.int32).tolist()
        metrics["pred_support"] = edge_payload["pred_support"].detach().cpu().to(torch.int32).tolist()
        metrics["true_support"] = edge_payload["true_support"].detach().cpu().to(torch.int32).tolist()
    return metrics
