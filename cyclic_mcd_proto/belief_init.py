"""Helpers for initializing belief states from covariance structure."""

from __future__ import annotations

import numpy as np
import torch

from cyclic_mcd_proto.correlation_utils import cov_to_corr_numpy, cov_to_corr_torch


def covariance_support_prior_numpy(cov: np.ndarray, upper_triangular: bool = False) -> np.ndarray:
    prior = (np.abs(cov) > 0.0).astype(np.float32)
    np.fill_diagonal(prior, 0.0)
    if upper_triangular:
        prior = np.triu(prior, k=1).astype(np.float32)
    return prior


def covariance_support_prior_torch(cov: torch.Tensor, upper_triangular: bool = False) -> torch.Tensor:
    prior = (cov.abs() > 0.0).to(torch.float32)
    idx = torch.arange(prior.shape[-1], device=prior.device)
    if prior.ndim == 2:
        prior[idx, idx] = 0.0
        if upper_triangular:
            prior = torch.triu(prior, diagonal=1)
        return prior
    prior[:, idx, idx] = 0.0
    if upper_triangular:
        prior = torch.triu(prior, diagonal=1)
    return prior


def corr_topk_pair_count(n_nodes: int, expected_density: float, orientation_probs: tuple[float, float, float]) -> int:
    p_forward, p_backward, p_both = orientation_probs
    mu = float(p_forward) + float(p_backward) + 2.0 * float(p_both)
    if mu <= 0.0:
        raise ValueError("init_orientation_probs must imply positive expected directed edges per selected pair.")
    num_pairs = int(n_nodes * (n_nodes - 1) // 2)
    if num_pairs <= 0:
        return 0
    q = min(1.0, (2.0 * float(expected_density)) / (mu * float(max(1, n_nodes))))
    k = int(round(q * float(num_pairs)))
    return max(0, min(num_pairs, k))


def init_adjacency_from_corr_topk_numpy(
    cov: np.ndarray,
    expected_density: float,
    orientation_probs: tuple[float, float, float],
    corr_eps: float,
    rng: np.random.Generator,
) -> np.ndarray:
    corr = cov_to_corr_numpy(cov=cov, eps=corr_eps, zero_diagonal=True)
    n_nodes = int(corr.shape[0])
    prior = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    if n_nodes <= 1:
        return prior

    rows, cols = np.triu_indices(n_nodes, k=1)
    k = corr_topk_pair_count(
        n_nodes=n_nodes,
        expected_density=expected_density,
        orientation_probs=orientation_probs,
    )
    if k == 0:
        return prior

    scores = np.abs(corr[rows, cols])
    order = np.argsort(scores)[::-1]
    top_rows = rows[order[:k]]
    top_cols = cols[order[:k]]
    draws = rng.random(k)
    p_forward, p_backward, _ = orientation_probs

    forward_mask = draws < float(p_forward)
    backward_mask = (draws >= float(p_forward)) & (draws < float(p_forward) + float(p_backward))
    both_mask = ~(forward_mask | backward_mask)

    prior[top_rows[forward_mask], top_cols[forward_mask]] = 1.0
    prior[top_cols[backward_mask], top_rows[backward_mask]] = 1.0
    prior[top_rows[both_mask], top_cols[both_mask]] = 1.0
    prior[top_cols[both_mask], top_rows[both_mask]] = 1.0
    np.fill_diagonal(prior, 0.0)
    return prior.astype(np.float32)


def init_adjacency_from_corr_topk_torch(
    cov: torch.Tensor,
    expected_density: float,
    orientation_probs: tuple[float, float, float],
    corr_eps: float,
    generator: torch.Generator,
) -> torch.Tensor:
    corr = cov_to_corr_torch(cov=cov, eps=corr_eps, zero_diagonal=True)
    single = corr.ndim == 2
    if single:
        corr = corr.unsqueeze(0)

    batch_size, n_nodes, _ = corr.shape
    prior = torch.zeros((batch_size, n_nodes, n_nodes), dtype=torch.float32, device=corr.device)
    if n_nodes <= 1:
        return prior[0] if single else prior

    rows, cols = torch.triu_indices(n_nodes, n_nodes, offset=1, device=corr.device)
    k = corr_topk_pair_count(
        n_nodes=n_nodes,
        expected_density=expected_density,
        orientation_probs=orientation_probs,
    )
    if k == 0:
        return prior[0] if single else prior

    scores = corr[:, rows, cols].abs()
    topk_idx = torch.topk(scores, k=k, dim=1, largest=True, sorted=True).indices
    pair_rows = rows[topk_idx]
    pair_cols = cols[topk_idx]
    batch_idx = torch.arange(batch_size, device=corr.device).unsqueeze(1).expand(-1, k)
    draws = torch.rand((batch_size, k), generator=generator, device=corr.device, dtype=torch.float32)

    p_forward, p_backward, _ = orientation_probs
    forward_mask = draws < float(p_forward)
    backward_mask = (draws >= float(p_forward)) & (draws < float(p_forward) + float(p_backward))
    both_mask = ~(forward_mask | backward_mask)

    prior[batch_idx[forward_mask], pair_rows[forward_mask], pair_cols[forward_mask]] = 1.0
    prior[batch_idx[backward_mask], pair_cols[backward_mask], pair_rows[backward_mask]] = 1.0
    prior[batch_idx[both_mask], pair_rows[both_mask], pair_cols[both_mask]] = 1.0
    prior[batch_idx[both_mask], pair_cols[both_mask], pair_rows[both_mask]] = 1.0

    idx = torch.arange(n_nodes, device=corr.device)
    prior[:, idx, idx] = 0.0
    return prior[0] if single else prior
