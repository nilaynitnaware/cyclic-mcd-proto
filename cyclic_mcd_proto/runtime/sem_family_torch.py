"""Torch-native SEM family sampling for the active batched runtime path."""

from __future__ import annotations

from typing import Tuple

import torch
from cyclic_mcd_proto.sem_specs import expected_density_for_sem_type, weight_params_for_sem_type


def _sample_graph_support(
    batch_size: int,
    n_nodes: int,
    sem_type: str,
    generator: torch.Generator,
    device: torch.device | str,
) -> torch.Tensor:
    """Sample support matrices with the same row-parent/col-child layout as the legacy generator."""
    p_node = float(max(0.0, min(1.0, expected_density_for_sem_type(sem_type) / float(max(1, n_nodes)))))
    adjacency = torch.zeros((batch_size, n_nodes, n_nodes), dtype=torch.float32, device=device)
    for child in range(n_nodes):
        counts = torch.sum(
            (torch.rand((batch_size, n_nodes - 1), generator=generator, device=device) < p_node).to(torch.int32),
            dim=1,
        )
        scores = torch.rand((batch_size, n_nodes), generator=generator, device=device)
        scores[:, child] = 2.0
        order = torch.argsort(scores, dim=1)
        ranks = torch.argsort(order, dim=1)
        select = ranks < counts.unsqueeze(1)
        select[:, child] = False
        adjacency[:, :, child] = select.to(torch.float32)
    return adjacency


def _make_contractive(weights: torch.Tensor) -> torch.Tensor:
    singular_vals = torch.linalg.svdvals(weights)
    leading = singular_vals[:, 0]
    scale = torch.where(
        leading >= 1.0,
        1.1 * leading,
        torch.full_like(leading, 1.1),
    )
    return weights / scale.view(-1, 1, 1)


def sample_sem_batch(
    batch_size: int,
    n_nodes: int,
    sem_type: str,
    generator: torch.Generator,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    low, high, noise_scale = weight_params_for_sem_type(sem_type)
    support = _sample_graph_support(
        batch_size=batch_size,
        n_nodes=n_nodes,
        sem_type=sem_type,
        generator=generator,
        device=device,
    )
    weights = torch.empty((batch_size, n_nodes, n_nodes), dtype=torch.float32, device=device)
    weights.uniform_(low, high, generator=generator)
    signs = torch.where(
        torch.rand((batch_size, n_nodes, n_nodes), generator=generator, device=device) < 0.5,
        torch.full((batch_size, n_nodes, n_nodes), -1.0, dtype=torch.float32, device=device),
        torch.ones((batch_size, n_nodes, n_nodes), dtype=torch.float32, device=device),
    )
    beta_true = weights * signs * support
    idx = torch.arange(n_nodes, device=device)
    beta_true[:, idx, idx] = 0.0
    beta_true = _make_contractive(beta_true).to(torch.float32)
    noise_scales = torch.full((batch_size,), float(noise_scale), dtype=torch.float32, device=device)
    return beta_true, noise_scales


def observational_covariance_batch(beta_true: torch.Tensor, noise_scales: torch.Tensor) -> torch.Tensor:
    n_nodes = int(beta_true.shape[-1])
    eye = torch.eye(n_nodes, dtype=torch.float32, device=beta_true.device).unsqueeze(0)
    mat = eye - beta_true.transpose(1, 2)
    inv = torch.linalg.inv(mat)
    cov = (noise_scales.view(-1, 1, 1) ** 2) * torch.bmm(inv, inv.transpose(1, 2))
    return 0.5 * (cov + cov.transpose(1, 2))


def sample_random_prior_batch(
    beta_true: torch.Tensor,
    belief_state_type: str,
    sem_type: str,
    generator: torch.Generator,
) -> torch.Tensor:
    if belief_state_type not in {"weighted", "adjacency_only"}:
        raise ValueError(f"Unsupported belief_state_type={belief_state_type!r}")

    batch_size, n_nodes, _ = beta_true.shape
    true_support = (beta_true.abs() > 1e-8).to(torch.float32)
    prior = torch.zeros_like(beta_true)
    resolved = torch.zeros((batch_size,), dtype=torch.bool, device=beta_true.device)

    for _ in range(16):
        proposal_beta, _ = sample_sem_batch(
            batch_size=batch_size,
            n_nodes=n_nodes,
            sem_type=sem_type,
            generator=generator,
            device=beta_true.device,
        )
        proposal = proposal_beta if belief_state_type == "weighted" else (proposal_beta.abs() > 0).to(torch.float32)
        proposal_support = (proposal.abs() > 1e-8).to(torch.float32)
        differs = (proposal_support != true_support).any(dim=(1, 2)) & (~resolved)
        if bool(differs.any().item()):
            prior[differs] = proposal[differs]
            resolved[differs] = True
        if bool(resolved.all().item()):
            break

    if bool((~resolved).any().item()):
        fallback_beta, _ = sample_sem_batch(
            batch_size=batch_size,
            n_nodes=n_nodes,
            sem_type=sem_type,
            generator=generator,
            device=beta_true.device,
        )
        fallback = fallback_beta if belief_state_type == "weighted" else (fallback_beta.abs() > 0).to(torch.float32)
        prior[~resolved] = fallback[~resolved]

    idx = torch.arange(n_nodes, device=beta_true.device)
    prior[:, idx, idx] = 0.0
    return prior.to(torch.float32)
