"""Correlation helpers for covariance-derived features and priors."""

from __future__ import annotations

import numpy as np
import torch


def cov_to_corr_numpy(cov: np.ndarray, eps: float, zero_diagonal: bool = True) -> np.ndarray:
    cov = np.asarray(cov, dtype=np.float32)
    diag = np.maximum(np.diag(cov), 0.0)
    std = np.sqrt(diag).astype(np.float32)
    denom = np.outer(std, std).astype(np.float32)
    corr = cov / (denom + float(eps))
    corr = 0.5 * (corr + corr.T)
    corr = corr.astype(np.float32)
    if zero_diagonal:
        np.fill_diagonal(corr, 0.0)
    return corr


def cov_to_corr_torch(cov: torch.Tensor, eps: float, zero_diagonal: bool = True) -> torch.Tensor:
    cov = cov.to(torch.float32)
    if cov.ndim == 2:
        diag = torch.clamp(torch.diagonal(cov), min=0.0)
        std = torch.sqrt(diag)
        denom = std[:, None] * std[None, :]
        corr = cov / (denom + float(eps))
        corr = 0.5 * (corr + corr.transpose(0, 1))
        if zero_diagonal:
            idx = torch.arange(corr.shape[0], device=corr.device)
            corr[idx, idx] = 0.0
        return corr.to(torch.float32)

    if cov.ndim == 3:
        diag = torch.clamp(torch.diagonal(cov, dim1=1, dim2=2), min=0.0)
        std = torch.sqrt(diag)
        denom = std.unsqueeze(2) * std.unsqueeze(1)
        corr = cov / (denom + float(eps))
        corr = 0.5 * (corr + corr.transpose(1, 2))
        if zero_diagonal:
            idx = torch.arange(corr.shape[-1], device=corr.device)
            corr[:, idx, idx] = 0.0
        return corr.to(torch.float32)

    raise ValueError(f"cov_to_corr_torch expects a 2D or 3D tensor, got shape={tuple(cov.shape)!r}.")


def make_corr_edge_features_torch(
    cov: torch.Tensor,
    eps: float,
    clip_value: float,
    tiny_threshold: float,
) -> torch.Tensor:
    corr = cov_to_corr_torch(cov=cov, eps=eps, zero_diagonal=True)
    corr = corr.clamp(min=-float(clip_value), max=float(clip_value))
    corr = torch.where(
        corr.abs() < float(tiny_threshold),
        torch.zeros_like(corr),
        corr,
    )
    if corr.ndim == 2:
        idx = torch.arange(corr.shape[0], device=corr.device)
        corr[idx, idx] = 0.0
    else:
        idx = torch.arange(corr.shape[-1], device=corr.device)
        corr[:, idx, idx] = 0.0
    return corr.to(torch.float32)
