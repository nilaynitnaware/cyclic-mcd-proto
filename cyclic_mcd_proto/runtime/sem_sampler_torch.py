"""Batched torch SEM sampler for cyclic linear SEM families."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

from cyclic_mcd_proto.sem_family import BicycleLinearSEMAdapter


class BatchedLinearCyclicSEMSampler:
    """Batched linear cyclic SEM sampler.

    Implements the same steady-state form used in the single-env SEM:
      X = (I - U W^T)^(-1) (U E + C)
    for a batch of environments.
    """

    def __init__(self, weights: torch.Tensor, noise_scales: torch.Tensor, device: str = "cpu"):
        if weights.dim() != 3:
            raise ValueError("weights must have shape [B, N, N]")
        if noise_scales.dim() != 1 or noise_scales.shape[0] != weights.shape[0]:
            raise ValueError("noise_scales must have shape [B]")

        self._device = self._resolve_device(device)
        self.weights = weights.to(device=self._device, dtype=torch.float32)
        self.noise_scales = noise_scales.to(device=self._device, dtype=torch.float32)
        self.batch_size = int(self.weights.shape[0])
        self.n_nodes = int(self.weights.shape[1])
        self._eye = torch.eye(self.n_nodes, dtype=torch.float32, device=self._device).unsqueeze(0)

    @classmethod
    def from_adapters(
        cls,
        adapters: Sequence[BicycleLinearSEMAdapter],
        device: str = "cpu",
    ) -> "BatchedLinearCyclicSEMSampler":
        if len(adapters) == 0:
            raise ValueError("adapters must be non-empty")
        weights = np.stack([a.sem.weights.astype(np.float32) for a in adapters], axis=0)
        noise_scales = np.asarray([float(a.sem.noise_scale) for a in adapters], dtype=np.float32)
        return cls(
            weights=torch.tensor(weights, dtype=torch.float32),
            noise_scales=torch.tensor(noise_scales, dtype=torch.float32),
            device=device,
        )

    def sample_steady_state_batch(
        self,
        intervention_mask: torch.Tensor,
        batch_size_per_context: int,
        intervention_value: float,
    ) -> torch.Tensor:
        """Sample steady-state batch for each env.

        Args:
          intervention_mask: [B, N] tensor in {0,1}
        Returns:
          tensor with shape [B, M, N]
        """
        mask = intervention_mask.to(device=self._device, dtype=torch.float32)
        if mask.shape != (self.batch_size, self.n_nodes):
            raise ValueError("intervention_mask must have shape [B, N]")

        observed = (1.0 - mask).to(torch.float32)  # [B, N]
        u = torch.diag_embed(observed)  # [B, N, N]

        m = int(batch_size_per_context)
        c = intervention_value * mask.unsqueeze(-1).expand(self.batch_size, self.n_nodes, m)
        e = torch.randn(
            (self.batch_size, self.n_nodes, m),
            dtype=torch.float32,
            device=self._device,
        ) * self.noise_scales[:, None, None]

        weights_t = self.weights.transpose(1, 2)  # [B, N, N]
        mat = self._eye - torch.bmm(u, weights_t)  # [B, N, N]
        rhs = torch.bmm(u, e) + c  # [B, N, M]
        x = torch.linalg.solve(mat, rhs)  # [B, N, M]
        return x.transpose(1, 2).contiguous()  # [B, M, N]

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device.startswith("cuda") and torch.cuda.is_available():
            return device
        return "cpu"

