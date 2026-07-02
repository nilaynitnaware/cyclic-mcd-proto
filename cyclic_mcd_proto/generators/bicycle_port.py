"""Minimal Bicycle-style synthetic generation utilities (vendored for self-sufficiency).

This module is a compact, local adaptation of Bicycle's cyclic synthetic generation logic:
- directed cyclic graph generation
- linear cyclic SEM with contractive weight scaling

It avoids importing the external Bicycle repo so the prototype can run standalone.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import networkx as nx
import numpy as np
import torch


def _make_contractive(weights: np.ndarray) -> np.ndarray:
    s = np.linalg.svd(weights, compute_uv=False)
    scale = 1.1
    if s[0] >= 1.0:
        scale = 1.1 * s[0]
    return weights / scale


@dataclass
class DirectedGraphGenerator:
    """Generate directed graphs that may contain cycles."""

    n_nodes: int
    expected_density: float
    enforce_dag: bool = False

    def sample(self, rng: np.random.Generator) -> nx.DiGraph:
        adjacency = np.zeros((self.n_nodes, self.n_nodes), dtype=np.float32)
        vertices = np.arange(self.n_nodes)
        p_node = float(self.expected_density) / float(max(1, self.n_nodes))
        p_node = float(np.clip(p_node, 0.0, 1.0))

        for child in range(self.n_nodes):
            if self.enforce_dag:
                possible_parents = vertices[:child]
            else:
                possible_parents = np.setdiff1d(vertices, child)
            if len(possible_parents) == 0:
                continue
            n_parents = int(rng.binomial(n=len(possible_parents), p=p_node))
            if n_parents > 0:
                parents = rng.choice(possible_parents, size=n_parents, replace=False)
                adjacency[parents, child] = 1.0

        return nx.DiGraph(adjacency)


@dataclass
class LinearCyclicSEM:
    """Linear cyclic SEM closely matching Bicycle's synthetic formulation.

    X = (I - U W^T)^(-1) (U E + C)
    """

    weights: np.ndarray  # W: [n, n], row-parent -> col-child
    noise_scale: float = 0.5
    device: str = "cpu"

    def __post_init__(self) -> None:
        self.n_nodes = int(self.weights.shape[0])
        self._device = self._resolve_device(self.device)
        self._weights_t = torch.tensor(self.weights, dtype=torch.float32, device=self._device)

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device.startswith("cuda") and torch.cuda.is_available():
            return device
        return "cpu"

    @classmethod
    def from_graph(
        cls,
        graph: nx.DiGraph,
        rng: np.random.Generator,
        abs_weight_low: float,
        abs_weight_high: float,
        noise_scale: float,
        device: str,
        contractive: bool = True,
    ) -> "LinearCyclicSEM":
        n = len(graph.nodes)
        weights = rng.uniform(abs_weight_low, abs_weight_high, size=(n, n)).astype(np.float32)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(n, n))
        weights *= signs
        weights *= nx.to_numpy_array(graph).astype(np.float32)
        np.fill_diagonal(weights, 0.0)
        if contractive:
            weights = _make_contractive(weights).astype(np.float32)
        return cls(weights=weights, noise_scale=float(noise_scale), device=device)

    def sample_steady_state_batch(
        self,
        intervention_nodes: Sequence[int] | None,
        batch_size: int,
        intervention_value: float,
        rng: np.random.Generator,
        return_torch: bool = False,
    ):
        if self._device.startswith("cuda"):
            return self._sample_torch(
                intervention_nodes=intervention_nodes,
                batch_size=batch_size,
                intervention_value=intervention_value,
                return_torch=return_torch,
            )
        return self._sample_numpy(
            intervention_nodes=intervention_nodes,
            batch_size=batch_size,
            intervention_value=intervention_value,
            rng=rng,
            return_torch=return_torch,
        )

    def _sample_numpy(
        self,
        intervention_nodes: Sequence[int] | None,
        batch_size: int,
        intervention_value: float,
        rng: np.random.Generator,
        return_torch: bool,
    ):
        if intervention_nodes is None:
            intervention_nodes = []
        intervention_nodes = list(intervention_nodes)

        observed_nodes = np.setdiff1d(np.arange(self.n_nodes), np.array(intervention_nodes, dtype=np.int32))
        u = np.zeros((self.n_nodes, self.n_nodes), dtype=np.float32)
        u[observed_nodes, observed_nodes] = 1.0

        c = np.zeros((self.n_nodes, batch_size), dtype=np.float32)
        if len(intervention_nodes) > 0:
            c[np.array(intervention_nodes, dtype=np.int32), :] = intervention_value

        e = (self.noise_scale * rng.standard_normal(size=(self.n_nodes, batch_size))).astype(np.float32)
        mat = np.eye(self.n_nodes, dtype=np.float32) - (u @ self.weights.T)
        x = np.linalg.inv(mat) @ (u @ e + c)
        out = x.T.astype(np.float32)
        if return_torch:
            return torch.from_numpy(out).to(self._device)
        return out

    def _sample_torch(
        self,
        intervention_nodes: Sequence[int] | None,
        batch_size: int,
        intervention_value: float,
        return_torch: bool,
    ):
        if intervention_nodes is None:
            intervention_nodes = []
        intervention_nodes = list(intervention_nodes)

        observed_nodes = np.setdiff1d(np.arange(self.n_nodes), np.array(intervention_nodes, dtype=np.int32))
        u = torch.zeros((self.n_nodes, self.n_nodes), dtype=torch.float32, device=self._device)
        if len(observed_nodes) > 0:
            obs_idx = torch.tensor(observed_nodes, dtype=torch.long, device=self._device)
            u[obs_idx, obs_idx] = 1.0

        c = torch.zeros((self.n_nodes, batch_size), dtype=torch.float32, device=self._device)
        if len(intervention_nodes) > 0:
            int_idx = torch.tensor(intervention_nodes, dtype=torch.long, device=self._device)
            c[int_idx, :] = float(intervention_value)

        e = self.noise_scale * torch.randn(
            (self.n_nodes, batch_size), dtype=torch.float32, device=self._device
        )
        mat = torch.eye(self.n_nodes, dtype=torch.float32, device=self._device) - (u @ self._weights_t.T)
        x = torch.linalg.inv(mat) @ (u @ e + c)
        out = x.T
        if return_torch:
            return out
        return out.detach().cpu().numpy().astype(np.float32)

    def observational_covariance(self) -> np.ndarray:
        """Return the no-intervention steady-state covariance matrix."""
        mat = np.eye(self.n_nodes, dtype=np.float32) - self.weights.T
        inv = np.linalg.inv(mat).astype(np.float32)
        cov = (self.noise_scale ** 2) * (inv @ inv.T)
        cov = cov.astype(np.float32)
        cov = 0.5 * (cov + cov.T)
        return cov
