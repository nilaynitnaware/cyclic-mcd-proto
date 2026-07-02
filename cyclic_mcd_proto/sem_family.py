"""Bicycle-style synthetic cyclic SEM family for MCD meta-RL."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

import networkx as nx
import numpy as np
import torch

from cyclic_mcd_proto.generators.bicycle_port import (
    DirectedGraphGenerator,
    LinearCyclicSEM as BicycleLinearSEM,
)
from cyclic_mcd_proto.sem_specs import expected_density_for_sem_type, weight_params_for_sem_type


@dataclass
class BicycleLinearSEMAdapter:
    """Adapter to the env-facing API used by the prototype."""

    sem: BicycleLinearSEM

    def sample_steady_state_batch(
        self,
        intervention_mask: np.ndarray | torch.Tensor | None,
        batch_size: int,
        intervention_value: float,
        rng: np.random.Generator,
        return_torch: bool = False,
        intervention_nodes: Sequence[int] | None = None,
    ):
        if intervention_nodes is None:
            if intervention_mask is None:
                intervention_nodes = []
            elif isinstance(intervention_mask, torch.Tensor):
                intervention_nodes = torch.where(intervention_mask > 0.5)[0].tolist()
            else:
                intervention_nodes = np.where(intervention_mask > 0.5)[0].tolist()
        return self.sem.sample_steady_state_batch(
            intervention_nodes=intervention_nodes,
            batch_size=batch_size,
            intervention_value=intervention_value,
            rng=rng,
            return_torch=return_torch,
        )

    def observational_covariance(self) -> np.ndarray:
        return self.sem.observational_covariance()


class BicycleSyntheticFamily:
    """Synthetic SEM family with Bicycle-style generation.

    SEM1/SEM2 map to two parameter regimes over the same generator backend.
    """

    def __init__(self, n_nodes: int, sem_type: str, seed: int, device: str = "cpu"):
        self.n_nodes = n_nodes
        self.sem_type = sem_type
        self.device = device
        self.rng = np.random.default_rng(seed)

    def sample_sem(self) -> Tuple[BicycleLinearSEMAdapter, np.ndarray]:
        graph = self._sample_graph()
        sem = self._sample_sem_from_graph(graph)
        beta_true = sem.weights.astype(np.float32)
        return BicycleLinearSEMAdapter(sem=sem), beta_true

    def sample_initial_belief_matrix(self, belief_state_type: str, avoid_graph: np.ndarray | None = None) -> np.ndarray:
        """Sample an initial epistemic graph prior independent of the target graph."""
        if belief_state_type not in {"weighted", "adjacency_only"}:
            raise ValueError(f"Unsupported belief_state_type={belief_state_type!r}")

        avoid_support = None
        if avoid_graph is not None:
            avoid_support = (np.abs(avoid_graph) > 1e-8).astype(np.float32)

        graph = self._sample_graph_avoiding_support(avoid_support=avoid_support)
        if belief_state_type == "adjacency_only":
            prior = nx.to_numpy_array(graph).astype(np.float32)
            np.fill_diagonal(prior, 0.0)
            return prior

        sem = self._sample_sem_from_graph(graph)
        prior = sem.weights.astype(np.float32)
        np.fill_diagonal(prior, 0.0)
        return prior

    def _sample_graph(self) -> nx.DiGraph:
        gen = DirectedGraphGenerator(
            n_nodes=self.n_nodes,
            expected_density=expected_density_for_sem_type(self.sem_type),
            enforce_dag=False,
        )
        g = gen.sample(self.rng)

        # Ensure fully cyclic setting: inject one 2-cycle if graph is acyclic.
        #if nx.is_directed_acyclic_graph(g) and self.n_nodes >= 2:
            #i, j = self.rng.choice(self.n_nodes, size=2, replace=False)
            #g.add_edge(int(i), int(j))
            #g.add_edge(int(j), int(i))
        return g

    def _sample_graph_avoiding_support(self, avoid_support: np.ndarray | None) -> nx.DiGraph:
        if avoid_support is None:
            return self._sample_graph()

        for _ in range(16):
            graph = self._sample_graph()
            graph_support = nx.to_numpy_array(graph).astype(np.float32)
            np.fill_diagonal(graph_support, 0.0)
            if not np.array_equal(graph_support, avoid_support):
                return graph
        return self._sample_graph()

    def _sample_sem_from_graph(self, graph: nx.DiGraph) -> BicycleLinearSEM:
        low, high, noise_scale = weight_params_for_sem_type(self.sem_type)

        return BicycleLinearSEM.from_graph(
            graph=graph,
            rng=self.rng,
            abs_weight_low=low,
            abs_weight_high=high,
            noise_scale=noise_scale,
            device=self.device,
            contractive=True,
        )
