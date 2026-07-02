"""Single-environment epistemic graph states for cyclic causal discovery."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class WeightedGraphState:
    """Tracks the agent's weighted estimate beta_hat."""

    n_nodes: int
    edge_add_value: float
    beta_clip_value: float
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            self.device = "cpu"
        self.beta_hat = torch.zeros((self.n_nodes, self.n_nodes), dtype=torch.float32, device=self.device)
        self._zero_diag()

    def reset(self) -> None:
        self.beta_hat.zero_()
        self._zero_diag()

    def set_matrix(self, matrix: torch.Tensor) -> None:
        self.beta_hat.copy_(matrix.to(device=self.beta_hat.device, dtype=torch.float32))
        self._postprocess()

    def add_edge(self, src: int, dst: int) -> bool:
        if src == dst:
            return False
        cur = self.beta_hat[src, dst]
        if torch.abs(cur) <= 1e-8:
            self.beta_hat[src, dst] = self.edge_add_value
        else:
            self.beta_hat[src, dst] += torch.sign(cur) * self.edge_add_value
        self._postprocess()
        return True

    def delete_edge(self, src: int, dst: int) -> bool:
        if src == dst:
            return False
        self.beta_hat[src, dst] = 0.0
        self._postprocess()
        return True

    def reverse_edge(self, src: int, dst: int) -> bool:
        if src == dst:
            return False
        old_weight = self.beta_hat[src, dst]
        if torch.abs(old_weight) <= 1e-8:
            return False
        self.beta_hat[src, dst] = 0.0
        self.beta_hat[dst, src] = old_weight
        self._postprocess()
        return True

    def adjacency(self, tau: float) -> torch.Tensor:
        adj = (torch.abs(self.beta_hat) > tau).to(torch.int32)
        idx = torch.arange(self.n_nodes, device=self.beta_hat.device)
        adj[idx, idx] = 0
        return adj

    def observation_matrix(self, tau: float) -> torch.Tensor:
        del tau
        return self.beta_hat.to(torch.float32)

    def score_matrix(self) -> torch.Tensor:
        return torch.abs(self.beta_hat).to(torch.float32)

    def reward_matrix(self) -> torch.Tensor:
        return self.beta_hat

    def as_numpy(self):
        return self.beta_hat.detach().cpu().numpy()

    def _postprocess(self) -> None:
        self._zero_diag()
        self.beta_hat.clamp_(-self.beta_clip_value, self.beta_clip_value)

    def _zero_diag(self) -> None:
        idx = torch.arange(self.n_nodes, device=self.beta_hat.device)
        self.beta_hat[idx, idx] = 0.0


@dataclass
class AdjacencyGraphState:
    """Tracks the agent's adjacency-only estimate."""

    n_nodes: int
    edge_add_value: float
    beta_clip_value: float
    device: str = "cpu"

    def __post_init__(self) -> None:
        del self.edge_add_value
        del self.beta_clip_value
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            self.device = "cpu"
        self.beta_hat = torch.zeros((self.n_nodes, self.n_nodes), dtype=torch.float32, device=self.device)
        self._zero_diag()

    def reset(self) -> None:
        self.beta_hat.zero_()
        self._zero_diag()

    def set_matrix(self, matrix: torch.Tensor) -> None:
        self.beta_hat.copy_(matrix.to(device=self.beta_hat.device, dtype=torch.float32))
        self._postprocess()

    def add_edge(self, src: int, dst: int) -> bool:
        if src == dst:
            return False
        self.beta_hat[src, dst] = 1.0
        self._postprocess()
        return True

    def delete_edge(self, src: int, dst: int) -> bool:
        if src == dst:
            return False
        self.beta_hat[src, dst] = 0.0
        self._postprocess()
        return True

    def reverse_edge(self, src: int, dst: int) -> bool:
        if src == dst or self.beta_hat[src, dst] <= 0.5:
            return False
        self.beta_hat[src, dst] = 0.0
        self.beta_hat[dst, src] = 1.0
        self._postprocess()
        return True

    def adjacency(self, tau: float) -> torch.Tensor:
        del tau
        adj = self.beta_hat.to(torch.int32)
        idx = torch.arange(self.n_nodes, device=self.beta_hat.device)
        adj[idx, idx] = 0
        return adj

    def observation_matrix(self, tau: float) -> torch.Tensor:
        del tau
        return self.beta_hat.to(torch.float32)

    def score_matrix(self) -> torch.Tensor:
        return self.beta_hat.to(torch.float32)

    def reward_matrix(self) -> torch.Tensor:
        return self.beta_hat.to(torch.float32)

    def as_numpy(self):
        return self.beta_hat.detach().cpu().numpy()

    def _postprocess(self) -> None:
        self._zero_diag()
        self.beta_hat.clamp_(0.0, 1.0)

    def _zero_diag(self) -> None:
        idx = torch.arange(self.n_nodes, device=self.beta_hat.device)
        self.beta_hat[idx, idx] = 0.0
