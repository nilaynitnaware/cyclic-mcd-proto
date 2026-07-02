"""Torch graph-state kernels for cyclic structure edits."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class BatchedWeightedGraphState:
    """Batched weighted epistemic graph state."""

    n_nodes: int
    batch_size: int
    edge_add_value: float
    beta_clip_value: float
    device: str = "cpu"
    eps: float = 1e-8

    OP_ADD = 0
    OP_DELETE = 1
    OP_REVERSE = 2

    def __post_init__(self) -> None:
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            self.device = "cpu"
        self.beta_hat = torch.zeros(
            (self.batch_size, self.n_nodes, self.n_nodes),
            dtype=torch.float32,
            device=self.device,
        )
        self._postprocess()

    def reset(self) -> None:
        self.beta_hat.zero_()
        self._postprocess()

    def set_state_batch(self, matrix: torch.Tensor) -> None:
        self.beta_hat.copy_(matrix.to(device=self.beta_hat.device, dtype=torch.float32))
        self._postprocess()

    def apply_structure_per_env(
        self,
        op_codes: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
    ) -> torch.Tensor:
        op_codes = op_codes.to(device=self.beta_hat.device, dtype=torch.long)
        src = src.to(device=self.beta_hat.device, dtype=torch.long)
        dst = dst.to(device=self.beta_hat.device, dtype=torch.long)

        env_idx = torch.arange(self.batch_size, device=self.beta_hat.device)
        valid = src != dst
        success = torch.zeros((self.batch_size,), dtype=torch.bool, device=self.beta_hat.device)

        add_mask = (op_codes == self.OP_ADD) & valid
        if add_mask.any():
            idx = env_idx[add_mask]
            s = src[add_mask]
            d = dst[add_mask]
            cur = self.beta_hat[idx, s, d]
            is_zero = torch.abs(cur) <= self.eps
            updated = torch.where(
                is_zero,
                torch.full_like(cur, self.edge_add_value),
                cur + torch.sign(cur) * self.edge_add_value,
            )
            self.beta_hat[idx, s, d] = updated
            success[add_mask] = True

        del_mask = (op_codes == self.OP_DELETE) & valid
        if del_mask.any():
            idx = env_idx[del_mask]
            s = src[del_mask]
            d = dst[del_mask]
            self.beta_hat[idx, s, d] = 0.0
            success[del_mask] = True

        rev_mask = (op_codes == self.OP_REVERSE) & valid
        if rev_mask.any():
            idx = env_idx[rev_mask]
            s = src[rev_mask]
            d = dst[rev_mask]
            old = self.beta_hat[idx, s, d]
            has_edge = torch.abs(old) > self.eps
            if has_edge.any():
                idx2 = idx[has_edge]
                s2 = s[has_edge]
                d2 = d[has_edge]
                old2 = old[has_edge]
                self.beta_hat[idx2, s2, d2] = 0.0
                self.beta_hat[idx2, d2, s2] = old2
                success[idx2] = True

        self._postprocess()
        return success

    def adjacency(self, tau: float) -> torch.Tensor:
        adj = (torch.abs(self.beta_hat) > tau).to(torch.int32)
        idx = torch.arange(self.n_nodes, device=self.beta_hat.device)
        adj[:, idx, idx] = 0
        return adj

    def observation_matrix(self, tau: float) -> torch.Tensor:
        del tau
        return self.beta_hat.to(torch.float32)

    def score_matrix(self) -> torch.Tensor:
        return torch.abs(self.beta_hat).to(torch.float32)

    def reward_matrix(self) -> torch.Tensor:
        return self.beta_hat

    def _postprocess(self) -> None:
        idx = torch.arange(self.n_nodes, device=self.beta_hat.device)
        self.beta_hat[:, idx, idx] = 0.0
        self.beta_hat.clamp_(-self.beta_clip_value, self.beta_clip_value)


@dataclass
class BatchedAdjacencyGraphState:
    """Batched adjacency-only epistemic graph state."""

    n_nodes: int
    batch_size: int
    edge_add_value: float
    beta_clip_value: float
    device: str = "cpu"

    OP_ADD = 0
    OP_DELETE = 1
    OP_REVERSE = 2

    def __post_init__(self) -> None:
        del self.edge_add_value
        del self.beta_clip_value
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            self.device = "cpu"
        self.beta_hat = torch.zeros(
            (self.batch_size, self.n_nodes, self.n_nodes),
            dtype=torch.float32,
            device=self.device,
        )
        self._postprocess()

    def reset(self) -> None:
        self.beta_hat.zero_()
        self._postprocess()

    def set_state_batch(self, matrix: torch.Tensor) -> None:
        self.beta_hat.copy_(matrix.to(device=self.beta_hat.device, dtype=torch.float32))
        self._postprocess()

    def apply_structure_per_env(
        self,
        op_codes: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
    ) -> torch.Tensor:
        op_codes = op_codes.to(device=self.beta_hat.device, dtype=torch.long)
        src = src.to(device=self.beta_hat.device, dtype=torch.long)
        dst = dst.to(device=self.beta_hat.device, dtype=torch.long)

        env_idx = torch.arange(self.batch_size, device=self.beta_hat.device)
        valid = src != dst
        success = torch.zeros((self.batch_size,), dtype=torch.bool, device=self.beta_hat.device)

        add_mask = (op_codes == self.OP_ADD) & valid
        if add_mask.any():
            idx = env_idx[add_mask]
            self.beta_hat[idx, src[add_mask], dst[add_mask]] = 1.0
            success[add_mask] = True

        del_mask = (op_codes == self.OP_DELETE) & valid
        if del_mask.any():
            idx = env_idx[del_mask]
            self.beta_hat[idx, src[del_mask], dst[del_mask]] = 0.0
            success[del_mask] = True

        rev_mask = (op_codes == self.OP_REVERSE) & valid
        if rev_mask.any():
            idx = env_idx[rev_mask]
            s = src[rev_mask]
            d = dst[rev_mask]
            old = self.beta_hat[idx, s, d]
            has_edge = old > 0.5
            if has_edge.any():
                idx2 = idx[has_edge]
                s2 = s[has_edge]
                d2 = d[has_edge]
                self.beta_hat[idx2, s2, d2] = 0.0
                self.beta_hat[idx2, d2, s2] = 1.0
                success[idx2] = True

        self._postprocess()
        return success

    def adjacency(self, tau: float) -> torch.Tensor:
        del tau
        adj = self.beta_hat.to(torch.int32)
        idx = torch.arange(self.n_nodes, device=self.beta_hat.device)
        adj[:, idx, idx] = 0
        return adj

    def observation_matrix(self, tau: float) -> torch.Tensor:
        del tau
        return self.beta_hat.to(torch.float32)

    def score_matrix(self) -> torch.Tensor:
        return self.beta_hat.to(torch.float32)

    def reward_matrix(self) -> torch.Tensor:
        return self.beta_hat.to(torch.float32)

    def _postprocess(self) -> None:
        idx = torch.arange(self.n_nodes, device=self.beta_hat.device)
        self.beta_hat[:, idx, idx] = 0.0
        self.beta_hat.clamp_(0.0, 1.0)


@dataclass
class WeightedGraphStateTorch:
    """Single-env wrapper over BatchedWeightedGraphState."""

    n_nodes: int
    edge_add_value: float
    beta_clip_value: float
    device: str = "cpu"

    def __post_init__(self) -> None:
        self._batched = BatchedWeightedGraphState(
            n_nodes=self.n_nodes,
            batch_size=1,
            edge_add_value=self.edge_add_value,
            beta_clip_value=self.beta_clip_value,
            device=self.device,
        )
        dev = self._batched.beta_hat.device
        self._op_buf = torch.zeros((1,), device=dev, dtype=torch.long)
        self._src_buf = torch.zeros((1,), device=dev, dtype=torch.long)
        self._dst_buf = torch.zeros((1,), device=dev, dtype=torch.long)

    @property
    def beta_hat(self) -> torch.Tensor:
        return self._batched.beta_hat[0]

    def reset(self) -> None:
        self._batched.reset()

    def set_matrix(self, matrix: torch.Tensor) -> None:
        self._batched.set_state_batch(matrix.to(device=self.beta_hat.device, dtype=torch.float32).unsqueeze(0))

    def apply_structure_op_code(self, op_code: int, src: int, dst: int) -> bool:
        self._op_buf[0] = int(op_code)
        self._src_buf[0] = int(src)
        self._dst_buf[0] = int(dst)
        success = self._batched.apply_structure_per_env(self._op_buf, self._src_buf, self._dst_buf)
        return bool(success[0].item())

    def add_edge(self, src: int, dst: int) -> bool:
        return self.apply_structure_op_code(BatchedWeightedGraphState.OP_ADD, src, dst)

    def delete_edge(self, src: int, dst: int) -> bool:
        return self.apply_structure_op_code(BatchedWeightedGraphState.OP_DELETE, src, dst)

    def reverse_edge(self, src: int, dst: int) -> bool:
        return self.apply_structure_op_code(BatchedWeightedGraphState.OP_REVERSE, src, dst)

    def adjacency(self, tau: float) -> torch.Tensor:
        return self._batched.adjacency(tau)[0]

    def observation_matrix(self, tau: float) -> torch.Tensor:
        return self._batched.observation_matrix(tau)[0]

    def score_matrix(self) -> torch.Tensor:
        return self._batched.score_matrix()[0]

    def reward_matrix(self) -> torch.Tensor:
        return self._batched.reward_matrix()[0]

    def as_numpy(self):
        return self.beta_hat.detach().cpu().numpy()


@dataclass
class AdjacencyGraphStateTorch:
    """Single-env wrapper over BatchedAdjacencyGraphState."""

    n_nodes: int
    edge_add_value: float
    beta_clip_value: float
    device: str = "cpu"

    def __post_init__(self) -> None:
        self._batched = BatchedAdjacencyGraphState(
            n_nodes=self.n_nodes,
            batch_size=1,
            edge_add_value=self.edge_add_value,
            beta_clip_value=self.beta_clip_value,
            device=self.device,
        )
        dev = self._batched.beta_hat.device
        self._op_buf = torch.zeros((1,), device=dev, dtype=torch.long)
        self._src_buf = torch.zeros((1,), device=dev, dtype=torch.long)
        self._dst_buf = torch.zeros((1,), device=dev, dtype=torch.long)

    @property
    def beta_hat(self) -> torch.Tensor:
        return self._batched.beta_hat[0]

    def reset(self) -> None:
        self._batched.reset()

    def set_matrix(self, matrix: torch.Tensor) -> None:
        self._batched.set_state_batch(matrix.to(device=self.beta_hat.device, dtype=torch.float32).unsqueeze(0))

    def apply_structure_op_code(self, op_code: int, src: int, dst: int) -> bool:
        self._op_buf[0] = int(op_code)
        self._src_buf[0] = int(src)
        self._dst_buf[0] = int(dst)
        success = self._batched.apply_structure_per_env(self._op_buf, self._src_buf, self._dst_buf)
        return bool(success[0].item())

    def add_edge(self, src: int, dst: int) -> bool:
        return self.apply_structure_op_code(BatchedAdjacencyGraphState.OP_ADD, src, dst)

    def delete_edge(self, src: int, dst: int) -> bool:
        return self.apply_structure_op_code(BatchedAdjacencyGraphState.OP_DELETE, src, dst)

    def reverse_edge(self, src: int, dst: int) -> bool:
        return self.apply_structure_op_code(BatchedAdjacencyGraphState.OP_REVERSE, src, dst)

    def adjacency(self, tau: float) -> torch.Tensor:
        return self._batched.adjacency(tau)[0]

    def observation_matrix(self, tau: float) -> torch.Tensor:
        return self._batched.observation_matrix(tau)[0]

    def score_matrix(self) -> torch.Tensor:
        return self._batched.score_matrix()[0]

    def reward_matrix(self) -> torch.Tensor:
        return self._batched.reward_matrix()[0]

    def as_numpy(self):
        return self.beta_hat.detach().cpu().numpy()
