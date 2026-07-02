"""Tensorized action codec for interventions + structure edits."""

from __future__ import annotations

from itertools import combinations
from typing import List, Sequence, Tuple

import numpy as np
import torch


class ActionCodecTorch:
    """Enumerate and decode discrete actions with tensor-backed tables.

    Action layout:
    - First block: intervention actions, all masks a in {0,1}^n with ||a||_0 <= k
    - Second block: structure actions for all ordered pairs (src, dst), src != dst
      with op in {add, delete, reverse}
    """

    OP_ADD = 0
    OP_DELETE = 1
    OP_REVERSE = 2

    def __init__(self, n_nodes: int, max_intervention_size: int, device: str = "cpu"):
        self.n_nodes = int(n_nodes)
        self.max_intervention_size = int(max_intervention_size)
        self.device = device

        intervention_masks, intervention_nodes = self._build_intervention_actions()
        structure_specs = self._build_structure_actions()

        self.n_intervention_actions = len(intervention_masks)
        self.n_structure_actions = len(structure_specs)
        self._size = self.n_intervention_actions + self.n_structure_actions

        if intervention_masks:
            self._intervention_masks = torch.tensor(
                np.asarray(intervention_masks, dtype=np.float32),
                dtype=torch.float32,
                device=self.device,
            )
        else:
            self._intervention_masks = torch.zeros((0, self.n_nodes), dtype=torch.float32, device=self.device)
        self._intervention_nodes = intervention_nodes

        self._op_codes = np.full((self._size,), -1, dtype=np.int8)
        self._src = np.full((self._size,), -1, dtype=np.int16)
        self._dst = np.full((self._size,), -1, dtype=np.int16)
        for i, (op, src, dst) in enumerate(structure_specs):
            j = self.n_intervention_actions + i
            self._op_codes[j] = np.int8(op)
            self._src[j] = np.int16(src)
            self._dst[j] = np.int16(dst)
        self._op_codes_t = torch.tensor(self._op_codes, dtype=torch.long, device=self.device)
        self._src_t = torch.tensor(self._src, dtype=torch.long, device=self.device)
        self._dst_t = torch.tensor(self._dst, dtype=torch.long, device=self.device)

    @property
    def size(self) -> int:
        return self._size

    def is_intervention(self, action_idx: int) -> bool:
        return int(action_idx) < self.n_intervention_actions

    def intervention_mask(self, action_idx: int) -> torch.Tensor:
        return self._intervention_masks[int(action_idx)]

    def intervention_masks(self, action_idx: torch.Tensor) -> torch.Tensor:
        return self._intervention_masks[action_idx.to(device=self.device, dtype=torch.long)]

    def intervention_nodes(self, action_idx: int) -> Sequence[int]:
        return self._intervention_nodes[int(action_idx)]

    def structure_spec(self, action_idx: int) -> Tuple[int, int, int]:
        idx = int(action_idx)
        return int(self._op_codes[idx]), int(self._src[idx]), int(self._dst[idx])

    def structure_spec_batch(self, action_idx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = action_idx.to(device=self.device, dtype=torch.long)
        return self._op_codes_t[idx], self._src_t[idx], self._dst_t[idx]

    def _build_intervention_actions(self) -> Tuple[List[np.ndarray], List[Tuple[int, ...]]]:
        masks: List[np.ndarray] = []
        nodes: List[Tuple[int, ...]] = []
        for s in range(self.max_intervention_size + 1):
            for combo in combinations(range(self.n_nodes), s):
                mask = np.zeros(self.n_nodes, dtype=np.float32)
                if combo:
                    mask[list(combo)] = 1.0
                masks.append(mask)
                nodes.append(tuple(int(v) for v in combo))
        return masks, nodes

    def _build_structure_actions(self) -> List[Tuple[int, int, int]]:
        acts: List[Tuple[int, int, int]] = []
        for src in range(self.n_nodes):
            for dst in range(self.n_nodes):
                if src == dst:
                    continue
                acts.append((self.OP_ADD, src, dst))
                acts.append((self.OP_DELETE, src, dst))
                acts.append((self.OP_REVERSE, src, dst))
        return acts
