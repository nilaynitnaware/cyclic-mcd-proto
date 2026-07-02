"""Discrete action codec for interventions + structure edits."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import List, Tuple
import numpy as np


@dataclass(frozen=True)
class DecodedAction:
    """Decoded action container.

    kind:
      - "intervene": payload is intervention mask
      - "structure": payload is (op, src, dst)
    """

    kind: str
    payload: object


class ActionCodec:
    """Enumerates a discrete action space for the prototype.

    Interventions:
      all masks a in {0,1}^n with ||a||_0 <= k (includes null intervention).

    Structure actions:
      add / delete / reverse for every ordered pair (i, j), i != j.
    """

    STRUCTURE_OPS: Tuple[str, ...] = ("add", "delete", "reverse")

    def __init__(self, n_nodes: int, max_intervention_size: int):
        self.n_nodes = n_nodes
        self.max_intervention_size = max_intervention_size

        self._intervention_masks = self._build_intervention_masks()
        self._structure_actions = self._build_structure_actions()

        self._actions: List[DecodedAction] = [
            DecodedAction(kind="intervene", payload=mask) for mask in self._intervention_masks
        ] + [
            DecodedAction(kind="structure", payload=spec) for spec in self._structure_actions
        ]

    @property
    def size(self) -> int:
        return len(self._actions)

    def decode(self, action_idx: int) -> DecodedAction:
        return self._actions[action_idx]

    def _build_intervention_masks(self) -> List[np.ndarray]:
        masks: List[np.ndarray] = []
        for s in range(self.max_intervention_size + 1):
            for combo in combinations(range(self.n_nodes), s):
                mask = np.zeros(self.n_nodes, dtype=np.float32)
                if combo:
                    mask[list(combo)] = 1.0
                masks.append(mask)
        return masks

    def _build_structure_actions(self) -> List[Tuple[str, int, int]]:
        acts: List[Tuple[str, int, int]] = []
        for src in range(self.n_nodes):
            for dst in range(self.n_nodes):
                if src == dst:
                    continue
                for op in self.STRUCTURE_OPS:
                    acts.append((op, src, dst))
        return acts

