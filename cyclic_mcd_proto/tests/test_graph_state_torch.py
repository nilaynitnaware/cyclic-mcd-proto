from __future__ import annotations

import unittest

import torch

from cyclic_mcd_proto.runtime.graph_state_torch import BatchedAdjacencyGraphState


class BatchedAdjacencyGraphStateTest(unittest.TestCase):
    def test_add_delete_reverse(self) -> None:
        state = BatchedAdjacencyGraphState(
            n_nodes=4,
            batch_size=2,
            edge_add_value=0.25,
            beta_clip_value=2.0,
            device="cpu",
        )

        success = state.apply_structure_per_env(
            op_codes=torch.tensor([state.OP_ADD, state.OP_ADD], dtype=torch.long),
            src=torch.tensor([0, 2], dtype=torch.long),
            dst=torch.tensor([1, 3], dtype=torch.long),
        )
        self.assertTrue(bool(success[0].item()))
        self.assertTrue(bool(success[1].item()))
        self.assertEqual(state.beta_hat[0, 0, 1].item(), 1.0)
        self.assertEqual(state.beta_hat[1, 2, 3].item(), 1.0)

        success = state.apply_structure_per_env(
            op_codes=torch.tensor([state.OP_REVERSE, state.OP_DELETE], dtype=torch.long),
            src=torch.tensor([0, 2], dtype=torch.long),
            dst=torch.tensor([1, 3], dtype=torch.long),
        )
        self.assertTrue(bool(success[0].item()))
        self.assertTrue(bool(success[1].item()))
        self.assertEqual(state.beta_hat[0, 0, 1].item(), 0.0)
        self.assertEqual(state.beta_hat[0, 1, 0].item(), 1.0)
        self.assertEqual(state.beta_hat[1, 2, 3].item(), 0.0)

        success = state.apply_structure_per_env(
            op_codes=torch.tensor([state.OP_REVERSE, state.OP_ADD], dtype=torch.long),
            src=torch.tensor([3, 1], dtype=torch.long),
            dst=torch.tensor([0, 1], dtype=torch.long),
        )
        self.assertFalse(bool(success[0].item()))
        self.assertFalse(bool(success[1].item()))
        self.assertEqual(state.beta_hat[1, 1, 1].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
