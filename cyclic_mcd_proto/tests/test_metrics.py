from __future__ import annotations

import math
import unittest

import numpy as np

from cyclic_mcd_proto.metrics import graph_metrics_from_matrices
from cyclic_mcd_proto.runtime.eval_torch import _action_count_metrics


class GraphMetricsTest(unittest.TestCase):
    def test_graph_metrics_from_matrices_handcrafted_case(self) -> None:
        tau = 0.5
        true_beta = np.array(
            [
                [0.0, 0.9, 0.0],
                [0.0, 0.0, 0.7],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        score_matrix = np.array(
            [
                [0.0, 0.9, 0.1],
                [0.2, 0.0, 0.2],
                [0.1, 0.8, 0.0],
            ],
            dtype=np.float32,
        )

        metrics = graph_metrics_from_matrices(score_matrix=score_matrix, true_beta=true_beta, tau=tau)

        self.assertEqual(metrics["d_shd"], 2.0)
        self.assertTrue(math.isclose(metrics["normalized_d_shd"], 2.0 / 6.0))
        self.assertTrue(math.isclose(metrics["precision"], 0.5))
        self.assertTrue(math.isclose(metrics["recall"], 0.5))
        self.assertTrue(math.isclose(metrics["f1"], 0.5))
        self.assertGreaterEqual(metrics["auroc"], 0.0)
        self.assertLessEqual(metrics["auroc"], 1.0)
        self.assertGreaterEqual(metrics["auprc"], 0.0)
        self.assertLessEqual(metrics["auprc"], 1.0)

    def test_action_count_metrics_splits_intervention_and_structure_actions(self) -> None:
        actions = np.array(
            [
                [0, 16],
                [3, 17],
                [15, 18],
                [16, 19],
            ],
            dtype=np.int64,
        )

        metrics = _action_count_metrics(actions=actions, n_intervention_actions=16)

        self.assertEqual(metrics[0]["intervention_action_count"], 3.0)
        self.assertEqual(metrics[0]["structure_action_count"], 1.0)
        self.assertEqual(metrics[1]["intervention_action_count"], 0.0)
        self.assertEqual(metrics[1]["structure_action_count"], 4.0)


if __name__ == "__main__":
    unittest.main()
