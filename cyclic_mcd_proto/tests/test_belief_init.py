from __future__ import annotations

import unittest

import numpy as np
import torch

from cyclic_mcd_proto.belief_init import (
    corr_topk_pair_count,
    init_adjacency_from_corr_topk_numpy,
    init_adjacency_from_corr_topk_torch,
)
from cyclic_mcd_proto.correlation_utils import make_corr_edge_features_torch


class CorrTopKInitTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cov4 = np.array(
            [
                [1.0, 0.9, 0.8, 0.1],
                [0.9, 1.0, 0.7, 0.2],
                [0.8, 0.7, 1.0, 0.3],
                [0.1, 0.2, 0.3, 1.0],
            ],
            dtype=np.float32,
        )

    def test_corr_topk_pair_count_matches_worked_example(self) -> None:
        self.assertEqual(corr_topk_pair_count(10, 2.0, (0.45, 0.45, 0.10)), 16)

    def test_numpy_corr_topk_prior_has_zero_diag_and_exact_selected_pairs(self) -> None:
        prior = init_adjacency_from_corr_topk_numpy(
            cov=self.cov4,
            expected_density=1.0,
            orientation_probs=(0.45, 0.45, 0.10),
            corr_eps=1e-8,
            rng=np.random.default_rng(7),
        )
        rows, cols = np.triu_indices(4, k=1)
        selected = ((prior[rows, cols] + prior[cols, rows]) > 0.0)

        self.assertEqual(float(np.abs(np.diag(prior)).sum()), 0.0)
        self.assertEqual(int(selected.sum()), corr_topk_pair_count(4, 1.0, (0.45, 0.45, 0.10)))

        selected_pairs = {(int(r), int(c)) for r, c, keep in zip(rows, cols, selected.tolist()) if keep}
        self.assertEqual(selected_pairs, {(0, 1), (0, 2), (1, 2)})
        self.assertTrue(np.all(prior[0, 3] == 0.0 and prior[3, 0] == 0.0))
        self.assertTrue(np.all(prior[1, 3] == 0.0 and prior[3, 1] == 0.0))
        self.assertTrue(np.all(prior[2, 3] == 0.0 and prior[3, 2] == 0.0))

    def test_numpy_corr_topk_is_not_forced_upper_triangular(self) -> None:
        prior = init_adjacency_from_corr_topk_numpy(
            cov=self.cov4,
            expected_density=1.0,
            orientation_probs=(0.0, 1.0, 0.0),
            corr_eps=1e-8,
            rng=np.random.default_rng(5),
        )
        self.assertGreater(float(np.tril(prior, k=-1).sum()), 0.0)
        self.assertEqual(float(np.triu(prior, k=1).sum()), 0.0)

    def test_torch_corr_topk_selected_pairs_have_only_allowed_states(self) -> None:
        cov = torch.tensor(self.cov4, dtype=torch.float32).unsqueeze(0).repeat(32, 1, 1)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(11)
        prior = init_adjacency_from_corr_topk_torch(
            cov=cov,
            expected_density=1.0,
            orientation_probs=(0.45, 0.45, 0.10),
            corr_eps=1e-8,
            generator=generator,
        )

        rows, cols = torch.triu_indices(4, 4, offset=1)
        pair_sums = prior[:, rows, cols] + prior[:, cols, rows]
        selected = pair_sums > 0.0
        self.assertEqual(float(torch.diagonal(prior, dim1=1, dim2=2).abs().sum().item()), 0.0)
        self.assertTrue(bool(torch.all((pair_sums[selected] == 1.0) | (pair_sums[selected] == 2.0)).item()))
        self.assertTrue(bool(torch.all(pair_sums[~selected] == 0.0).item()))

    def test_torch_corr_topk_mean_directed_edge_count_matches_mu_k(self) -> None:
        batch_size = 2000
        cov = torch.eye(10, dtype=torch.float32).unsqueeze(0).repeat(batch_size, 1, 1)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(23)
        probs = (0.45, 0.45, 0.10)
        prior = init_adjacency_from_corr_topk_torch(
            cov=cov,
            expected_density=2.0,
            orientation_probs=probs,
            corr_eps=1e-8,
            generator=generator,
        )
        k = corr_topk_pair_count(10, 2.0, probs)
        mu = probs[0] + probs[1] + 2.0 * probs[2]
        directed_edge_counts = prior.sum(dim=(1, 2)).to(torch.float32)
        self.assertAlmostEqual(float(directed_edge_counts.mean().item()), mu * k, delta=0.15)


class CorrObservationHelperTest(unittest.TestCase):
    def test_corr_edge_features_clip_threshold_and_preserve_sign(self) -> None:
        cov = torch.tensor(
            [
                [4.0, 0.04, -4.0],
                [0.04, 1.0, 0.2],
                [-4.0, 0.2, 9.0],
            ],
            dtype=torch.float32,
        )
        corr = make_corr_edge_features_torch(cov=cov, eps=1e-8, clip_value=0.5, tiny_threshold=0.05)

        self.assertEqual(float(torch.diagonal(corr).abs().sum().item()), 0.0)
        self.assertEqual(float(corr[0, 1].item()), 0.0)
        self.assertAlmostEqual(float(corr[0, 2].item()), -0.5, places=6)
        self.assertGreater(float(corr[1, 2].item()), 0.0)
        self.assertLessEqual(float(corr.abs().max().item()), 0.5)


if __name__ == "__main__":
    unittest.main()
