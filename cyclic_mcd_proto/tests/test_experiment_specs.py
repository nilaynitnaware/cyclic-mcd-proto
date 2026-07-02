from __future__ import annotations

import unittest

from cyclic_mcd_proto.experiments.run_covariance_init_adjacency_upper_tri_n5 import build_run_specs


class UpperTriN5LauncherSpecTest(unittest.TestCase):
    def test_n5_upper_tri_launcher_uses_h30_budget(self) -> None:
        specs = build_run_specs(seed=42)
        self.assertEqual(len(specs), 2)

        for spec in specs:
            self.assertEqual(spec["episode_horizon"], 30)
            self.assertEqual(spec["n_steps"], 120)
            self.assertEqual(spec["batch_size"], 480)
            self.assertEqual(spec["total_steps"], 33_408_000)
            self.assertEqual(spec["eval_frequency"], 167_040)
            self.assertEqual(spec["early_stop_patience_steps"], 6_681_600)
            self.assertEqual(spec["early_stop_min_steps"], 6_681_601)
            self.assertEqual(spec["campaign_name"], "covariance_init_adjacency_upper_tri_h30_n5_b480")
            self.assertEqual(spec["condition_name"], "adjacency_covariance_upper_tri_init_n5_h30_k2_b480")


if __name__ == "__main__":
    unittest.main()
