from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from stable_baselines3.common.logger import configure

from cyclic_mcd_proto.callbacks import PeriodicTorchEvalCallback
from cyclic_mcd_proto.config import PrototypeConfig


class _DummyModel:
    def __init__(self, log_dir: str):
        self.logger = configure(log_dir, ["csv"])
        self.num_timesteps = 0
        self.saved_paths: list[str] = []

    def save(self, path: str) -> None:
        self.saved_paths.append(path)


class PeriodicTorchEvalCallbackTest(unittest.TestCase):
    def test_callback_records_single_episode_metric_and_artifact(self) -> None:
        cfg = PrototypeConfig(
            n_nodes=5,
            batch_size_per_context=8,
            episode_horizon=30,
            env_device="cpu",
            graph_state_backend="batched",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            callback = PeriodicTorchEvalCallback(
                cfg=cfg,
                save_dir=tmpdir,
                eval_frequency=10,
                n_eval_episodes=2,
                n_eval_envs=1,
                eval_seed=123,
                early_stop_patience_steps=0,
                early_stop_min_steps=0,
            )
            model = _DummyModel(tmpdir)
            callback.init_callback(model)
            callback._on_training_start()
            callback.locals = {}
            model.num_timesteps = 10

            with (
                patch(
                    "cyclic_mcd_proto.callbacks.evaluate_frozen_policy_torch",
                    return_value=(
                        {
                            "eval_reward_mean": -0.1,
                            "eval_d_shd_mean": 1.0,
                            "eval_normalized_d_shd_mean": 0.2,
                            "eval_precision_mean": 0.3,
                            "eval_recall_mean": 0.4,
                            "eval_f1_mean": 0.5,
                            "eval_auroc_mean": 0.6,
                            "eval_auprc_mean": 0.7,
                            "eval_l1_beta_mean": 0.8,
                            "eval_stability_mean": 0.9,
                            "eval_intervention_actions_mean": 1.0,
                            "eval_structure_actions_mean": 2.0,
                            "n_eval_episodes": 2.0,
                        },
                        {},
                    ),
                ),
                patch(
                    "cyclic_mcd_proto.callbacks.evaluate_single_episode_torch",
                    return_value={
                        "single_episode_d_shd": 2.0,
                        "single_episode_normalized_d_shd": 0.25,
                        "single_episode_reward_terminal": -0.25,
                    },
                ),
            ):
                self.assertTrue(callback.on_step())

            latest_single = Path(tmpdir) / "learning_curve" / "latest_single_episode_metrics.json"
            self.assertTrue(latest_single.exists())
            with open(latest_single, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.assertEqual(payload["timesteps"], 10)
            self.assertAlmostEqual(payload["single_episode_normalized_d_shd"], 0.25)

            per_step_path = Path(tmpdir) / "learning_curve" / "single_episode_eval_step_10.json"
            self.assertTrue(per_step_path.exists())

            latest_eval = Path(tmpdir) / "learning_curve" / "latest_eval_metrics.json"
            with open(latest_eval, "r", encoding="utf-8") as f:
                eval_payload = json.load(f)
            self.assertAlmostEqual(eval_payload["single_episode_normalized_d_shd"], 0.25)


if __name__ == "__main__":
    unittest.main()
