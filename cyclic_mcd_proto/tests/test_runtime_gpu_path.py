from __future__ import annotations

import unittest

import torch
from sb3_contrib.common.recurrent.type_aliases import RNNStates

from cyclic_mcd_proto.reward import terminal_reward_torch, terminal_reward_torch_batch
from cyclic_mcd_proto.runtime.rollout_buffer_torch import TorchRecurrentRolloutBuffer


class BatchedTerminalRewardTest(unittest.TestCase):
    def test_batched_terminal_reward_matches_single_env(self) -> None:
        state = torch.tensor(
            [
                [
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0, 0.0],
                ],
                [
                    [0.0, 0.0, 1.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                ],
            ],
            dtype=torch.float32,
        )
        score = state.clone()
        beta_true = torch.tensor(
            [
                [
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                ],
                [
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0],
                ],
            ],
            dtype=torch.float32,
        )

        batch_reward, batch_metrics = terminal_reward_torch_batch(
            state_matrix=state,
            score_matrix=score,
            beta_true=beta_true,
            tau=0.1,
            lambda_shd=1.0,
            lambda_beta=0.1,
            lambda_stab=0.1,
            penalize_weights=False,
            include_edge_payload=False,
            include_shd_term=True,
            include_curve_metrics=False,
        )

        for idx in range(state.shape[0]):
            reward_single, metrics_single = terminal_reward_torch(
                state_matrix=state[idx],
                score_matrix=score[idx],
                beta_true=beta_true[idx],
                tau=0.1,
                lambda_shd=1.0,
                lambda_beta=0.1,
                lambda_stab=0.1,
                penalize_weights=False,
                include_edge_payload=False,
                include_shd_term=True,
            )
            self.assertAlmostEqual(float(batch_reward[idx].item()), reward_single, places=6)
            for key in ("d_shd", "normalized_d_shd", "precision", "recall", "f1", "l1_beta", "stability_penalty", "reward_terminal"):
                self.assertAlmostEqual(float(batch_metrics[key][idx].item()), float(metrics_single[key]), places=6)
            self.assertAlmostEqual(
                float(metrics_single["reward_terminal"]),
                -float(metrics_single["normalized_d_shd"]),
                places=6,
            )


class SynchronizedRolloutBufferTest(unittest.TestCase):
    def test_synchronized_minibatches_preserve_all_valid_tokens(self) -> None:
        buffer = TorchRecurrentRolloutBuffer(
            horizon=4,
            n_envs=2,
            obs_dim=3,
            hidden_state_shape=(1, 2, 4),
            device="cpu",
        )
        initial_obs = torch.zeros((2, 3), dtype=torch.float32)
        initial_episode_starts = torch.ones((2,), dtype=torch.float32)
        buffer.reset(initial_obs=initial_obs, initial_episode_starts=initial_episode_starts)

        lstm_states = RNNStates(
            (
                torch.zeros((1, 2, 4), dtype=torch.float32),
                torch.zeros((1, 2, 4), dtype=torch.float32),
            ),
            (
                torch.zeros((1, 2, 4), dtype=torch.float32),
                torch.zeros((1, 2, 4), dtype=torch.float32),
            ),
        )

        actions_per_step = [
            torch.tensor([0, 1], dtype=torch.long),
            torch.tensor([2, 3], dtype=torch.long),
            torch.tensor([4, 5], dtype=torch.long),
            torch.tensor([6, 7], dtype=torch.long),
        ]
        next_episode_starts = [
            torch.tensor([0.0, 0.0], dtype=torch.float32),
            torch.tensor([1.0, 1.0], dtype=torch.float32),
            torch.tensor([0.0, 0.0], dtype=torch.float32),
            torch.tensor([0.0, 0.0], dtype=torch.float32),
        ]

        for step_idx, actions in enumerate(actions_per_step):
            next_obs = torch.full((2, 3), float(step_idx + 1), dtype=torch.float32)
            rewards = torch.full((2,), float(step_idx), dtype=torch.float32)
            dones = torch.zeros((2,), dtype=torch.bool)
            buffer.add_step(
                actions=actions,
                rewards=rewards,
                dones=dones,
                next_obs=next_obs,
                next_episode_starts=next_episode_starts[step_idx],
                values=torch.full((2,), float(step_idx), dtype=torch.float32),
                log_probs=torch.full((2,), -float(step_idx + 1), dtype=torch.float32),
                lstm_states=lstm_states,
            )

        batches = list(buffer.iter_minibatches(batch_size=8))
        self.assertEqual(len(batches), 1)
        batch = batches[0]
        self.assertEqual(int(batch.mask.sum().item()), 8)
        self.assertEqual(tuple(batch.observations.shape), (8, 3))
        self.assertEqual(tuple(batch.lstm_states.pi[0].shape), (1, 4, 4))

        valid_actions = batch.actions[batch.mask].detach().cpu().tolist()
        self.assertEqual(sorted(valid_actions), list(range(8)))


if __name__ == "__main__":
    unittest.main()
