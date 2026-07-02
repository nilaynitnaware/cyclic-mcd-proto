from __future__ import annotations

import unittest

import torch

from cyclic_mcd_proto.config import PrototypeConfig
from cyclic_mcd_proto.correlation_utils import cov_to_corr_torch, make_corr_edge_features_torch
from cyclic_mcd_proto.encoder import GraphStateGNNExtractor
from cyclic_mcd_proto.env import CyclicMetaDiscoveryEnv
from cyclic_mcd_proto.runtime.torch_env_batch import BatchedCyclicMetaDiscoveryTorchEnv


def _base_cfg(**overrides) -> PrototypeConfig:
    defaults = dict(
        n_nodes=4,
        batch_size_per_context=8,
        episode_horizon=5,
        env_device="cpu",
        graph_state_backend="batched",
    )
    defaults.update(overrides)
    cfg = PrototypeConfig(**defaults)
    cfg.validate()
    return cfg


def _node_dim(cfg: PrototypeConfig) -> int:
    return cfg.n_nodes * 4


def _edge_dim(cfg: PrototypeConfig) -> int:
    return cfg.n_nodes * cfg.n_nodes


class ObservationShapeTest(unittest.TestCase):
    def test_initial_belief_mode_controls_nonempty_prior(self) -> None:
        random_env = CyclicMetaDiscoveryEnv(
            config=_base_cfg(initial_belief_mode="random_sem_density", belief_state_type="weighted"),
            seed=5,
        )
        random_env.reset_torch(seed=5)
        self.assertGreater(float(torch.abs(random_env.graph_state.beta_hat).sum().item()), 0.0)

        random_adj_env = CyclicMetaDiscoveryEnv(
            config=_base_cfg(initial_belief_mode="random_sem_density", belief_state_type="adjacency_only"),
            seed=5,
        )
        random_adj_env.reset_torch(seed=5)
        self.assertGreater(float(torch.abs(random_adj_env.graph_state.beta_hat).sum().item()), 0.0)

        empty_env = CyclicMetaDiscoveryEnv(
            config=_base_cfg(initial_belief_mode="empty", belief_state_type="weighted"),
            seed=5,
        )
        empty_env.reset_torch(seed=5)
        self.assertEqual(float(torch.abs(empty_env.graph_state.beta_hat).sum().item()), 0.0)

    def test_covariance_upper_tri_initial_belief_is_upper_triangular(self) -> None:
        single_env = CyclicMetaDiscoveryEnv(
            config=_base_cfg(
                initial_belief_mode="sem_covariance_support_upper_tri",
                belief_state_type="adjacency_only",
            ),
            seed=19,
        )
        single_env.reset_torch(seed=19)
        single_prior = single_env.graph_state.beta_hat
        self.assertEqual(float(torch.diagonal(single_prior).abs().sum().item()), 0.0)
        self.assertEqual(float(torch.tril(single_prior, diagonal=-1).abs().sum().item()), 0.0)

        batched_env = BatchedCyclicMetaDiscoveryTorchEnv(
            config=_base_cfg(
                initial_belief_mode="sem_covariance_support_upper_tri",
                belief_state_type="adjacency_only",
            ),
            n_envs=2,
            seed=19,
        )
        batched_env.reset_torch(seed=19)
        batched_prior = batched_env.graph_state.beta_hat
        self.assertEqual(float(torch.diagonal(batched_prior, dim1=1, dim2=2).abs().sum().item()), 0.0)
        self.assertEqual(float(torch.tril(batched_prior, diagonal=-1).abs().sum().item()), 0.0)

    def test_single_env_observation_shapes_for_all_modes(self) -> None:
        weighted_env = CyclicMetaDiscoveryEnv(
            config=_base_cfg(
                encoder_type="gnn",
                belief_state_type="weighted",
                initial_belief_mode="random_sem_density",
            ),
            seed=7,
        )
        weighted_obs, _ = weighted_env.reset_torch(seed=7)
        self.assertEqual(weighted_obs.shape, (weighted_env.cfg.obs_dim,))

        flat_env = CyclicMetaDiscoveryEnv(
            config=_base_cfg(
                encoder_type="flat",
                belief_state_type="weighted",
                initial_belief_mode="random_sem_density",
            ),
            seed=7,
        )
        flat_obs, _ = flat_env.reset_torch(seed=7)
        self.assertEqual(flat_obs.shape, (flat_env.cfg.obs_dim,))
        self.assertEqual(
            flat_env.cfg.obs_dim,
            4 * flat_env.cfg.n_nodes + 3 * flat_env.cfg.n_nodes * flat_env.cfg.n_nodes + 2,
        )
        flat_env.graph_state.add_edge(0, 1)
        rebuilt_flat = flat_env._build_observation_torch(batch=flat_env.last_batch, t=flat_env.steps)
        node_dim = _node_dim(flat_env.cfg)
        edge_dim = _edge_dim(flat_env.cfg)
        graph_block_flat = rebuilt_flat[node_dim : node_dim + edge_dim]
        expected_flat_graph = flat_env.graph_state.observation_matrix(flat_env.cfg.support_threshold_tau)
        self.assertEqual(
            graph_block_flat.reshape(flat_env.cfg.n_nodes, flat_env.cfg.n_nodes)[0, 1].item(),
            expected_flat_graph[0, 1].item(),
        )

        adj_env = CyclicMetaDiscoveryEnv(config=_base_cfg(encoder_type="gnn", belief_state_type="adjacency_only"), seed=7)
        adj_obs, _ = adj_env.reset_torch(seed=7)
        self.assertEqual(adj_obs.shape, (adj_env.cfg.obs_dim,))
        adj_env.graph_state.add_edge(0, 1)
        rebuilt = adj_env._build_observation_torch(batch=adj_env.last_batch, t=adj_env.steps)
        node_dim = _node_dim(adj_env.cfg)
        edge_dim = _edge_dim(adj_env.cfg)
        graph_block = rebuilt[node_dim : node_dim + edge_dim]
        self.assertEqual(graph_block.reshape(adj_env.cfg.n_nodes, adj_env.cfg.n_nodes)[0, 1].item(), 1.0)
        initial_corr_block = rebuilt[node_dim + edge_dim : node_dim + 2 * edge_dim]
        corr_delta_block = rebuilt[node_dim + 2 * edge_dim : node_dim + 3 * edge_dim]
        initial_corr_matrix = initial_corr_block.reshape(adj_env.cfg.n_nodes, adj_env.cfg.n_nodes)
        corr_delta_matrix = corr_delta_block.reshape(adj_env.cfg.n_nodes, adj_env.cfg.n_nodes)
        expected_cov = adj_env._sample_covariance_torch(adj_env.last_batch)
        expected_raw_corr = cov_to_corr_torch(
            cov=expected_cov,
            eps=adj_env.cfg.init_corr_eps,
            zero_diagonal=False,
        )
        expected_corr = make_corr_edge_features_torch(
            cov=expected_cov,
            eps=adj_env.cfg.init_corr_eps,
            clip_value=adj_env.cfg.obs_corr_clip,
            tiny_threshold=adj_env.cfg.obs_corr_tiny_threshold,
        )
        self.assertTrue(torch.allclose(adj_env.last_raw_cov_torch, expected_cov))
        self.assertTrue(torch.allclose(adj_env.last_raw_corr_torch, expected_raw_corr))
        self.assertTrue(torch.allclose(initial_corr_matrix, adj_env.initial_corr_torch))
        self.assertTrue(torch.allclose(corr_delta_matrix, expected_corr - adj_env.initial_corr_torch))
        self.assertGreater(float(torch.diagonal(adj_env.last_raw_cov_torch).abs().sum().item()), 0.0)
        self.assertGreater(float(torch.diagonal(adj_env.last_raw_corr_torch).abs().sum().item()), 0.0)
        self.assertLessEqual(float(initial_corr_matrix.abs().max().item()), 1.0)
        self.assertEqual(float(torch.diagonal(initial_corr_matrix).abs().sum().item()), 0.0)
        self.assertEqual(float(torch.diagonal(corr_delta_matrix).abs().sum().item()), 0.0)

    def test_batched_env_observation_shapes_for_all_modes(self) -> None:
        weighted_env = BatchedCyclicMetaDiscoveryTorchEnv(
            config=_base_cfg(
                encoder_type="gnn",
                belief_state_type="weighted",
                initial_belief_mode="random_sem_density",
            ),
            n_envs=2,
            seed=11,
        )
        weighted_obs, _ = weighted_env.reset_torch(seed=11)
        self.assertEqual(weighted_obs.shape, (2, weighted_env.cfg.obs_dim))

        flat_env = BatchedCyclicMetaDiscoveryTorchEnv(
            config=_base_cfg(
                encoder_type="flat",
                belief_state_type="weighted",
                initial_belief_mode="random_sem_density",
            ),
            n_envs=2,
            seed=11,
        )
        flat_obs, _ = flat_env.reset_torch(seed=11)
        self.assertEqual(flat_obs.shape, (2, flat_env.cfg.obs_dim))
        flat_env.graph_state.apply_structure_per_env(
            op_codes=torch.tensor([0, 0], dtype=torch.long),
            src=torch.tensor([0, 1], dtype=torch.long),
            dst=torch.tensor([1, 2], dtype=torch.long),
        )
        rebuilt_flat = flat_env._build_observation_torch(batch=flat_env.last_batch, steps=flat_env.steps)
        flat_node_dim = _node_dim(flat_env.cfg)
        flat_edge_dim = _edge_dim(flat_env.cfg)
        flat_graph_block = rebuilt_flat[:, flat_node_dim : flat_node_dim + flat_edge_dim]
        flat_graph_matrix = flat_graph_block.reshape(2, flat_env.cfg.n_nodes, flat_env.cfg.n_nodes)
        expected_flat_graph = flat_env.graph_state.observation_matrix(flat_env.cfg.support_threshold_tau)
        self.assertEqual(flat_graph_matrix[0, 0, 1].item(), expected_flat_graph[0, 0, 1].item())
        self.assertEqual(flat_graph_matrix[1, 1, 2].item(), expected_flat_graph[1, 1, 2].item())
        flat_initial_corr_block = rebuilt_flat[:, flat_node_dim + flat_edge_dim : flat_node_dim + 2 * flat_edge_dim]
        flat_corr_delta_block = rebuilt_flat[:, flat_node_dim + 2 * flat_edge_dim : flat_node_dim + 3 * flat_edge_dim]
        flat_initial_corr_matrix = flat_initial_corr_block.reshape(2, flat_env.cfg.n_nodes, flat_env.cfg.n_nodes)
        flat_corr_delta_matrix = flat_corr_delta_block.reshape(2, flat_env.cfg.n_nodes, flat_env.cfg.n_nodes)
        expected_flat_cov = flat_env._sample_covariance_torch(flat_env.last_batch)
        expected_flat_corr = make_corr_edge_features_torch(
            cov=expected_flat_cov,
            eps=flat_env.cfg.init_corr_eps,
            clip_value=flat_env.cfg.obs_corr_clip,
            tiny_threshold=flat_env.cfg.obs_corr_tiny_threshold,
        )
        self.assertTrue(torch.allclose(flat_initial_corr_matrix, flat_env.initial_corr_torch))
        self.assertTrue(torch.allclose(flat_corr_delta_matrix, expected_flat_corr - flat_env.initial_corr_torch))
        self.assertLessEqual(float(flat_initial_corr_matrix.abs().max().item()), 1.0)
        self.assertEqual(float(torch.diagonal(flat_initial_corr_matrix, dim1=1, dim2=2).abs().sum().item()), 0.0)
        self.assertEqual(float(torch.diagonal(flat_corr_delta_matrix, dim1=1, dim2=2).abs().sum().item()), 0.0)

        adj_env = BatchedCyclicMetaDiscoveryTorchEnv(
            config=_base_cfg(encoder_type="gnn", belief_state_type="adjacency_only"),
            n_envs=2,
            seed=11,
        )
        adj_obs, _ = adj_env.reset_torch(seed=11)
        self.assertEqual(adj_obs.shape, (2, adj_env.cfg.obs_dim))
        adj_env.graph_state.apply_structure_per_env(
            op_codes=torch.tensor([0, 0], dtype=torch.long),
            src=torch.tensor([0, 1], dtype=torch.long),
            dst=torch.tensor([1, 2], dtype=torch.long),
        )
        rebuilt = adj_env._build_observation_torch(batch=adj_env.last_batch, steps=adj_env.steps)
        node_dim = _node_dim(adj_env.cfg)
        edge_dim = _edge_dim(adj_env.cfg)
        graph_block = rebuilt[:, node_dim : node_dim + edge_dim]
        graph_matrix = graph_block.reshape(2, adj_env.cfg.n_nodes, adj_env.cfg.n_nodes)
        self.assertEqual(graph_matrix[0, 0, 1].item(), 1.0)
        self.assertEqual(graph_matrix[1, 1, 2].item(), 1.0)
        initial_corr_block = rebuilt[:, node_dim + edge_dim : node_dim + 2 * edge_dim]
        corr_delta_block = rebuilt[:, node_dim + 2 * edge_dim : node_dim + 3 * edge_dim]
        initial_corr_matrix = initial_corr_block.reshape(2, adj_env.cfg.n_nodes, adj_env.cfg.n_nodes)
        corr_delta_matrix = corr_delta_block.reshape(2, adj_env.cfg.n_nodes, adj_env.cfg.n_nodes)
        expected_cov = adj_env._sample_covariance_torch(adj_env.last_batch)
        expected_raw_corr = cov_to_corr_torch(
            cov=expected_cov,
            eps=adj_env.cfg.init_corr_eps,
            zero_diagonal=False,
        )
        expected_corr = make_corr_edge_features_torch(
            cov=expected_cov,
            eps=adj_env.cfg.init_corr_eps,
            clip_value=adj_env.cfg.obs_corr_clip,
            tiny_threshold=adj_env.cfg.obs_corr_tiny_threshold,
        )
        self.assertTrue(torch.allclose(adj_env.last_raw_cov_torch, expected_cov))
        self.assertTrue(torch.allclose(adj_env.last_raw_corr_torch, expected_raw_corr))
        self.assertTrue(torch.allclose(initial_corr_matrix, adj_env.initial_corr_torch))
        self.assertTrue(torch.allclose(corr_delta_matrix, expected_corr - adj_env.initial_corr_torch))
        self.assertGreater(float(torch.diagonal(adj_env.last_raw_cov_torch, dim1=1, dim2=2).abs().sum().item()), 0.0)
        self.assertGreater(float(torch.diagonal(adj_env.last_raw_corr_torch, dim1=1, dim2=2).abs().sum().item()), 0.0)
        self.assertLessEqual(float(initial_corr_matrix.abs().max().item()), 1.0)
        self.assertEqual(float(torch.diagonal(initial_corr_matrix, dim1=1, dim2=2).abs().sum().item()), 0.0)
        self.assertEqual(float(torch.diagonal(corr_delta_matrix, dim1=1, dim2=2).abs().sum().item()), 0.0)

    def test_observation_correlation_thresholding_preserves_sign_and_zeros_small_values(self) -> None:
        env = CyclicMetaDiscoveryEnv(
            config=_base_cfg(
                belief_state_type="adjacency_only",
                obs_corr_clip=0.5,
                obs_corr_tiny_threshold=0.05,
            ),
            seed=17,
        )
        crafted_cov = torch.tensor(
            [
                [4.0, 0.04, -4.0, 0.0],
                [0.04, 1.0, 0.2, 0.0],
                [-4.0, 0.2, 9.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        corr = make_corr_edge_features_torch(
            cov=crafted_cov,
            eps=env.cfg.init_corr_eps,
            clip_value=env.cfg.obs_corr_clip,
            tiny_threshold=env.cfg.obs_corr_tiny_threshold,
        )
        self.assertEqual(float(corr[0, 1].item()), 0.0)
        self.assertAlmostEqual(float(corr[0, 2].item()), -0.5, places=6)
        self.assertGreater(float(corr[1, 2].item()), 0.0)

    def test_correlation_observation_ignores_legacy_covariance_flag(self) -> None:
        env = CyclicMetaDiscoveryEnv(
            config=_base_cfg(
                belief_state_type="adjacency_only",
                obs_use_corr_instead_of_cov=False,
            ),
            seed=29,
        )
        obs, _ = env.reset_torch(seed=29)
        node_dim = _node_dim(env.cfg)
        edge_dim = _edge_dim(env.cfg)
        initial_corr_block = obs[node_dim + edge_dim : node_dim + 2 * edge_dim]
        corr_delta_block = obs[node_dim + 2 * edge_dim : node_dim + 3 * edge_dim]
        initial_corr_matrix = initial_corr_block.reshape(env.cfg.n_nodes, env.cfg.n_nodes)
        corr_delta_matrix = corr_delta_block.reshape(env.cfg.n_nodes, env.cfg.n_nodes)
        step_corr = make_corr_edge_features_torch(
            cov=env.last_raw_cov_torch,
            eps=env.cfg.init_corr_eps,
            clip_value=env.cfg.obs_corr_clip,
            tiny_threshold=env.cfg.obs_corr_tiny_threshold,
        )

        self.assertGreater(float(torch.diagonal(env.last_raw_cov_torch).abs().sum().item()), 0.0)
        self.assertTrue(torch.allclose(initial_corr_matrix, env.initial_corr_torch))
        self.assertTrue(torch.allclose(corr_delta_matrix, step_corr - env.initial_corr_torch))
        self.assertEqual(float(torch.diagonal(initial_corr_matrix).abs().sum().item()), 0.0)
        self.assertEqual(float(torch.diagonal(corr_delta_matrix).abs().sum().item()), 0.0)

    def test_observation_uses_episode_baseline_and_node_deltas(self) -> None:
        env = CyclicMetaDiscoveryEnv(
            config=_base_cfg(
                belief_state_type="adjacency_only",
                max_intervention_size=1,
                batch_size_per_context=8,
            ),
            seed=29,
        )
        obs, _ = env.reset_torch(seed=29)
        self.assertEqual(env.initial_baseline_batch_size, 2 * env.cfg.batch_size_per_context)
        self.assertEqual(env.last_batch.shape[0], env.cfg.batch_size_per_context)

        node_features = obs[: _node_dim(env.cfg)].reshape(env.cfg.n_nodes, 4)
        step_mean = env.last_batch.mean(dim=0)
        step_std = env.last_batch.std(dim=0, unbiased=False)
        eps = float(env.cfg.init_corr_eps)
        expected_delta_mean = (step_mean - env.initial_mean_torch) / (env.initial_std_torch + eps)
        expected_log_std_ratio = torch.log((step_std + eps) / (env.initial_std_torch + eps))
        self.assertTrue(torch.allclose(node_features[:, 0], expected_delta_mean))
        self.assertTrue(torch.allclose(node_features[:, 1], expected_log_std_ratio))
        self.assertTrue(torch.allclose(node_features[:, 2], torch.zeros(env.cfg.n_nodes)))
        self.assertTrue(torch.allclose(node_features[:, 3], torch.zeros(env.cfg.n_nodes)))

        obs, _, _, _, _ = env.step_torch(1)
        node_features = obs[: _node_dim(env.cfg)].reshape(env.cfg.n_nodes, 4)
        self.assertAlmostEqual(float(node_features[0, 3].item()), 0.5)

    def test_episode_baseline_is_resampled_on_reset(self) -> None:
        env = CyclicMetaDiscoveryEnv(
            config=_base_cfg(
                belief_state_type="adjacency_only",
                batch_size_per_context=8,
            ),
            seed=31,
        )
        env.reset_torch(seed=31)
        first_initial_corr = env.initial_corr_torch.clone()
        env.reset_torch(seed=32)

        self.assertEqual(env.initial_baseline_batch_size, 2 * env.cfg.batch_size_per_context)
        self.assertFalse(torch.allclose(env.initial_corr_torch, first_initial_corr))

    def test_batched_observation_uses_episode_baseline_and_node_deltas(self) -> None:
        env = BatchedCyclicMetaDiscoveryTorchEnv(
            config=_base_cfg(
                belief_state_type="adjacency_only",
                max_intervention_size=1,
                batch_size_per_context=8,
            ),
            n_envs=2,
            seed=33,
        )
        obs, _ = env.reset_torch(seed=33)
        self.assertEqual(env.initial_baseline_batch_size, 2 * env.cfg.batch_size_per_context)
        self.assertEqual(env.last_batch.shape[1], env.cfg.batch_size_per_context)

        node_features = obs[:, : _node_dim(env.cfg)].reshape(env.n_envs, env.cfg.n_nodes, 4)
        step_mean = env.last_batch.mean(dim=1)
        step_std = env.last_batch.std(dim=1, unbiased=False)
        eps = float(env.cfg.init_corr_eps)
        expected_delta_mean = (step_mean - env.initial_mean_torch) / (env.initial_std_torch + eps)
        expected_log_std_ratio = torch.log((step_std + eps) / (env.initial_std_torch + eps))
        self.assertTrue(torch.allclose(node_features[:, :, 0], expected_delta_mean))
        self.assertTrue(torch.allclose(node_features[:, :, 1], expected_log_std_ratio))
        self.assertTrue(torch.allclose(node_features[:, :, 2], torch.zeros(env.n_envs, env.cfg.n_nodes)))
        self.assertTrue(torch.allclose(node_features[:, :, 3], torch.zeros(env.n_envs, env.cfg.n_nodes)))

        obs, _, _, _, _ = env.step_torch(actions=torch.tensor([1, env.codec.n_intervention_actions], dtype=torch.long))
        node_features = obs[:, : _node_dim(env.cfg)].reshape(env.n_envs, env.cfg.n_nodes, 4)
        self.assertAlmostEqual(float(node_features[0, 0, 3].item()), 0.5)
        self.assertAlmostEqual(float(node_features[1, :, 3].sum().item()), 0.0)

    def test_default_context_batch_size_is_256(self) -> None:
        cfg = PrototypeConfig(env_device="cpu")
        self.assertEqual(cfg.batch_size_per_context, 256)

    def test_default_initial_belief_is_corr_topk_adjacency(self) -> None:
        cfg = PrototypeConfig(env_device="cpu")
        self.assertEqual(cfg.belief_state_type, "adjacency_only")
        self.assertEqual(cfg.initial_belief_mode, "sem_corr_topk")
        env = CyclicMetaDiscoveryEnv(config=cfg, seed=61)
        env.reset_torch(seed=61)
        self.assertGreater(float(env.graph_state.beta_hat.sum().item()), 0.0)

    def test_raw_matrices_refresh_after_intervention_step(self) -> None:
        env = CyclicMetaDiscoveryEnv(
            config=_base_cfg(
                belief_state_type="adjacency_only",
                max_intervention_size=1,
            ),
            seed=31,
        )
        env.reset_torch(seed=31)
        initial_cov = env.last_raw_cov_torch.clone()
        initial_corr = env.last_raw_corr_torch.clone()

        env.step_torch(1)

        self.assertFalse(torch.allclose(env.last_raw_cov_torch, initial_cov))
        self.assertFalse(torch.allclose(env.last_raw_corr_torch, initial_corr))
        self.assertGreater(float(torch.diagonal(env.last_raw_cov_torch).abs().sum().item()), 0.0)
        self.assertGreater(float(torch.diagonal(env.last_raw_corr_torch).abs().sum().item()), 0.0)

    def test_batched_raw_matrices_refresh_after_intervention_step(self) -> None:
        env = BatchedCyclicMetaDiscoveryTorchEnv(
            config=_base_cfg(
                belief_state_type="adjacency_only",
                max_intervention_size=1,
            ),
            n_envs=2,
            seed=37,
        )
        env.reset_torch(seed=37)
        initial_cov = env.last_raw_cov_torch.clone()
        initial_corr = env.last_raw_corr_torch.clone()

        structure_action = env.codec.n_intervention_actions
        env.step_torch(actions=torch.tensor([1, structure_action], dtype=torch.long))

        self.assertFalse(torch.allclose(env.last_raw_cov_torch, initial_cov))
        self.assertFalse(torch.allclose(env.last_raw_corr_torch, initial_corr))
        self.assertGreater(float(torch.diagonal(env.last_raw_cov_torch, dim1=1, dim2=2).abs().sum().item()), 0.0)
        self.assertGreater(float(torch.diagonal(env.last_raw_corr_torch, dim1=1, dim2=2).abs().sum().item()), 0.0)

    def test_gnn_extractor_preserves_both_auxiliary_observation_features(self) -> None:
        env = CyclicMetaDiscoveryEnv(config=_base_cfg(encoder_type="gnn", belief_state_type="adjacency_only"), seed=23)
        obs, _ = env.reset_torch(seed=23)
        extractor = GraphStateGNNExtractor(observation_space=env.observation_space, n_nodes=env.cfg.n_nodes)

        features = extractor(obs.unsqueeze(0))

        self.assertEqual(features.shape, (1, extractor.features_dim))
        self.assertEqual(extractor.features_dim, extractor.hidden_dim + 2)
        self.assertAlmostEqual(float(features[0, -2].item()), float(obs[-2].item()))
        self.assertAlmostEqual(float(features[0, -1].item()), float(obs[-1].item()))

    def test_single_env_observation_appends_time_and_intervention_count(self) -> None:
        env = CyclicMetaDiscoveryEnv(
            config=_base_cfg(
                belief_state_type="adjacency_only",
                max_intervention_size=1,
                episode_horizon=5,
            ),
            seed=43,
        )
        obs, _ = env.reset_torch(seed=43)
        self.assertAlmostEqual(float(obs[-2].item()), 0.0)
        self.assertAlmostEqual(float(obs[-1].item()), 0.0)

        obs, _, _, _, _ = env.step_torch(1)
        self.assertAlmostEqual(float(obs[-2].item()), 1.0 / 5.0)
        self.assertAlmostEqual(float(obs[-1].item()), 1.0 / 5.0)

        structure_action = env.codec.n_intervention_actions
        obs, _, _, _, _ = env.step_torch(structure_action)
        self.assertAlmostEqual(float(obs[-2].item()), 2.0 / 5.0)
        self.assertAlmostEqual(float(obs[-1].item()), 1.0 / 5.0)

    def test_batched_env_observation_appends_time_and_intervention_count(self) -> None:
        env = BatchedCyclicMetaDiscoveryTorchEnv(
            config=_base_cfg(
                belief_state_type="adjacency_only",
                max_intervention_size=1,
                episode_horizon=5,
            ),
            n_envs=2,
            seed=47,
        )
        obs, _ = env.reset_torch(seed=47)
        self.assertTrue(torch.allclose(obs[:, -2], torch.zeros(2, dtype=torch.float32)))
        self.assertTrue(torch.allclose(obs[:, -1], torch.zeros(2, dtype=torch.float32)))

        structure_action = env.codec.n_intervention_actions
        obs, _, _, _, _ = env.step_torch(actions=torch.tensor([1, structure_action], dtype=torch.long))
        expected_time = torch.tensor([1.0 / 5.0, 1.0 / 5.0], dtype=torch.float32)
        expected_interventions = torch.tensor([1.0 / 5.0, 0.0], dtype=torch.float32)
        self.assertTrue(torch.allclose(obs[:, -2].cpu(), expected_time))
        self.assertTrue(torch.allclose(obs[:, -1].cpu(), expected_interventions))

    def test_single_env_intervention_reward_is_count_based_for_k1(self) -> None:
        env = CyclicMetaDiscoveryEnv(
            config=_base_cfg(
                belief_state_type="adjacency_only",
                episode_horizon=90,
                max_intervention_size=1,
            ),
            seed=13,
        )
        env.reset_torch(seed=13)
        expected_scale = env.cfg.k1_node_intervention_reward_scale

        _, reward_1, _, _, info_1 = env.step_torch(1)
        self.assertAlmostEqual(reward_1, expected_scale)
        self.assertAlmostEqual(info_1["intervention_reward"], expected_scale)
        self.assertAlmostEqual(info_1["intervention_reward_node_tier"], expected_scale)
        self.assertAlmostEqual(info_1["intervention_reward_total_penalty"], 0.0)
        self.assertEqual(info_1["episode_intervention_count"], 1)
        self.assertEqual(info_1["acted_node_intervention_count"], 1)

        _, reward_2, _, _, info_2 = env.step_torch(1)
        self.assertAlmostEqual(reward_2, 0.0)
        self.assertAlmostEqual(info_2["intervention_reward"], 0.0)
        self.assertAlmostEqual(info_2["intervention_reward_node_tier"], 0.0)
        self.assertAlmostEqual(info_2["intervention_reward_total_penalty"], 0.0)
        self.assertEqual(info_2["episode_intervention_count"], 2)
        self.assertEqual(info_2["acted_node_intervention_count"], 2)

        _, reward_3, _, _, info_3 = env.step_torch(1)
        self.assertAlmostEqual(reward_3, -expected_scale)
        self.assertAlmostEqual(info_3["intervention_reward"], -expected_scale)
        self.assertAlmostEqual(info_3["intervention_reward_node_tier"], -expected_scale)
        self.assertAlmostEqual(info_3["intervention_reward_total_penalty"], 0.0)
        self.assertEqual(info_3["episode_intervention_count"], 3)
        self.assertEqual(info_3["acted_node_intervention_count"], 3)

    def test_batched_env_intervention_reward_is_independent_per_env_for_k1(self) -> None:
        env = BatchedCyclicMetaDiscoveryTorchEnv(
            config=_base_cfg(
                belief_state_type="adjacency_only",
                episode_horizon=90,
                max_intervention_size=1,
            ),
            n_envs=3,
            seed=17,
        )
        env.reset_torch(seed=17)
        env.node_intervention_counts[0, 0] = 0
        env.node_intervention_counts[1, 0] = 1
        env.node_intervention_counts[2, 0] = 2
        env.episode_intervention_count = torch.tensor([0, 1, 2], dtype=torch.long, device=env.steps.device)
        _, rewards, _, _, infos = env.step_torch(actions=torch.tensor([1, 1, 1], dtype=torch.long))
        expected_scale = env.cfg.k1_node_intervention_reward_scale

        self.assertAlmostEqual(float(infos[0]["intervention_reward"]), expected_scale)
        self.assertAlmostEqual(float(infos[1]["intervention_reward"]), 0.0)
        self.assertAlmostEqual(float(infos[2]["intervention_reward"]), -expected_scale)
        self.assertAlmostEqual(float(rewards[0].item()), expected_scale, places=6)
        self.assertAlmostEqual(float(rewards[1].item()), 0.0, places=6)
        self.assertAlmostEqual(float(rewards[2].item()), -expected_scale, places=6)
        self.assertEqual(int(infos[0]["acted_node_intervention_count"]), 1)
        self.assertEqual(int(infos[1]["acted_node_intervention_count"]), 2)
        self.assertEqual(int(infos[2]["acted_node_intervention_count"]), 3)

    def test_single_env_intervention_reward_adds_total_penalty_after_2n(self) -> None:
        env = CyclicMetaDiscoveryEnv(
            config=_base_cfg(
                belief_state_type="adjacency_only",
                episode_horizon=90,
                max_intervention_size=1,
            ),
            seed=23,
        )
        env.reset_torch(seed=23)
        env.episode_intervention_count = 2 * env.cfg.n_nodes
        expected_scale = env.cfg.k1_node_intervention_reward_scale
        expected_penalty = env.cfg.k1_over_budget_intervention_penalty

        _, reward, _, _, info = env.step_torch(1)
        self.assertAlmostEqual(reward, expected_scale + expected_penalty)
        self.assertAlmostEqual(info["intervention_reward"], expected_scale + expected_penalty)
        self.assertAlmostEqual(info["intervention_reward_node_tier"], expected_scale)
        self.assertAlmostEqual(info["intervention_reward_total_penalty"], expected_penalty)
        self.assertEqual(info["episode_intervention_count"], 2 * env.cfg.n_nodes + 1)

        _, reward_later, _, _, info_later = env.step_torch(1)
        self.assertAlmostEqual(reward_later, expected_penalty)
        self.assertAlmostEqual(info_later["intervention_reward_node_tier"], 0.0)
        self.assertAlmostEqual(info_later["intervention_reward_total_penalty"], expected_penalty)

    def test_k1_reward_helpers_scale_for_n10(self) -> None:
        cfg = _base_cfg(
            n_nodes=10,
            episode_horizon=70,
            max_intervention_size=1,
        )
        self.assertAlmostEqual(cfg.k1_node_intervention_reward_scale, 0.01)
        self.assertAlmostEqual(cfg.k1_intervention_reward_for_count(1), 0.01)
        self.assertAlmostEqual(cfg.k1_intervention_reward_for_count(2), 0.0)
        self.assertAlmostEqual(cfg.k1_intervention_reward_for_count(3), -0.01)
        self.assertAlmostEqual(cfg.k1_over_budget_intervention_penalty, -0.02)
        self.assertAlmostEqual(cfg.k1_total_intervention_penalty(20), 0.0)
        self.assertAlmostEqual(cfg.k1_total_intervention_penalty(21), -0.02)
        self.assertAlmostEqual(cfg.resolved_lambda_dshd_progress, 0.1 / 70.0)

    def test_k_gt_one_intervention_reward_uses_old_step_schedule(self) -> None:
        env = CyclicMetaDiscoveryEnv(
            config=_base_cfg(
                belief_state_type="adjacency_only",
                episode_horizon=90,
                max_intervention_size=2,
            ),
            seed=53,
        )
        env.reset_torch(seed=53)
        env.steps = 3

        _, reward, _, _, info = env.step_torch(1)
        expected_reward = env.cfg.intervention_reward_for_step(4)
        self.assertAlmostEqual(reward, expected_reward)
        self.assertAlmostEqual(info["intervention_reward"], expected_reward)
        self.assertAlmostEqual(info["intervention_reward_node_tier"], 0.0)
        self.assertAlmostEqual(info["intervention_reward_total_penalty"], 0.0)

    def test_reset_clears_intervention_reward_counters(self) -> None:
        env = CyclicMetaDiscoveryEnv(
            config=_base_cfg(
                belief_state_type="adjacency_only",
                episode_horizon=90,
                max_intervention_size=1,
            ),
            seed=59,
        )
        env.reset_torch(seed=59)
        _, _, _, _, _ = env.step_torch(1)
        _, _, _, _, _ = env.step_torch(1)
        self.assertEqual(env.episode_intervention_count, 2)
        self.assertEqual(int(env.node_intervention_counts[0].item()), 2)

        env.reset_torch(seed=60)
        self.assertEqual(env.episode_intervention_count, 0)
        self.assertEqual(int(env.node_intervention_counts.sum().item()), 0)

    def test_episode_intervention_value_depends_on_sem_type(self) -> None:
        sem1_env = CyclicMetaDiscoveryEnv(
            config=_base_cfg(sem_type="SEM1"),
            seed=29,
        )
        sem1_env.reset_torch(seed=29)
        self.assertAlmostEqual(sem1_env.episode_intervention_value, 1.1)

        sem2_env = CyclicMetaDiscoveryEnv(
            config=_base_cfg(sem_type="SEM2"),
            seed=31,
        )
        sem2_env.reset_torch(seed=31)
        self.assertAlmostEqual(sem2_env.episode_intervention_value, 0.5)

    def test_batched_episode_intervention_value_depends_on_sem_type(self) -> None:
        sem1_env = BatchedCyclicMetaDiscoveryTorchEnv(
            config=_base_cfg(sem_type="SEM1"),
            n_envs=2,
            seed=33,
        )
        sem1_env.reset_torch(seed=33)
        self.assertAlmostEqual(sem1_env.episode_intervention_value, 1.1)

        sem2_env = BatchedCyclicMetaDiscoveryTorchEnv(
            config=_base_cfg(sem_type="SEM2"),
            n_envs=2,
            seed=35,
        )
        sem2_env.reset_torch(seed=35)
        self.assertAlmostEqual(sem2_env.episode_intervention_value, 0.5)

    def test_structure_action_resets_to_null_intervention_single_env(self) -> None:
        env = CyclicMetaDiscoveryEnv(
            config=_base_cfg(
                belief_state_type="adjacency_only",
                max_intervention_size=1,
                lambda_intervention=0.0,
            ),
            seed=37,
        )
        env.reset_torch(seed=37)

        _, _, _, _, _ = env.step_torch(1)
        self.assertGreater(float(env.current_intervention_mask.sum().item()), 0.0)

        structure_action = env.codec.n_intervention_actions
        obs, _, _, _, _ = env.step_torch(structure_action)
        self.assertEqual(float(env.current_intervention_mask.sum().item()), 0.0)
        self.assertEqual(env.current_intervention_nodes, [])
        node_features = obs[: _node_dim(env.cfg)].reshape(env.cfg.n_nodes, 4)
        self.assertEqual(float(node_features[:, 2].abs().sum().item()), 0.0)

    def test_structure_action_resets_to_null_intervention_batched_env(self) -> None:
        env = BatchedCyclicMetaDiscoveryTorchEnv(
            config=_base_cfg(
                belief_state_type="adjacency_only",
                max_intervention_size=1,
                lambda_intervention=0.0,
            ),
            n_envs=2,
            seed=41,
        )
        env.reset_torch(seed=41)

        _, _, _, _, _ = env.step_torch(actions=torch.tensor([1, 1], dtype=torch.long))
        self.assertTrue(bool((env.current_intervention_mask.sum(dim=1) > 0).all().item()))

        structure_action = env.codec.n_intervention_actions
        obs, _, _, _, _ = env.step_torch(actions=torch.tensor([structure_action, structure_action], dtype=torch.long))
        self.assertEqual(float(env.current_intervention_mask.abs().sum().item()), 0.0)
        node_features = obs[:, : _node_dim(env.cfg)].reshape(env.n_envs, env.cfg.n_nodes, 4)
        self.assertEqual(float(node_features[:, :, 2].abs().sum().item()), 0.0)

    def test_single_env_shd_progress_reward(self) -> None:
        env = CyclicMetaDiscoveryEnv(
            config=_base_cfg(
                belief_state_type="adjacency_only",
                initial_belief_mode="empty",
                max_intervention_size=0,
                lambda_intervention=0.0,
            ),
            seed=29,
        )
        env.reset_torch(seed=29)
        env.beta_true = torch.tensor(
            [
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        env.graph_state.reset()

        add_01 = env.codec.n_intervention_actions
        _, reward, terminated, _, info = env.step_torch(add_01)

        self.assertFalse(terminated)
        expected_progress = env.cfg.resolved_lambda_dshd_progress
        self.assertAlmostEqual(reward, expected_progress, places=6)
        self.assertAlmostEqual(info["reward_progress_shd"], expected_progress, places=6)
        self.assertAlmostEqual(info["d_shd_prev"], 1.0)
        self.assertAlmostEqual(info["d_shd_curr"], 0.0)

    def test_batched_env_shd_progress_reward(self) -> None:
        env = BatchedCyclicMetaDiscoveryTorchEnv(
            config=_base_cfg(
                belief_state_type="adjacency_only",
                initial_belief_mode="empty",
                max_intervention_size=0,
                lambda_intervention=0.0,
            ),
            n_envs=2,
            seed=31,
        )
        env.reset_torch(seed=31)
        env.beta_true = torch.tensor(
            [
                [
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ],
                [
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ],
            ],
            dtype=torch.float32,
            device=env.beta_true.device,
        )
        env.graph_state.reset()

        add_01 = env.codec.n_intervention_actions
        no_op_intervention = 0
        _, rewards, terminated, _, infos = env.step_torch(
            actions=torch.tensor([add_01, no_op_intervention], dtype=torch.long),
        )

        self.assertFalse(bool(terminated[0].item()))
        self.assertFalse(bool(terminated[1].item()))
        expected_progress = env.cfg.resolved_lambda_dshd_progress
        self.assertAlmostEqual(float(rewards[0].item()), expected_progress, places=6)
        self.assertAlmostEqual(float(rewards[1].item()), 0.0, places=6)
        self.assertAlmostEqual(float(infos[0]["reward_progress_shd"]), expected_progress, places=6)
        self.assertAlmostEqual(float(infos[1]["reward_progress_shd"]), 0.0, places=6)

    def test_explicit_lambda_dshd_progress_override_is_preserved(self) -> None:
        cfg = _base_cfg(
            episode_horizon=5,
            lambda_dshd_progress=0.005,
        )
        self.assertAlmostEqual(cfg.resolved_lambda_dshd_progress, 0.005)

    def test_terminal_reward_is_negative_normalized_dshd(self) -> None:
        env = CyclicMetaDiscoveryEnv(
            config=_base_cfg(
                belief_state_type="adjacency_only",
                initial_belief_mode="empty",
                episode_horizon=1,
                max_intervention_size=0,
                lambda_intervention=0.0,
                lambda_dshd_progress=0.0,
                lambda_shd=1.0,
                lambda_beta=0.0,
                lambda_stab=0.0,
                include_terminal_shd_reward=False,
            ),
            seed=37,
        )
        env.reset_torch(seed=37)
        env.beta_true = torch.tensor(
            [
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
        )
        env.graph_state.reset()

        _, reward, terminated, _, info = env.step_torch(0)

        self.assertTrue(terminated)
        self.assertAlmostEqual(reward, -1.0 / 12.0, places=6)
        self.assertAlmostEqual(info["reward_terminal"], -1.0 / 12.0, places=6)
        self.assertAlmostEqual(info["d_shd"], 1.0)
        self.assertAlmostEqual(info["normalized_d_shd"], 1.0 / 12.0, places=6)


if __name__ == "__main__":
    unittest.main()
