"""Feature extractors for the cyclic MCD prototype."""

from __future__ import annotations

from typing import Type

import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from cyclic_mcd_proto.config import PrototypeConfig


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GraphStateGNNExtractor(BaseFeaturesExtractor):
    """GNN extractor for graph-aware observation modes.

    Observation layout:
      [ node_feats(n*4), graph_state(n*n), initial_corr(n*n), corr_delta(n*n), t/H, intervention_count/H ]
    """

    def __init__(
        self,
        observation_space: spaces.Box,
        n_nodes: int,
        hidden_dim: int = 64,
        message_dim: int = 64,
        n_layers: int = 2,
    ):
        self.n_nodes = n_nodes
        self.hidden_dim = hidden_dim
        self.message_dim = message_dim
        self.n_layers = n_layers
        super().__init__(observation_space, hidden_dim + 2)

        self.node_encoder = MLP(in_dim=4, hidden_dim=hidden_dim, out_dim=hidden_dim)
        self.msg_mlps = nn.ModuleList(
            [MLP(in_dim=hidden_dim * 2 + 3, hidden_dim=message_dim, out_dim=message_dim) for _ in range(n_layers)]
        )
        self.upd_mlps = nn.ModuleList(
            [MLP(in_dim=hidden_dim + message_dim, hidden_dim=hidden_dim, out_dim=hidden_dim) for _ in range(n_layers)]
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        batch_size = obs.shape[0]
        n_nodes = self.n_nodes
        node_dim = n_nodes * 4
        edge_dim = n_nodes * n_nodes

        node_flat = obs[:, :node_dim]
        edge_flat = obs[:, node_dim : node_dim + edge_dim]
        initial_corr_flat = obs[:, node_dim + edge_dim : node_dim + 2 * edge_dim]
        corr_delta_flat = obs[:, node_dim + 2 * edge_dim : node_dim + 3 * edge_dim]
        aux_features = obs[:, node_dim + 3 * edge_dim : node_dim + 3 * edge_dim + 2]

        node_feats = node_flat.view(batch_size, n_nodes, 4)
        graph_feats = edge_flat.view(batch_size, n_nodes, n_nodes, 1)
        initial_corr_feats = initial_corr_flat.view(batch_size, n_nodes, n_nodes, 1)
        corr_delta_feats = corr_delta_flat.view(batch_size, n_nodes, n_nodes, 1)
        edge_feats = torch.cat([graph_feats, initial_corr_feats, corr_delta_feats], dim=-1)

        hidden = self.node_encoder(node_feats)
        for msg_mlp, upd_mlp in zip(self.msg_mlps, self.upd_mlps):
            h_sender = hidden.unsqueeze(2).expand(batch_size, n_nodes, n_nodes, self.hidden_dim)
            h_recv = hidden.unsqueeze(1).expand(batch_size, n_nodes, n_nodes, self.hidden_dim)
            msg_input = torch.cat([h_sender, h_recv, edge_feats], dim=-1)
            messages = msg_mlp(msg_input)
            edge_gate = torch.sigmoid(torch.linalg.vector_norm(edge_feats, dim=-1, keepdim=True))
            messages = messages * edge_gate
            hidden = upd_mlp(torch.cat([hidden, messages.sum(dim=1)], dim=-1))

        pooled = hidden.mean(dim=1)
        return torch.cat([pooled, aux_features], dim=-1)


class FlatObservationMLPExtractor(BaseFeaturesExtractor):
    """Flat MLP extractor over the full flattened observation vector."""

    def __init__(
        self,
        observation_space: spaces.Box,
        input_dim: int,
        hidden_dim: int = 128,
    ):
        super().__init__(observation_space, hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


BetaGraphGNNExtractor = GraphStateGNNExtractor


def get_feature_extractor_class(cfg: PrototypeConfig) -> Type[BaseFeaturesExtractor]:
    if cfg.encoder_type == "flat":
        return FlatObservationMLPExtractor
    return GraphStateGNNExtractor


def get_feature_extractor_kwargs(cfg: PrototypeConfig) -> dict:
    if cfg.encoder_type == "flat":
        return {
            "input_dim": cfg.obs_dim,
            "hidden_dim": cfg.flat_hidden_dim,
        }
    return {
        "n_nodes": cfg.n_nodes,
        "hidden_dim": cfg.gnn_hidden_dim,
        "message_dim": cfg.gnn_message_dim,
        "n_layers": cfg.gnn_layers,
    }
