"""Models that score every node of an attribution graph.

DirGINE: the directed, edge-aware GINE of the project proposal (after Rossi et al., 2023, "Edge Directionality
Improves Learning on Heterophilic Graphs"). Each layer combines a node's own state with two separately
parameterised aggregates, one over its incoming edges (upstream: what feeds it) and one over its outgoing
edges (downstream: what it feeds, and through them the output):

    h_v' = LayerNorm(h_v + MLP((1 + eps) h_v + a * sum_{u -> v} phi_in(h_u, e_uv)
                                             + (1 - a) * sum_{v -> w} phi_out(h_w, e_vw)))
    phi(h, e) = ReLU(h + W e)          (GINE message)

``a`` is learned (sigmoid of a scalar). NodeMLP has the same encoder, depth, residuals and head but no
messages, so the comparison isolates what the edges contribute.
"""
import torch
from torch import nn


def mlp(dim):
    return nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))


class DirGINELayer(nn.Module):
    def __init__(self, dim, edge_dim):
        super().__init__()
        self.edge_in = nn.Linear(edge_dim, dim)
        self.edge_out = nn.Linear(edge_dim, dim)
        self.update = mlp(dim)
        self.norm = nn.LayerNorm(dim)
        self.eps = nn.Parameter(torch.zeros(1))
        self.mix = nn.Parameter(torch.zeros(1))  # a = sigmoid(mix); starts at 0.5

    def forward(self, h, edge_index, edge_attr):
        src, dst = edge_index
        msg_in = torch.relu(h[src] + self.edge_in(edge_attr))    # upstream u -> v, delivered to v = dst
        msg_out = torch.relu(h[dst] + self.edge_out(edge_attr))  # downstream v -> w, delivered to v = src
        agg_in = torch.zeros_like(h).index_add_(0, dst, msg_in)
        agg_out = torch.zeros_like(h).index_add_(0, src, msg_out)
        a = torch.sigmoid(self.mix)
        return self.norm(h + self.update((1 + self.eps) * h + a * agg_in + (1 - a) * agg_out))


class NodeLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.update = mlp(dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, edge_index=None, edge_attr=None):
        return self.norm(h + self.update(h))


class Scorer(nn.Module):
    """Encoder -> ``layers`` x (DirGINE | node-only) -> linear head; one score per node."""

    def __init__(self, in_dim, edge_dim, dim=64, layers=4, graph=True):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(in_dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.layers = nn.ModuleList(DirGINELayer(dim, edge_dim) if graph else NodeLayer(dim) for _ in range(layers))
        self.head = nn.Linear(dim, 1)

    def forward(self, x, edge_index, edge_attr):
        h = self.encode(x)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
        return self.head(h).squeeze(-1)
