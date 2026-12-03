"""Models that score every node of an attribution graph.

DirGINE: the directed, edge-aware GINE of the project proposal (after Rossi et al., 2023, "Edge Directionality
Improves Learning on Heterophilic Graphs"). Each layer combines a node's own state with two separately
parameterised aggregates, one over its incoming edges (upstream: what feeds it) and one over its outgoing
edges (downstream: what it feeds, and through them the output):

    h_v' = LayerNorm(h_v + MLP((1 + eps) h_v + a * sum_{u -> v} phi_in(h_u, e_uv)
                                             + (1 - a) * sum_{v -> w} phi_out(h_w, e_vw)))
    phi(h, e) = ReLU(h + W e)          (GINE message)

``a`` is learned (sigmoid of a scalar). Every model below shares the encoder, depth, residual + LayerNorm and
linear head, so comparisons isolate the message passing:

    model             messages
    ---------------   -----------------------------------------------------------------
    dirgine           in- and out-edges, separate phi_in / phi_out, learned mix a (default)
    dirgine_in        in-edges only  (a = 1: upstream only)
    dirgine_out       out-edges only (a = 0: downstream only)
    gine_undirected   one shared phi over in- and out-edges (direction thrown away)
    gcn               torch_geometric GCNConv on the undirected graph, unweighted (signed weights break GCN norm)
    sage              GraphSAGE (mean aggregation), undirected, no edge features
    gatv2             GATv2 with edge features, undirected (reverse edges get the same features)
    mlp               NO-GRAPH CONTROL: no messages at all, each node sees only its own features

Two different things are called "MLP" here. ``--model mlp`` is the no-graph control baseline (NoGraphLayer
stack). ``mlp()`` below is just the small Linear-ReLU-Linear block that every layer type, GNN or not, uses as
its update step.
"""
import torch
from torch import nn

MODELS = ['dirgine', 'dirgine_in', 'dirgine_out', 'gine_undirected', 'gcn', 'sage', 'gatv2', 'mlp']


def mlp(dim, dropout=0.0):
    """Linear -> ReLU -> Linear: the update block inside every layer (not the no-graph baseline)."""
    # Dropout only when asked for, so the parameter names match the loss-ablation checkpoints when it is off.
    drop = [nn.Dropout(dropout)] if dropout > 0 else []
    return nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), *drop, nn.Linear(dim, dim))


class DirGINELayer(nn.Module):
    """mode: 'both' (learned mix), 'in', 'out', or 'undirected' (shared message function, plain sum)."""

    def __init__(self, dim, edge_dim, mode='both', dropout=0.0):
        super().__init__()
        self.mode = mode
        self.edge_in = nn.Linear(edge_dim, dim)
        self.edge_out = nn.Linear(edge_dim, dim) if mode in ('both', 'out') else None
        self.update = mlp(dim, dropout)
        self.norm = nn.LayerNorm(dim)
        self.eps = nn.Parameter(torch.zeros(1))
        self.mix = nn.Parameter(torch.zeros(1))  # a = sigmoid(mix); starts at 0.5; used only in mode 'both'

    def forward(self, h, edge_index, edge_attr):
        src, dst = edge_index
        agg = (1 + self.eps) * h
        if self.mode == 'undirected':
            e = self.edge_in(edge_attr)
            agg = agg + torch.zeros_like(h).index_add_(0, dst, torch.relu(h[src] + e)) \
                      + torch.zeros_like(h).index_add_(0, src, torch.relu(h[dst] + e))
        else:
            if self.mode in ('both', 'in'):
                msg_in = torch.relu(h[src] + self.edge_in(edge_attr))    # upstream u -> v, delivered to v = dst
                agg_in = torch.zeros_like(h).index_add_(0, dst, msg_in)
            if self.mode in ('both', 'out'):
                lin = self.edge_out if self.edge_out is not None else self.edge_in
                msg_out = torch.relu(h[dst] + lin(edge_attr))            # downstream v -> w, delivered to v = src
                agg_out = torch.zeros_like(h).index_add_(0, src, msg_out)
            if self.mode == 'both':
                a = torch.sigmoid(self.mix)
                agg = agg + a * agg_in + (1 - a) * agg_out
            elif self.mode == 'in':
                agg = agg + agg_in
            else:
                agg = agg + agg_out
        return self.norm(h + self.update(agg))


class PygLayer(nn.Module):
    """A torch_geometric conv on the undirected graph, wrapped in the same residual + MLP + LayerNorm block."""

    def __init__(self, kind, dim, edge_dim, dropout=0.0):
        super().__init__()
        from torch_geometric.nn import GATv2Conv, GCNConv, SAGEConv
        self.kind = kind
        if kind == 'gcn':
            self.conv = GCNConv(dim, dim)
        elif kind == 'sage':
            self.conv = SAGEConv(dim, dim)
        elif kind == 'gatv2':
            self.conv = GATv2Conv(dim, dim // 4, heads=4, edge_dim=edge_dim)
        else:
            raise ValueError(kind)
        self.update = mlp(dim, dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, edge_index, edge_attr):
        ei = torch.cat([edge_index, edge_index.flip(0)], 1)
        if self.kind == 'gatv2':
            m = self.conv(h, ei, torch.cat([edge_attr, edge_attr], 0))
        else:
            m = self.conv(h, ei)
        return self.norm(h + self.update(torch.relu(m)))


class NoGraphLayer(nn.Module):
    """The no-graph control (``--model mlp``): residual MLP update of each node's own state; edges are ignored."""

    def __init__(self, dim, dropout=0.0):
        super().__init__()
        self.update = mlp(dim, dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, edge_index=None, edge_attr=None):
        return self.norm(h + self.update(h))


NodeLayer = NoGraphLayer  # old name, kept for compatibility


def make_layer(model, dim, edge_dim, dropout):
    if model == 'mlp':
        return NoGraphLayer(dim, dropout)
    if model in ('gcn', 'sage', 'gatv2'):
        return PygLayer(model, dim, edge_dim, dropout)
    mode = {'dirgine': 'both', 'dirgine_in': 'in', 'dirgine_out': 'out', 'gine_undirected': 'undirected'}[model]
    return DirGINELayer(dim, edge_dim, mode, dropout)


class Scorer(nn.Module):
    """Encoder -> ``layers`` x (message-passing layer of ``model``) -> linear head; one score per node."""

    def __init__(self, in_dim, edge_dim, dim=64, layers=4, model='dirgine', dropout=0.0, graph=None):
        super().__init__()
        if graph is not None:  # backward compatibility with the loss-ablation checkpoints
            model = 'dirgine' if graph else 'mlp'
        assert model in MODELS, model
        self.model = model
        self.encode = nn.Sequential(nn.Linear(in_dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.layers = nn.ModuleList(make_layer(model, dim, edge_dim, dropout) for _ in range(layers))
        self.head = nn.Linear(dim, 1)

    def forward(self, x, edge_index, edge_attr):
        h = self.encode(x)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
        return self.head(h).squeeze(-1)
