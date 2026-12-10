"""Node scorers beyond the Directed GINE. Every model shares the encoder, residual + LayerNorm blocks and head of
gnn/model.py so that comparisons isolate the message passing.

    model        local messages                                            global
    -----------  --------------------------------------------------------  -----------------------------
    dirgine      gnn/model.py DirGINELayer (in + out GINE, learned mix)     -
    mlp          no messages (node MLP control)                             -
    dirgat       GATv2 over in-edges and over out-edges (edge-aware), mix   -
    dirtrans     TransformerConv over in- and out-edges (edge-aware), mix   -
    dirpna       in/out GINE messages, sum+mean+max+std aggregators          -
    gps          local = DirGINE layer                                      multi-head self-attention over
                                                                            all nodes of each graph (+FFN)
    gps_pna      local = DirPNA layer                                       same
    gps_gat      local = DirGATv2 layer                                     same
    transformer  none                                                       self-attention only (+FFN)

Options: ``jk`` (concatenate every layer's output into the head), ``aux`` (second head for the signed target).
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model import DirGINELayer, NoGraphLayer, mlp  # noqa: E402

MODELS = ['dirgine', 'mlp', 'dirgat', 'dirtrans', 'dirpna', 'gps', 'gps_pna', 'gps_gat', 'transformer']


def scatter_sum(src, index, n):
    return torch.zeros(n, src.shape[1], device=src.device, dtype=src.dtype).index_add_(0, index, src)


class DirAttnLayer(nn.Module):
    """Directed, edge-aware attention: one PyG conv on edges u->v (delivered to v), another on the reversed edges
    (delivered to u), learned mix as in DirGINE, then residual MLP + LayerNorm."""

    def __init__(self, kind, dim, edge_dim, heads=4, dropout=0.0):
        super().__init__()
        from torch_geometric.nn import GATv2Conv, TransformerConv
        if kind == 'gat':
            mk = lambda: GATv2Conv(dim, dim // heads, heads=heads, edge_dim=edge_dim, add_self_loops=False)
        else:
            mk = lambda: TransformerConv(dim, dim // heads, heads=heads, edge_dim=edge_dim, root_weight=False)
        self.conv_in, self.conv_out = mk(), mk()
        self.update = mlp(dim, dropout)
        self.norm = nn.LayerNorm(dim)
        self.mix = nn.Parameter(torch.zeros(1))

    def forward(self, h, edge_index, edge_attr):
        a = torch.sigmoid(self.mix)
        m = a * self.conv_in(h, edge_index, edge_attr) + (1 - a) * self.conv_out(h, edge_index.flip(0), edge_attr)
        return self.norm(h + self.update(h + m))


class DirPNALayer(nn.Module):
    """Directed multi-aggregator: GINE messages over in- and out-edges, each aggregated by sum, mean, max and std
    (degree-aware: log-degree scaler on the sum), projected back to dim."""

    def __init__(self, dim, edge_dim, dropout=0.0):
        super().__init__()
        self.edge_in = nn.Linear(edge_dim, dim)
        self.edge_out = nn.Linear(edge_dim, dim)
        self.proj = nn.Linear(9 * dim, dim)
        self.update = mlp(dim, dropout)
        self.norm = nn.LayerNorm(dim)

    @staticmethod
    def aggs(msg, index, n):
        ones = torch.ones(len(index), 1, device=msg.device, dtype=msg.dtype)
        deg = scatter_sum(ones, index, n)
        s = scatter_sum(msg, index, n)
        mean = s / deg.clamp_min(1)
        sq = scatter_sum(msg * msg, index, n) / deg.clamp_min(1)
        std = (sq - mean * mean).clamp_min(0).add(1e-6).sqrt()
        mx = torch.full((n, msg.shape[1]), -1e4, device=msg.device, dtype=msg.dtype)
        mx = mx.scatter_reduce(0, index[:, None].expand_as(msg), msg, reduce='amax')
        mx = torch.where(deg > 0, mx, torch.zeros_like(mx))
        return [s / torch.log1p(deg).clamp_min(1) * 0.25, mean, mx, std]

    def forward(self, h, edge_index, edge_attr):
        src, dst = edge_index
        n = h.shape[0]
        mi = torch.relu(h[src] + self.edge_in(edge_attr))
        mo = torch.relu(h[dst] + self.edge_out(edge_attr))
        agg = self.proj(torch.cat([h] + self.aggs(mi, dst, n) + self.aggs(mo, src, n), 1))
        return self.norm(h + self.update(agg))


class GlobalAttn(nn.Module):
    """Pre-norm multi-head self-attention over all nodes of each graph (dense, padded), then FFN."""

    def __init__(self, dim, heads=8, dropout=0.0):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.o = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))
        self.dropout = dropout

    def forward(self, h, batch, n_graphs):
        from torch_geometric.utils import to_dense_batch
        x, mask = to_dense_batch(self.norm1(h), batch, batch_size=n_graphs)
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        am = mask[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=am, dropout_p=self.dropout if self.training else 0.0)
        y = self.o(y.transpose(1, 2).reshape(B, N, D))[mask]
        h = h + y
        return h + self.ffn(self.norm2(h))


class Block(nn.Module):
    def __init__(self, model, dim, edge_dim, dropout, heads):
        super().__init__()
        local = {'dirgine': 'gine', 'gps': 'gine', 'dirgat': 'gat', 'gps_gat': 'gat', 'dirtrans': 'trans',
                 'dirpna': 'pna', 'gps_pna': 'pna', 'mlp': 'none', 'transformer': None}[model]
        if local == 'gine':
            self.local = DirGINELayer(dim, edge_dim, 'both', dropout)
        elif local in ('gat', 'trans'):
            self.local = DirAttnLayer(local, dim, edge_dim, 4, dropout)
        elif local == 'pna':
            self.local = DirPNALayer(dim, edge_dim, dropout)
        elif local == 'none':
            self.local = NoGraphLayer(dim, dropout)
        else:
            self.local = None
        self.glob = GlobalAttn(dim, heads, dropout) if model.startswith('gps') or model == 'transformer' else None

    def forward(self, h, edge_index, edge_attr, batch, n_graphs):
        if self.local is not None:
            h = self.local(h, edge_index, edge_attr)
        if self.glob is not None:
            h = self.glob(h, batch, n_graphs)
        return h


class ScorerV2(nn.Module):
    def __init__(self, in_dim, edge_dim, dim=256, layers=4, model='dirgine', dropout=0.0, heads=8, jk=False,
                 aux=False, n_ids=0, id_dim=32):
        super().__init__()
        assert model in MODELS, model
        self.model, self.jk = model, jk
        # optional embedding of the transcoder feature identity (index 0 = unknown / non-feature node)
        self.id_emb = nn.Embedding(n_ids + 1, id_dim) if n_ids else None
        if self.id_emb is not None:
            nn.init.normal_(self.id_emb.weight, std=0.02)
            in_dim = in_dim + id_dim
        self.encode = nn.Sequential(nn.Linear(in_dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList(Block(model, dim, edge_dim, dropout, heads) for _ in range(layers))
        hd = dim * (layers + 1) if jk else dim
        self.head = nn.Linear(hd, 1) if not jk else nn.Sequential(nn.Linear(hd, dim), nn.ReLU(), nn.Linear(dim, 1))
        self.aux_head = nn.Linear(hd, 1) if aux else None

    def forward(self, x, edge_index, edge_attr, batch, n_graphs, return_aux=False, ids=None):
        if self.id_emb is not None:
            x = torch.cat([x, self.id_emb(ids)], 1)
        h = self.encode(x)
        hs = [h]
        for b in self.blocks:
            h = b(h, edge_index, edge_attr, batch, n_graphs)
            hs.append(h)
        z = torch.cat(hs, 1) if self.jk else h
        s = self.head(z).squeeze(-1)
        if return_aux:
            return s, (self.aux_head(z).squeeze(-1) if self.aux_head is not None else None)
        return s
