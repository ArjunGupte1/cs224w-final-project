#!/usr/bin/env python3
"""Build circuit-tracer's interactive attribution-graph viewer for one dataset prompt, annotated with our labels.

Recomputes the attribution graph (same model, transcoders, logit-gap target and 1,000-feature budget as the
dataset), prunes it the usual circuit-tracer way, and additionally forces in every node from three top-k lists:
measured knockout effect (truth), circuit-tracer influence (attribution) and a trained GNN's prediction. Each
feature node's label (the "clerp" shown on hover and in the node list) carries its measured knockout effect and
its rank under the three orderings, e.g. ``KO +0.73 (#3) | GNN #5 | infl #12 [truth, GNN]``.
Hovering a feature in the viewer also shows its top-activating text examples, loaded from the transcoders'
``features/`` folder on Hugging Face.

    python gnn/interactive_graph.py --pid ioi_01459 --raw hub/data --graphs graphs_k16.pt --checkpoint run.pt \
        --out viewer/ [--serve 8032]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from visualize_circuit import load_model, score_all, topk  # noqa: E402

SCAN = 'mwhanna/gemma-scope-2-1b-pt//transcoder_all/width_16k_l0_small_affine'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pid', required=True)
    ap.add_argument('--raw', type=Path, required=True)
    ap.add_argument('--graphs', type=Path, required=True)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--model', default='unsloth/gemma-3-1b-pt')
    ap.add_argument('--transcoders', default='mwhanna/gemma-scope-2-1b-pt/transcoder_all/width_16k_l0_small_affine')
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--node-threshold', type=float, default=0.8)
    ap.add_argument('--edge-threshold', type=float, default=0.98)
    ap.add_argument('--serve', type=int, default=0, help='port to serve the viewer on (0 = just write files)')
    args = ap.parse_args()
    torch.set_num_threads(2)

    from circuit_tracer import ReplacementModel, attribute
    from circuit_tracer.attribution.targets import CustomTarget
    from circuit_tracer.graph import prune_graph
    from circuit_tracer.utils.create_graph_files import create_nodes, create_used_nodes_and_edges, build_model, add_graph_metadata

    d = torch.load(args.raw / f'{args.pid}.pt', map_location='cpu', weights_only=False)
    r = d['record']
    t0 = time.time()
    model = ReplacementModel.from_pretrained(args.model, args.transcoders, dtype=torch.float32, backend='nnsight', device='cpu')
    a, f = int(d['answer_id']), int(d['foil_id'])
    W = model.unembed_weight
    target = CustomTarget(token_str=f"logit({r['answer'].strip()}) - logit({r['foil'].strip()})", prob=1.0,
                          vec=(W[a] - W[f]).detach().float())
    graph = attribute(d['tokens'], model, attribution_targets=[target], max_feature_nodes=len(d['effect']), batch_size=64)
    print(f'attribution {time.time() - t0:.0f}s', flush=True)

    # ---- match this graph's feature nodes to the dataset's labels by (layer, position, feature id)
    feats = graph.active_features[graph.selected_features].tolist()
    key = {tuple(x): i for i, x in enumerate(d['features'].tolist())}
    idx = [key.get(tuple(x)) for x in feats]
    print(f'{sum(i is not None for i in idx)}/{len(idx)} feature nodes match the dataset graph', flush=True)
    blob = torch.load(args.graphs, weights_only=False)
    g = [x for x in blob['graphs'] if x.pid == args.pid]
    gnn_model, norm = load_model(args.checkpoint, blob, 0, 4)
    gnn = score_all(gnn_model, norm, g)[args.pid]
    eff = d['effect'].numpy()
    lists = {'truth': topk(np.abs(eff), args.k), 'attribution': topk(d['influence'].numpy(), args.k), 'GNN': topk(gnn, args.k)}
    rank = {name: {i: n for n, i in enumerate(np.argsort(-v, kind='stable'))}
            for name, v in (('KO', np.abs(eff)), ('GNN', gnn), ('infl', d['influence'].numpy()))}

    # ---- prune as circuit-tracer does, then force in the three top-k lists and their strongest local edges
    node_mask, edge_mask, cum = (x.cpu() for x in prune_graph(graph, args.node_threshold, args.edge_threshold))
    A = graph.adjacency_matrix
    forced = [j for j, i in enumerate(idx) if i is not None and any(i in v for v in lists.values())]
    node_mask[forced] = True
    for j in forced:
        for vec, is_in in ((A[j], True), (A[:, j], False)):
            cand = torch.where(node_mask)[0]
            w = vec[cand].abs()
            for c in cand[w.argsort(descending=True)[:3]].tolist():
                if vec[c] != 0:
                    if is_in:
                        edge_mask[j, c] = True
                    else:
                        edge_mask[c, j] = True
    edge_mask &= node_mask[:, None] & node_mask[None, :]

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    nodes = create_nodes(graph, node_mask, tok, cum)
    for j, i in enumerate(idx):
        if j not in nodes or i is None:
            continue
        tags = [name for name, v in lists.items() if i in v]
        nodes[j].clerp = (f"KO {eff[i]:+.3f} (#{rank['KO'][i] + 1}) | GNN #{rank['GNN'][i] + 1} | infl #{rank['infl'][i] + 1}"
                          + (f" [top-{args.k}: {', '.join(tags)}]" if tags else ''))
    used_nodes, used_edges = create_used_nodes_and_edges(graph, nodes, edge_mask)
    slug = f"{args.pid}-knockout-annotated"
    out = build_model(graph, used_nodes, used_edges, slug, SCAN, args.node_threshold, tok)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f'{slug}.json').write_text(out.model_dump_json(indent=2))
    add_graph_metadata(out.metadata.model_dump(), str(args.out))
    shown = {n.node_id for n in used_nodes}
    print(json.dumps({'slug': slug, 'nodes': len(used_nodes), 'edges': len(used_edges),
                      'forced_shown': sum(1 for j in forced if j in nodes and nodes[j].node_id in shown),
                      'top_lists': {k: [int(i) for i in v] for k, v in lists.items()}}), flush=True)
    if args.serve:
        from circuit_tracer.frontend.local_server import serve
        serve(data_dir=str(args.out), port=args.serve)
        print(f'SERVING http://localhost:{args.serve}/index.html', flush=True)
        while True:
            time.sleep(3600)


if __name__ == '__main__':
    main()
