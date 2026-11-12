"""Validate the pinned circuit-tracer graph layout after serialization."""


def inspect_graph(graph, target_id, input_ids):
    import networkx as nx
    import torch
    matrix = graph.adjacency_matrix.cpu()
    selected = graph.selected_features.cpu()
    n_features = len(selected)
    n_tokens = len(graph.input_tokens)
    n_errors = graph.cfg.n_layers * n_tokens
    expected = n_features + n_errors + n_tokens + len(graph.logit_targets)
    if matrix.shape != (expected, expected):
        raise ValueError('Unexpected adjacency dimensions for selected features and context nodes')
    if not torch.isfinite(matrix).all():
        raise ValueError('Nonfinite edge weight')
    if not torch.equal(graph.input_tokens.cpu().flatten(), input_ids.cpu().flatten()):
        raise ValueError('Saved graph input IDs differ from baseline')
    if [t.vocab_idx for t in graph.logit_targets] != [target_id]:
        raise ValueError('Saved graph target differs from validated answer token')
    if n_features == 0 or selected.min() < 0 or selected.max() >= len(graph.active_features):
        raise ValueError('Invalid selected feature indices')
    if len(selected.unique()) != n_features:
        raise ValueError('Duplicate selected feature indices')
    features = graph.active_features[selected].cpu()
    if not ((features[:, 0] >= 0) & (features[:, 0] < graph.cfg.n_layers)).all():
        raise ValueError('Invalid feature layer')
    if not ((features[:, 1] >= 0) & (features[:, 1] < n_tokens)).all():
        raise ValueError('Invalid feature token position')
    # Upstream explicitly defines rows as targets and columns as sources.
    target_rows, source_cols = matrix.nonzero(as_tuple=True)
    topology = nx.DiGraph()
    topology.add_nodes_from(range(expected))
    topology.add_edges_from(zip(source_cols.tolist(), target_rows.tolist()))
    if not nx.is_directed_acyclic_graph(topology):
        raise ValueError('Extracted graph contains a directed cycle')
    if not len(source_cols) or not torch.count_nonzero(matrix[-1]):
        raise ValueError('Graph has no edges into the answer logit')
    return {'selected_feature_nodes': n_features, 'all_active_features': len(graph.active_features),
            'error_nodes': n_errors, 'input_nodes': n_tokens, 'output_nodes': len(graph.logit_targets),
            'total_nodes': expected, 'nonzero_edges': len(source_cols),
            'positive_edges': int((matrix > 0).sum()), 'negative_edges': int((matrix < 0).sum()),
            'acyclic': True, 'edge_orientation': 'adjacency[target, source]',
            'finite_weights': True, 'target_token_id': target_id}
