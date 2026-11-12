"""Baseline capture, attribution, and raw/viewable graph serialization."""
import time
from .runtime import write_json, require_fp32, precision_metadata
from .inspect_graph import inspect_graph


def extract(model, config, prompt, out):
    import torch
    from circuit_tracer import attribute
    from circuit_tracer.graph import Graph
    from circuit_tracer.utils import create_graph_files
    text = prompt['text']
    tokenizer = model.tokenizer
    prefix = tokenizer.encode(text, add_special_tokens=False)
    full = tokenizer.encode(text + prompt['expected_continuation'], add_special_tokens=False)
    if full[:len(prefix)] != prefix or len(full) != len(prefix) + 1:
        raise ValueError('Expected answer is not exactly one continuation token in context')
    answer_id = full[-1]
    input_ids = model.ensure_tokenized(text)
    with torch.no_grad():
        logits, _ = model.get_activations(input_ids)
    last_logits = require_fp32(logits).squeeze(0)[-1]
    values, indices = last_logits.topk(10)
    probs = last_logits.softmax(-1)
    baseline = {'prompt': prompt, 'input_token_ids': input_ids.flatten().tolist(),
                'precision': precision_metadata(), 'answer_id': answer_id, 'answer_token': tokenizer.decode([answer_id]),
                'target_position': int(input_ids.numel() - 1),
                'top_predictions': [{'id': i, 'text': tokenizer.decode([i]), 'logit': v,
                                     'probability': float(probs[i])} for i, v in zip(indices.tolist(), values.tolist())]}
    write_json(out / 'baseline.json', baseline)
    if int(indices[0]) != answer_id:
        raise ValueError('Expected answer is not the top prediction; inspect baseline.json')
    del logits, last_logits, probs
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    settings = config['attribution']
    graph = attribute(prompt=text, model=model,
                      attribution_targets=torch.tensor([answer_id]), batch_size=settings['batch_size'],
                      max_feature_nodes=settings['max_feature_nodes'], offload=settings['offload'], verbose=True)
    elapsed = time.monotonic() - started
    peak = torch.cuda.max_memory_allocated()
    graph.to_pt(str(out / 'graph.pt'))
    del graph
    graph = Graph.from_pt(str(out / 'graph.pt'))
    checks = inspect_graph(graph, answer_id, input_ids)
    if not config.get('export_viewer', True):
        return {'graph_checks': checks, 'extraction_seconds': elapsed, 'peak_extraction_cuda_bytes': peak,
                'raw_graph_bytes': (out / 'graph.pt').stat().st_size}
    visual = config['visualization']
    create_graph_files(graph_or_path=out / 'graph.pt', slug=visual['slug'],
                       output_path=str(out / 'graph_files'), node_threshold=visual['node_threshold'],
                       edge_threshold=visual['edge_threshold'])
    exports = list((out / 'graph_files').rglob('*.json'))
    if not exports:
        raise ValueError('No visualization JSON files were exported')
    for path in exports:
        import json
        json.loads(path.read_text())
    return {'graph_checks': checks, 'extraction_seconds': elapsed, 'peak_extraction_cuda_bytes': peak,
            'raw_graph_bytes': (out / 'graph.pt').stat().st_size,
            'visualization_json_files': [str(p.relative_to(out)) for p in exports],
            'visual_inspection': 'pending human browser inspection'}
