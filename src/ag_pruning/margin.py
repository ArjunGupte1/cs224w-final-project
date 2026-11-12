"""Fixed-candidate local attribution to the measured, soft-capped logit margin."""
import hashlib
import json
import time
import torch
from .runtime import write_json, require_fp32, precision_metadata
from .knockouts import fixed_competitor, hook_counts


def margin_directions(weights, raw_logits, target, competitor, soft_cap):
    """Jacobian of each returned output logit at the baseline unembed input."""
    if target == competitor:
        raise ValueError('Target and competitor must differ')
    if soft_cap < 0:
        raise ValueError('Invalid output soft cap')
    derivatives = torch.ones(2, device=weights.device, dtype=weights.dtype)
    if soft_cap:
        selected = raw_logits[[target, competitor]].to(weights.device)
        derivatives = (1 - (selected / soft_cap).tanh().square()).to(weights.dtype)
    target_vec = weights[:, target] * derivatives[0]
    competitor_vec = weights[:, competitor] * derivatives[1]
    return torch.stack([target_vec, competitor_vec, target_vec - competitor_vec])


def margin_adjacency(adjacency, target_row, competitor_row):
    """Preserve candidate graph; cancel signed output contributions before abs."""
    if target_row.shape != adjacency[-1, :-1].shape or competitor_row.shape != target_row.shape:
        raise ValueError('Output row/candidate graph dimensions differ')
    result = adjacency.clone().float()
    result[-1] = 0
    result[-1, :-1] = target_row.float() - competitor_row.float()
    return result


def run_alignment(model, graph, saved_baseline, out, source_graph_path):
    from circuit_tracer.attribution.targets import AttributionTargets
    from circuit_tracer.graph import compute_node_influence
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    model.eval()
    inputs = graph.input_tokens.to(model.cfg.device)
    if inputs.flatten().tolist() != saved_baseline['input_token_ids']:
        raise ValueError('Graph/baseline input tokens differ')
    initial_hooks = hook_counts(model)
    ctx = model.setup_attribution(inputs)
    require_fp32(ctx.logits)
    base = ctx.logits.reshape(-1, ctx.logits.shape[-1])[-1].detach().float()
    target = saved_baseline['answer_id']
    competitor = fixed_competitor(base, target)
    if len(graph.logit_targets) != 1 or graph.logit_targets[0].vocab_idx != target:
        raise ValueError('Alignment requires the original single-target graph')
    margin = float(base[target]-base[competitor])
    if int(base.argmax()) != target or margin <= .5:
        raise ValueError('Baseline correctness/margin guard failed')
    baseline_error = max(abs(float(base[p['id']])-p['logit']) for p in saved_baseline['top_predictions'])
    if baseline_error > 1e-4:
        raise ValueError('Saved graph baseline does not reproduce')
    # The final normalized residual is precisely the injection site used upstream.
    with ctx.install_hooks(model):
        residual = model.forward(inputs.expand(4, -1), stop_at_layer=model.cfg.n_layers)
        final = model.ln_final(residual)
        ctx._resid_activations[-1] = final
    with torch.no_grad():
        raw = model.unembed(final[:1, -1:]).reshape(-1)
        cap = float(model.cfg.output_logits_soft_cap)
        reconstructed = cap * (raw / cap).tanh() if cap else raw
        forward_error = float((reconstructed.float() - base).abs().max())
        if forward_error > 1e-4:
            raise ValueError('Unembedding/soft-cap baseline reconstruction failed')
        vectors = margin_directions(model.unembed.W_U, raw, target, competitor, cap)
        reference = AttributionTargets(torch.tensor([target]), ctx.logits[0,-1], model.unembed.W_U, model.tokenizer).logit_vectors.to(vectors.device)
        vectors = torch.cat([vectors, reference], dim=0)
    rows = ctx.compute_batch(layers=torch.full((4,),model.cfg.n_layers),
        positions=torch.full((4,),inputs.numel()-1), inject_values=vectors).detach().float().cpu()
    identities = ctx.activation_matrix.indices().T.cpu().tolist()
    lookup = {tuple(identity): i for i,identity in enumerate(identities)}
    selected = graph.active_features[graph.selected_features].cpu().tolist()
    columns = [lookup[tuple(identity)] for identity in selected]
    live = ctx.activation_matrix.values().detach().cpu()
    for column, ai in zip(columns, graph.selected_features.tolist()):
        if abs(float(live[column])-float(graph.activation_values[ai])) > 1e-4:
            raise ValueError('Selected graph feature activation changed')
    # Context row layout: all live features, then all error and embedding nodes.
    columns += list(range(len(identities), rows.shape[1]))
    rows = rows[:, columns]
    original = graph.adjacency_matrix[-1, :-1].float().cpu()
    if rows.shape[1] != original.numel():
        raise ValueError('Saved graph/context node layout mismatch')
    reference_error = float((rows[3]-original).abs().max())
    if not torch.allclose(rows[3], original, atol=1e-4, rtol=1e-4):
        raise ValueError(f'Original target attribution did not reproduce: {reference_error}')
    difference = rows[0]-rows[1]
    linearity_error = float((rows[2]-difference).abs().max())
    if not torch.allclose(rows[2],difference,atol=1e-4,rtol=1e-4):
        raise ValueError(f'Margin-vector vs signed-row subtraction mismatch: {linearity_error}')
    matrix = margin_adjacency(graph.adjacency_matrix.cpu(),rows[0],rows[1])
    weights = torch.zeros(matrix.shape[0]); weights[-1]=1
    influence = compute_node_influence(matrix,weights)
    scores = []
    for i,(layer,pos,feature) in enumerate(selected):
        scores.append({'node_id':f'{layer}_{feature}_{pos}', 'graph_row':i,
            'layer':layer,'position':pos,'feature_index':feature,
            'graph_direct_margin_attribution':float(difference[i]),
            'graph_margin_abs_influence':float(influence[i])})
    if hook_counts(model) != initial_hooks:
        raise ValueError('Attribution hook state leaked')
    metadata = {'status':'margin_alignment_validated','metric':'returned_target_logit_minus_fixed_competitor_logit',
        'target_id':target,'competitor_id':competitor,'input_token_ids':inputs.flatten().tolist(),
        'baseline_margin':margin,'candidate_count':len(scores),
        'source_graph_sha256':hashlib.sha256(source_graph_path.read_bytes()).hexdigest(),
        'output_soft_cap':cap,'baseline_match_max_error':baseline_error,
        'softcap_reconstruction_max_error':forward_error,'original_output_row_max_error':reference_error,
        'signed_row_linearity_max_error':linearity_error,
        'precision':precision_metadata(), 'row_check_atol':1e-4,'row_check_rtol':1e-4, 'baseline_check_atol':1e-4,
        'influence_definition':'Keep the original internal graph and candidates; replace only the output row by soft-cap-aware target attribution minus competitor attribution, then run compute_node_influence on normalized absolute edges. Signed cancellation occurs before absolute normalization. This is a margin-specific adaptation, not subtraction of two absolute influence scores or the full prune_graph procedure.',
        'scope':'Same output metric; graph remains a local linear approximation with frozen attention/norms. Knockouts recompute the nonlinear original model. Candidates remain target-graph-selected.',
        'seconds':time.monotonic()-start}
    score_bytes = ''.join(json.dumps(score)+'\n' for score in scores).encode()
    temporary = out/'.margin_scores.tmp'
    temporary.write_bytes(score_bytes)
    temporary.replace(out/'margin_scores.jsonl')
    metadata['scores_sha256'] = hashlib.sha256(score_bytes).hexdigest()
    write_json(out/'alignment.json',metadata)
    return metadata
