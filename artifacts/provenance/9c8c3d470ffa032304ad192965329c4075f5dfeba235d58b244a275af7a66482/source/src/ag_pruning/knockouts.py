"""Sample and validate original-model feature decoder knockouts."""
import csv
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from .runtime import write_json, require_fp32, precision_metadata


def effect_record(baseline_margin, intervened_margin, min_margin):
    raw = baseline_margin - intervened_margin
    valid = math.isfinite(baseline_margin) and math.isfinite(intervened_margin) and baseline_margin > min_margin
    normalized = raw / baseline_margin if valid else None
    return {'raw_margin_change': raw, 'normalized_effect': normalized,
            'magnitude_target': math.log1p(abs(normalized)) if valid else None,
            'normalization_valid': valid}


def fixed_competitor(logits, answer_id):
    other = logits.clone()
    other[answer_id] = -torch.inf
    return int(other.argmax())


def decoder_patch(activations, hook, *, position, delta):
    """Independent single-site decoder patch; do not mutate upstream input."""
    if activations.ndim != 3 or activations.shape[0] != 1:
        raise ValueError('Independent patch expects one sequence')
    result = activations.clone()
    result[0, position] += delta
    return result


def choose_features(graph, config):
    from circuit_tracer.graph import compute_node_influence
    weights = torch.zeros(graph.adjacency_matrix.shape[0])
    weights[-1] = 1
    influences = compute_node_influence(graph.adjacency_matrix, weights)
    records = []
    for row, active_idx in enumerate(graph.selected_features.tolist()):
        layer, position, feature = graph.active_features[active_idx].tolist()
        records.append({'graph_row': row, 'active_feature_index': active_idx,
            'node_id': f'{layer}_{feature}_{position}', 'layer': layer, 'position': position,
            'feature_index': feature, 'graph_activation': float(graph.activation_values[active_idx]),
            'graph_direct_target_attribution': float(graph.adjacency_matrix[-1, row]),
            'graph_abs_influence': float(influences[row])})
    if config.get('candidate_mode') == 'all':
        return [{**r, 'selection_reason': 'all_graph_candidates'} for r in records]
    n, top_n = config['sample_size'], config['top_direct_attribution_count']
    if not 0 < top_n <= n <= len(records):
        raise ValueError('Invalid sample sizes')
    ranking = sorted(range(len(records)), key=lambda i: (-abs(records[i]['graph_direct_target_attribution']), i))
    reasons = {i: ['top_abs_direct_target_attribution'] for i in ranking[:top_n]}
    by_id = {r['node_id']: i for i, r in enumerate(records)}
    for node in config['include_node_ids']:
        if node not in by_id:
            raise ValueError(f'Requested node absent from selected graph: {node}')
        reasons.setdefault(by_id[node], []).append('explicit_user_viewed_example')
    if len(reasons) > n:
        raise ValueError('Explicit sample exceeds budget')
    remaining = [i for i in range(len(records)) if i not in reasons]
    rng = np.random.default_rng(config['seed'])
    for i in rng.choice(remaining, size=n - len(reasons), replace=False):
        reasons[int(i)] = ['seeded_random_remaining']
    return [{**records[i], 'selection_reason': ';'.join(reason)} for i, reason in reasons.items()]


def hook_counts(model):
    return {name: (len(h.fwd_hooks), len(h.bwd_hooks)) for name, h in model.hook_dict.items()}


@torch.no_grad()
def run_knockouts(model, graph, saved_baseline, config, out):
    from functools import partial
    if config['freeze_attention'] is not False or config['constrained_layers'] is not None:
        raise ValueError('This protocol requires full nonlinear downstream recomputation')
    if config['repeats_per_feature'] != 2:
        raise ValueError('This protocol requires two repetitions per feature')
    model.eval()
    inputs = graph.input_tokens.to(model.cfg.device)
    if inputs.flatten().tolist() != saved_baseline['input_token_ids']:
        raise ValueError('Graph input IDs mismatch')
    answer = saved_baseline['answer_id']
    if [t.vocab_idx for t in graph.logit_targets] != [answer]:
        raise ValueError('Graph target mismatch')
    initial_hooks = hook_counts(model)
    checks_path = out / 'sanity_checks.json'
    controls = json.loads(checks_path.read_text()) if checks_path.exists() else {}
    final_logits = {}
    validation_count = config.get('validation_count', config['sample_size'])
    diagnostic_logits = config.get('diagnostic_logits', True)
    def timed(call):
        torch.cuda.synchronize()
        start = time.monotonic()
        with torch.no_grad():
            value = call()
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        require_fp32(value)
        last = value.reshape(-1, value.shape[-1])[-1].detach().float().cpu()
        if not torch.isfinite(last).all():
            raise ValueError('Nonfinite logits')
        if hook_counts(model) != initial_hooks:
            raise ValueError('Model hook state leaked across calls')
        return last, elapsed
    def original():
        return model(inputs)
    def intervene(specs):
        logits, _ = model.feature_intervention(inputs, specs, freeze_attention=False,
            constrained_layers=None, return_activations=False)
        return logits
    def compare(name, actual, reference, tolerance):
        error = float((actual - reference).abs().max())
        controls[name] = {'max_abs_logit_error': error, 'atol': tolerance, 'passed': error <= tolerance}
        write_json(out / 'sanity_checks.json', controls)
        if error > tolerance:
            torch.save({'actual': actual, 'reference': reference}, out / 'failed_comparison.pt')
            raise ValueError(f'{name} failed: max logit error {error} > {tolerance}')
        return error
    with torch.no_grad():
        baseline_raw, activations = model.get_activations(inputs)
    require_fp32(baseline_raw)
    base = baseline_raw.reshape(-1, baseline_raw.shape[-1])[-1].detach().float().cpu()
    del baseline_raw
    if not torch.isfinite(base).all():
        raise ValueError('Nonfinite baseline')
    if hook_counts(model) != initial_hooks:
        raise ValueError('Baseline cache leaked hooks')
    competitor = fixed_competitor(base, answer)
    margin = float(base[answer] - base[competitor])
    top_vals, top_ids = base.topk(min(10, base.numel()))
    baseline = {'precision': precision_metadata(), 'input_token_ids': inputs.flatten().tolist(), 'answer_id': answer,
        'answer_token': model.tokenizer.decode([answer]), 'competitor_id': competitor,
        'competitor_token': model.tokenizer.decode([competitor]), 'baseline_margin': margin,
        'target_position': int(inputs.numel() - 1), 'baseline_target_logit': float(base[answer]),
        'baseline_competitor_logit': float(base[competitor]),
        'top_predictions': [{'id': i, 'text': model.tokenizer.decode([i]), 'logit': v}
                            for i, v in zip(top_ids.tolist(), top_vals.tolist())],
        'freeze_attention': False, 'constrained_layers': None,
        'error_handling': 'preserve current-input original MLP residual error at intervention site; downstream original computation recomputes'}
    write_json(out / 'baseline.json', baseline)
    baseline_path = out / 'baseline_logits.pt'
    if baseline_path.exists() and not torch.equal(torch.load(baseline_path, weights_only=True, map_location='cpu'), base):
        raise ValueError('Resume baseline logits changed')
    torch.save(base, baseline_path)
    final_logits['baseline'] = base
    if int(base.argmax()) != answer or margin <= config['normalization_min_margin']:
        raise ValueError('Baseline correctness/margin guard failed; raw baseline saved')
    saved_errors = [abs(float(base[r['id']]) - r['logit']) for r in saved_baseline['top_predictions']]
    controls['saved_baseline_match'] = {'max_abs_logit_error': max(saved_errors),
        'atol': config['saved_logit_atol'], 'passed': max(saved_errors) <= config['saved_logit_atol']}
    if not controls['saved_baseline_match']['passed']:
        write_json(out / 'sanity_checks.json', controls)
        raise ValueError('Saved baseline logits do not reproduce')
    candidates = choose_features(graph, config)
    for candidate in candidates:
        l, p, f = candidate['layer'], candidate['position'], candidate['feature_index']
        candidate['live_activation'] = float(activations[l, p, f])
        if abs(candidate['live_activation'] - candidate['graph_activation']) > config['within_run_logit_atol']:
            raise ValueError(f'Graph-to-live activation mismatch: {candidate["node_id"]}')
        if candidate['live_activation'] <= 0:
            raise ValueError('Selected feature is not active')
        candidate['token'] = model.tokenizer.decode([int(inputs[p])])
    if config.get('write_selection_file', True):
        write_json(out / 'selected_features.json', candidates)
    atol = config['within_run_logit_atol']
    repeated, _ = timed(original)
    final_logits['baseline_repeat'] = repeated
    compare('baseline_repeat', repeated, base, atol)
    empty, _ = timed(lambda: intervene([]))
    final_logits['empty_intervention'] = empty
    compare('empty_intervention', empty, base, atol)
    probe = candidates[0]
    spec = (probe['layer'], probe['position'], probe['feature_index'], probe['live_activation'])
    unchanged, _ = timed(lambda: intervene([spec]))
    final_logits['set_to_original_activation'] = unchanged
    compare('set_to_original_activation', unchanged, base, atol)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    label_path = out / config.get('labels_filename', 'knockouts.jsonl')
    rows = read_label_rows(label_path)
    allowed = {c['node_id'] for c in candidates}
    if len({r['node_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate saved node labels')
    for row in rows:
        if row['node_id'] not in allowed or row['baseline_margin'] != margin:
            raise ValueError('Saved labels do not match candidate set/baseline')
    done = {r['node_id'] for r in rows}
    if (out / 'final_logits.pt').exists():
        previous_logits = torch.load(out / 'final_logits.pt', weights_only=True, map_location='cpu')
        if not torch.equal(previous_logits['baseline'], base):
            raise ValueError('Resume baseline logits changed')
        final_logits.update(previous_logits)
    for number, candidate in enumerate(candidates):
        if candidate['node_id'] in done:
            continue
        l, p, f = candidate['layer'], candidate['position'], candidate['feature_index']
        specification = [(l, p, f, 0.0)]
        knocked, elapsed = timed(lambda: intervene(specification))
        repeat_error = patch_error = restoration_error = None
        validate = number < validation_count
        if validate:
            repeat, _ = timed(lambda: intervene(specification))
            repeat_error = compare(f'{candidate["node_id"]}:repeat', repeat, knocked, atol)
            decoder = model.transcoders._get_decoder_vectors(l, torch.tensor([f], device=inputs.device))[0]
            delta = -activations[l, p, f] * decoder
            def manual():
                patch = partial(decoder_patch, position=p, delta=delta)
                with model.hooks([(f'blocks.{l}.{model.feature_output_hook}', patch)]):
                    return model(inputs)
            independent, _ = timed(manual)
            patch_error = compare(f'{candidate["node_id"]}:independent_patch', independent, knocked, atol)
            restored, _ = timed(original)
            restoration_error = compare(f'{candidate["node_id"]}:restoration', restored, base, atol)
        intervened_margin = float(knocked[answer] - knocked[competitor])
        row = {**candidate, 'baseline_margin': margin, 'intervened_margin': intervened_margin,
            'intervened_target_logit': float(knocked[answer]), 'intervened_competitor_logit': float(knocked[competitor]),
            **effect_record(margin, intervened_margin, config['normalization_min_margin']),
            'knockout_seconds': elapsed, 'repeat_max_logit_error': repeat_error,
            'independent_patch_max_logit_error': patch_error, 'restoration_max_logit_error': restoration_error,
            'decoder_l2_norm': float(decoder.float().norm()) if validate else None, 'removed_component_l2_norm': float(delta.float().norm()) if validate else None,
            'checks_passed': True if validate else None,
            'validation_status': 'full' if validate else 'primary_only'}
        if validate and row['removed_component_l2_norm'] <= 0:
            raise ValueError('Intervention removed no decoder contribution')
        rows.append(row)
        with label_path.open('a') as handle:
            handle.write(json.dumps(row) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        if validate and diagnostic_logits:
            for name, value in [('knockout', knocked), ('repeat', repeat), ('independent', independent), ('restored', restored)]:
                final_logits[f'{candidate["node_id"]}:{name}'] = value
            torch.save(final_logits, out / 'final_logits.pt')
        print(f'[{number+1}/{len(candidates)}] {candidate["node_id"]}: margin {margin:.6f} -> {intervened_margin:.6f}; change {row["raw_margin_change"]:+.6f}', flush=True)
    restored_final, _ = timed(original)
    compare('final_restoration', restored_final, base, atol)
    duration = time.monotonic() - started
    candidate_order = {c['node_id']: i for i,c in enumerate(candidates)}
    rows.sort(key=lambda r: candidate_order[r['node_id']])
    if config.get('export_csv', True):
        with (out / 'knockouts.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_json(out / 'sanity_checks.json', controls)
    summary = {'status': 'individual_knockouts_validated', 'sample_size': len(rows),
        'fully_validated_features': sum(r.get('validation_status', 'full') == 'full' for r in rows),
        'candidate_universe_size': len(graph.selected_features), 'baseline_margin': margin,
        'target_id': answer, 'competitor_id': competitor, 'all_checks_passed': all(c['passed'] for c in controls.values()),
        'positive_raw_changes': sum(r['raw_margin_change'] > 0 for r in rows),
        'negative_raw_changes': sum(r['raw_margin_change'] < 0 for r in rows),
        'zero_raw_changes': sum(r['raw_margin_change'] == 0 for r in rows),
        'measurement_loop_seconds': duration, 'mean_knockout_seconds': sum(r['knockout_seconds'] for r in rows)/len(rows),
        'peak_measurement_cuda_bytes': torch.cuda.max_memory_allocated(),
        'max_within_run_check_error': max(c['max_abs_logit_error'] for k,c in controls.items() if k != 'saved_baseline_match'),
        'precision': precision_metadata(),
        'joint_circuit_mask': 'not evaluated by this operation; use the joint-mask command',
        'attribution_target_caveat': 'Graph scores attribute the target logit; knockout labels measure the fixed target-versus-competitor margin. Coverage and selection are recorded; no ranking analysis is performed here.'}
    lines = ['# One-prompt knockout validation', '',
        f'Baseline: {baseline["answer_token"]!r} ({answer}) versus {baseline["competitor_token"]!r} ({competitor}); margin **{margin:.6f}**.',
        '', f'{len(rows)} labeled nodes; {summary["fully_validated_features"]} received repeated/independent/restoration checks. All recorded checks passed.', '',
        'Graph score below is the signed direct edge into the target logit. It is not a margin-matched attribution baseline.', '',
        '| Node (layer_feature_position) | Token | Target graph edge | Baseline margin | Knockout margin | Signed change | Normalized effect | log1p magnitude |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in rows[:config.get('report_rows', len(rows))]:
        token = json.dumps(row['token']).replace('|', '\\|')
        lines.append(f'| {row["node_id"]} | {token} | {row["graph_direct_target_attribution"]:.6f} | {margin:.6f} | {row["intervened_margin"]:.6f} | {row["raw_margin_change"]:+.6f} | {row["normalized_effect"]:+.6f} | {row["magnitude_target"]:.6f} |')
    lines += ['', f'Mean single-knockout forward time: {summary["mean_knockout_seconds"]:.4f}s. Measurement loop including repeats, independent patches, restoration, and disk writes: {duration:.2f}s.',
        '', 'Primary operation: original MLP output minus selected activation times decoder vector; attention and downstream original computation recompute. Current-input reconstruction residual at intervention site preserved.',
        '', 'Checks: baseline and graph activation alignment; baseline repeat; empty and set-to-original no-ops; repeats, independent decoder patch, and restoration on the declared validation sample; hook-state cleanup on all forwards.',
        '', 'Limitations: one prompt; candidate selection and validation coverage recorded in config/summary; FP32 measurements still require numerical sensitivity checks; this operation does not evaluate joint masking or train a model.']
    (out / 'REPORT.md').write_text('\n'.join(lines)+'\n')
    return summary


def read_label_rows(path):
    """Recover committed JSONL records; discard only a torn final append."""
    if not path.exists():
        return []
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    rows = []
    committed = 0
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if i != len(lines)-1 or line.endswith(b'\n'):
                raise ValueError('Corrupt committed label row')
            with path.open('r+b') as handle:
                handle.truncate(committed)
            break
        rows.append(row)
        committed += len(line)
    if rows and data and not data.endswith(b'\n') and committed == len(data):
        with path.open('ab') as handle:
            handle.write(b'\n')
    return rows
