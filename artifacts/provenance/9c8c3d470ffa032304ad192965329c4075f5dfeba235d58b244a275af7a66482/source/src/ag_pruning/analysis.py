"""Descriptive rankings for one prompt's direct attribution and measured effects."""
import math


def average_ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2
        for i in order[start:end]:
            ranks[i] = rank
        start = end
    return ranks


def spearman(x, y):
    if len(x) != len(y):
        raise ValueError('Ranking lengths differ')
    if len(x) < 2:
        return None
    a, b = average_ranks(x), average_ranks(y)
    ma, mb = sum(a)/len(a), sum(b)/len(b)
    numerator = sum((u-ma)*(v-mb) for u,v in zip(a,b))
    denominator = math.sqrt(sum((u-ma)**2 for u in a)*sum((v-mb)**2 for v in b))
    return numerator/denominator if denominator else None


def analyze(rows, candidate_count, ks=(1, 5, 10, 25, 50)):
    if not rows or len({r['node_id'] for r in rows}) != len(rows):
        raise ValueError('Need nonempty labels with unique node IDs for one prompt')
    if candidate_count < len(rows):
        raise ValueError('Candidate count is smaller than labeled coverage')
    margins = {r['baseline_margin'] for r in rows}
    if len(margins) != 1 or not all(math.isfinite(m) and m > 0 for m in margins):
        raise ValueError('Labels must share one finite positive baseline margin')
    points = []
    for r in rows:
        key = 'graph_direct_target_attribution' if 'graph_direct_target_attribution' in r else 'graph_direct_paris_attribution'
        score, effect = float(r[key]), float(r['raw_margin_change'])
        if not math.isfinite(score) or not math.isfinite(effect):
            raise ValueError('Nonfinite attribution/effect')
        if not math.isclose(r['baseline_margin']-r['intervened_margin'], effect, abs_tol=1e-8):
            raise ValueError('Saved knockout margin and effect disagree')
        points.append({'node_id': r['node_id'], 'graph_row': r.get('graph_row', 0),
                       'attribution': score, 'knockout_effect': effect})
    baselines = {'direct_attribution': compare_ranking(points, [abs(p['attribution']) for p in points], ks)}
    if all('graph_abs_influence' in r for r in rows):
        influence = [float(r['graph_abs_influence']) for r in rows]
        if any(not math.isfinite(v) or v < 0 for v in influence):
            raise ValueError('Graph influence must be finite and nonnegative')
        for point, value in zip(points, influence):
            point['influence'] = value
        baselines['circuit_tracer_node_influence'] = compare_ranking(points, influence, ks)
    elif any('graph_abs_influence' in r for r in rows):
        raise ValueError('Influence must cover the same labeled candidates as direct attribution')
    aligned = all('graph_direct_margin_attribution' in r and 'graph_margin_abs_influence' in r for r in rows)
    if not aligned and any('graph_direct_margin_attribution' in r or 'graph_margin_abs_influence' in r for r in rows):
        raise ValueError('Aligned scores must cover the same labeled candidates')
    if aligned:
        for point,row in zip(points,rows):
            direct, influence = float(row['graph_direct_margin_attribution']), float(row['graph_margin_abs_influence'])
            if not math.isfinite(direct) or not math.isfinite(influence) or influence < 0:
                raise ValueError('Invalid aligned scores')
            point['margin_attribution'], point['margin_influence'] = direct, influence
        baselines['margin_direct_attribution'] = compare_ranking(points,[abs(p['margin_attribution']) for p in points],ks)
        baselines['circuit_tracer_margin_influence'] = compare_ranking(points,[p['margin_influence'] for p in points],ks)
    return {'schema_version': 3, 'baselines': baselines, 'labeled_count': len(points), 'candidate_count': candidate_count,
            'complete_candidate_coverage': len(points) == candidate_count,
            'comparison_status': 'margin_baselines_available' if aligned else 'preliminary_output_metrics_differ',
            'warning': ('Margin baselines and knockouts use the same returned target-minus-fixed-competitor logit metric. Original target-only baselines remain unaligned references. Attribution is a local linear approximation; knockout effects are nonlinear. Candidates and internal edges remain those of the original target-selected graph. ' if aligned else 'Both graph baselines score the target logit; knockouts measure the fixed target-minus-competitor margin. These descriptive results are not a matched-metric benchmark. ') + 'Subset results rank only labeled nodes and may reflect selection bias.',
            'ranking': 'absolute direct target-logit attribution versus absolute signed margin change; magnitude is monotonic with proposed training label for a fixed positive baseline margin',
            'influence_definition': 'circuit-tracer compute_node_influence: absolute adjacency normalized by incoming-edge sums, propagated backward over graph paths. Single output seeded with weight 1; probability weighting would rescale all node scores equally. This is node-influence ranking, not the complete threshold-and-edge prune_graph procedure.',
            'gnn_status': 'not trained; no GNN scores included',
            'tie_policy': 'average ranks for Spearman; graph row then node ID for top-k',
            'points': points}


def compare_ranking(points, scores, ks):
    tie = lambda i: (points[i]['graph_row'], points[i]['node_id'])
    attr_order = sorted(range(len(points)), key=lambda i: (-scores[i], tie(i)))
    ko_order = sorted(range(len(points)), key=lambda i: (-abs(points[i]['knockout_effect']), tie(i)))
    topk = []
    for k in ks:
        if k < 1:
            raise ValueError('k must be positive')
        if k > len(points):
            topk.append({'k': k, 'overlap_fraction': None, 'reason': 'fewer than k labeled candidates'})
            continue
        attr = [points[i]['node_id'] for i in attr_order[:k]]
        ko = [points[i]['node_id'] for i in ko_order[:k]]
        overlap = len(set(attr) & set(ko))
        topk.append({'k': k, 'overlap_count': overlap, 'overlap_fraction': overlap/k,
                     'attribution_top': attr, 'knockout_top': ko})
    return {'spearman_magnitude': spearman(scores, [abs(p['knockout_effect']) for p in points]), 'topk': topk}


def join_alignment(rows, baseline, metadata, scores, source_graph_sha256):
    """Join by stable identity only after validating prompt, metric, and graph."""
    if metadata.get('status') != 'margin_alignment_validated':
        raise ValueError('Alignment has not passed its runtime checks')
    if metadata.get('metric') != 'returned_target_logit_minus_fixed_competitor_logit':
        raise ValueError('Unknown alignment output metric')
    if not source_graph_sha256 or metadata['source_graph_sha256'] != source_graph_sha256:
        raise ValueError('Alignment and label source graphs differ')
    for key in ['input_token_ids', 'competitor_id']:
        if baseline[key] != metadata[key]:
            raise ValueError(f'Alignment and labels differ: {key}')
    if baseline['answer_id'] != metadata['target_id']:
        raise ValueError('Alignment target differs')
    if not math.isclose(baseline['baseline_margin'], metadata['baseline_margin'], abs_tol=1e-4):
        raise ValueError('Alignment baseline margin differs')
    mapping = {s['node_id']: s for s in scores}
    if len(mapping) != len(scores) or len(mapping) != metadata['candidate_count']:
        raise ValueError('Incomplete or duplicate alignment feature scores')
    joined = []
    for row in rows:
        if row['node_id'] not in mapping:
            raise ValueError('Labeled feature missing from alignment')
        score = mapping[row['node_id']]
        for key in ['layer', 'position', 'feature_index', 'graph_row']:
            if row[key] != score[key]:
                raise ValueError('Aligned feature identity differs')
        if not math.isclose(row['baseline_margin'], metadata['baseline_margin'], abs_tol=1e-4):
            raise ValueError('Label row baseline differs from alignment')
        joined.append({**row, 'graph_direct_margin_attribution':score['graph_direct_margin_attribution'],
                       'graph_margin_abs_influence':score['graph_margin_abs_influence']})
    return joined
