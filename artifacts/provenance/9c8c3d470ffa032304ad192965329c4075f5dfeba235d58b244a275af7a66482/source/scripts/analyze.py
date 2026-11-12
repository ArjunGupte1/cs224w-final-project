#!/usr/bin/env python3
"""Analyze one prompt's label table on CPU; never edits source measurements."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ag_pruning.analysis import analyze, join_alignment
from ag_pruning.runtime import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('labels', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--alignment', type=Path, help='Validated alignment directory from collect.py align or knockout collection')
    parser.add_argument('--candidate-count', type=int, help='Default: infer from adjacent summary.json')
    args = parser.parse_args()
    data = args.labels.read_bytes()
    if not data.endswith(b'\n'):
        parser.error('Label file has an unfinished final line; wait for writer completion')
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    count = args.candidate_count
    if count is None:
        summary_path = args.labels.parent/'summary.json'
        if not summary_path.exists():
            parser.error('Provide --candidate-count when no summary.json is available')
        summary = json.loads(summary_path.read_text())
        if summary.get('status') != 'individual_knockouts_validated':
            parser.error('Label run is not successfully completed')
        count = summary['candidate_universe_size']
    alignment_source = None
    if args.alignment:
        metadata_bytes = (args.alignment/'alignment.json').read_bytes()
        scores_bytes = (args.alignment/'margin_scores.jsonl').read_bytes()
        metadata = json.loads(metadata_bytes)
        if metadata.get('scores_sha256') != hashlib.sha256(scores_bytes).hexdigest():
            parser.error('Alignment metadata and score table checksum differ')
        baseline = json.loads((args.labels.parent/'baseline.json').read_text())
        config = json.loads((args.labels.parent/'config.resolved.json').read_text())
        graph_sha = config.get('source_graph_sha256')
        if not graph_sha and config.get('source_graph'):
            graph_sha = hashlib.sha256((Path(config['source_graph'])/'graph.pt').read_bytes()).hexdigest()
        # Full batch collection keeps graph.pt alongside the labels.
        if not graph_sha and (args.labels.parent/'graph.pt').exists():
            graph_sha = hashlib.sha256((args.labels.parent/'graph.pt').read_bytes()).hexdigest()
        if metadata['candidate_count'] != count:
            parser.error('Alignment candidate universe differs from label summary')
        rows = join_alignment(rows,baseline,metadata,[json.loads(l) for l in scores_bytes.splitlines()],graph_sha)
        alignment_source = {'directory':str(args.alignment.resolve()), 'metadata_sha256':hashlib.sha256(metadata_bytes).hexdigest(),
                            'scores_sha256':hashlib.sha256(scores_bytes).hexdigest(), 'definition':metadata['influence_definition']}
    result = analyze(rows, count)
    if alignment_source:
        result['alignment_source'] = alignment_source
    result['source'] = {'labels': str(args.labels.resolve()), 'sha256': hashlib.sha256(data).hexdigest()}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    args.out.mkdir(parents=True, exist_ok=True)
    has_influence = 'circuit_tracer_node_influence' in result['baselines']
    aligned = alignment_source is not None
    columns = 3 if has_influence else 2
    if aligned:
        fig, axes = plt.subplots(2, 3, figsize=(15,8))
        axes = axes.flatten()
        axes[5].set_visible(False)
    else:
        fig, axes = plt.subplots(1, columns, figsize=(5*columns,4))
    x = [p['attribution'] for p in result['points']]
    y = [p['knockout_effect'] for p in result['points']]
    axes[0].scatter(x,y,s=25,alpha=.7)
    axes[0].axhline(0,color='gray',linewidth=.6); axes[0].axvline(0,color='gray',linewidth=.6)
    axes[0].set(xlabel='Signed direct target-logit attribution',ylabel='Signed knockout margin change')
    axes[1].scatter([abs(v) for v in x],[abs(v) for v in y],s=25,alpha=.7)
    axes[1].set(xlabel='Absolute direct target-logit attribution',ylabel='Absolute knockout margin change')
    if has_influence:
        axes[2].scatter([p['influence'] for p in result['points']], [abs(v) for v in y], s=25, alpha=.7)
        axes[2].set(xlabel='Normalized graph node influence', ylabel='Absolute knockout margin change')
    if aligned:
        axes[3].scatter([abs(p['margin_attribution']) for p in result['points']], [abs(v) for v in y],s=25,alpha=.7)
        axes[3].set(xlabel='Absolute margin attribution (aligned)',ylabel='Absolute knockout margin change')
        axes[4].scatter([p['margin_influence'] for p in result['points']], [abs(v) for v in y],s=25,alpha=.7)
        axes[4].set(xlabel='Margin graph influence (aligned objective)',ylabel='Absolute knockout margin change')
    title = 'Margin baselines aligned; target-only references unaligned' if aligned else 'Preliminary: output metrics differ'
    fig.suptitle(f'{title} | {len(rows)}/{count} labeled features')
    fig.tight_layout(); fig.savefig(args.out/'comparison.png',dpi=180); plt.close(fig)
    write_json(args.out/'metrics.json',result)
    names = {'direct_attribution': 'Direct attribution (target only)', 'circuit_tracer_node_influence': 'Circuit-tracer node influence (target only)', 'margin_direct_attribution':'Direct margin attribution', 'circuit_tracer_margin_influence':'Margin-adapted graph influence'}
    lines=['# Attribution versus knockout: preliminary diagnostic','',result['warning'],'',
           f'Coverage: **{len(rows)}/{count}** selected graph features. All reported baselines rank the same labeled nodes.',
           '', '| Baseline | Spearman vs knockout magnitude |', '| --- | ---: |']
    for key, metrics in result['baselines'].items():
        lines.append(f"| {names[key]} | {metrics['spearman_magnitude']} |")
    if not has_influence:
        lines += ['', 'Influence baseline unavailable: labels contain no graph_abs_influence column.']
    lines += ['', '| Baseline | k | Shared top-k nodes | Overlap fraction |','| --- | ---: | ---: | ---: |']
    for key, metrics in result['baselines'].items():
        for row in metrics['topk']:
            lines.append(f"| {names[key]} | {row['k']} | {row.get('overlap_count', 'N/A')} | {row['overlap_fraction'] if row['overlap_fraction'] is not None else 'N/A: insufficient labels'} |")
    if alignment_source:
        lines += ['',alignment_source['definition']]
    lines += ['', 'Direct attribution uses absolute direct edge weight. Knockout importance uses absolute margin change.',
              '', result['influence_definition'], '', result['tie_policy'],
              '', 'Correlation is undefined for constant scores or fewer than two nodes; reported as null.',
              '', 'No GNN is trained or evaluated. These results do not evaluate jointly selected circuits.',
              '', '![Attribution and knockout scatterplots](comparison.png)', '',f"Input SHA256: `{result['source']['sha256']}`."]
    (args.out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(f"Analyzed {len(rows)}/{count} features. Report: {args.out/'REPORT.md'}")

if __name__ == '__main__': main()
