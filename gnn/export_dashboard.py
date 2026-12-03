#!/usr/bin/env python3
"""Export suite/sweep results into JSON files for the results dashboard.

    python gnn/export_dashboard.py --runs <runs_dir> [--old artifacts/gnn-loss-ablation] --out <dir>

Writes ``{rows, meta}`` JSON files (meta carries this script's text, so readers can see how each number was made):

* ``configs.json``: one row per run configuration (mean over finished seeds) plus the attribution baselines and the
  old width-32 loss-ablation model: test / val / train-probe Spearman at the kept epoch, P@10, P@50, FineWeb Spearman.
* ``curves.json``: per-epoch train-probe and validation Spearman for every run, finished or still running (from logs).
* ``families.json``: test Spearman per prompt family for every finished configuration and the baselines.
* ``progress.json``: per experiment group, how many runs are done, running and queued (from the pool queue).
* ``runs.json``: every queued run with its state, epochs so far, best validation Spearman and (when done) test Spearman.
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

FAMS = ['sva', 'ioi', 'facts', 'antonyms', 'multihop']


def group_of(name):
    if name.startswith('sweep_'):
        kind = name.split('_')[1]
        return {'dirgine': 'capacity', 'mlp': 'capacity', 'opt': 'optimisation', 'reg': 'regularisation',
                'pairs16k': 'context', 'k32': 'context', 'long160': 'budget'}.get(kind, 'sweep')
    return name.split('_')[0]


def parse(name):
    m = re.search(r'_d(\d+)', name)
    l = re.search(r'_l(\d+)', name)
    model = 'mlp' if '_mlp' in name else ('dirgine' if 'dirgine' in name or name.startswith('sweep_') else '')
    for k in ('dirgine_in', 'dirgine_out', 'gine_undirected', 'gcn', 'sage', 'gatv2'):
        if name.startswith(f'arch_{k}'):
            model = k
    return model, int(m.group(1)) if m else None, int(l.group(1)) if l else None


def history_rows(path):
    rows = []
    for line in path.read_text(errors='replace').splitlines():
        if line.startswith('{"epoch"'):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', type=Path, required=True)
    ap.add_argument('--old', type=Path, default=None, help='loss-ablation dir with dirgine_lam0.9_seed*.json')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    now = time.strftime('%Y-%m-%d %H:%M %Z')
    code = Path(__file__).read_text()

    finished = {}
    for f in sorted(args.runs.glob('*__seed*.json')):
        name, seed = re.match(r'(.*)__seed(\d+)$', f.stem).groups()
        finished.setdefault(name, []).append(json.loads(f.read_text()))

    configs, families = [], []
    base = json.loads((args.runs / 'baselines.json').read_text())
    for n, label in (('influence', 'circuit-tracer influence'), ('abs_direct', '|direct effect|'), ('random', 'random')):
        b = base['baselines'][n]
        configs.append({'name': n, 'label': label, 'group': 'baseline', 'model': n, 'width': None, 'depth': None,
                        'seeds': None, 'params': None, 'kept_epoch': None, 'epochs_ran': None, 'train_sp': None,
                        'val_sp': b['val']['all']['spearman'], 'test_sp': b['test']['all']['spearman'], 'test_sp_sd': None,
                        'p10': b['test']['all']['p@10'], 'p50': b['test']['all']['p@50'],
                        'fineweb_sp': b['test_ood']['all']['spearman']})
        families += [{'name': n, 'family': fam, 'test_sp': b['test'][fam]['spearman']} for fam in FAMS]
    if args.old:
        olds = [json.loads(f.read_text()) for f in sorted(args.old.glob('dirgine_lam0.9_seed*.json'))]
        if olds:
            k = [max(r['history'], key=lambda h: h['val_spearman']) for r in olds]
            configs.append({'name': 'old_dirgine_d32_l4', 'label': 'old GINE (width 32, 8 epochs)', 'group': 'reference',
                            'model': 'dirgine', 'width': 32, 'depth': 4, 'seeds': len(olds), 'params': olds[0].get('n_params'),
                            'kept_epoch': float(np.mean([x['epoch'] + 1 for x in k])),
                            'epochs_ran': float(np.mean([len(r['history']) for r in olds])), 'train_sp': None,
                            'val_sp': float(np.mean([x['val_spearman'] for x in k])),
                            'test_sp': float(np.mean([r['test']['all']['spearman'] for r in olds])),
                            'test_sp_sd': float(np.std([r['test']['all']['spearman'] for r in olds])),
                            'p10': float(np.mean([r['test']['all']['p@10'] for r in olds])),
                            'p50': float(np.mean([r['test']['all']['p@50'] for r in olds])),
                            'fineweb_sp': float(np.mean([r['test_ood']['all']['spearman'] for r in olds]))})
            families += [{'name': 'old_dirgine_d32_l4', 'family': fam,
                          'test_sp': float(np.mean([r['test'][fam]['spearman'] for r in olds]))} for fam in FAMS]
    for name, rows in sorted(finished.items()):
        k = [max(r['history'], key=lambda h: h['val_spearman']) for r in rows]
        model, width, depth = parse(name)
        width = width or int(rows[0]['args']['dim'])
        depth = depth or int(rows[0]['args']['layers'])
        configs.append({
            'name': name, 'label': name.removeprefix('sweep_'), 'group': group_of(name), 'model': model or rows[0]['args']['model'],
            'width': width, 'depth': depth, 'seeds': len(rows), 'params': rows[0].get('n_params'),
            'kept_epoch': float(np.mean([x['epoch'] + 1 for x in k])),
            'epochs_ran': float(np.mean([len(r['history']) for r in rows])),
            'train_sp': float(np.mean([x['train_spearman'] for x in k])) if 'train_spearman' in k[0] else None,
            'val_sp': float(np.mean([x['val_spearman'] for x in k])),
            'test_sp': float(np.mean([r['test']['all']['spearman'] for r in rows])),
            'test_sp_sd': float(np.std([r['test']['all']['spearman'] for r in rows])),
            'p10': float(np.mean([r['test']['all']['p@10'] for r in rows])),
            'p50': float(np.mean([r['test']['all']['p@50'] for r in rows])),
            'fineweb_sp': float(np.mean([r['test_ood']['all']['spearman'] for r in rows if r.get('test_ood')])),
        })
        families += [{'name': name, 'family': fam,
                      'test_sp': float(np.mean([r['test'][fam]['spearman'] for r in rows if fam in r['test']]))}
                     for fam in FAMS if any(fam in r['test'] for r in rows)]

    curves = []
    for log in sorted(args.runs.glob('*__seed*.log')):
        name, seed = re.match(r'(.*)__seed(\d+)$', log.stem).groups()
        done = (args.runs / f'{log.stem}.json').exists()
        for h in history_rows(log):
            curves.append({'run': name, 'seed': int(seed), 'epoch': h['epoch'] + 1, 'done': done,
                           'train_sp': h.get('train_spearman'), 'val_sp': h['val_spearman']})

    progress, runs = [], []
    q = args.runs / 'queue_pool.txt'
    if q.exists():
        nxt0 = int((args.runs / 'queue_pool.next').read_text())
        qlines = q.read_text().splitlines()
        last = {re.search(r'--out (\S+)\.json', l).group(1): i for i, l in enumerate(qlines)}  # a requeued run: its last line wins
        for i, line in enumerate(qlines):
            if last[re.search(r'--out (\S+)\.json', line).group(1)] != i:
                continue
            out = Path(re.search(r'--out (\S+)\.json', line).group(1))
            m = re.match(r'(.*)__seed(\d+)$', out.name)
            if not m:
                continue
            name, seed = m.group(1), int(m.group(2))
            state = 'done' if out.with_suffix('.json').exists() else ('running' if i < nxt0 else 'queued')
            hist = history_rows(out.with_suffix('.log')) if state == 'running' and out.with_suffix('.log').exists() else []
            res = json.loads(out.with_suffix('.json').read_text()) if state == 'done' else None
            runs.append({'run': f'{name}__seed{seed}', 'name': name, 'seed': seed, 'group': group_of(name), 'state': state,
                         'epoch': len(hist) if hist else (len(res['history']) if res else 0),
                         'best_val': max((h['val_spearman'] for h in hist), default=None) if hist else (res['best_val_spearman'] if res else None),
                         'test_sp': res['test']['all']['spearman'] if res else None})
        lines = q.read_text().splitlines()
        nxt = int((args.runs / 'queue_pool.next').read_text())
        counts = {}
        lastp = {re.search(r'--out (\S+)\.json', l).group(1): i for i, l in enumerate(lines)}
        for i, line in enumerate(lines):
            out = re.search(r'--out (\S+)\.json', line).group(1)
            if lastp[out] != i:
                continue
            name = re.sub(r'__seed\d+$', '', Path(out).name)
            g = 'baseline' if name == 'baselines' else group_of(name)
            state = 'done' if Path(out + '.json').exists() else ('running' if i < nxt else 'queued')
            counts.setdefault(g, {'done': 0, 'running': 0, 'queued': 0})[state] += 1
        order = ['baseline', 'capacity', 'optimisation', 'regularisation', 'context', 'budget', 'arch', 'feat',
                 'curve', 'lofo', 'only']
        progress = [{'group': g, **counts[g]} for g in order if g in counts]

    meta = [{'label': 'export_dashboard.py', 'value': code, 'type': 'code', 'lang': 'python'},
            {'label': 'Input', 'value': f'{args.runs} (train.py results JSON and logs)'}, {'label': 'Exported', 'value': now}]
    for fname, rows in (('configs', configs), ('curves', curves), ('families', families), ('progress', progress),
                        ('runs', runs)):
        (args.out / f'{fname}.json').write_text(json.dumps({'rows': rows, 'meta': meta}, allow_nan=False))
        print(fname, len(rows))


if __name__ == '__main__':
    main()
