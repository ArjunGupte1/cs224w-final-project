#!/usr/bin/env python3
"""Validate an all-kept and a graph-selected joint feature mask."""
import argparse, hashlib, json, os, shutil, socket, subprocess, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ag_pruning.runtime import load_model, read_config, source_manifest, write_json

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, default=ROOT / 'configs/first_knockouts.json')
    args = ap.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        ap.error('Run inside a Slurm GPU allocation')
    import torch
    from circuit_tracer.graph import Graph
    cfg = json.loads(args.config.read_text())
    graph_dir = ROOT / cfg['graph_run_dir']
    saved_cfg = read_config(graph_dir / 'config.resolved.json')
    saved_base = json.loads((graph_dir / 'baseline.json').read_text())
    graph = Graph.from_pt(str(graph_dir / 'graph.pt'))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    out = ROOT / 'artifacts/first-joint-mask' / f'{stamp}-france'
    (out / 'environment').mkdir(parents=True)
    config = {'graph_run_dir': cfg['graph_run_dir'], 'candidate_count': len(graph.selected_features),
              'keep_count': 64, 'ranking': 'descending absolute signed direct edge to Paris output; stable graph-row tie break',
              'intervention': 'zero decoder-direction contribution for selected graph feature nodes omitted from keep set; keep-set activations set to live original values',
              'freeze_attention': False, 'constrained_layers': None,
              'boundary': 'all active features outside the graph selected-feature set remain in the original network; error/input/output nodes are not intervened on; residual errors at masked sites and downstream computation follow circuit-tracer original-model semantics',
              'source_graph_sha256': hashlib.sha256((graph_dir / 'graph.pt').read_bytes()).hexdigest()}
    write_json(out / 'config.resolved.json', config)
    manifest = source_manifest()
    write_json(out / 'environment/source-sha256.json', manifest)
    for rel in manifest:
        dest = out / 'environment/source' / rel
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT / rel, dest)
    (out / 'environment/requirements.freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    write_json(out / 'environment/runtime.json', {'host': socket.gethostname(), 'python': sys.version,
        'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0), 'slurm_job_id': os.environ['SLURM_JOB_ID']})
    model = load_model(saved_cfg, out); model.eval()
    inputs = graph.input_tokens.to(model.cfg.device)
    if inputs.flatten().tolist() != saved_base['input_token_ids']:
        raise ValueError('Input token mismatch')
    answer = saved_base['answer_id']
    if [t.vocab_idx for t in graph.logit_targets] != [answer]: raise ValueError('Target mismatch')
    baseline_raw, acts = model.get_activations(inputs)
    base = baseline_raw.reshape(-1, baseline_raw.shape[-1])[-1].detach().float().cpu(); del baseline_raw
    comp = int(saved_base['competitor_id']); margin = float(base[answer]-base[comp])
    if not torch.isfinite(base).all() or int(base.argmax()) != answer: raise ValueError('Invalid baseline')
    atol = 1e-4; controls = {}
    def compare(label, got):
        err = float((got-base).abs().max()); controls[label] = {'max_abs_logit_error': err, 'atol': atol, 'passed': err <= atol}
        if err > atol: raise ValueError(f'{label} logit mismatch: {err}')
    feats=[]
    for row, ai in enumerate(graph.selected_features.tolist()):
        layer,pos,feat = graph.active_features[ai].tolist(); val=float(acts[layer,pos,feat])
        if val <= 0: raise ValueError(f'Graph candidate unexpectedly inactive at runtime: {layer}_{feat}_{pos}')
        feats.append({'graph_row':row,'active_feature_index':ai,'layer':layer,'position':pos,'feature_index':feat,
                      'node_id':f'{layer}_{feat}_{pos}','activation':val,'direct_paris_edge':float(graph.adjacency_matrix[-1,row])})
    order=sorted(range(len(feats)),key=lambda i:(-abs(feats[i]['direct_paris_edge']),i))
    keep=set(order[:config['keep_count']])
    specs_all=[]; specs_64=[]
    for i,f in enumerate(feats):
        spec=(f['layer'],f['position'],f['feature_index'], f['activation'] if i in keep else 0.0)
        specs_all.append((f['layer'],f['position'],f['feature_index'],f['activation']))
        specs_64.append(spec); f['keep_top64']=i in keep
    write_json(out/'selected_features.json',feats)
    results={}
    for label,specs in [('all_kept',specs_all),('top64_kept',specs_64)]:
        torch.cuda.synchronize(); start=time.monotonic()
        logits,_=model.feature_intervention(inputs,specs,freeze_attention=False,constrained_layers=None,return_activations=False)
        torch.cuda.synchronize(); elapsed=time.monotonic()-start
        vec=logits.reshape(-1,logits.shape[-1])[-1].detach().float().cpu()
        if not torch.isfinite(vec).all(): raise ValueError(f'{label} produced nonfinite logits')
        if label=='all_kept': compare(label,vec)
        results[label]={'target_logit':float(vec[answer]),'competitor_logit':float(vec[comp]),'margin':float(vec[answer]-vec[comp]),
                        'raw_margin_change':float(margin-(vec[answer]-vec[comp])),
                        'retained_margin_ratio':float((vec[answer]-vec[comp])/margin),'seconds':elapsed,
                        'max_abs_logit_difference_from_original':float((vec-base).abs().max())}
        torch.save(vec,out/f'{label}_logits.pt')
    write_json(out/'checks.json',controls)
    summary={'status':'joint_mask_validated' if all(x['passed'] for x in controls.values()) else 'failed',
             'all_checks_passed':all(x['passed'] for x in controls.values()),'baseline_margin':margin,
             'target_id':answer,'competitor_id':comp,'candidate_count':len(feats),'keep_count':len(keep),
             'results':results,'controls':controls,'boundary':config['boundary'],
             'interpretation':'Top64 is an exploratory graph-selected mask; graph ranks Paris-logit edges while faithfulness is measured on the fixed Paris-versus-France margin. This is not full-network feature ablation or proof the displayed graph is a complete circuit.'}
    write_json(out/'summary.json',summary)
    (out/'REPORT.md').write_text('# Joint feature-mask sanity check\n\n'+f"Baseline Paris-versus-France margin: **{margin:.6f}**.\n\n"+
        f"All-kept mask maximum full-logit error: **{controls['all_kept']['max_abs_logit_error']:.8g}** (tolerance {atol:g}).\n\n"+
        f"Top-64 selected mask margin: **{results['top64_kept']['margin']:.6f}**; retained-margin ratio **{results['top64_kept']['retained_margin_ratio']:.6f}**; signed margin change **{results['top64_kept']['raw_margin_change']:+.6f}**.\n\n"+
        config['boundary']+'\n\n'+summary['interpretation']+'\n')
    print(json.dumps({'run_dir':str(out.relative_to(ROOT)),**summary},indent=2),flush=True)
    return 0

if __name__=='__main__':
    try: sys.exit(main())
    except Exception:
        traceback.print_exc(); sys.exit(1)
