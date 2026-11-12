"""Exploratory graph-selected joint masks, with original downstream recomputation."""
import torch
import time
from .runtime import write_json, require_fp32, precision_metadata

@torch.no_grad()
def run_joint_mask(model, graph, saved_base, out, keep_count=64):
    config = {
        'keep_count': min(keep_count, len(graph.selected_features)),
        'ranking': 'absolute direct target-logit edge; stable graph-row tie break',
        'freeze_attention': False, 'constrained_layers': None,
        'boundary': 'Mask only selected graph feature candidates; features outside this set remain in the original network. Error/input/output nodes are untouched. At intervention sites preserve current-input MLP residual error; downstream original computation recomputes.'}
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'config.resolved.json', config)
    model.eval()
    inputs = graph.input_tokens.to(model.cfg.device)
    if inputs.flatten().tolist() != saved_base['input_token_ids']:
        raise ValueError('Input token mismatch')
    answer = saved_base['answer_id']
    if [t.vocab_idx for t in graph.logit_targets] != [answer]: raise ValueError('Target mismatch')
    baseline_raw, acts = model.get_activations(inputs)
    require_fp32(baseline_raw)
    base = baseline_raw.reshape(-1, baseline_raw.shape[-1])[-1].detach().float().cpu(); del baseline_raw
    other = base.clone(); other[answer] = -torch.inf
    comp = int(other.argmax()); margin = float(base[answer]-base[comp])
    if margin <= 0.5:
        raise ValueError('Joint-mask baseline margin is below the diagnostic normalization floor')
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
                      'node_id':f'{layer}_{feat}_{pos}','activation':val,'direct_target_edge':float(graph.adjacency_matrix[-1,row])})
    order=sorted(range(len(feats)),key=lambda i:(-abs(feats[i]['direct_target_edge']),i))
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
        require_fp32(logits)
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
             'precision':precision_metadata(),
             'all_checks_passed':all(x['passed'] for x in controls.values()),'baseline_margin':margin,
             'target_id':answer,'competitor_id':comp,'candidate_count':len(feats),'keep_count':len(keep),
             'results':results,'controls':controls,'boundary':config['boundary'],
             'interpretation':'Top64 is an exploratory graph-selected mask; graph ranks target-logit edges while faithfulness is measured on the fixed target-versus-competitor margin. This is not full-network feature ablation or proof the displayed graph is a complete circuit.'}
    torch.save(base, out/'baseline_logits.pt')
    write_json(out/'summary.json',summary)
    (out/'REPORT.md').write_text('# Joint feature-mask sanity check\n\n'+f"Baseline target-versus-competitor margin: **{margin:.6f}**.\n\n"+
        f"All-kept mask maximum full-logit error: **{controls['all_kept']['max_abs_logit_error']:.8g}** (tolerance {atol:g}).\n\n"+
        f"Top-64 selected mask margin: **{results['top64_kept']['margin']:.6f}**; retained-margin ratio **{results['top64_kept']['retained_margin_ratio']:.6f}**; signed margin change **{results['top64_kept']['raw_margin_change']:+.6f}**.\n\n"+
        config['boundary']+'\n\n'+summary['interpretation']+'\n')
    return summary
