"""Compare top-k feature selections by measured joint Gemma-3 margin preservation."""

import argparse
import hashlib
import json
import math
import sys
import time
from itertools import chain
from pathlib import Path

import torch

from collect_conditional_knockouts import graph_digest, resolve_checkpoints


OBJECTIVES = ('individual', 'conditional')
SEEDS = (0, 1)
ROOT = Path(__file__).resolve().parents[2]


@torch.no_grad()
def select(graph_path, runs, source, keep):
    from torch_geometric.loader import DataLoader

    sys.path.insert(0, str(ROOT / 'gnn'))
    from model import Scorer

    blob = torch.load(graph_path, map_location='cpu', weights_only=False)
    models, checksums = {}, {}
    for objective in OBJECTIVES:
        for seed in SEEDS:
            name = f'{objective}-{seed}'
            path = runs / f'dirgine_{objective}_seed{seed}.pt'
            ck = torch.load(path, map_location='cpu', weights_only=True)
            args = ck['args']
            if (args['model'], args['objective'], args['seed']) != ('dirgine', objective, seed):
                raise ValueError(f'{path} does not contain the expected ablation model')
            model = Scorer(len(blob['features']), 2, args['dim'], args['layers'])
            model.load_state_dict(ck['state_dict'])
            models[name] = (model.eval(), ck['norm'])
            checksums[name] = hashlib.sha256(path.read_bytes()).hexdigest()

    graphs = [g for g in blob['graphs'] if blob['split'][g.pid] in ('test', 'test_ood')]
    rows = []
    for batch in DataLoader(graphs, batch_size=8):
        scores = {name: model((batch.x - mean) / std, batch.edge_index, batch.edge_attr)
                  for name, (model, (mean, std)) in models.items()}
        scores['influence'] = batch.influence
        for i, pid in enumerate(batch.pid):
            sl = slice(int(batch.ptr[i]), int(batch.ptr[i + 1]))
            mask = batch.label_mask[sl]
            raw = torch.load(source / f'{pid}.pt', map_location='cpu', weights_only=True)
            n = len(raw['features'])
            if (n < keep or int(mask.sum()) != n or raw['record']['id'] != pid
                    or not torch.equal(batch.delta[sl][mask], raw['delta'])):
                raise ValueError(f'{pid} has mismatched or insufficient feature candidates')
            kept = {name: score[sl][mask].topk(keep).indices.tolist() for name, score in scores.items()}
            kept['individual-knockout'] = batch.delta[sl][mask].abs().topk(keep).indices.tolist()
            rows.append({'pid': pid, 'family': raw['record']['family'], 'split': blob['split'][pid],
                         'graph_sha256': graph_digest(raw), 'candidates': n, 'keep': kept})
    return {'keep_count': keep, 'graph_edge_budget': blob['k'], 'checkpoints_sha256': checksums, 'prompts': rows}


class JointFeatureMask:
    """Zero live decoder contributions at each MLP write, retaining original downstream computation."""

    def __init__(self, hf, transcoders):
        self.hf = hf
        self.transcoders = transcoders
        if (transcoders.feature_input_hook, transcoders.feature_output_hook) != ('mlp.hook_in', 'hook_mlp_out'):
            raise ValueError('Expected Gemma-3 per-layer transcoders at the MLP input/output')

    @torch.no_grad()
    def margins(self, raw, selections):
        device = next(self.hf.parameters()).device
        features = raw['features'].long()
        layer, pos, feature = features.unbind(dim=1)
        tokens = raw['tokens'].to(device).reshape(-1)
        # The first row is clean. Run identical keep sets once so their measured margins agree exactly.
        unique_keeps = list(dict.fromkeys(tuple(sorted(keep)) for keep in selections.values()))
        count = len(unique_keeps) + 1
        remove = torch.ones((count, len(features)), dtype=torch.bool)
        remove[0] = False
        for i, keep in enumerate(unique_keeps, 1):
            remove[i, list(keep)] = False

        handles = []
        try:
            for layer_id in layer.unique().tolist():
                nodes = (layer == layer_id).nonzero(as_tuple=True)[0]
                rows, local_nodes = remove[:, nodes].nonzero(as_tuple=True)
                if not len(rows):
                    continue
                # Encode each edited (batch row, token position) once, then gather its feature activations.
                sites = rows * len(tokens) + pos[nodes[local_nodes]]
                sites, inverse = sites.unique(return_inverse=True)
                batch_row, position = (sites // len(tokens)).to(device), (sites % len(tokens)).to(device)
                feature_ids = feature[nodes].to(device)
                node_index, inverse = local_nodes.to(device), inverse.to(device)
                decoders = self.transcoders._get_decoder_vectors(layer_id, feature_ids)
                if decoders.dtype != torch.float32 or decoders.ndim != 2:
                    raise ValueError('Expected FP32 per-layer decoder vectors')
                pending = {}

                def read(_block, _args, out, l=layer_id, b=batch_row, p=position, inv=inverse,
                         fi=feature_ids, ni=node_index, decoder=decoders, state=pending):
                    live = self.transcoders.encode_layer(out[b, p], l)[inv, fi[ni]]
                    patch = out.new_zeros((len(b), out.shape[-1]))
                    patch.index_add_(0, inv, -live[:, None] * decoder[ni])
                    state['patch'] = patch

                def write(_block, _args, out, b=batch_row, p=position, state=pending):
                    out = out.clone()
                    out[b, p] += state.pop('patch')
                    return out

                block = self.hf.model.layers[layer_id]
                handles.append(block.pre_feedforward_layernorm.register_forward_hook(read))
                handles.append(block.post_feedforward_layernorm.register_forward_hook(write))
            hidden = self.hf.model(input_ids=tokens[None].expand(count, -1),
                                   use_cache=False).last_hidden_state[:, -1]
            logits = self.hf.lm_head(hidden)
        finally:
            for handle in handles:
                handle.remove()

        if not logits.isfinite().all():
            raise ValueError('Joint intervention produced non-finite logits')
        margins = readout(logits, raw).tolist()
        by_keep = dict(zip(unique_keeps, margins[1:]))
        return margins[0], {name: by_keep[tuple(sorted(keep))] for name, keep in selections.items()}


def readout(logits, raw):
    foil = raw['foil_id']
    competitor = logits.mean(-1) if foil is None or foil < 0 else logits[..., foil]
    return logits[..., raw['answer_id']] - competitor


def independent_margin(model, raw, keep):
    prompt = raw['record']['prompt']
    if not torch.equal(model.ensure_tokenized(prompt).flatten().cpu(), raw['tokens'].flatten()):
        raise ValueError('Reference tokenizer differs from the saved graph tokens')
    keep = set(keep)
    interventions = [(*location, 0.) for i, location in enumerate(raw['features'].tolist()) if i not in keep]
    logits, _ = model.feature_intervention(prompt, interventions, freeze_attention=False, return_activations=False)
    margin = float(readout(logits.reshape(-1, logits.shape[-1])[-1], raw))
    if not math.isfinite(margin):
        raise ValueError('Circuit Tracer produced a non-finite margin')
    return margin


def measure(args):
    from circuit_tracer import ReplacementModel
    from huggingface_hub import snapshot_download

    manifest = json.loads(args.selections.read_text())
    rows = manifest['prompts']
    if args.per_family:
        counts = {}
        sampled = []
        for row in rows:
            family = row['family']
            if counts.get(family, 0) < args.per_family:
                sampled.append(row)
                counts[family] = counts.get(family, 0) + 1
        rows = sampled
    rows = rows[args.shard_index::args.shard_count]
    remeasure = set(args.reference_prompt)
    if remeasure - {row['pid'] for row in rows}:
        raise ValueError('--reference-prompt must be present in the selected shard')
    provenance, model_path, transcoder_path = resolve_checkpoints(args.model, args.transcoders, manifest['graph_edge_budget'])
    if model_path is None:
        from collect_conditional_knockouts import MODEL_FILES
        model_path = snapshot_download(provenance['model']['repo'], revision=provenance['model']['revision'],
                                       allow_patterns=MODEL_FILES)
    device = torch.device(args.device)
    torch.set_float32_matmul_precision('highest')
    model = ReplacementModel.from_pretrained(model_path, transcoder_path, dtype=torch.float32,
                                             backend='nnsight', device=device)
    hf = model._module.eval()
    transcoders = getattr(model.transcoders, '_module', model.transcoders).eval()
    for module in (hf, transcoders):
        for tensor in chain(module.parameters(), module.buffers()):
            if tensor.is_floating_point() and tensor.dtype != torch.float32:
                raise ValueError('Joint knockout evaluation requires FP32 weights and buffers')
    if getattr(hf.config, 'final_logit_softcapping', None) is not None:
        raise ValueError('Joint knockout evaluation expects Gemma-3 logits without final soft capping')
    runner = JointFeatureMask(hf, transcoders)

    args.out.mkdir(parents=True, exist_ok=True)
    metadata = {'checkpoint_provenance': provenance, 'keep_count': manifest['keep_count'],
                'checkpoints_sha256': manifest['checkpoints_sha256'], 'device': args.device,
                'hardware': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
                'torch': str(torch.__version__), 'prompt_count': len(rows), 'method': 'live-joint-mlp-write-fp32',
                'reference_prompts': sorted(remeasure),
                'evaluator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.out / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
    checked = set()
    partial = args.out / 'margins.jsonl.incomplete'
    with partial.open('w') as output:
        for i, row in enumerate(rows, 1):
            start = time.monotonic()
            pid = row['pid']
            raw = torch.load(args.data / f'{pid}.pt', map_location='cpu', weights_only=True)
            if row['graph_sha256'] != graph_digest(raw):
                raise ValueError(f'{pid}: graph inputs changed after scoring')
            selections = {**row['keep'], 'all-removed': []}
            clean, margins = runner.margins(raw, selections)
            if abs(clean - float(raw['m'])) > 2e-4 or clean <= 0:
                raise ValueError(f'{pid}: clean margin {clean:.6f} does not match saved margin {raw["m"]:.6f}')
            reference_error = None
            reference_correction = None
            if pid in remeasure:
                # A threshold crossing can amplify the FP32 rounding difference between batch shapes.
                reference_margins = {}
                by_keep = {}
                for name, keep in selections.items():
                    key = tuple(sorted(keep))
                    if key not in by_keep:
                        by_keep[key] = independent_margin(model, raw, keep)
                    reference_margins[name] = by_keep[key]
                reference_correction = {name: reference_margins[name] - margin for name, margin in margins.items()}
                margins = reference_margins
                print(f'{pid}: remeasured all masks with Circuit Tracer; '
                      f'maximum correction {max(map(abs, reference_correction.values())):.6g} logits', flush=True)
            if args.check and row['family'] not in checked and reference_correction is None:
                name = 'conditional-0'
                reference = independent_margin(model, raw, selections[name])
                reference_error = abs(reference - margins[name])
                if reference_error > 5e-4:
                    raise ValueError(f'{pid}: joint margin {margins[name]:.6f} differs from reference {reference:.6f}')
                checked.add(row['family'])
                print(f'{pid}: Circuit Tracer difference {reference_error:.6g} logits', flush=True)
            output.write(json.dumps({**row, 'clean_margin': clean, 'margins': margins,
                                     'reference_error': reference_error, 'reference_correction': reference_correction,
                                     'seconds': time.monotonic() - start}) + '\n')
            if i % 100 == 0:
                output.flush()
                print(f'{i}/{len(rows)} prompts measured', flush=True)
    partial.replace(args.out / 'margins.jsonl')
    print(f'{len(rows)} prompts measured', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    choose = commands.add_parser('select')
    choose.add_argument('--graphs', type=Path, required=True)
    choose.add_argument('--runs', type=Path, required=True)
    choose.add_argument('--data', type=Path, required=True)
    choose.add_argument('--out', type=Path, required=True)
    choose.add_argument('--keep', type=int, default=10)
    test = commands.add_parser('measure')
    test.add_argument('--selections', type=Path, required=True)
    test.add_argument('--data', type=Path, required=True)
    test.add_argument('--out', type=Path, required=True)
    test.add_argument('--model', default='google/gemma-3-1b-pt')
    test.add_argument('--transcoders', default='mwhanna/gemma-scope-2-1b-pt/transcoder_all/width_16k_l0_small_affine')
    test.add_argument('--device', default='cuda')
    test.add_argument('--per-family', type=int, default=0)
    test.add_argument('--shard', default='0/1', help='zero-based index and total number of shards as i/n')
    test.add_argument('--check', action='store_true', help='verify one joint mask per family against Circuit Tracer')
    test.add_argument('--reference-prompt', action='append', default=[],
                      help='remeasure all masks for a specified numerically sensitive prompt with Circuit Tracer')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.command == 'select':
        if args.keep < 1:
            parser.error('--keep must be positive')
        manifest = select(args.graphs, args.runs, args.data, args.keep)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(manifest, indent=2) + '\n')
        print(f"{len(manifest['prompts'])} prompts scored", flush=True)
    else:
        try:
            args.shard_index, args.shard_count = map(int, args.shard.split('/'))
        except ValueError:
            parser.error('--shard must be i/n')
        if not 0 <= args.shard_index < args.shard_count or args.per_family < 0:
            parser.error('require 0 <= i < n and nonnegative --per-family')
        measure(args)


if __name__ == '__main__':
    main()
