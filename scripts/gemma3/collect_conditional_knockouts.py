"""Measure conditional feature knockouts on saved Gemma-3 attribution graphs."""

import argparse
import hashlib
import os
import re
import sys
import time
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from ag_pruning.conditional_labels import PROTOCOL, graph_digest, prepare_directory, read_provenance, validated_effects


MODEL_FILES = ('*.json', '*.safetensors', 'pytorch_model*.bin', '*.model', '*.txt', '*.tiktoken', '*.jinja')


def resolve_checkpoints(model_ref, transcoder_ref, k):
    """Identify exact checkpoint inputs before a shard can reuse or write labels."""
    from circuit_tracer.utils.hf_utils import HfUri
    from huggingface_hub import HfApi

    def commit(repo, revision):
        if revision and re.fullmatch(r'[0-9a-f]{40}', revision):
            return revision
        sha = HfApi().model_info(repo, revision=revision).sha
        if not sha or not re.fullmatch(r'[0-9a-f]{40}', sha):
            raise ValueError(f'Could not resolve an immutable checkpoint revision for {repo}')
        return sha

    path = Path(model_ref).expanduser()
    if path.is_dir():
        files = sorted({file for pattern in MODEL_FILES for file in path.glob(pattern) if file.is_file()})
        if not (path / 'config.json').is_file():
            raise ValueError(f'{path} is missing the model configuration')
        hashes = {}
        for file in files:
            with file.open('rb') as stream:
                hashes[file.name] = hashlib.file_digest(stream, 'sha256').hexdigest()
        expected_model = {'kind': 'local', 'files_sha256': hashes}
        model_path = str(path.resolve())
    else:
        repo, _, revision = model_ref.partition('@')
        expected_model = {'kind': 'hub', 'repo': repo, 'revision': commit(repo, revision or None)}
        model_path = None

    ref = HfUri.from_str('mntss/gemma-scope-transcoders' if transcoder_ref == 'gemma' else transcoder_ref)
    expected_transcoders = {'repo': ref.repo_id, 'subfolder': ref.file_path,
                            'revision': commit(ref.repo_id, ref.revision)}
    pinned_transcoders = '/'.join(filter(None, (ref.repo_id, ref.file_path))) + '@' + expected_transcoders['revision']
    provenance = {'protocol': PROTOCOL, 'k': k, 'model': expected_model, 'transcoders': expected_transcoders}
    return provenance, model_path, pinned_transcoders


def feature_edge_pairs(graph, k):
    """Return (upstream, target) for each nonzero feature edge retained by the GNN."""
    n_features = len(graph['features'])
    src = graph['edge_src'][:, :k].long()
    dst = graph['edge_rows'].long()[:, None].expand_as(src)
    keep = (graph['edge_w'][:, :k] != 0) & (src < n_features) & (dst < n_features)
    return src[keep], dst[keep]


class ConditionalKnockout:
    def __init__(self, hf, transcoders):
        self.hf = hf
        self.layers = hf.model.layers
        self.transcoders = transcoders
        if (transcoders.feature_input_hook, transcoders.feature_output_hook) != ('mlp.hook_in', 'hook_mlp_out'):
            raise ValueError('Conditional knockouts expect Gemma-3 per-layer transcoders at the MLP input/output')

    @torch.no_grad()
    def measure(self, graph, src, dst, batch_size):
        """Return the extra margin drop from removing A after U for each input edge."""
        if not src.numel():
            return torch.empty(0, dtype=torch.float32)
        device = next(self.hf.parameters()).device
        layer, pos, feature = graph['features'].to(device=device, dtype=torch.long).unbind(dim=1)
        src, dst = src.to(device), dst.to(device)
        if (layer[src] >= layer[dst]).any():
            raise ValueError('Expected all feature edges to point from an earlier Gemma layer')
        tokens = graph['tokens'].to(device).reshape(-1)
        acts = graph['acts'].to(device)
        decoders = torch.empty((len(layer), self.hf.config.hidden_size), device=device, dtype=torch.float32)
        for layer_id in layer.unique().tolist():
            nodes = (layer == layer_id).nonzero(as_tuple=True)[0]
            decoders[nodes] = self.transcoders._get_decoder_vectors(layer_id, feature[nodes])
        return self._measure(tokens, layer, pos, feature, decoders, acts, src, dst,
                             graph['answer_id'], graph['foil_id'], batch_size)

    def _measure(self, tokens, layer, pos, feature, decoders, acts, src, dst, answer, foil, batch_size):
        order = src.argsort(stable=True)
        src, dst = src[order], dst[order]
        effects = torch.empty(len(src), dtype=torch.float32)
        order = order.cpu()
        for start in range(0, len(src), batch_size):
            stop = start + batch_size
            upstream, target = src[start:stop], dst[start:stop]
            effects[order[start:stop]] = self._paired_effects(
                tokens, layer, pos, feature, decoders, acts, upstream, target, answer, foil).cpu()
        return effects

    def _margin(self, last_hidden, answer, foil):
        logits = self.hf.lm_head(last_hidden)
        return logits[:, answer] - (logits.mean(-1) if foil is None or foil < 0 else logits[:, foil])

    def _paired_effects(self, tokens, layer, pos, feature, decoders, acts, upstream, target, answer, foil):
        # Edges sharing an upstream feature also share its reference row within the same batch.
        refs, ref_index = upstream.unique_consecutive(return_inverse=True)
        first_target = len(refs)
        sources = torch.cat((refs, upstream))
        upstream_layers, target_layers = layer[sources], layer[target]
        target_deltas = {}
        handles = []
        try:
            for layer_id in torch.cat((upstream_layers, target_layers)).unique().tolist():
                src_rows = (upstream_layers == layer_id).nonzero(as_tuple=True)[0]
                dst_index = (target_layers == layer_id).nonzero(as_tuple=True)[0]
                dst_rows = dst_index + first_target
                src_nodes, dst_nodes = sources[src_rows], target[dst_index]
                src_pos, dst_pos = pos[src_nodes], pos[dst_nodes]
                src_delta = acts[src_nodes, None] * decoders[src_nodes]
                block = self.layers[layer_id]

                if len(dst_rows):
                    def capture(_module, _inputs, out, rows=dst_rows, positions=dst_pos,
                                nodes=dst_nodes, l=layer_id):
                        # Re-encode A from its input after U was removed, then zero its live contribution.
                        live = self.transcoders.encode_layer(out[rows, positions], l)
                        live = live.gather(1, feature[nodes, None])
                        target_deltas[l] = live * decoders[nodes]

                    handles.append(block.pre_feedforward_layernorm.register_forward_hook(capture))

                def ablate(_module, _inputs, out, rows=src_rows, positions=src_pos, delta=src_delta,
                           target_rows=dst_rows, target_pos=dst_pos, l=layer_id):
                    out = out.clone()
                    out[rows, positions] -= delta
                    if len(target_rows):
                        out[target_rows, target_pos] -= target_deltas.pop(l)
                    return out

                handles.append(block.post_feedforward_layernorm.register_forward_hook(ablate))

            hidden = self.hf.model(input_ids=tokens[None].expand(len(sources), -1),
                                   use_cache=False).last_hidden_state[:, -1]
            margins = self._margin(hidden, answer, foil)
            return margins[ref_index] - margins[first_target:]
        finally:
            for handle in handles:
                handle.remove()


class CachedConditionalKnockout(ConditionalKnockout):
    """Branch each U+A forward pass only when A's decoder contribution is removed."""

    cache_batches = 32

    def _forward_inputs(self, tokens):
        # Let the HF model supply its original causal/sliding masks and RoPE values for this prompt.
        inputs, kwargs = {}, {}

        def capture(block, args, kw):
            kwargs[block.layer_idx] = kw
            if block.layer_idx == 0:
                inputs['hidden'] = args[0]

        handles = [block.register_forward_pre_hook(capture, with_kwargs=True) for block in self.layers]
        try:
            self.hf.model(input_ids=tokens[None], use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        return inputs['hidden'], kwargs

    def _fork(self, block, hidden, kwargs, source, target):
        """Run an upstream-only batch and form the new joint rows at this layer's MLP write."""
        src_row, src_pos, src_delta = source
        dst_row, dst_pos, dst_feature, dst_decoder = target
        saved = {}

        def read(_module, args, out):
            live = self.transcoders.encode_layer(out[dst_row, dst_pos], block.layer_idx)
            live = live.gather(1, dst_feature[:, None])
            saved['residual'] = args[0][dst_row, dst_pos]
            saved['delta'] = live * dst_decoder

        def write(_module, _args, out):
            if len(dst_row):
                # Match Gemma's addition order: apply the decoder patch before adding the MLP residual.
                saved['patched'] = saved['residual'] + (out[dst_row, dst_pos] - saved['delta'])
            if len(src_row):
                out = out.clone()
                out[src_row, src_pos] -= src_delta
            return out

        handles = []
        try:
            if len(dst_row):
                handles.append(block.pre_feedforward_layernorm.register_forward_hook(read))
            if len(src_row) or len(dst_row):
                handles.append(block.post_feedforward_layernorm.register_forward_hook(write))
            upstream = block(hidden, **kwargs)[0]
        finally:
            for handle in handles:
                handle.remove()
        return upstream, saved.get('patched')

    def _measure(self, tokens, layer, pos, feature, decoders, acts, src, dst, answer, foil, batch_size):
        embeddings, kwargs = self._forward_inputs(tokens)
        # Keep pairs sharing an upstream feature together when the cache must be split.
        order = src.argsort(stable=True)
        effects = torch.empty(len(dst), dtype=torch.float32)
        for indices in order.split(self.cache_batches * batch_size):
            effects[indices.cpu()] = self._measure_chunk(embeddings, kwargs, layer, pos, feature, decoders,
                                                         acts, src[indices], dst[indices], answer, foil, batch_size)
        return effects

    def _measure_chunk(self, embeddings, kwargs, layer, pos, feature, decoders, acts, src, dst, answer, foil, batch_size):
        # Sort pairs by their fork layer so all previously branched rows occupy a contiguous prefix.
        order = layer[dst].argsort(stable=True)
        dst = dst[order]
        refs, pair_ref = src[order].unique(sorted=True, return_inverse=True)
        ref_layers, fork_refs = layer[refs].cpu(), pair_ref.cpu()
        forks_per_layer = layer[dst].bincount(minlength=len(self.layers)).tolist()
        upstream = embeddings.expand(len(refs), -1, -1).clone()
        paired = embeddings.new_empty((len(dst), *embeddings.shape[1:]))
        source_deltas = acts[refs, None] * decoders[refs]

        first_fork = 0
        for l, block in enumerate(self.layers):
            for start in range(0, first_fork, batch_size):
                stop = min(start + batch_size, first_fork)
                paired[start:stop] = block(paired[start:stop], **kwargs[l])[0]

            last_fork = first_fork + forks_per_layer[l]
            layer_refs = fork_refs[first_fork:last_fork]
            for start in range(0, len(refs), batch_size):
                stop = min(start + batch_size, len(refs))
                src_row = (ref_layers[start:stop] == l).nonzero(as_tuple=True)[0].to(src.device)
                src_ids = refs[start + src_row]
                f = ((layer_refs >= start) & (layer_refs < stop)).nonzero(as_tuple=True)[0].to(src.device)
                pair_rows = first_fork + f
                dst_row = pair_ref[pair_rows] - start
                nodes = dst[pair_rows]
                source = (src_row, pos[src_ids], source_deltas[start + src_row])
                target = (dst_row, pos[nodes], feature[nodes], decoders[nodes])
                out, patched = self._fork(block, upstream[start:stop], kwargs[l], source, target)
                upstream[start:stop] = out
                if len(pair_rows):
                    paired[pair_rows] = out[dst_row]
                    paired[pair_rows, pos[nodes]] = patched
            first_fork = last_fork

        def margins(states):
            return torch.cat([self._margin(self.hf.model.norm(batch[:, -1]), answer, foil)
                              for batch in states.split(batch_size)])

        effects = torch.empty(len(dst), dtype=torch.float32)
        effects[order.cpu()] = (margins(upstream)[pair_ref] - margins(paired)).cpu()
        return effects


def check_effects(model, graph, src, dst, effects, count):
    """Check sampled batched results against circuit-tracer's independent intervention path."""
    prompt = graph['record']['prompt']
    if not torch.equal(model.ensure_tokenized(prompt).reshape(-1).cpu(), graph['tokens'].reshape(-1)):
        raise ValueError('Saved graph tokens differ from the intervention tokenizer')
    def margin(nodes):
        interventions = [(*graph['features'][node].tolist(), 0.) for node in nodes]
        logits, _ = model.feature_intervention(prompt, interventions, freeze_attention=False,
                                               return_activations=False)
        logits = logits.reshape(-1, logits.shape[-1])[-1]
        foil = graph['foil_id']
        return float(logits[graph['answer_id']] - (logits.mean() if foil is None or foil < 0 else logits[foil]))

    sampled = torch.linspace(0, len(src) - 1, min(count, len(src))).long()
    expected = torch.tensor([margin([src[i]]) - margin([src[i], dst[i]]) for i in sampled])
    torch.testing.assert_close(effects[sampled], expected, rtol=0, atol=2e-4)
    return (effects[sampled] - expected).abs().max().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='directory of saved per-prompt graph .pt files')
    parser.add_argument('--out', type=Path, required=True, help='separate directory for conditional label files')
    parser.add_argument('--k', type=int, default=16, help='incoming edge budget used in build_dataset.py')
    parser.add_argument('--pair-batch', type=int, default=64, help='pairs per pass, plus shared reference rows')
    parser.add_argument('--engine', choices=['full', 'cached'], default='full',
                        help='full model passes or reuse upstream activations until the fork layer')
    parser.add_argument('--shard', default='0/1', help='zero-based shard as i/n')
    parser.add_argument('--limit', type=int, default=0, help='maximum graphs to process in this shard (0 = all)')
    parser.add_argument('--ids', type=Path, help='newline-delimited prompt IDs, in collection order')
    parser.add_argument('--check-pairs', type=int, default=0, help='verify this many pairs per graph against circuit-tracer')
    parser.add_argument('--model', default='google/gemma-3-1b-pt', help='local checkpoint or Hub model[@revision]')
    parser.add_argument('--transcoders', default='mwhanna/gemma-scope-2-1b-pt/transcoder_all/width_16k_l0_small_affine')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    try:
        shard, shards = map(int, args.shard.split('/'))
    except ValueError:
        parser.error('--shard must be i/n')
    if not 0 <= shard < shards or args.k < 1 or args.pair_batch < 1 or min(args.limit, args.check_pairs) < 0:
        parser.error('require 0 <= i < n, positive --k and --pair-batch, and nonnegative --limit and --check-pairs')
    if args.data.resolve() == args.out.resolve():
        parser.error('--out must differ from --data')
    files = sorted(args.data.glob('*.pt'))
    if not files:
        parser.error(f'no graph .pt files in {args.data}')
    if args.ids is not None:
        ids = args.ids.read_text().split()
        available = {path.stem: path for path in files}
        missing = set(ids) - available.keys()
        if not ids or missing or len(ids) != len(set(ids)):
            parser.error(f'invalid --ids manifest, missing examples: {sorted(missing)[:5]}')
        files = [available[pid] for pid in ids]
    files = files[shard::shards]
    if args.limit:
        files = files[:args.limit]
    if any(args.out.glob('*.pt')):
        read_provenance(args.out, args.k)
    from huggingface_hub import snapshot_download

    provenance, model_path, pinned_transcoders = resolve_checkpoints(args.model, args.transcoders, args.k)
    prepare_directory(args.out, provenance)
    pending = []
    for path in files:
        saved = args.out / path.name
        if saved.exists():
            graph = torch.load(path, map_location='cpu', weights_only=True)
            result = torch.load(saved, map_location='cpu', weights_only=True)
            src, dst = feature_edge_pairs(graph, args.k)
            validated_effects(result, graph, args.k, src, dst, provenance)
        else:
            pending.append(path)
    files = pending
    if not files:
        return

    from circuit_tracer import ReplacementModel

    if model_path is None:
        pinned_model = provenance['model']
        model_path = snapshot_download(pinned_model['repo'], revision=pinned_model['revision'], allow_patterns=MODEL_FILES)
    torch.set_float32_matmul_precision('highest')
    model = ReplacementModel.from_pretrained(model_path, pinned_transcoders, dtype=torch.float32,
                                             backend='nnsight', device=torch.device(args.device))
    hf = model._module.eval()
    transcoders = getattr(model.transcoders, '_module', model.transcoders).eval()
    for module in (hf, transcoders):
        for tensor in chain(module.parameters(), module.buffers()):
            if tensor.is_floating_point() and tensor.dtype != torch.float32:
                raise ValueError('Conditional knockout collection requires FP32 weights and buffers')
    if getattr(hf.config, 'final_logit_softcapping', None) is not None:
        raise ValueError('Conditional knockout collection expects Gemma-3 logits without a final soft cap')
    knockout_class = CachedConditionalKnockout if args.engine == 'cached' else ConditionalKnockout
    knockout = knockout_class(hf, transcoders)
    print(f'engine={args.engine}, pair_batch={args.pair_batch}', flush=True)

    for path in files:
        started = time.monotonic()
        graph = torch.load(path, map_location='cpu', weights_only=True)
        src, dst = feature_edge_pairs(graph, args.k)
        effect = knockout.measure(graph, src, dst, args.pair_batch) if len(src) else torch.empty(0)
        if not effect.isfinite().all():
            raise ValueError(f'{path.name}: non-finite conditional knockout effect')
        result = {'pid': graph['record']['id'], 'k': args.k, 'features': graph['features'],
                  'src': src, 'dst': dst, 'effect': effect, 'seconds': time.monotonic() - started,
                  'engine': args.engine, 'pair_batch': args.pair_batch,
                  'provenance': provenance, 'graph_sha256': graph_digest(graph)}
        if args.check_pairs and len(src):
            result['check_max_abs_error'] = check_effects(model, graph, src, dst, effect, args.check_pairs)
        with NamedTemporaryFile(dir=args.out) as tmp:
            torch.save(result, tmp)
            tmp.flush()
            try:
                # Publish a completed file atomically, with no overwrite during a retry.
                os.link(tmp.name, args.out / path.name)
            except FileExistsError:
                existing = torch.load(args.out / path.name, map_location='cpu', weights_only=True)
                validated_effects(existing, graph, args.k, src, dst, provenance)
                continue
        print(f'{path.stem} {len(src)} pairs in {result["seconds"]:.2f}s, '
              f'check_max_abs_error={result.get("check_max_abs_error")}', flush=True)


if __name__ == '__main__':
    main()
