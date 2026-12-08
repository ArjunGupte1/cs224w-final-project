import importlib.util
import json
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts' / 'gemma3'))
sys.path.insert(0, str(ROOT / 'gnn'))
from collect_conditional_knockouts import ConditionalKnockout, feature_edge_pairs
from ag_pruning.conditional_labels import PROTOCOL, graph_digest, prepare_directory, validated_effects


class ToyGemma(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=1)
        self.weight = nn.Parameter(torch.ones(1))
        self.layers = nn.ModuleList([
            nn.ModuleDict({key: nn.Identity() for key in ('pre_feedforward_layernorm', 'post_feedforward_layernorm')})
            for _ in range(3)
        ])

    @property
    def model(self):
        return self

    def forward(self, input_ids, use_cache=False):
        hidden = input_ids[..., None] * self.weight
        for layer in self.layers:
            hidden = hidden + layer.post_feedforward_layernorm(layer.pre_feedforward_layernorm(hidden))
        return SimpleNamespace(last_hidden_state=hidden)

    def lm_head(self, h):
        return torch.cat((h, torch.zeros_like(h)), dim=1)


class ToyTranscoders:
    feature_input_hook = 'mlp.hook_in'
    feature_output_hook = 'hook_mlp_out'

    def _get_decoder_vectors(self, layer, feature):
        return torch.ones((len(feature), 1))

    def encode_layer(self, h, layer):
        return torch.cat((h, 2 * h), dim=1)


def example_graph():
    return {
        'record': {'id': 'example', 'family': 'facts'},
        'features': torch.tensor([[0, 1, 0], [1, 1, 0], [2, 1, 1]]),
        'tokens': torch.tensor([2, 3]), 'acts': torch.tensor([3., 6., 24.]), 'answer_id': 0, 'foil_id': 1,
        'm': 24., 'm_ref': 24., 'n_nodes': 12, 'n_pos': 2, 'n_layers': 3,
        'effect': torch.tensor([12., 12., 24.]), 'delta': torch.tensor([0.5, 0.5, 1.]),
        'direct': torch.zeros(3), 'influence': torch.ones(3), 'logit_row': torch.zeros(12),
        'edge_rows': torch.tensor([0, 1, 2, 11]),
        'edge_src': torch.tensor([[3, 0], [0, 4], [1, 0], [2, 1]]),
        'edge_w': torch.tensor([[1., 0.], [2., 1.], [-2., 1.], [2., 1.]]),
        'in_abs_sum': torch.tensor([1., 3., 3., 3.]), 'in_sum': torch.tensor([1., 3., -1., 3.]),
    }


def example_labels(graph):
    src, dst = feature_edge_pairs(graph, 2)
    provenance = {'protocol': PROTOCOL, 'k': 2,
                  'model': {'kind': 'hub', 'repo': 'team/model', 'revision': '1' * 40},
                  'transcoders': {'repo': 'team/transcoders', 'subfolder': 'layers', 'revision': '2' * 40}}
    return {'pid': graph['record']['id'], 'k': 2, 'features': graph['features'], 'src': src, 'dst': dst,
            'effect': torch.tensor([6., 12., -12.]), 'provenance': provenance, 'graph_sha256': graph_digest(graph)}


class ConditionalKnockoutTests(unittest.TestCase):
    def test_joint_mask_sums_live_contributions_and_preserves_clean_rows(self):
        from evaluate_joint_pruning import JointFeatureMask

        raw = example_graph()
        raw['features'] = torch.cat((raw['features'], torch.tensor([[0, 1, 1]])))
        hf = ToyGemma()
        runner = JointFeatureMask(hf, ToyTranscoders())
        keep = {'all-kept': [0, 1, 2, 3], 'all-removed': [], 'late': [1, 2], 'late-repeat': [2, 1]}
        clean, measured = runner.margins(raw, keep)
        self.assertEqual(clean, 24.)
        self.assertEqual(measured, {'all-kept': 24., 'all-removed': 0., 'late': -12., 'late-repeat': -12.})
        raw['foil_id'] = None
        clean, measured = runner.margins(raw, keep)
        self.assertEqual(clean, 12.)
        self.assertEqual(measured['late'], -6.)

    def test_paired_forward_removes_live_target_and_releases_hooks(self):
        graph = example_graph()
        src, dst = feature_edge_pairs(graph, 2)
        self.assertEqual(list(zip(src.tolist(), dst.tolist())), [(0, 1), (1, 2), (0, 2)])
        hf = ToyGemma()
        knockout = ConditionalKnockout(hf, ToyTranscoders())
        # Removing node 0 halves node 1's live activation from 6 to 3. Its conditional effect is 6 logits.
        expected = torch.tensor([6., 12., 12.])
        torch.testing.assert_close(knockout.measure(graph, src, dst, batch_size=2), expected)
        torch.testing.assert_close(knockout.measure(graph, src, dst, batch_size=1), expected)
        torch.testing.assert_close(hf(graph['tokens'][None]).last_hidden_state[0, -1], torch.tensor([24.]))

    @unittest.skipUnless(importlib.util.find_spec('transformers'), 'requires the Gemma-3 implementation')
    def test_cached_gemma_forks_match_full_pass(self):
        from transformers import Gemma3ForCausalLM, Gemma3TextConfig
        from collect_conditional_knockouts import CachedConditionalKnockout

        torch.manual_seed(17)
        config = Gemma3TextConfig(vocab_size=32, hidden_size=8, intermediate_size=16, num_hidden_layers=4,
                                  num_attention_heads=2, num_key_value_heads=1, head_dim=4, sliding_window=3,
                                  layer_types=['sliding_attention', 'full_attention'] * 2)
        hf = Gemma3ForCausalLM(config).eval()

        class Transcoders(ToyTranscoders):
            def _get_decoder_vectors(self, layer, feature):
                return (feature.float()[:, None] + 1) * torch.arange(8).float()[None] / 16

            def encode_layer(self, h, layer):
                return h[:, :2].abs()

        graph = {'tokens': torch.tensor([2, 4, 5, 8, 3]),
                 'features': torch.tensor([[0, 1, 0], [1, 2, 1], [2, 4, 0], [3, 4, 1], [2, 3, 1]]),
                 'acts': torch.tensor([1.5, .25, .4, .9, 1.2]), 'answer_id': 0, 'foil_id': 1}
        src, dst = torch.tensor([1, 0, 2, 0, 1]), torch.tensor([3, 2, 3, 4, 2])
        full, cached = ConditionalKnockout(hf, Transcoders()), CachedConditionalKnockout(hf, Transcoders())
        cached.cache_batches = 2
        for foil in (1, None):
            graph['foil_id'] = foil
            expected = full.measure(graph, src, dst, batch_size=3)
            self.assertGreater(expected.abs().max(), 0.001)
            for batch_size in (1, 2, 8):
                with patch.object(cached, '_measure_chunk', wraps=cached._measure_chunk) as chunks:
                    torch.testing.assert_close(cached.measure(graph, src, dst, batch_size), expected,
                                               rtol=1e-5, atol=1e-6)
                    self.assertTrue(all(len(call.args[7]) <= 2 * batch_size for call in chunks.call_args_list))

    def test_reusing_labels_requires_matching_measurement_inputs(self):
        raw = example_graph()
        labels = example_labels(raw)
        provenance = labels['provenance']
        src, dst = labels['src'], labels['dst']
        torch.testing.assert_close(validated_effects(labels, raw, 2, src, dst, provenance), labels['effect'])
        for field, altered in {'tokens': raw['tokens'] + 1, 'acts': raw['acts'] + 1,
                               'answer_id': 2, 'foil_id': None, 'm_ref': 25.}.items():
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'provenance does not match'):
                validated_effects(labels, {**raw, field: altered}, 2, src, dst, provenance)
        with self.assertRaisesRegex(ValueError, 'provenance does not match'):
            validated_effects(labels, raw, 2, src, dst, {**provenance, 'model': 'different'})
        legacy = {k: v for k, v in labels.items() if k not in ('provenance', 'graph_sha256')}
        with self.assertRaisesRegex(ValueError, 'require their collection provenance'):
            validated_effects(legacy, raw, 2, src, dst, None)
        torch.testing.assert_close(validated_effects(legacy, raw, 2, src, dst, None, allow_legacy=True), labels['effect'])
        with self.assertRaisesRegex(ValueError, 'require their collection provenance'):
            validated_effects(labels, raw, 2, src, dst, None, allow_legacy=True)

    def test_incompatible_shards_cannot_share_a_label_directory(self):
        provenance = example_labels(example_graph())['provenance']
        changed = {**provenance, 'transcoders': {**provenance['transcoders'], 'revision': '3' * 40}}
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)

            def publish(candidate):
                try:
                    prepare_directory(directory, candidate)
                except ValueError as exc:
                    self.assertIn('different model or transcoder checkpoints', str(exc))
                    return False
                return True

            with ThreadPoolExecutor(max_workers=2) as executor:
                winners = list(executor.map(publish, (provenance, changed)))
            self.assertEqual(sum(winners), 1)
            prepare_directory(directory, (provenance, changed)[winners.index(True)])

    @unittest.skipUnless(importlib.util.find_spec('circuit_tracer'), 'requires circuit-tracer checkpoint loading')
    def test_checkpoint_identity_tracks_local_changes_and_pins_hub_refs(self):
        from collect_conditional_knockouts import resolve_checkpoints

        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / 'config.json').write_text('{}')
            weights = path / 'model.safetensors'
            weights.write_bytes(b'one')
            transcoder = 'team/transcoders/layers@main'
            with patch('huggingface_hub.HfApi.model_info', return_value=SimpleNamespace(sha='2' * 40)) as lookup:
                first, local, pinned = resolve_checkpoints(tmp, transcoder, 2)
                self.assertEqual(local, tmp)
                self.assertEqual(pinned, 'team/transcoders/layers@' + '2' * 40)
                lookup.assert_called_once_with('team/transcoders', revision='main')
            weights.write_bytes(b'two')
            second, _, _ = resolve_checkpoints(tmp, pinned, 2)
            self.assertNotEqual(first['model'], second['model'])
            remote, path, _ = resolve_checkpoints('team/model@' + '1' * 40, pinned, 2)
            self.assertIsNone(path)
            self.assertEqual(remote['model']['revision'], '1' * 40)

    @unittest.skipUnless(importlib.util.find_spec('torch_geometric'), 'GNN tests require torch-geometric')
    def test_conditional_labels_are_matched_averaged_and_masked(self):
        from build_dataset import convert
        from torch_geometric.loader import DataLoader
        from train import knockout_losses

        raw = example_graph()
        labels = example_labels(raw)
        graph = convert(raw, 2, labels, labels['provenance'])
        self.assertTrue(graph.conditional_complete)
        self.assertEqual(graph.conditional_mask.nonzero().flatten().tolist(), [1, 2])
        torch.testing.assert_close(graph.conditional_target[:3], torch.log1p(torch.tensor([0., 25., 0.])))
        self.assertFalse(convert(raw, 2).conditional_complete)
        with self.assertRaisesRegex(ValueError, 'do not match'):
            convert(raw, 2, dict(labels, dst=labels['dst'].flip(0)), labels['provenance'])

        batch = next(iter(DataLoader([graph, graph], batch_size=2)))
        score = batch.target.clone().requires_grad_(True)
        individual, conditional = knockout_losses(score, batch, True, lambda target: target)
        self.assertEqual(individual.item(), 0.)
        self.assertEqual(conditional.item(), 0.)
        (individual + conditional).backward()
        torch.testing.assert_close(score.grad, torch.zeros_like(score.grad))

        score = (batch.target + 1).requires_grad_(True)
        individual, conditional = knockout_losses(score, batch, True, lambda target: target)
        torch.testing.assert_close(individual, torch.tensor(1.))
        weights = batch.conditional_target.masked_fill(~batch.conditional_mask, 0.)
        torch.testing.assert_close(conditional, weights[batch.label_mask].mean())
        (individual + conditional).backward()
        expected_gradient = 2 * (1 + weights) / batch.label_mask.sum()
        torch.testing.assert_close(score.grad, expected_gradient.masked_fill(~batch.label_mask, 0.))
        batch.conditional_mask.fill_(False)
        self.assertEqual(knockout_losses(score, batch, True, lambda target: target)[1].item(), 0.)


class AblationRunTests(unittest.TestCase):
    def test_runner_rejects_controlled_arguments_before_creating_runs(self):
        with TemporaryDirectory() as tmp:
            runs = Path(tmp) / 'runs'
            launcher = ['bash', str(ROOT / 'gnn' / 'run_ablation.sh'), 'graphs.pt', str(runs)]
            for extra in (['--objective', 'individual'], ['0 1', '--obj=individual'], ['0 1', '--model=mlp'],
                          ['0 1', '--seed', '9'], ['0 1', '--baselines'], ['0 1', '--out=other.json']):
                with self.subTest(extra=extra):
                    result = subprocess.run(launcher + extra, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn('ablation runner controls', result.stderr)
                    self.assertFalse(runs.exists())

    @unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'requires matplotlib for plotting')
    def test_comparison_rejects_settings_that_disagree_with_labels(self):
        from plot_conditional_ablation import ARCHITECTURE, RUNS, SEEDS, load_results

        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            previous, current = directory / 'previous', directory / 'current'
            previous.mkdir()
            current.mkdir()
            for source, stem, _, _, settings in RUNS:
                for seed in SEEDS:
                    path = directory / source / f'{stem}_seed{seed}.json'
                    path.write_text(json.dumps({'args': {'seed': seed, **ARCHITECTURE, **settings}}))
            self.assertEqual(len(load_results(previous, current)), 4)
            path = current / 'dirgine_conditional_seed0.json'
            original = json.loads(path.read_text())['args']
            for field, value in {'model': 'mlp', 'objective': 'individual', 'dim': 64, 'layers': 3}.items():
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, f'expected {field}='):
                    path.write_text(json.dumps({'args': {**original, field: value}}))
                    load_results(previous, current)


if __name__ == '__main__':
    unittest.main()
