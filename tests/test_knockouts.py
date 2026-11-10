"""Test sign conventions, fixed competitors, sampling and independent patches."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ag_pruning.knockouts import effect_record, fixed_competitor, decoder_patch, choose_features


class KnockoutTests(unittest.TestCase):
    def test_signed_effects_and_magnitude_target(self):
        positive = effect_record(2, 1, 0.5)
        negative = effect_record(2, 3, 0.5)
        self.assertEqual(positive['normalized_effect'], 0.5)
        self.assertEqual(negative['normalized_effect'], -0.5)
        self.assertEqual(positive['magnitude_target'], negative['magnitude_target'])
        self.assertGreater(effect_record(2, -2, 0.5)['normalized_effect'], 1)

    def test_small_margin_is_not_stabilized_by_epsilon(self):
        row = effect_record(0, -1, 0.5)
        self.assertEqual(row['raw_margin_change'], 1)
        self.assertIsNone(row['normalized_effect'])
        self.assertFalse(row['normalization_valid'])

    def test_competitor_excludes_target_with_stable_tie(self):
        self.assertEqual(fixed_competitor(torch.tensor([2., 9., 2.]), 1), 0)

    def test_manual_patch_changes_only_one_position_without_mutation(self):
        original = torch.ones(1, 3, 2)
        result = decoder_patch(original, None, position=1, delta=torch.tensor([-2., 3.]))
        self.assertTrue(torch.equal(original, torch.ones_like(original)))
        self.assertTrue(torch.equal(result[0, 1], torch.tensor([-1., 4.])))
        self.assertTrue(torch.equal(result[0, 0], original[0, 0]))
        self.assertTrue(torch.equal(result[0, 2], original[0, 2]))

    def test_selection_uses_active_feature_mapping_and_is_reproducible(self):
        graph = SimpleNamespace(selected_features=torch.tensor([1, 3, 4, 6]),
            active_features=torch.tensor([[0, 0, i] for i in range(7)]),
            activation_values=torch.arange(1, 8).float(), adjacency_matrix=torch.zeros(5, 5))
        graph.adjacency_matrix[-1, :4] = torch.tensor([0.1, -3., 1., 0.2])
        config = {'sample_size': 3, 'top_direct_attribution_count': 1, 'seed': 0, 'include_node_ids': ['0_6_0']}
        a, b = choose_features(graph, config), choose_features(graph, config)
        self.assertEqual(a, b)
        self.assertEqual(a[0]['node_id'], '0_3_0')
        self.assertEqual(a[0]['graph_activation'], 4.)
        self.assertEqual(len({r['node_id'] for r in a}), 3)
        self.assertIn('0_6_0', [r['node_id'] for r in a])


if __name__ == '__main__':
    unittest.main()
