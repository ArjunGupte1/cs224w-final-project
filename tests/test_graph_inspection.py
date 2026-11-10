"""Check graph validation independently of gated model weights or CUDA."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ag_pruning.inspect_graph import inspect_graph


def example():
    # 2 selected features, 1 error, 1 input, 1 output. Rows=targets.
    matrix = torch.zeros(5, 5)
    matrix[0, 3], matrix[1, 0], matrix[4, 1] = 1.0, -0.5, 2.0
    return SimpleNamespace(adjacency_matrix=matrix, selected_features=torch.tensor([0, 2]),
        active_features=torch.tensor([[0, 0, 5], [0, 0, 8], [0, 0, 12]]),
        input_tokens=torch.tensor([7]), cfg=SimpleNamespace(n_layers=1),
        logit_targets=[SimpleNamespace(vocab_idx=42)])


class InspectionTests(unittest.TestCase):
    def test_selected_features_are_distinct_from_all_active_features(self):
        result = inspect_graph(example(), 42, torch.tensor([7]))
        self.assertEqual(result['selected_feature_nodes'], 2)
        self.assertEqual(result['all_active_features'], 3)
        self.assertEqual(result['negative_edges'], 1)
        self.assertEqual(result['nonzero_edges'], 3)

    def test_rejects_cycle(self):
        graph = example()
        graph.adjacency_matrix[3, 4] = 1.0
        with self.assertRaisesRegex(ValueError, 'cycle'):
            inspect_graph(graph, 42, torch.tensor([7]))

    def test_rejects_nonfinite_weight(self):
        graph = example()
        graph.adjacency_matrix[0, 3] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            inspect_graph(graph, 42, torch.tensor([7]))

    def test_rejects_wrong_target(self):
        with self.assertRaisesRegex(ValueError, 'target'):
            inspect_graph(example(), 43, torch.tensor([7]))

    def test_rejects_reversed_orientation(self):
        graph = example()
        graph.adjacency_matrix = graph.adjacency_matrix.T
        with self.assertRaisesRegex(ValueError, 'answer logit'):
            inspect_graph(graph, 42, torch.tensor([7]))


if __name__ == '__main__':
    unittest.main()
