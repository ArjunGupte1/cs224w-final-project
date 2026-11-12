import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ag_pruning.analysis import analyze, average_ranks, spearman

class AnalysisTests(unittest.TestCase):
    def test_ties_and_undefined_correlations(self):
        self.assertEqual(average_ranks([3,1,1]),[3,1.5,1.5])
        self.assertAlmostEqual(spearman([1,1,2],[1,2,3]),3**.5/2)
        self.assertIsNone(spearman([1,1],[2,3]))
        self.assertIsNone(spearman([1],[2]))
    def test_topk_uses_stable_ties_and_does_not_clip(self):
        rows=[{'node_id':str(i),'graph_row':i,'baseline_margin':5.,'intervened_margin':5.-effect,'raw_margin_change':effect,'graph_direct_target_attribution':attr} for i,attr,effect in [(2,-3,1),(1,3,4),(3,0,2)]]
        result=analyze(rows,100,ks=[1,2,5])
        self.assertFalse(result['complete_candidate_coverage'])
        self.assertEqual(result['baselines']['direct_attribution']['topk'][0]['attribution_top'],['1'])
        self.assertEqual(result['baselines']['direct_attribution']['topk'][0]['overlap_fraction'],1)
        self.assertEqual(result['baselines']['direct_attribution']['topk'][1]['overlap_fraction'],.5)
        self.assertIsNone(result['baselines']['direct_attribution']['topk'][2]['overlap_fraction'])
        with self.assertRaises(ValueError): analyze(rows+rows,100)
        rows[0]['raw_margin_change']=10
        with self.assertRaises(ValueError): analyze(rows,100)

    def test_influence_is_separate_and_uses_the_same_candidates(self):
        rows=[{'node_id':str(i),'graph_row':i,'baseline_margin':5.,'intervened_margin':5.-i,
               'raw_margin_change':i,'graph_direct_target_attribution':4-i,'graph_abs_influence':float(i)} for i in [1,2,3]]
        result=analyze(rows,3,ks=[1])
        direct=result['baselines']['direct_attribution']
        influence=result['baselines']['circuit_tracer_node_influence']
        self.assertAlmostEqual(direct['spearman_magnitude'],-1)
        self.assertAlmostEqual(influence['spearman_magnitude'],1)
        self.assertEqual(influence['topk'][0]['overlap_count'],1)
        self.assertEqual(direct['topk'][0]['overlap_count'],0)
        rows[0]['graph_abs_influence']=-1
        with self.assertRaises(ValueError): analyze(rows,3)
        del rows[0]['graph_abs_influence']
        with self.assertRaises(ValueError): analyze(rows,3)

if __name__=='__main__': unittest.main()
