"""Soft-cap-aware directions, signed cancellation, and fixed-candidate alignment."""
from contextlib import contextmanager
import json
import subprocess
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ag_pruning.margin import margin_directions, margin_adjacency, run_alignment
from ag_pruning.analysis import join_alignment, analyze


class MarginTests(unittest.TestCase):
    def test_softcap_margin_direction_matches_autograd(self):
        w=torch.tensor([[2.,-1.,.2],[.5,3.,1.]],dtype=torch.float64)
        h=torch.tensor([.8,-.3],dtype=torch.float64,requires_grad=True)
        z=h@w+torch.tensor([.2,-.1,.4],dtype=torch.float64)
        for cap in [0.,3.]:
            y=cap*(z/cap).tanh() if cap else z
            expected=torch.autograd.grad(y[0]-y[1],h,retain_graph=True)[0]
            actual=margin_directions(w,z.detach(),0,1,cap)[2]
            self.assertTrue(torch.allclose(actual,expected,atol=1e-12,rtol=1e-12))
        with self.assertRaises(ValueError): margin_directions(w,z,0,0,0)

    def test_cancellation_precedes_influence_abs_and_internal_edges_preserved(self):
        a=torch.zeros(4,4); a[1,0]=7; a[-1,:3]=torch.tensor([3.,4.,5.])
        original=a.clone()
        result=margin_adjacency(a,torch.tensor([5.,-2.,1.]),torch.tensor([5.,-1.,4.]))
        self.assertTrue(torch.equal(result[-1],torch.tensor([0.,-1.,-3.,0.])))
        self.assertTrue(torch.equal(result[:-1],original[:-1]))
        self.assertTrue(torch.equal(a,original))

    def test_runtime_maps_original_selected_candidates(self):
        class Context:
            logits=torch.tensor([[[5.,2.,0.]]])
            activation_matrix=torch.sparse_coo_tensor(torch.tensor([[0,0],[0,0],[0,2]]),torch.tensor([1.,2.]),(1,1,3)).coalesce()
            _resid_activations=[None,None]
            @contextmanager
            def install_hooks(self,model): yield
            def compute_batch(self, layers,positions,inject_values):
                return inject_values[:,0,None]*torch.tensor([[1.,2.,3.,4.]])
        class Unembed:
            W_U=torch.tensor([[5.,2.,0.],[0.,0.,0.]])
            def __call__(self,x): return x@self.W_U
        class Model:
            cfg=SimpleNamespace(device='cpu',n_layers=1,output_logits_soft_cap=0.)
            hook_dict={}
            unembed=Unembed()
            tokenizer=SimpleNamespace(decode=lambda x:str(x))
            def eval(self): pass
            def setup_attribution(self,inputs): return Context()
            def forward(self,inputs,stop_at_layer): return torch.tensor([[[1.,0.]]]).expand(4,-1,-1)
            def ln_final(self,residual): return residual
        matrix=torch.zeros(4,4);matrix[-1,:3]=torch.tensor([16/3,8.,32/3])
        graph=SimpleNamespace(input_tokens=torch.tensor([1]),logit_targets=[SimpleNamespace(vocab_idx=0)],
            selected_features=torch.tensor([1]),active_features=torch.tensor([[0,0,0],[0,0,2]]),
            activation_values=torch.tensor([1.,2.]),adjacency_matrix=matrix)
        baseline={'input_token_ids':[1],'answer_id':0,'top_predictions':[{'id':0,'logit':5.}]}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);source=p/'graph.pt';source.write_bytes(b'original graph')
            result=run_alignment(Model(),graph,baseline,p/'alignment',source)
            scores=[json.loads(l) for l in (p/'alignment/margin_scores.jsonl').read_text().splitlines()]
            self.assertEqual(scores[0]['node_id'],'0_2_0')
            self.assertEqual(scores[0]['graph_direct_margin_attribution'],6.)
            label={'node_id':'0_2_0','graph_row':0,'layer':0,'position':0,'feature_index':2,
                   'baseline_margin':3.,'intervened_margin':2.,'raw_margin_change':1.,'graph_direct_target_attribution':5.,'graph_abs_influence':.2}
            label_base={**baseline,'competitor_id':1,'baseline_margin':3.}
            joined=join_alignment([label],label_base,result,scores,result['source_graph_sha256'])
            report=analyze(joined,1)
            self.assertEqual(report['comparison_status'],'margin_baselines_available')
            self.assertIn('margin_direct_attribution',report['baselines'])
            (p/'baseline.json').write_text(json.dumps(label_base))
            (p/'config.resolved.json').write_text(json.dumps({'source_graph_sha256':result['source_graph_sha256']}))
            (p/'labels.jsonl').write_text(json.dumps(label)+'\n')
            (p/'summary.json').write_text(json.dumps({'status':'individual_knockouts_validated','candidate_universe_size':1}))
            cli=Path(__file__).resolve().parents[1]/'scripts/analyze.py'
            subprocess.run([sys.executable,str(cli),str(p/'labels.jsonl'),'--alignment',str(p/'alignment'),'--out',str(p/'report')],check=True,capture_output=True)
            written=json.loads((p/'report/metrics.json').read_text())
            self.assertEqual(len(written['baselines']),4)
            self.assertEqual(written['comparison_status'],'margin_baselines_available')
            self.assertTrue((p/'report/comparison.png').exists())
            for change in [{'competitor_id':2},{'target_id':2},{'input_token_ids':[2]}, {'source_graph_sha256':'wrong'}, {'baseline_margin':4.}]:
                with self.assertRaises(ValueError): join_alignment([label],label_base,{**result,**change},scores,result['source_graph_sha256'])
            with self.assertRaises(ValueError): join_alignment([label],label_base,result,[],result['source_graph_sha256'])

if __name__=='__main__': unittest.main()
