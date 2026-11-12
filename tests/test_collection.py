"""Exercise recovery, contract protection, and sampled validation without a GPU."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ag_pruning.collection import bind_run, run_lock, shared_snapshot
from ag_pruning.joint_mask import run_joint_mask
from ag_pruning.knockouts import read_label_rows, run_knockouts


class CollectionTests(unittest.TestCase):
    def test_recovery_discards_only_torn_tail(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'labels.jsonl'
            p.write_bytes(b'{"node_id":"a"}\n{"node_id":')
            self.assertEqual(read_label_rows(p), [{'node_id':'a'}])
            with p.open('a') as h: h.write('{"node_id":"b"}\n')
            self.assertEqual(len(read_label_rows(p)), 2)

    def test_complete_last_record_without_newline_is_kept(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'labels.jsonl'; p.write_text('{"node_id":"a"}')
            self.assertEqual(len(read_label_rows(p)), 1)
            self.assertTrue(p.read_bytes().endswith(b'\n'))

    def test_corrupt_committed_row_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'labels.jsonl'; p.write_text('{bad}\n')
            with self.assertRaises(ValueError): read_label_rows(p)

    def test_resume_rejects_changed_contract(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); bind_run(p, {'prompt':'A', 'snapshot':'old'})
            with self.assertRaises(ValueError): bind_run(p, {'prompt':'B', 'snapshot':'old'})
            with self.assertRaises(ValueError): bind_run(p, {'prompt':'A', 'snapshot':'new'})

    def test_concurrent_writer_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with run_lock(Path(d)):
                with self.assertRaises(ValueError):
                    with run_lock(Path(d)): pass

    def test_provenance_is_shared_and_changes_with_source(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/'src').mkdir(); source=root/'src/example.py'
            source.write_text('version one')
            def manifest(): return {'src/example.py':hashlib.sha256(source.read_bytes()).hexdigest()}
            with patch('ag_pruning.collection.ROOT',root), patch('ag_pruning.collection.source_manifest',side_effect=manifest), patch('subprocess.check_output',return_value='torch==pinned'):
                first=shared_snapshot(); self.assertEqual(first,shared_snapshot())
                source.write_text('version two')
                self.assertNotEqual(first,shared_snapshot())
                self.assertEqual((root/first/'source/src/example.py').read_text(),'version one')

    def test_primary_only_rows_and_resume_do_not_repeat_completed_knockouts(self):
        class Model:
            cfg=SimpleNamespace(device='cpu')
            hook_dict={}
            tokenizer=SimpleNamespace(decode=lambda ids: str(ids[0]))
            feature_output_hook='hook_mlp_out'
            transcoders=SimpleNamespace(_get_decoder_vectors=lambda l, ids: torch.tensor([[float(ids[0])+1,0,0]]))
            current_patch=None
            zero_calls=0
            def eval(self): pass
            def __call__(self, inputs):
                logits=torch.tensor([[[5.,2.,0.]]])
                return self.current_patch(logits,None) if self.current_patch else logits
            def get_activations(self, inputs): return self(inputs), torch.ones(1,1,2)
            def feature_intervention(self, inputs, specs, **kwargs):
                logits=self(inputs)
                for layer,pos,feature,value in specs:
                    if value==0:
                        self.zero_calls+=1; logits[0,0,0]-=feature+1
                return logits,None
            @contextmanager
            def hooks(self, hooks):
                self.current_patch=hooks[0][1]
                try: yield
                finally: self.current_patch=None
        candidates=[{'node_id':f'0_{f}_0','layer':0,'position':0,'feature_index':f,'graph_activation':1.,'graph_direct_target_attribution':float(f+1)} for f in range(2)]
        graph=SimpleNamespace(input_tokens=torch.tensor([1]), logit_targets=[SimpleNamespace(vocab_idx=0)],selected_features=torch.tensor([0,1]))
        baseline={'input_token_ids':[1],'answer_id':0,'top_predictions':[{'id':0,'logit':5.}]}
        config={'freeze_attention':False,'constrained_layers':None,'repeats_per_feature':2,'sample_size':2,
                'normalization_min_margin':.5,'saved_logit_atol':.25,'within_run_logit_atol':1e-4,
                'validation_count':1,'diagnostic_logits':False,'export_csv':False,'labels_filename':'labels.jsonl'}
        with tempfile.TemporaryDirectory() as d, patch('ag_pruning.knockouts.choose_features',return_value=candidates), patch('torch.cuda.synchronize'), patch('torch.cuda.reset_peak_memory_stats'), patch('torch.cuda.max_memory_allocated',return_value=0):
            model=Model(); out=Path(d)
            first=run_knockouts(model,graph,baseline,config,out)
            calls=model.zero_calls
            second=run_knockouts(model,graph,baseline,config,out)
            self.assertEqual(model.zero_calls,calls)
            rows=read_label_rows(out/'labels.jsonl')
            self.assertEqual([r['validation_status'] for r in rows],['full','primary_only'])
            self.assertEqual(first['fully_validated_features'],1)
            self.assertEqual(second['sample_size'],2)
            self.assertFalse((out/'knockouts.csv').exists())
            self.assertFalse((out/'final_logits.pt').exists())
            self.assertTrue((out/'baseline_logits.pt').exists())
            graph.active_features=torch.tensor([[0,0,0],[0,0,1]])
            graph.adjacency_matrix=torch.tensor([[0.,0.,0.],[0.,0.,0.],[1.,2.,0.]])
            joint=run_joint_mask(model,graph,baseline,out/'joint-mask',keep_count=1)
            self.assertEqual(joint['competitor_id'],1)
            self.assertEqual(joint['results']['all_kept']['margin'],3.)
            self.assertEqual(joint['results']['top64_kept']['margin'],2.)

if __name__=='__main__': unittest.main()
