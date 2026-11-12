"""Guard native FP32 measurements and prevent reuse of lower-precision graphs."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from ag_pruning.runtime import configure_fp32, precision_metadata, read_config, require_fp32, load_model

class PrecisionTests(unittest.TestCase):
    def test_native_readout_preserves_sub_bfloat16_changes(self):
        logits=torch.tensor([25.125,25.126],dtype=torch.float32)
        self.assertGreater(float(require_fp32(logits)[1]-logits[0]),0)
        rounded=logits.bfloat16()
        self.assertEqual(float(rounded[1]-rounded[0]),0)
        with self.assertRaises(ValueError): require_fp32(rounded)

    def test_default_config_is_fp32_and_old_precision_is_rejected(self):
        root=Path(__file__).resolve().parents[1]
        config=read_config(root/'configs/first_graph.json')
        self.assertEqual(config['model']['dtype'],'float32')
        config['model']['dtype']='bfloat16'
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'config.json';p.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError,'Re-extract'): read_config(p)

    def test_loader_passes_fp32_to_both_model_and_transcoders(self):
        from circuit_tracer.replacement_model.replacement_model_transformerlens import TransformerLensReplacementModel
        import yaml
        root=Path(__file__).resolve().parents[1]
        config=read_config(root/'configs/first_graph.json')
        prefix='hf://'+config['transcoders']['weights_repo_id']+'/'
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);tc=out/'config.yaml'
            tc.write_text(yaml.safe_dump({'transcoders':[prefix+str(i) for i in range(26)]}))
            model=torch.nn.Linear(2,2,dtype=torch.float32)
            transcoders=torch.nn.Linear(2,2,dtype=torch.float32)
            with patch('huggingface_hub.hf_hub_download',return_value=str(tc)), patch('circuit_tracer.utils.hf_utils.load_transcoders',return_value=transcoders) as tc_load, patch.object(TransformerLensReplacementModel,'from_pretrained_and_transcoders',return_value=model) as model_load, patch('ag_pruning.runtime.importlib.metadata.distribution') as distribution:
                distribution.return_value.read_text.return_value=json.dumps({'vcs_info':{'commit_id':config['circuit_tracer_commit']}})
                self.assertIs(load_model(config,out),model)
                self.assertEqual(tc_load.call_args.kwargs['dtype'],torch.float32)
                self.assertEqual(model_load.call_args.kwargs['dtype'],torch.float32)
                transcoders.to(torch.bfloat16)
                with self.assertRaisesRegex(ValueError,'transcoders'): load_model(config,out)

    def test_reduced_precision_modes_are_disabled(self):
        old=(torch.get_float32_matmul_precision(),torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
        try:
            configure_fp32();report=precision_metadata()
            self.assertEqual(report['float32_matmul_precision'],'highest')
            self.assertFalse(report['cuda_matmul_allow_tf32'])
            self.assertFalse(report['cudnn_allow_tf32'])
            with torch.autocast('cpu',dtype=torch.bfloat16):
                with self.assertRaisesRegex(ValueError,'autocast'): configure_fp32()
        finally:
            torch.set_float32_matmul_precision(old[0]);torch.backends.cuda.matmul.allow_tf32=old[1];torch.backends.cudnn.allow_tf32=old[2]

if __name__=='__main__':unittest.main()
