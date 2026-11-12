"""Presentation generation must exclude unverified data and escape LaTeX."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
MODULE=Path(__file__).resolve().parents[1]/'scripts/milestone.py'
spec=importlib.util.spec_from_file_location('milestone',MODULE)
milestone=importlib.util.module_from_spec(spec);spec.loader.exec_module(milestone)

class MilestoneTests(unittest.TestCase):
    def test_unfinished_or_failed_labels_are_not_presented(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            with self.assertRaises(ValueError): milestone.load_example(p,p/'analysis')
            for summary in [{'status':'running'}, {'status':'individual_knockouts_validated','all_checks_passed':False}]:
                (p/'summary.json').write_text(json.dumps(summary))
                with self.assertRaises(ValueError): milestone.load_example(p,p/'analysis')
            (p/'summary.json').write_text(json.dumps({'status':'individual_knockouts_validated','all_checks_passed':True,'sample_size':1}))
            (p/'labels.jsonl').write_text('{"node_id":')
            with self.assertRaises(ValueError): milestone.load_example(p,p/'analysis')
    def test_latex_escaping_for_node_ids_and_prompt_text(self):
        self.assertEqual(milestone.tex('12_2082_13 & 5%'),r'12\_2082\_13 \& 5\%')
        self.assertEqual(milestone.tex('{x}'),r'\{x\}')

if __name__=='__main__':unittest.main()
