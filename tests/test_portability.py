"""A fresh checkout must not require the original author's filesystem layout."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]

class PortabilityTests(unittest.TestCase):
    def test_environment_resolves_moved_checkout_and_generic_cache(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);clone=base/'teammate checkout';(clone/'scripts').mkdir(parents=True)
            shutil.copy2(ROOT/'scripts/env.sh',clone/'scripts/env.sh')
            env={'PATH':os.environ['PATH'],'HOME':str(base/'home')}
            command=['bash','-c','source "$1"; printf "%s\\n" "$AG_PROJECT_ROOT" "$AG_SCRATCH_ROOT" "$AG_VENV_PATH"','bash',str(clone/'scripts/env.sh')]
            result=subprocess.check_output(command,env=env,cwd='/tmp',text=True).splitlines()
            default=base/'home/.cache/ag-pruning'
            self.assertEqual(result,[str(clone),str(default),str(default/'envs/circuit-tracer')])
            env['XDG_CACHE_HOME']=str(base/'cache')
            result=subprocess.check_output(command,env=env,cwd='/tmp',text=True).splitlines()
            self.assertEqual(result[1],str(base/'cache/ag-pruning'))
            env['AG_SCRATCH_ROOT']=str(base/'allocated scratch')
            result=subprocess.check_output(command,env=env,cwd='/tmp',text=True).splitlines()
            self.assertEqual(result[1],str(base/'allocated scratch'))

    def test_default_knockout_profile_has_no_private_run_or_feature(self):
        profile=json.loads((ROOT/'configs/first_knockouts.json').read_text())
        self.assertFalse(profile.get('graph_run_dir'))
        self.assertEqual(profile['include_node_ids'],[])

    def test_active_runtime_contains_no_author_absolute_paths(self):
        for folder in ['scripts','src','configs']:
            for path in (ROOT/folder).rglob('*'):
                if path.suffix not in ['.py','.sh','.sbatch','.json']:continue
                text=path.read_text()
                self.assertNotIn('/home/users/arjgupte/',text,str(path))
                self.assertNotIn('/scratch/users/arjgupte/',text,str(path))

if __name__=='__main__':unittest.main()
