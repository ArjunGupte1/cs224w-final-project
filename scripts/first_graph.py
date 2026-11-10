#!/usr/bin/env python3
"""Generate the first graph inside a Slurm GPU allocation."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ag_pruning.runtime import read_config, load_model, source_manifest, write_json
from ag_pruning.extract import extract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/first_graph.json')
    args = parser.parse_args()
    config = read_config(args.config)
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run within a Slurm GPU allocation, not on the login node')
    import torch
    if not torch.cuda.is_available():
        parser.error('CUDA unavailable in this allocation')
    if not torch.cuda.is_bf16_supported():
        parser.error('Allocated GPU does not support configured bfloat16')
    prompt = json.loads((ROOT / config['prompt_file']).read_text())
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    out = ROOT / 'artifacts/first-graph' / f'{stamp}-{config["run_name"]}'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'environment').mkdir()
    config['prompt'] = prompt
    write_json(out / 'config.resolved.json', config)
    write_json(out / 'environment/source-sha256.json', source_manifest())
    (out / 'environment/requirements.freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True))
    write_json(out / 'environment/runtime.json', {'host': socket.gethostname(), 'python': sys.version,
        'torch': torch.__version__, 'cuda_build': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
        'slurm_job_id': os.environ['SLURM_JOB_ID']})
    torch.manual_seed(config['seed'])
    class Tee:
        def __init__(self, stream, log): self.stream, self.log = stream, log
        def write(self, data): self.stream.write(data); self.log.write(data); self.log.flush()
        def flush(self): self.stream.flush(); self.log.flush()
    with (out / 'run.log').open('w') as log:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(old_out, log), Tee(old_err, log)
        try:
            print(f'Run directory: {out}', flush=True)
            write_json(out / 'summary.json', {'status': 'running'})
            model = load_model(config, out)
            result = extract(model, config, prompt, out)
            result['status'] = 'generated_and_structurally_validated'
            write_json(out / 'summary.json', result)
            print(json.dumps(result, indent=2))
        except Exception as exc:
            write_json(out / 'summary.json', {'status': 'failed', 'error_type': type(exc).__name__, 'error': str(exc)})
            traceback.print_exc()
            return 1
        finally:
            sys.stdout, sys.stderr = old_out, old_err
    return 0


if __name__ == '__main__':
    sys.exit(main())
