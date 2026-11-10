#!/usr/bin/env python3
"""Run the authorized one-prompt individual-knockout sanity experiment."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ag_pruning.runtime import load_model, read_config, source_manifest, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/first_knockouts.json')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run inside a Slurm GPU allocation')
    import torch
    from circuit_tracer.graph import Graph
    from ag_pruning.knockouts import run_knockouts
    from ag_pruning.record_knockouts import record_success
    if not torch.cuda.is_available():
        parser.error('CUDA unavailable')
    graph_dir = ROOT / config['graph_run_dir']
    saved_config = read_config(graph_dir / 'config.resolved.json')
    baseline = json.loads((graph_dir / 'baseline.json').read_text())
    graph = Graph.from_pt(str(graph_dir / 'graph.pt'))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    out = ROOT / 'artifacts/first-knockouts' / f'{stamp}-france'
    (out / 'environment').mkdir(parents=True, exist_ok=False)
    config['source_graph_sha256'] = hashlib.sha256((graph_dir / 'graph.pt').read_bytes()).hexdigest()
    config['model_configuration'] = saved_config
    write_json(out / 'config.resolved.json', config)
    manifest = source_manifest()
    write_json(out / 'environment/source-sha256.json', manifest)
    for relative in manifest:
        destination = out / 'environment/source' / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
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
            model = load_model(saved_config, out)
            summary = run_knockouts(model, graph, baseline, config, out)
            write_json(out / 'summary.json', summary)
            try:
                record_success(ROOT, out, summary, os.environ['SLURM_JOB_ID'])
            except Exception as record_error:
                write_json(out / 'record_update.json', {'status': 'failed', 'error': str(record_error)})
                traceback.print_exc()
                return 1
            print(json.dumps(summary, indent=2), flush=True)
        except Exception as exc:
            write_json(out / 'summary.json', {'status': 'failed', 'error_type': type(exc).__name__, 'error': str(exc)})
            traceback.print_exc()
            return 1
        finally:
            sys.stdout, sys.stderr = old_out, old_err
    return 0


if __name__ == '__main__':
    sys.exit(main())
