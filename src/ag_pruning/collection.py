"""One collection lifecycle for extraction, labels, and joint-mask diagnostics."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import traceback

from .runtime import ROOT, load_model, read_config, source_manifest, write_json, precision_metadata


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def shared_snapshot():
    """Publish one content-addressed source/environment snapshot, safe across jobs."""
    manifest = source_manifest()
    freeze = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
    identity = {'source_sha256': manifest, 'requirements': freeze, 'python': sys.version}
    parent = ROOT / 'artifacts/provenance'
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / fingerprint(identity)
    if not dest.exists():
        stage = Path(tempfile.mkdtemp(prefix='.staging-', dir=parent))
        try:
            for rel, digest in manifest.items():
                target = stage / 'source' / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / rel, target)
                if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                    raise ValueError('Source changed while snapshotting; retry')
            write_json(stage / 'manifest.json', identity)
            with (parent / '.publish.lock').open('a') as guard:
                fcntl.flock(guard, fcntl.LOCK_EX)
                if not dest.exists():
                    stage.rename(dest)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    return str(dest.relative_to(ROOT))


@contextmanager
def run_lock(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f'Another collector owns {out}') from None
        yield


def bind_run(out, contract):
    path = out / 'manifest.json'
    if path.exists():
        previous = json.loads(path.read_text())
        if previous['contract'] != contract:
            raise ValueError('Resume contract changed (inputs/config/source/environment); use a new output directory')
        return previous
    manifest = {'contract': contract, 'status': 'running', 'prompts': {}}
    write_json(path, manifest)
    return manifest


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log
    def write(self, text):
        self.stream.write(text)
        self.log.write(text)
        self.log.flush()
    def flush(self):
        self.stream.flush()
        self.log.flush()


def main(default_operation=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', nargs='?', choices=['graph', 'knockouts', 'joint-mask', 'align', 'collect'], default=default_operation or 'collect')
    parser.add_argument('--config', type=Path, help='Pinned model config for graph/collect; existing knockout config otherwise')
    parser.add_argument('--prompts', type=Path, help='JSON list or JSONL prompt records with unique id/text/expected_continuation')
    parser.add_argument('--graph-run', type=Path, help='Existing saved graph run for knockouts/joint-mask')
    parser.add_argument('--out', type=Path, help='New batch output directory; reuse exactly this path to resume')
    parser.add_argument('--align-margin', action=argparse.BooleanOptionalAction, default=True, help='Compute fixed-candidate margin attribution before labels; disable explicitly with --no-align-margin')
    parser.add_argument('--all-features', action='store_true', help='Label all graph-selected feature candidates')
    parser.add_argument('--validate-nodes', type=int, default=16, help='Full repeated/independent/restoration checks for first N selected nodes')
    parser.add_argument('--diagnostic-logits', action='store_true', help='Save full logits for checked nodes; default stores baseline plus two logits per label')
    parser.add_argument('--export-csv', action='store_true', help='Also export a derived CSV')
    parser.add_argument('--viewer', action='store_true', default=default_operation == 'graph', help='Export viewer JSON during graph extraction')
    args = parser.parse_args()
    if args.validate_nodes < 1:
        parser.error('At least one fully checked node is required')
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run in a Slurm GPU allocation')
    import torch
    from circuit_tracer.graph import Graph
    from .extract import extract
    from .knockouts import run_knockouts
    from .joint_mask import run_joint_mask
    from .margin import run_alignment
    if not torch.cuda.is_available():
        parser.error('CUDA required for FP32 collection')
    uses_saved = args.operation in ['knockouts', 'joint-mask', 'align']
    if args.prompts and uses_saved:
        parser.error('--prompts is for graph/collect operations')
    if args.graph_run and not uses_saved:
        parser.error('--graph-run is for knockouts/joint-mask operations')
    config_path = args.config or ROOT / ('configs/first_knockouts.json' if uses_saved else 'configs/first_graph.json')
    supplied = json.loads(config_path.read_text())
    reference = args.graph_run or supplied.get('graph_run_dir')
    if uses_saved and not reference:
        parser.error('Provide --graph-run pointing to an existing FP32 graph directory')
    source_graph = (ROOT / reference).resolve() if uses_saved else None
    model_config = read_config(source_graph / 'config.resolved.json' if uses_saved else config_path)
    if uses_saved:
        saved_baseline = json.loads((source_graph / 'baseline.json').read_text())
        prompts = [saved_baseline['prompt']]
        label_config = supplied
    else:
        if args.prompts:
            text = args.prompts.read_text()
            prompts = json.loads(text) if text.lstrip().startswith('[') else [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            prompts = [json.loads((ROOT / model_config['prompt_file']).read_text())]
        label_config = json.loads((ROOT / 'configs/first_knockouts.json').read_text())
    if not prompts or len({p['id'] for p in prompts}) != len(prompts):
        parser.error('Prompt IDs must be nonempty and unique')
    for p in prompts:
        if not p['id'] or Path(p['id']).name != p['id'] or p['id'] in ['.', '..'] or not p['text'] or not p['expected_continuation']:
            parser.error('Each prompt requires a safe id, text, and expected_continuation')
    label_config = {**label_config, 'validation_count': args.validate_nodes, 'export_csv': args.export_csv, 'labels_filename': 'labels.jsonl', 'report_rows': 16, 'write_selection_file': False, 'diagnostic_logits': args.diagnostic_logits}
    label_config.pop('graph_run_dir', None)
    label_config.pop('status', None)
    if not args.config and (not uses_saved or args.graph_run):
        label_config['include_node_ids'] = []
    if args.all_features:
        label_config['candidate_mode'] = 'all'
    snapshot = shared_snapshot()
    contract = {'operation': args.operation, 'model_config': model_config, 'label_config': label_config,
                'prompts': prompts, 'snapshot': snapshot, 'viewer': args.viewer, 'align_margin': args.align_margin,
                'source_graph': str(source_graph) if uses_saved else None,
                'graph_sha256': hashlib.sha256((source_graph / 'graph.pt').read_bytes()).hexdigest() if uses_saved else None,
                'source_baseline': saved_baseline if uses_saved else None}
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    out = (args.out or ROOT / 'artifacts/runs' / stamp).resolve()
    with run_lock(out):
        manifest = bind_run(out, contract)
        if manifest['status'] == 'complete':
            print(f'Already complete: {out}')
            return 0
        with (out / 'run.log').open('a') as log:
            old_stdout, old_stderr = sys.stdout, sys.stderr
            sys.stdout, sys.stderr = Tee(old_stdout, log), Tee(old_stderr, log)
            try:
                print(f'Collection directory: {out}', flush=True)
                manifest['status'] = 'running'
                manifest.setdefault('attempts', []).append({'job_id': os.environ['SLURM_JOB_ID'], 'host': socket.gethostname(), 'gpu': torch.cuda.get_device_name(0), 'at': stamp})
                write_json(out / 'manifest.json', manifest)
                torch.manual_seed(model_config['seed'])
                model = load_model(model_config, out)
                manifest['precision'] = precision_metadata()
                write_json(out / 'manifest.json', manifest)
                for prompt in prompts:
                    pid = prompt['id']
                    if manifest['prompts'].get(pid, {}).get('status') == 'complete':
                        continue
                    target = out / pid
                    target.mkdir(exist_ok=True)
                    try:
                        graph_dir = source_graph or target
                        config = {**model_config, 'prompt': prompt, 'export_viewer': args.viewer}
                        config['visualization'] = {**model_config['visualization'], 'slug': pid}
                        if not uses_saved and not (target / 'graph_summary.json').exists():
                            write_json(target / 'config.resolved.json', config)
                            graph_summary = extract(model, config, prompt, target)
                            write_json(target / 'graph_summary.json', graph_summary)
                        if args.operation != 'graph':
                            graph = Graph.from_pt(str(graph_dir / 'graph.pt'))
                            baseline = json.loads((graph_dir / 'baseline.json').read_text())
                            write_json(target / 'config.resolved.json', {'model': model_config, 'labels': label_config, 'source_graph': str(graph_dir)}) if uses_saved else None
                            if args.operation == 'align' or (args.align_margin and args.operation in ['knockouts','collect']):
                                run_alignment(model,graph,baseline,target/'alignment',graph_dir/'graph.pt')
                            if args.operation in ['knockouts', 'collect']:
                                summary = run_knockouts(model, graph, baseline, label_config, target)
                                write_json(target / 'summary.json', summary)
                            elif args.operation == 'joint-mask':
                                run_joint_mask(model, graph, baseline, target / 'joint-mask')
                            del graph
                        manifest['prompts'][pid] = {'status': 'complete', 'directory': pid}
                    except Exception as exc:
                        traceback.print_exc()
                        manifest['prompts'][pid] = {'status': 'failed', 'directory': pid, 'error': str(exc)}
                    write_json(out / 'manifest.json', manifest)
                manifest['status'] = 'complete' if all(p.get('status') == 'complete' for p in manifest['prompts'].values()) else 'incomplete'
                write_json(out / 'manifest.json', manifest)
                return 0 if manifest['status'] == 'complete' else 1
            except Exception as exc:
                manifest['status'] = 'failed'
                manifest['error'] = str(exc)
                write_json(out / 'manifest.json', manifest)
                traceback.print_exc()
                return 1
            finally:
                sys.stdout, sys.stderr = old_stdout, old_stderr
