#!/usr/bin/env python3
"""Check installation and checkpoint access without loading model weights."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/first_graph.json')
    parser.add_argument('--require-cuda', action='store_true')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = ROOT / 'artifacts/environment' / f'preflight-{stamp}'
    out.mkdir(parents=True, exist_ok=False)
    report = {'host': socket.gethostname(), 'python': platform.python_version(),
              'executable': sys.executable, 'cuda_required': args.require_cuda,
              'packages': {}, 'storage': {}, 'checkpoints': {}, 'errors': []}
    for name in ['torch', 'circuit-tracer', 'transformer-lens', 'transformers', 'huggingface-hub']:
        try:
            report['packages'][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report['errors'].append(f'Missing package: {name}')
    try:
        direct_url = json.loads(importlib.metadata.distribution('circuit-tracer').read_text('direct_url.json') or '{}')
        report['circuit_tracer_commit'] = direct_url.get('vcs_info', {}).get('commit_id')
        if report['circuit_tracer_commit'] != config['circuit_tracer_commit']:
            report['errors'].append('Installed circuit-tracer commit differs from configuration')
    except importlib.metadata.PackageNotFoundError:
        pass
    check = subprocess.run([sys.executable, '-m', 'pip', 'check'], capture_output=True, text=True)
    report['pip_check'] = {'exit_code': check.returncode, 'output': check.stdout.strip()}
    if check.returncode:
        report['errors'].append('pip check failed')
    for var in ['AG_SCRATCH_ROOT', 'HF_HOME', 'HF_HUB_CACHE', 'TMPDIR']:
        value = os.environ.get(var)
        if not value or not Path(value).is_dir():
            report['errors'].append(f'Missing directory or environment variable: {var}; source scripts/env.sh')
        else:
            report['storage'][var] = {'path': value, 'free_bytes': shutil.disk_usage(value).free}
    try:
        import torch
        import circuit_tracer
        from circuit_tracer.replacement_model.replacement_model_transformerlens import TransformerLensReplacementModel
        from circuit_tracer.utils import create_graph_files
        report['full_transformerlens_backend_import'] = True
        report['torch_cuda_build'] = torch.version.cuda
        if args.require_cuda:
            report['cuda_available'] = torch.cuda.is_available()
            if not report['cuda_available']:
                report['errors'].append('CUDA unavailable; run this check within a GPU allocation')
            else:
                report['gpu'] = torch.cuda.get_device_name(0)
                report['gpu_memory_bytes'] = torch.cuda.get_device_properties(0).total_memory
                report['bfloat16_supported'] = torch.cuda.is_bf16_supported()
                if not report['bfloat16_supported']:
                    report['errors'].append('Configured bfloat16 is unsupported by allocated GPU')
    except Exception as exc:
        report['errors'].append(f'Package import failed: {type(exc).__name__}: {exc}')
    try:
        from huggingface_hub import HfApi, hf_hub_download, hf_hub_url, get_hf_file_metadata
        api = HfApi()
        for key in ['model', 'transcoders']:
            spec = config[key]
            try:
                info = api.model_info(spec['repo_id'], revision=spec.get('revision') or 'main')
                spec['revision'] = info.sha
                # Metadata can be public even when actual gated files are inaccessible.
                config_name = 'config.yaml' if key == 'transcoders' else 'config.json'
                local_config = hf_hub_download(spec['repo_id'], config_name, revision=info.sha)
                if key == 'transcoders':
                    import yaml
                    transcoder_config = yaml.safe_load(Path(local_config).read_text())
                    weight_refs = transcoder_config['transcoders']
                    weight_repo = 'google/gemma-scope-2b-pt-transcoders'
                    weight_info = api.model_info(weight_repo, revision=spec.get('weights_revision') or 'main')
                    spec['weights_repo_id'] = weight_repo
                    spec['weights_revision'] = weight_info.sha
                    for ref in weight_refs:
                        prefix = f'hf://{weight_repo}/'
                        if not ref.startswith(prefix):
                            raise ValueError('Unexpected transcoder weight repository')
                        get_hf_file_metadata(hf_hub_url(weight_repo, ref[len(prefix):], revision=weight_info.sha), token=api.token)
                    report['transcoder_weights'] = {'repo_id': weight_repo, 'revision': weight_info.sha, 'accessible_files': len(weight_refs)}
                report['checkpoints'][key] = {'repo_id': spec['repo_id'], 'revision': info.sha,
                                               'config_access': True}
            except Exception as exc:
                # Deliberately avoid request headers or raw credentials in reports.
                status = getattr(getattr(exc, 'response', None), 'status_code', None)
                report['checkpoints'][key] = {'repo_id': spec['repo_id'],
                                               'revision': spec.get('revision'), 'config_access': False,
                                               'error_type': type(exc).__name__, 'http_status': status}
                report['errors'].append(f'{key} access failed: {type(exc).__name__} (HTTP {status})')
    except ImportError:
        report['errors'].append('huggingface_hub unavailable; cannot check checkpoint access')
    if all(v.get('config_access') for v in report['checkpoints'].values()) and len(report['checkpoints']) == 2:
        config['status'] = 'revisions_resolved_unexecuted'
        (out / 'config.resolved.json').write_text(json.dumps(config, indent=2) + '\n')
    report['status'] = 'failed' if report['errors'] else 'passed'
    (out / 'preflight.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    print(f'Report: {out}')
    return bool(report['errors'])


if __name__ == '__main__':
    sys.exit(main())
