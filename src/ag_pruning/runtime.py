"""Pinned checkpoint loading and small provenance helpers."""
import hashlib
import importlib.metadata
import json
import os
import tempfile
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]


def write_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.' + path.name, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(json.dumps(value, indent=2) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_config(path):
    config = json.loads(Path(path).read_text())
    for spec, key in [(config['model'], 'revision'), (config['transcoders'], 'revision'),
                      (config['transcoders'], 'weights_revision')]:
        if not re.fullmatch(r'[0-9a-f]{40}', spec.get(key) or ''):
            raise ValueError(f'Missing immutable checkpoint {key}')
    if config['model']['backend'] != 'transformerlens' or config['model']['dtype'] != 'float32':
        raise ValueError('Collection requires TransformerLens/float32. Re-extract historical bfloat16 graphs in a fresh output directory; casting old measurements does not restore precision.')
    for key in ['batch_size', 'max_feature_nodes']:
        if not isinstance(config['attribution'][key], int) or config['attribution'][key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    if config['attribution']['target_mode'] != 'explicit_answer_token_id':
        raise ValueError('Unsupported attribution target mode')
    return config


def load_model(config, output_dir):
    import torch
    import yaml
    configure_fp32()
    if config['model']['dtype'] != 'float32':
        raise ValueError('Model and transcoders must be loaded in float32')
    from huggingface_hub import hf_hub_download
    from circuit_tracer.utils.hf_utils import load_transcoders
    from circuit_tracer.replacement_model.replacement_model_transformerlens import TransformerLensReplacementModel
    actual = json.loads(importlib.metadata.distribution('circuit-tracer').read_text('direct_url.json'))
    if actual.get('vcs_info', {}).get('commit_id') != config['circuit_tracer_commit']:
        raise ValueError('Installed circuit-tracer source revision differs from config')
    spec = config['transcoders']
    path = hf_hub_download(spec['repo_id'], 'config.yaml', revision=spec['revision'])
    tc = yaml.safe_load(Path(path).read_text())
    prefix = f"hf://{spec['weights_repo_id']}/"
    if len(tc['transcoders']) != 26 or any(not r.startswith(prefix) for r in tc['transcoders']):
        raise ValueError('Unexpected GemmaScope layer count or weight repository')
    tc['transcoders'] = [r + '?revision=' + spec['weights_revision'] for r in tc['transcoders']]
    tc.update(repo_id=spec['repo_id'], revision=spec['revision'],
              scan_name=f"{spec['repo_id']}@{spec['revision']}")
    (output_dir / 'transcoders.resolved.yaml').write_text(yaml.safe_dump(tc))
    transcoders = load_transcoders(tc, device=torch.device('cuda'), dtype=torch.float32)
    model = TransformerLensReplacementModel.from_pretrained_and_transcoders(
        config['model']['repo_id'], transcoders, revision=config['model']['revision'],
        device='cuda', dtype=torch.float32)
    for name, module in [('model', model), ('transcoders', transcoders)]:
        if any(p.is_floating_point() and p.dtype != torch.float32 for p in (*module.parameters(), *module.buffers())):
            raise ValueError(f'{name} contains non-FP32 floating parameters/buffers')
    return model


def source_manifest():
    paths = [p for folder in ['src', 'scripts', 'configs', 'data/prompts']
             for p in (ROOT / folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def configure_fp32():
    """Use full FP32 kernels, with no TF32 or autocast precision reduction."""
    import torch
    if torch.is_autocast_enabled('cuda') or torch.is_autocast_enabled('cpu'):
        raise ValueError('Disable autocast for FP32 collection')
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def require_fp32(value):
    import torch
    if value.dtype != torch.float32:
        raise ValueError(f'Expected native FP32 measurements, got {value.dtype}; converting rounded logits afterward is insufficient')
    return value


def precision_metadata():
    import torch
    return {'model_dtype': 'float32', 'transcoder_dtype': 'float32', 'logit_dtype': 'float32',
            'float32_matmul_precision': torch.get_float32_matmul_precision(),
            'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
            'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
            'autocast_cuda': torch.is_autocast_enabled('cuda'),
            'autocast_cpu': torch.is_autocast_enabled('cpu')}
