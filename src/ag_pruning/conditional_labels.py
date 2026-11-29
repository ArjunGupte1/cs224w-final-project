"""Provenance and validation shared by the conditional collector and dataset builder."""

import hashlib
import json
import os
import re
from tempfile import NamedTemporaryFile

import torch


MANIFEST = 'provenance.json'
PROTOCOL = 'gemma3-live-conditional-fp32-v1'


def graph_digest(graph):
    """Hash the prompt, readout, intervention inputs, and normalization of a graph."""
    digest = hashlib.sha256()
    record = graph['record']
    readout = (record['id'], record.get('prompt'), graph['answer_id'], graph['foil_id'], float(graph['m_ref']))
    digest.update(json.dumps(readout, allow_nan=False).encode())
    for key in ('tokens', 'features', 'acts'):
        tensor = graph[key].detach().cpu().contiguous()
        digest.update(json.dumps((key, str(tensor.dtype), list(tensor.shape))).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _hub_checkpoint(reference):
    if not isinstance(reference, dict) or not isinstance(reference.get('repo'), str) or not reference['repo']:
        return False
    revision = reference.get('revision')
    return isinstance(revision, str) and re.fullmatch(r'[0-9a-f]{40}', revision) is not None


def _model_checkpoint(reference):
    if not isinstance(reference, dict):
        return False
    if reference.get('kind') == 'hub':
        return _hub_checkpoint(reference)
    hashes = reference.get('files_sha256')
    return (reference.get('kind') == 'local' and isinstance(hashes, dict) and 'config.json' in hashes
            and all(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) for value in hashes.values()))


def read_provenance(directory, k, *, allow_legacy=False):
    if not directory.is_dir():
        raise ValueError(f'conditional label directory does not exist: {directory}')
    path = directory / MANIFEST
    if not path.exists():
        if allow_legacy:
            return None
        raise ValueError(f'{path} is missing. Use a new directory for collection, or use '
                         '--allow-legacy-conditional-labels to rebuild from a trusted archive.')
    provenance = json.loads(path.read_text())
    if (not isinstance(provenance, dict) or provenance.get('protocol') != PROTOCOL or provenance.get('k') != k
            or not _model_checkpoint(provenance.get('model')) or not _hub_checkpoint(provenance.get('transcoders'))):
        raise ValueError(f'{path} does not describe {PROTOCOL} with k={k}')
    return provenance


def prepare_directory(directory, provenance):
    """Pin collection settings before independent shards can write any labels."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / MANIFEST
    if not path.exists() and not any(directory.glob('*.pt')):
        with NamedTemporaryFile(mode='w', dir=directory) as tmp:
            json.dump(provenance, tmp, indent=2, sort_keys=True)
            tmp.write('\n')
            tmp.flush()
            try:
                os.link(tmp.name, path)
            except FileExistsError:
                pass
    if read_provenance(directory, provenance['k']) != provenance:
        raise ValueError(f'{path} uses different model or transcoder checkpoints. Use a separate --out.')


def validated_effects(labels, graph, k, src, dst, provenance, *, allow_legacy=False):
    pid = graph['record']['id']
    if (labels['pid'] != pid or labels['k'] != k or not torch.equal(labels['features'], graph['features'])
            or not torch.equal(labels['src'], src) or not torch.equal(labels['dst'], dst)):
        raise ValueError(f'{pid}: conditional labels do not match the graph and k={k}')
    if provenance is None:
        if not allow_legacy or 'provenance' in labels or 'graph_sha256' in labels:
            raise ValueError(f'{pid}: conditional labels require their collection provenance manifest')
    elif labels.get('provenance') != provenance or labels.get('graph_sha256') != graph_digest(graph):
        raise ValueError(f'{pid}: conditional label provenance does not match the checkpoint or graph inputs')
    effects = labels['effect']
    if effects.shape != dst.shape or not effects.isfinite().all():
        raise ValueError(f'{pid}: invalid conditional knockout effects')
    return effects
