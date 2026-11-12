#!/usr/bin/env python3
"""Cache exact first-graph weights without running model inference."""
import json
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from ag_pruning.runtime import read_config


def main():
    import yaml
    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoTokenizer
    config = read_config(ROOT / 'configs/first_graph.json')
    model = config['model']
    snapshot_download(model['repo_id'], revision=model['revision'],
                      allow_patterns=['*.json', '*.model', '*.safetensors'], max_workers=4)
    spec = config['transcoders']
    path = hf_hub_download(spec['repo_id'], 'config.yaml', revision=spec['revision'])
    tc = yaml.safe_load(Path(path).read_text())
    prefix = f"hf://{spec['weights_repo_id']}/"
    if any(not ref.startswith(prefix) for ref in tc['transcoders']):
        raise ValueError('Unexpected weight reference')
    def download(ref):
        return hf_hub_download(spec['weights_repo_id'], ref[len(prefix):], revision=spec['weights_revision'])
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(download, tc['transcoders']))
    tokenizer = AutoTokenizer.from_pretrained(model['repo_id'], revision=model['revision'])
    prompt = json.loads((ROOT / config['prompt_file']).read_text())
    prefix_ids = tokenizer.encode(prompt['text'], add_special_tokens=False)
    full_ids = tokenizer.encode(prompt['text'] + prompt['expected_continuation'], add_special_tokens=False)
    ok = full_ids[:len(prefix_ids)] == prefix_ids and len(full_ids) == len(prefix_ids) + 1
    report = {'model_revision': model['revision'], 'transcoder_weight_revision': spec['weights_revision'],
              'cached_transcoder_files': len(paths), 'prompt_token_ids_without_bos': prefix_ids,
              'continuation_is_single_token': ok, 'continuation_token_id': full_ids[-1] if ok else None}
    out = ROOT / 'artifacts/environment/checkpoint-cache.json'
    out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    if not ok:
        raise ValueError('Smoke prompt continuation is not exactly one token')


if __name__ == '__main__':
    main()
