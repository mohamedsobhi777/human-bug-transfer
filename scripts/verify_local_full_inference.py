"""Bind a completed local full-token validation run to its recovery amendment."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from cexsearch.provenance import sha256_file, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--bundle', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
if a.output.exists():
    raise ValueError('Refusing to overwrite inference verification')
read = lambda path: json.loads(path.read_text())
request = read(a.bundle/'request.json')
amendment = Path('configs/source-full-local-recovery-v1.json')
amend = read(amendment)
if request['role'] != 'source_token_cap_inference_request':
    raise ValueError('Wrong inference request')
condition = request['condition']
frozen = amend['conditions'][condition]
if (request['recovery']['amendment_sha256'] != sha256_file(amendment)
    or request['recovery']['original_request_sha256'] != frozen['original_request_sha256']):
    raise ValueError('Wrong recovery amendment or original request')
for name, expected in request['files_sha256'].items():
    if Path(name).name != name or sha256_file(a.bundle/name) != expected:
        raise ValueError('Frozen local input changed: '+name)
original = Path('outputs/source-token-caps-v1/inference-bundles')/condition
if sha256_file(original/'request.json') != frozen['original_request_sha256']:
    raise ValueError('Original request changed')
for name in ['manifest.json', 'requests.json']:
    if (a.bundle/name).read_bytes() != (original/name).read_bytes():
        raise ValueError('Frozen inference content changed: '+name)
run = read(a.bundle/'run.json')
adapter = Path(run['adapter_path'])
if sha256_file(adapter/'adapter_model.safetensors') != frozen['adapter_sha256']:
    raise ValueError('Sampling adapter changed')
if run['output_name'] != 'result':
    raise ValueError('Unexpected local result path')
result = a.bundle/'result'
meta = read(result/'metadata.json'); complete = read(result/'complete.json')
manifest = read(a.bundle/'manifest.json'); requests = read(a.bundle/'requests.json')
if (meta['role'] != 'episode_round_inference' or meta['manifest_sha256'] != sha256_file(a.bundle/'manifest.json')
    or meta['gpu'] != amend['gpu'] or meta['torch'] != amend['torch']):
    raise ValueError('Wrong inference identity or hardware')
for key in ['requests_sha256', 'adapter_sha256', 'round_index', 'seed']:
    if meta[key] != manifest[key]:
        raise ValueError('Inference metadata differs: '+key)
if meta['parameters'] != manifest['generation_config']:
    raise ValueError('Generation settings changed')
rows = [json.loads(line) for line in (result/'predictions.jsonl').read_text().splitlines()]
if complete != dict(examples=112, predictions_sha256=sha256_file(result/'predictions.jsonl')) or len(rows) != len(requests) or len(rows) != 112:
    raise ValueError('Incomplete inference artifact')
seen = set()
for row, wanted in zip(rows, requests):
    key = row['id'], row['source_sha256']
    if key in seen or wanted['split'] != 'validation':
        raise ValueError('Duplicate or held-out response')
    seen.add(key)
    for field in ['id', 'source_sha256', 'request_sha256', 'attempt']:
        if row[field] != wanted[field]:
            raise ValueError('Response/request identity differs: '+field)
    seed = (manifest['seed']+int(hashlib.sha256((''.join(key)).encode()).hexdigest()[:8],16)
            +wanted['attempt']*1_000_003) % 2**32
    if row['seed'] != seed or not math.isfinite(row['seconds']) or row['seconds'] < 0:
        raise ValueError('Changed seed or invalid timing')
    if row['status'] == 'generated':
        if not 0 < row['generated_tokens'] <= wanted['max_new_tokens'] or row['truncated'] != (row['generated_tokens'] == wanted['max_new_tokens']):
            raise ValueError('Invalid action token accounting')
    elif row['status'] != 'context_limit' or row['generated_tokens'] or row['response'] or row['seconds']:
        raise ValueError('Unexpected inference failure')
write_json(a.output, dict(role='verified_local_full_token_inference', condition=condition,
    examples=len(rows), gpu=meta['gpu'], torch=meta['torch'],
    generated_tokens=sum(row['generated_tokens'] for row in rows),
    prompt_tokens=sum(row['prompt_tokens'] for row in rows),
    generation_seconds=sum(row['seconds'] for row in rows),
    metadata_sha256=sha256_file(result/'metadata.json'), completion=complete,
    request_sha256=sha256_file(a.bundle/'request.json'), amendment_sha256=sha256_file(amendment),
    original_request_sha256=frozen['original_request_sha256'],
    lost_prior_work=amend['lost_human_full_work'] if condition == 'human-full' else None,
    verifier_sha256=sha256_file(Path(__file__)),
    note='Inference identity and transport checks; independent program judgments and all-positive semantic/repeat audits remain required. Lost cost is separate, and unknown seconds are not zero.'))
print(dict(condition=condition, examples=len(rows), generated_tokens=sum(row['generated_tokens'] for row in rows)))
