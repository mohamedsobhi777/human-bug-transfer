"""Preserve a completed token-cap inference before reusing the GPU directory."""
import hashlib
import json
import re
import tarfile
from pathlib import Path

root = Path('/content/icips-episodes')
read = lambda path: json.loads(path.read_text())
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
request = read(root/'request.json')
condition = request['condition']
if request['role'] != 'source_token_cap_inference_request' or not re.fullmatch(r'(human|mutation)-(target|full)', condition):
    raise ValueError('Unexpected inference request')
for name, expected in request['files_sha256'].items():
    if Path(name).name != name or digest(root/name) != expected:
        raise ValueError('Frozen inference input changed: '+name)
run = read(root/'run.json')
if Path(run['output_name']).name != run['output_name']:
    raise ValueError('Unsafe result path')
result = root/run['output_name']
manifest = read(root/'manifest.json')
metadata = read(result/'metadata.json')
complete = read(result/'complete.json')
if metadata['role'] != 'episode_round_inference' or metadata['manifest_sha256'] != digest(root/'manifest.json'):
    raise ValueError('Inference belongs to another round')
for key in ['adapter_sha256', 'requests_sha256', 'round_index', 'seed']:
    if metadata[key] != manifest[key]:
        raise ValueError('Inference identity changed: '+key)
if metadata['parameters'] != manifest['generation_config']:
    raise ValueError('Inference generation settings changed')
if digest(result/'predictions.jsonl') != complete['predictions_sha256']:
    raise ValueError('Prediction hash changed')
predictions = [json.loads(line) for line in (result/'predictions.jsonl').read_text().splitlines()]
requests = read(root/'requests.json')
expected = {(r['id'], r['source_sha256']): r for r in requests}
actual = {(r['id'], r['source_sha256']): r for r in predictions}
if len(expected) != len(requests) or len(actual) != len(predictions) or actual.keys() != expected.keys() or len(predictions) != complete['examples']:
    raise ValueError('Incomplete or duplicate prediction coverage')
for key, prediction in actual.items():
    for field in ['attempt', 'request_sha256']:
        if prediction[field] != expected[key][field]:
            raise ValueError('Prediction request identity changed')
archive = Path('/content')/f'source-{condition}-inference-v1.tar.gz'
receipt = archive.with_suffix('.receipt.json')
if archive.exists() or receipt.exists():
    raise ValueError('Refusing to overwrite an inference archive')
with tarfile.open(archive, 'w:gz') as stream:
    stream.add(result, arcname='result')
record = dict(role='source_token_cap_inference_archive_receipt', condition=condition,
    archive_sha256=digest(archive), archive_bytes=archive.stat().st_size,
    inference_request_sha256=digest(root/'request.json'), completion=complete,
    metadata_sha256=digest(result/'metadata.json'),
    note='Remote packaging checks only; independent local judging and positive audits remain required.')
receipt.write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps(record), flush=True)
