"""Archive a completed token-cap condition after checking its frozen provenance."""
import hashlib
import json
import re
import tarfile
from pathlib import Path

root = Path('/content/icips-sft')
read = lambda path: json.loads(path.read_text())
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
request = read(root/'request.json')
condition = request['condition']
if request['role'] != 'source_training_request' or not re.fullmatch(r'(human|mutation)-(target|full)', condition):
    raise ValueError('Unexpected training request')
for name, expected in request['files_sha256'].items():
    if Path(name).name != name or digest(root/name) != expected:
        raise ValueError('Frozen input changed: '+name)
config = read(root/'config.json')
result = root/'result'
report = read(result/'report.json')
complete = read(result/'complete.json')
if config['role'] != 'source_transfer_token_cap_training' or report['config'] != config:
    raise ValueError('Wrong completed training recipe')
if report['training_exposure'] != config['expected_training_exposure']:
    raise ValueError('Measured exposure differs')
if complete['epoch'] != 1.0 or complete['optimizer_steps'] != config['expected_optimizer_steps']:
    raise ValueError('Final checkpoint not complete')
for name, key in [('adapter/adapter_model.safetensors', 'adapter_sha256'),
                  ('report.json', 'report_sha256'), ('training-log.json', 'history_sha256')]:
    if digest(result/name) != complete[key]:
        raise ValueError('Completed result changed: '+name)
archive = Path('/content')/f'source-{condition}-result-v1.tar.gz'
receipt = archive.with_suffix('.receipt.json')
if archive.exists() or receipt.exists():
    raise ValueError('Refusing to overwrite a saved archive')
with tarfile.open(archive, 'w:gz') as stream:
    stream.add(result, arcname='result')
record = dict(role='source_token_cap_archive_receipt', condition=condition,
    archive_sha256=digest(archive), archive_bytes=archive.stat().st_size,
    training_request_sha256=digest(root/'request.json'), completion=complete,
    note='Remote packaging checks only; download and independent local verification remain required.')
receipt.write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps(record), flush=True)
