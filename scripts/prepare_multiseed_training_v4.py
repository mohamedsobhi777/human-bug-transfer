"""Derive additional-seed training bundles from the frozen corrected equal-example bundles.

Only the seed, role and remote root change. Data, manifest, token audit and all
optimization settings stay byte-identical to the verified v2 bundles.
"""
import hashlib
import json
import tarfile
from pathlib import Path

PARENT = Path('outputs/source-semantic-equal-examples-v2')
OUTPUT = Path('outputs/source-multiseed-v4/training')
PROTOCOL = Path('configs/source-multiseed-v4.json')
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

protocol = json.loads(PROTOCOL.read_text())
if OUTPUT.exists():
    raise ValueError('Refusing to overwrite multiseed bundles')
OUTPUT.mkdir(parents=True)
jobs = []
for label in protocol['training_conditions']:
    parent = PARENT/label
    request = json.loads((parent/'request.json').read_text())
    for name, digest in request['files_sha256'].items():
        if sha(parent/name) != digest:
            raise ValueError(f'Frozen v2 bundle changed: {label}/{name}')
    config = json.loads((parent/'config.json').read_text())
    if config['seed'] != protocol['existing_seed']:
        raise ValueError('Unexpected parent seed')
    old_root = f"root = Path({request['remote_root']!r})"
    trainer = (parent/'trainer.py').read_text()
    if trainer.count(old_root) != 1:
        raise ValueError('Unexpected trainer root literal')
    for seed in protocol['new_seeds']:
        name = f'{label}-s{seed}'
        remote = f'/content/icips-multiseed-v4/{name}'
        target = OUTPUT/name
        target.mkdir()
        derived = dict(config, seed=seed, role='source_transfer_multiseed_v4_training',
                       parent_request_sha256=sha(parent/'request.json'))
        (target/'config.json').write_text(json.dumps(derived, indent=2)+'\n')
        (target/'trainer.py').write_text(trainer.replace(old_root, f'root = Path({remote!r})'))
        for file in ['manifest.json', 'train.jsonl', 'token-audit.json']:
            (target/file).write_bytes((parent/file).read_bytes())
        files = {p.name: sha(p) for p in sorted(target.iterdir())}
        (target/'request.json').write_text(json.dumps(dict(
            role='multiseed_v4_training_request', condition=label, seed=seed, remote_root=remote,
            parent_request_sha256=sha(parent/'request.json'), files_sha256=files,
            adaptation='Seed, role and root path only; data and optimization unchanged.'), indent=2)+'\n')
        jobs.append(dict(name=name, condition=label, seed=seed, request_sha256=sha(target/'request.json')))
with tarfile.open(OUTPUT/'bundle.tar.gz', 'w:gz') as tar:
    for job in jobs:
        tar.add(OUTPUT/job['name'], arcname=job['name'])
    tar.add('scripts/colab/run_multiseed_training_v4.py', arcname='run_multiseed_training_v4.py')
receipt = dict(role='multiseed_v4_training_bundle', jobs=jobs, bundle_sha256=sha(OUTPUT/'bundle.tar.gz'),
               protocol_sha256=sha(PROTOCOL), preparer_sha256=sha(Path(__file__)))
(OUTPUT/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
print(json.dumps(receipt, indent=2))
