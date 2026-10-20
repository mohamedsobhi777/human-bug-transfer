"""Derive additional-seed token-cap training bundles from the frozen corrected v2 cap bundles.

Only the seed and role change. Data, manifest, token audit, selector and all optimization
settings stay byte-identical to the verified v2 bundles (configs/token-cap-multiseed-v5.json).
"""
import hashlib
import json
from pathlib import Path

PARENT = Path('outputs/source-token-caps-semantic-v2')
OUTPUT = Path('outputs/token-cap-multiseed-v5/training')
PROTOCOL = Path('configs/token-cap-multiseed-v5.json')
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

protocol = json.loads(PROTOCOL.read_text())
if OUTPUT.exists():
    raise ValueError('Refusing to overwrite v5 bundles')
OUTPUT.mkdir(parents=True)
jobs = []
for label in protocol['conditions']:
    parent = PARENT/label
    request = json.loads((parent/'request.json').read_text())
    for name, digest in request['files_sha256'].items():
        if sha(parent/name) != digest:
            raise ValueError(f'Frozen v2 bundle changed: {label}/{name}')
    config = json.loads((parent/'config.json').read_text())
    if config['seed'] != protocol['existing_seed']:
        raise ValueError('Unexpected parent seed')
    for seed in protocol['new_seeds']:
        name = f'{label}-s{seed}'
        target = OUTPUT/name
        target.mkdir()
        derived = dict(config, seed=seed, role='token_cap_multiseed_v5_training',
                       parent_request_sha256=sha(parent/'request.json'))
        (target/'config.json').write_text(json.dumps(derived, indent=2)+'\n')
        for file in request['files_sha256']:
            if file != 'config.json':
                (target/file).write_bytes((parent/file).read_bytes())
        files = {p.name: sha(p) for p in sorted(target.iterdir())}
        (target/'request.json').write_text(json.dumps(dict(
            role='token_cap_multiseed_v5_training_request', condition=label, seed=seed,
            remote_root='/content/icips-sft', parent_request_sha256=sha(parent/'request.json'),
            files_sha256=files, adaptation='Seed and role only; data and optimization unchanged.'), indent=2)+'\n')
        jobs.append(dict(name=name, condition=label, seed=seed, request_sha256=sha(target/'request.json')))
receipt = dict(role='token_cap_multiseed_v5_training_bundle', jobs=jobs,
               protocol_sha256=sha(PROTOCOL), preparer_sha256=sha(Path(__file__)))
(OUTPUT/'receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
print(json.dumps(receipt, indent=2))
