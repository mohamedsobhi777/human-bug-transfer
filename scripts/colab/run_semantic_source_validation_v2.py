"""Run both corrected source validations with unchanged shared inference code."""
import gc
import hashlib
import json
import runpy
import tarfile
from pathlib import Path
import torch

digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert 'A100' in torch.cuda.get_device_name() and torch.__version__ == '2.11.0+cu130'
for kind in ['human', 'mutation']:
    launch = json.loads(Path(f'/content/source-{kind}-validation-launch.json').read_text())
    assert launch['role'] == 'corrected_source_validation_launch' and launch['condition'] == kind
    archive = Path(f'/content/source-{kind}-validation-input.tar.gz')
    assert digest(archive) == launch['archive_sha256']
    root = Path('/content/icips-episodes')
    retained = Path(f'/content/icips-source-{kind}-validation-v2')
    output = Path(f'/content/icips-source-{kind}-validation-v2-result.tar.gz')
    if root.exists() or retained.exists() or output.exists():
        raise ValueError('Refusing to reuse validation paths')
    root.mkdir()
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        assert {m.name for m in members} == {'manifest.json', 'requests.json', 'run.json', 'infer_episode_round.py', 'inference-input-receipt.json'}
        assert len(members) == 5 and all(m.isfile() for m in members)
        tar.extractall(root, filter='data')
    receipt_path = root/'inference-input-receipt.json'
    assert digest(receipt_path) == launch['receipt_sha256']
    receipt = json.loads(receipt_path.read_text())
    assert receipt['role'] == 'corrected_source_validation_input_receipt' and receipt['condition'] == kind
    assert receipt['adapter_sha256'] == launch['adapter_sha256']
    for name, expected in receipt['files_sha256'].items():
        assert Path(name).name == name and digest(root/name) == expected
    gc.collect()
    torch.cuda.empty_cache()
    print('SOURCE_VALIDATION_START', kind, flush=True)
    runpy.run_path(str(root/'infer_episode_round.py'), run_name='__main__')
    result = root/f'semantic-source-{kind}-result'
    complete = json.loads((result/'complete.json').read_text())
    assert complete['examples'] == 112 and digest(result/'predictions.jsonl') == complete['predictions_sha256']
    with tarfile.open(output, 'w:gz') as tar:
        for path in sorted(result.iterdir()):
            assert path.is_file()
            tar.add(path, arcname='result/'+path.name)
    root.rename(retained)
    print('SOURCE_VALIDATION_ARCHIVED', json.dumps(dict(condition=kind, path=str(output),
        bytes=output.stat().st_size, sha256=digest(output))), flush=True)
    gc.collect()
    torch.cuda.empty_cache()
