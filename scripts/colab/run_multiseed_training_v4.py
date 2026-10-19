"""Train every multiseed v4 job in the uploaded bundle sequentially on one A100.

Completed jobs are archived immediately and skipped on rerun, so a lost runtime
only costs the job in progress.
"""
import gc
import hashlib
import json
import runpy
import tarfile
from pathlib import Path
import torch

base = Path('/content/icips-multiseed-v4')
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert 'A100' in torch.cuda.get_device_name()
for request_path in sorted(base.glob('*/request.json')):
    root = request_path.parent
    request = json.loads(request_path.read_text())
    archive = base/f'{root.name}-result.tar.gz'
    if archive.exists():
        print('MULTISEED_SKIP_ARCHIVED', root.name, flush=True)
        continue
    assert request['remote_root'] == str(root)
    for name, expected in request['files_sha256'].items():
        assert digest(root/name) == expected, name
    if (root/'result').exists():
        raise ValueError(f'Partial result exists for {root.name}; inspect before rerunning')
    gc.collect(); torch.cuda.empty_cache()
    print('MULTISEED_TRAINING_START', root.name, flush=True)
    runpy.run_path(str(root/'trainer.py'), run_name='__main__')
    complete = json.loads((root/'result/complete.json').read_text())
    assert complete['optimizer_steps'] == 168 and complete['epoch'] == 3.0
    with tarfile.open(archive, 'w:gz') as tar:
        for p in sorted((root/'result').rglob('*')):
            if p.is_file() and 'checkpoints' not in p.relative_to(root/'result').parts:
                tar.add(p, arcname='result/'+str(p.relative_to(root/'result')))
    print('MULTISEED_TRAINING_ARCHIVED', json.dumps(dict(name=root.name, bytes=archive.stat().st_size,
          sha256=digest(archive), completion=complete)), flush=True)
print('MULTISEED_TRAINING_ALL_DONE', flush=True)
