"""Train the multiseed v4 (or, with TRAINING_ROOT, v5 token-cap) jobs on the local GPU with the target-logit trainer patch.

Each job runs in its own process. Finished jobs (result/complete.json) are skipped,
intermediate epoch checkpoints are deleted after verification to save disk, and a
partial result directory stops the run for inspection.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from target_logit_trainer import patch

PY = Path('../counterexample-search-rl/outputs/local-gpu-env-v1/bin/python').absolute()
root = Path(os.environ.get('TRAINING_ROOT', 'outputs/source-multiseed-v4/training'))
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
names = sys.argv[1:] or sorted(p.parent.name for p in root.glob('*/request.json'))
for name in names:
    job = root/name
    request = json.loads((job/'request.json').read_text())
    for file, expected in request['files_sha256'].items():
        if digest(job/file) != expected:
            raise ValueError(f'{name}: {file} changed')
    if (job/'result/complete.json').exists():
        print('SKIP_COMPLETE', name, flush=True)
        continue
    if (job/'result').exists():
        raise ValueError(f'{name}: partial result directory; inspect before rerunning')
    local = job/'trainer-local.py'
    local.write_text(patch((job/'trainer.py').read_text(), f"root = Path({request['remote_root']!r})"))
    print('LOCAL_TRAINING_START', name, flush=True)
    with (job/'training.log').open('w') as log:
        subprocess.run([str(PY), str(local.resolve()), str(job.resolve())], check=True, stdout=log,
                       stderr=subprocess.STDOUT, env={'HF_HUB_OFFLINE': '1', 'PATH': '/usr/bin:/bin',
                       'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'HOME': str(Path.home())})
    complete = json.loads((job/'result/complete.json').read_text())
    config = json.loads((job/'config.json').read_text())
    if complete['optimizer_steps'] != config.get('expected_optimizer_steps', 168) or complete['epoch'] != float(config['epochs']):
        raise ValueError(f'{name}: unexpected endpoint')
    if digest(job/'result/adapter/adapter_model.safetensors') != complete['adapter_sha256']:
        raise ValueError(f'{name}: adapter hash mismatch')
    shutil.rmtree(job/'result/checkpoints', ignore_errors=True)
    receipt = dict(name=name, completion=complete, trainer_local_sha256=digest(local),
                   report=json.loads((job/'result/report.json').read_text())['training_exposure'])
    (job/'local-receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print('LOCAL_TRAINING_DONE', json.dumps(receipt), flush=True)
