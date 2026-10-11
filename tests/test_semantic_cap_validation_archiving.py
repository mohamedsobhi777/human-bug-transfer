"""Exercise process isolation, failure preservation and archive integrity on CPU."""
import importlib.util
import json
from pathlib import Path
import subprocess
import tarfile

import pytest


def setup_worker(tmp_path, fail=False):
    path = Path('scripts/colab/run_semantic_token_cap_validation_v2.py')
    spec = importlib.util.spec_from_file_location('cap_validation', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.BASE = tmp_path
    module.STAGE = tmp_path/'stage'
    module.WORK = tmp_path/'working'
    module.SCRIPT = tmp_path/'fake_inference.py'
    module.STAGE.mkdir()
    launch = dict(request_sha256={})
    for condition in module.CONDITIONS:
        root = module.STAGE/condition
        root.mkdir()
        manifest = dict(active=112, adapter_sha256=condition, generation_config={'seed':1})
        (root/'manifest.json').write_text(json.dumps(manifest))
        (root/'run.json').write_text(json.dumps(dict(output_name='result')))
        request = dict(role='corrected_source_token_cap_inference_request',
                       condition=condition, files_sha256={p.name:module.digest(p) for p in root.iterdir()})
        (root/'request.json').write_text(json.dumps(request))
        launch['request_sha256'][condition] = module.digest(root/'request.json')
    (module.STAGE/'launch.json').write_text(json.dumps(launch))
    module.SCRIPT.write_text(f'''
import hashlib,json,os
from pathlib import Path
if {fail!r}: raise RuntimeError('injected inference failure')
root=Path({str(module.WORK)!r}); out=root/'result';out.mkdir()
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
m=json.loads((root/'manifest.json').read_text())
(out/'predictions.jsonl').write_text(json.dumps(dict(pid=os.getpid()))+'\\n')
(out/'metadata.json').write_text(json.dumps(dict(manifest_sha256=digest(root/'manifest.json'),
 adapter_sha256=m['adapter_sha256'],parameters=m['generation_config'],
 gpu='NVIDIA A100-SXM4-40GB',torch='2.11.0+cu130')))
(out/'complete.json').write_text(json.dumps(dict(examples=112,predictions_sha256=digest(out/'predictions.jsonl'))))
''')
    return module


def test_separate_processes_verified_archives_and_no_repeat(tmp_path):
    m=setup_worker(tmp_path)
    m.worker()
    assert (m.STAGE/'complete.json').exists()
    pids=[]
    original={}
    for condition in m.CONDITIONS:
        r=m.read(m.STAGE/f'{condition}-archive.json')
        archive=Path(r['path'])
        assert m.digest(archive)==r['sha256'] and archive.stat().st_size==r['bytes']
        original[archive]=m.digest(archive)
        with tarfile.open(archive) as tar:
            pids.append(json.load(tar.extractfile('result/predictions.jsonl'))['pid'])
    assert len(set(pids))==4 and not m.WORK.exists()
    with pytest.raises(AssertionError):m.worker()
    assert all(m.digest(p)==sha for p,sha in original.items())


def test_failure_preserves_inputs_and_never_starts_next_condition(tmp_path):
    m=setup_worker(tmp_path,fail=True)
    with pytest.raises(subprocess.CalledProcessError):m.worker()
    assert m.WORK.exists() and (m.STAGE/'mutation-target').exists()
    assert not list(tmp_path.glob('*.tar.gz')) and not (m.STAGE/'complete.json').exists()
    with pytest.raises(AssertionError):m.worker()


def test_tampered_manifest_rejected_before_subprocess(tmp_path):
    m=setup_worker(tmp_path)
    (m.STAGE/'human-target/manifest.json').write_text('{}')
    with pytest.raises(AssertionError):m.worker()
    assert not m.WORK.exists() and not list(tmp_path.glob('*.tar.gz'))
