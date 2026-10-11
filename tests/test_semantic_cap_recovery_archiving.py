import importlib.util
import json
import subprocess
import tarfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1]/'scripts/colab/launch_semantic_cap_recovery_v3.py'
spec = importlib.util.spec_from_file_location('launcher', SCRIPT)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)

CHILD = '''import argparse,hashlib,json,os,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--input',type=Path);p.add_argument('--expected-request');a=p.parse_args()
if (a.input/'fail').exists():sys.exit(3)
result=a.input/'result';result.mkdir()
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
recovery=dict(recovery_request_sha256=a.expected_request,pid=os.getpid())
(result/'recovery.json').write_text(json.dumps(recovery))
(result/'metadata.json').write_text(json.dumps(dict(execution_recovery=recovery)))
(result/'prefix.jsonl').write_bytes((a.input/'prefix.jsonl').read_bytes())
(result/'predictions.jsonl').write_bytes(b'{}\\n'*112)
(result/'complete.json').write_text(json.dumps(dict(examples=112,predictions_sha256=digest(result/'predictions.jsonl'),prefix_sha256=digest(result/'prefix.jsonl'),recovery_sha256=digest(result/'recovery.json'))))
'''


def prepare(tmp_path, monkeypatch, fail=None):
    stage = tmp_path/'stage'
    stage.mkdir()
    monkeypatch.setattr(launcher,'BASE',tmp_path)
    monkeypatch.setattr(launcher,'STAGE',stage)
    requests = {}
    for condition in launcher.CONDITIONS:
        root = stage/condition
        root.mkdir()
        (root/'run.json').write_text(json.dumps(dict(output_name='result')))
        (root/'prefix.jsonl').write_bytes(b'')
        (root/'recovery_runner.py').write_text(CHILD)
        if condition == fail:
            (root/'fail').write_text('fail')
        files = {p.name:launcher.digest(p) for p in root.iterdir()}
        (root/'recovery-request.json').write_text(json.dumps(dict(files_sha256=files)))
        requests[condition] = launcher.digest(root/'recovery-request.json')
    (stage/'launch.json').write_text(json.dumps(dict(role='corrected_source_cap_recovery_launch',
        conditions=launcher.CONDITIONS,request_sha256=requests)))
    return stage


def test_three_fresh_processes_archive_each_result_and_refuse_replay(tmp_path, monkeypatch):
    stage = prepare(tmp_path,monkeypatch)
    launcher.worker()
    pids = []
    for condition in launcher.CONDITIONS:
        result = stage/condition/'result'
        pids.append(json.loads((result/'recovery.json').read_text())['pid'])
        receipt = json.loads((stage/(condition+'-archive.json')).read_text())
        archive = Path(receipt['path'])
        assert launcher.digest(archive) == receipt['sha256']
        with tarfile.open(archive) as tar:
            assert len(tar.getmembers()) == 5
            assert tar.extractfile('result/predictions.jsonl').read() == (result/'predictions.jsonl').read_bytes()
    assert len(set(pids)) == 3
    assert (stage/'complete.json').exists()
    with pytest.raises(AssertionError):
        launcher.worker()


def test_failed_condition_preserves_prior_archive_and_does_not_advance(tmp_path, monkeypatch):
    stage = prepare(tmp_path,monkeypatch,fail='human-full')
    with pytest.raises(subprocess.CalledProcessError):
        launcher.worker()
    assert (stage/'mutation-target-archive.json').exists()
    assert not (stage/'human-full-archive.json').exists()
    assert not (stage/'mutation-full/result').exists()
    assert not (stage/'complete.json').exists()
