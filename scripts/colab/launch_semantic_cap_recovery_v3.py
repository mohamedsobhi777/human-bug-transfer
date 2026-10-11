"""Run the three frozen recovery bundles sequentially, retaining every result."""
import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path

BASE = Path('/content')
SCRIPT = BASE/'launch_semantic_cap_recovery_v3.py'
STAGE = BASE/'source-cap-recovery-v3'
CONDITIONS = ['mutation-target', 'human-full', 'mutation-full']
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_text())


def worker():
    launch = read(STAGE/'launch.json')
    assert launch['role'] == 'corrected_source_cap_recovery_launch'
    assert launch['conditions'] == CONDITIONS
    for condition in CONDITIONS:
        root = STAGE/condition
        request_sha = launch['request_sha256'][condition]
        assert digest(root/'recovery-request.json') == request_sha
        for name, expected in read(root/'recovery-request.json')['files_sha256'].items():
            assert Path(name).name == name and digest(root/name) == expected
        result = root/read(root/'run.json')['output_name']
        archive = BASE/f'source-semantic-cap-{condition}-recovery-v3.tar.gz'
        assert not result.exists() and not archive.exists()
        print('SOURCE_CAP_RECOVERY_START', condition, flush=True)
        subprocess.run([sys.executable, str(root/'recovery_runner.py'), '--input', str(root),
                        '--expected-request', request_sha], check=True)
        complete = read(result/'complete.json')
        assert complete['examples'] == 112
        assert digest(result/'predictions.jsonl') == complete['predictions_sha256']
        assert digest(result/'prefix.jsonl') == complete['prefix_sha256'] == digest(root/'prefix.jsonl')
        assert digest(result/'recovery.json') == complete['recovery_sha256']
        assert read(result/'metadata.json')['execution_recovery'] == read(result/'recovery.json')
        assert read(result/'recovery.json')['recovery_request_sha256'] == request_sha
        assert {p.name for p in result.iterdir()} == {'predictions.jsonl','metadata.json','complete.json','prefix.jsonl','recovery.json'}
        with tarfile.open(archive, 'x:gz') as tar:
            for path in sorted(result.iterdir()):
                assert path.is_file()
                tar.add(path, arcname='result/'+path.name)
        receipt = dict(role='corrected_source_cap_recovery_archive', condition=condition,
            path=str(archive), bytes=archive.stat().st_size, sha256=digest(archive),
            request_sha256=request_sha, completion_sha256=digest(result/'complete.json'))
        (STAGE/f'{condition}-archive.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print('SOURCE_CAP_RECOVERY_ARCHIVED', json.dumps(receipt), flush=True)
    (STAGE/'complete.json').write_text(json.dumps(dict(
        role='corrected_source_cap_recovery_suite_complete', conditions=CONDITIONS))+'\n')


def launch_worker():
    launch_path = BASE/'source-cap-recovery-v3-launch.json'
    archive = BASE/'source-cap-recovery-v3-input.tar.gz'
    launch = read(launch_path)
    assert launch['role'] == 'corrected_source_cap_recovery_launch' and launch['conditions'] == CONDITIONS
    assert digest(SCRIPT) == launch['launcher_sha256']
    assert digest(archive) == launch['archive_sha256']
    restored = read(BASE/'source-cap-models-restored-v3.json')
    assert restored['role'] == 'corrected_source_cap_models_restored'
    assert set(restored['models']) == set(CONDITIONS)
    assert not STAGE.exists(), 'Existing recovery stage must be inspected, never relaunched'
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        assert len(members) == len(launch['files_sha256'])
        assert {m.name for m in members} == launch['files_sha256'].keys()
        assert all(m.isfile() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts for m in members)
        STAGE.mkdir()
        tar.extractall(STAGE, filter='data')
    for name, expected in launch['files_sha256'].items():
        assert digest(STAGE/name) == expected
    (STAGE/'launch.json').write_bytes(launch_path.read_bytes())
    with (STAGE/'worker.log').open('xb') as log:
        process = subprocess.Popen([sys.executable, str(SCRIPT), '--worker'], stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    print(json.dumps(dict(role='corrected_source_cap_recovery_worker_launched',
                         pid=process.pid, log=str(STAGE/'worker.log'))), flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        worker()
    else:
        assert len(sys.argv) == 1
        launch_worker()
