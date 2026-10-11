"""Run frozen corrected token-cap validation bundles in fresh subprocesses.

The original inference implementation is executed unchanged. Each condition is
archived before the shared working path is reused; existing state forbids retries.
"""
import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path

BASE = Path('/content')
SCRIPT = BASE/'run_semantic_token_cap_validation_v2.py'
STAGE = BASE/'icips-semantic-token-cap-validation-v2'
WORK = BASE/'icips-episodes'
CONDITIONS = ['human-target', 'mutation-target', 'human-full', 'mutation-full']
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_text())


def check_input(root, condition, expected_request):
    assert digest(root/'request.json') == expected_request
    request = read(root/'request.json')
    assert request['role'] == 'corrected_source_token_cap_inference_request'
    assert request['condition'] == condition
    for name, expected in request['files_sha256'].items():
        assert Path(name).name == name and digest(root/name) == expected
    return request


def worker():
    launch = read(STAGE/'launch.json')
    for condition in CONDITIONS:
        retained = BASE/f'source-semantic-cap-{condition}-validation'
        archive = BASE/f'source-semantic-cap-{condition}-inference.tar.gz'
        assert not WORK.exists() and not retained.exists() and not archive.exists()
        source = STAGE/condition
        expected = launch['request_sha256'][condition]
        check_input(source, condition, expected)
        source.rename(WORK)
        print('CORRECTED_CAP_VALIDATION_START', condition, flush=True)
        subprocess.run([sys.executable, str(SCRIPT), '--infer', condition, expected], check=True)
        check_input(WORK, condition, expected)
        result = WORK/read(WORK/'run.json')['output_name']
        complete = read(result/'complete.json')
        manifest = read(WORK/'manifest.json')
        metadata = read(result/'metadata.json')
        assert complete['examples'] == manifest['active'] == 112
        assert complete['predictions_sha256'] == digest(result/'predictions.jsonl')
        assert metadata['manifest_sha256'] == digest(WORK/'manifest.json')
        assert metadata['adapter_sha256'] == manifest['adapter_sha256']
        assert metadata['parameters'] == manifest['generation_config']
        assert metadata['gpu'].startswith('NVIDIA A100') and metadata['torch'] == '2.11.0+cu130'
        with tarfile.open(archive, 'x:gz') as tar:
            for path in sorted(result.iterdir()):
                assert path.is_file()
                tar.add(path, arcname='result/'+path.name)
        WORK.rename(retained)
        receipt = dict(role='corrected_source_token_cap_inference_archive',
                       condition=condition, bytes=archive.stat().st_size,
                       sha256=digest(archive), path=str(archive),
                       request_sha256=expected,
                       completion_sha256=digest(retained/result.relative_to(WORK)/'complete.json'))
        (STAGE/f'{condition}-archive.json').write_text(json.dumps(receipt, indent=2)+'\n')
        print('CORRECTED_CAP_VALIDATION_ARCHIVE', json.dumps(receipt), flush=True)
    (STAGE/'complete.json').write_text(json.dumps(dict(
        role='corrected_source_token_cap_validation_suite_archived',
        conditions=CONDITIONS))+'\n')


def launch_worker():
    launch_path = BASE/'semantic-token-cap-validation-launch.json'
    archive = BASE/'semantic-token-cap-validation-input.tar.gz'
    launch = read(launch_path)
    assert launch['role'] == 'corrected_source_token_cap_validation_suite_launch'
    assert launch['conditions'] == CONDITIONS
    assert digest(SCRIPT) == launch['launcher_sha256']
    assert digest(archive) == launch['archive_sha256']
    # The shared GPU must have finished all training before inference begins.
    training = read(BASE/'icips-source-token-caps-semantic-v2/complete.json')
    assert training['role'] == 'corrected_source_token_cap_suite_archived'
    assert not STAGE.exists() and not WORK.exists()
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        assert len(members) == len(launch['files_sha256'])
        assert {m.name for m in members} == launch['files_sha256'].keys()
        assert all(m.isfile() and not Path(m.name).is_absolute()
                   and '..' not in Path(m.name).parts for m in members)
        STAGE.mkdir()
        tar.extractall(STAGE, filter='data')
    for name, expected in launch['files_sha256'].items():
        assert digest(STAGE/name) == expected
    (STAGE/'launch.json').write_bytes(launch_path.read_bytes())
    with (STAGE/'worker.log').open('xb') as log:
        process = subprocess.Popen([sys.executable, str(SCRIPT), '--worker'],
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    print(json.dumps(dict(role='corrected_source_token_cap_validation_worker_launched',
                         pid=process.pid, log=str(STAGE/'worker.log'))), flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        worker()
    elif len(sys.argv) == 4 and sys.argv[1] == '--infer':
        import runpy
        import torch
        assert 'A100' in torch.cuda.get_device_name() and torch.__version__ == '2.11.0+cu130'
        check_input(WORK, sys.argv[2], sys.argv[3])
        runpy.run_path(str(WORK/'runner.py'), run_name='__main__')
    else:
        assert len(sys.argv) == 1
        launch_worker()
