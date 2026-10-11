"""Train four frozen corrected token-cap conditions in separate Python processes."""
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

base = Path('/content')
stage = base/'icips-source-token-caps-semantic-v2'
root = base/'icips-sft'
script = base/'run_semantic_token_cap_suite_v2.py'
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_text())


def worker():
    import torch
    assert 'A100' in torch.cuda.get_device_name() and torch.__version__ == '2.11.0+cu130'
    launch = read(stage/'launch.json')
    for condition in ['human-target', 'mutation-target', 'human-full', 'mutation-full']:
        source = stage/condition
        retained = base/('source-semantic-cap-'+condition)
        archive = base/(retained.name+'-result.tar.gz')
        if root.exists() or retained.exists() or archive.exists():
            raise ValueError('Existing training state; inspect rather than retrain')
        request = read(source/'request.json')
        assert digest(source/'request.json') == launch['request_sha256'][condition]
        assert request['role'] == 'corrected_source_token_cap_training_request'
        assert request['condition'] == condition
        for name, expected in request['files_sha256'].items():
            assert Path(name).name == name and digest(source/name) == expected
        config = read(source/'config.json')
        assert config['role'] == 'source_transfer_semantically_corrected_token_cap_training'
        assert read(source/'manifest.json')['data_review_complete'] is True
        assert digest(source/'trainer.py') == config['shared_trainer_sha256']
        shutil.copytree(source, root)
        print('CORRECTED_TOKEN_CAP_TRAINING_START', condition, flush=True)
        subprocess.run([sys.executable, str(root/'trainer.py')], check=True)
        result = root/'result'
        report = read(result/'report.json')
        complete = read(result/'complete.json')
        assert report['config'] == config and report['manifest'] == read(source/'manifest.json')
        assert report['training_exposure'] == config['expected_training_exposure']
        assert complete['optimizer_steps'] == config['expected_optimizer_steps'] and complete['epoch'] == 1.0
        for name, key in [('adapter/adapter_model.safetensors', 'adapter_sha256'),
                          ('report.json', 'report_sha256'), ('training-log.json', 'history_sha256')]:
            assert digest(result/name) == complete[key]
        fields = ['id', 'source_sha256', 'prompt_tokens', 'target_tokens', 'total_tokens', 'included']
        expected = [{k:r[k] for k in fields} for r in read(source/'token-audit-expected.json')]
        assert expected == read(result/'token-audit.json')
        with tarfile.open(archive, 'x:gz') as tar:
            for path in sorted(result.rglob('*')):
                if path.is_file():
                    tar.add(path, arcname='result/'+str(path.relative_to(result)))
        root.rename(retained)
        receipt = dict(condition=condition, path=str(archive), bytes=archive.stat().st_size,
                       sha256=digest(archive), completion=complete,
                       request_sha256=launch['request_sha256'][condition])
        (stage/(condition+'-archive.json')).write_text(json.dumps(receipt, indent=2)+'\n')
        print('CORRECTED_TOKEN_CAP_ARCHIVE', json.dumps(receipt), flush=True)
    (stage/'complete.json').write_text(json.dumps(dict(role='corrected_source_token_cap_suite_archived',
        conditions={c:read(stage/(c+'-archive.json')) for c in launch['request_sha256']}), indent=2)+'\n')


def launch_worker():
    launch_path = base/'source-token-caps-semantic-launch.json'
    launch = read(launch_path)
    assert launch['role'] == 'corrected_source_token_cap_suite_launch'
    assert digest(script) == launch['runner_sha256']
    archive = base/'source-token-caps-semantic-input.tar.gz'
    assert digest(archive) == launch['archive_sha256']
    assert set(launch['request_sha256']) == {'human-target', 'mutation-target', 'human-full', 'mutation-full'}
    if stage.exists() or root.exists():
        raise ValueError('Existing training stage; inspect rather than relaunch')
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        assert len(members) == len(launch['files_sha256'])
        assert {m.name for m in members} == launch['files_sha256'].keys()
        assert all(m.isfile() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts for m in members)
        stage.mkdir()
        tar.extractall(stage, filter='data')
    for name, expected in launch['files_sha256'].items():
        assert digest(stage/name) == expected
    (stage/'launch.json').write_bytes(launch_path.read_bytes())
    with (stage/'worker.log').open('xb') as log:
        process = subprocess.Popen([sys.executable, str(script), '--worker'], stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    print(json.dumps(dict(role='corrected_source_token_cap_worker_launched', pid=process.pid,
                          log=str(stage/'worker.log'))), flush=True)


if __name__ == '__main__':
    worker() if '--worker' in sys.argv else launch_worker()
