"""Collect completed recovery archives using read-only Colab downloads."""
import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', required=True)
    parser.add_argument('--observations', type=int, default=180)
    args = parser.parse_args()
    assert args.session == 'icips-source-caps-recovery-v3' and args.observations > 0
    base = Path('outputs/source-token-caps-semantic-v2')
    launch = json.loads((base/'recovery-v3/launch.json').read_text())
    log_path = base/'recovery-v3/collection.jsonl'
    assert not log_path.exists()
    for condition in launch['conditions']:
        destination = base/f'{condition}-inference-downloaded'
        archive_path = base/f'{condition}-recovery-v3.tar.gz'
        receipt_path = base/f'{condition}-recovery-v3-archive.json'
        assert not destination.exists() and not archive_path.exists() and not receipt_path.exists()
        for observation in range(args.observations):
            event = dict(condition=condition, observation=observation, time_unix=time.time())
            try:
                with tempfile.TemporaryDirectory(dir=base/'recovery-v3') as temporary:
                    temporary = Path(temporary)

                    def download(remote, local):
                        result = subprocess.run(['colab','download','-s',args.session,remote,str(local)],
                            capture_output=True, timeout=55)
                        if result.returncode:
                            raise OSError('Download unavailable')

                    receipt_file = temporary/'receipt.json'
                    download(f'/content/source-cap-recovery-v3/{condition}-archive.json', receipt_file)
                    receipt = json.loads(receipt_file.read_text())
                    assert receipt['role'] == 'corrected_source_cap_recovery_archive'
                    assert receipt['condition'] == condition
                    assert receipt['request_sha256'] == launch['request_sha256'][condition]
                    assert receipt['path'] == f'/content/source-semantic-cap-{condition}-recovery-v3.tar.gz'
                    archive = temporary/'archive.tar.gz'
                    download(receipt['path'], archive)
                    assert archive.stat().st_size == receipt['bytes'] and digest(archive) == receipt['sha256']
                    extracted = temporary/'extracted'
                    with tarfile.open(archive) as tar:
                        members = tar.getmembers()
                        names = {'result/'+n for n in ('metadata.json','predictions.jsonl','complete.json','prefix.jsonl','recovery.json')}
                        assert len(members) == 5 and {m.name for m in members} == names
                        assert all(m.isfile() for m in members)
                        extracted.mkdir()
                        tar.extractall(extracted, filter='data')
                    result = extracted/'result'
                    complete = json.loads((result/'complete.json').read_text())
                    assert digest(result/'complete.json') == receipt['completion_sha256']
                    assert complete['examples'] == 112
                    for name, key in [('predictions.jsonl','predictions_sha256'),('prefix.jsonl','prefix_sha256'),('recovery.json','recovery_sha256')]:
                        assert digest(result/name) == complete[key]
                    inputs = base/'recovery-v3'/condition
                    assert (result/'prefix.jsonl').read_bytes() == (inputs/'prefix.jsonl').read_bytes()
                    assert (result/'predictions.jsonl').read_bytes().startswith((inputs/'prefix.jsonl').read_bytes())
                    provenance = json.loads((result/'recovery.json').read_text())
                    assert provenance['recovery_request_sha256'] == launch['request_sha256'][condition]
                    assert provenance['amendment_sha256'] == digest(inputs/'amendment.json')
                    assert json.loads((result/'metadata.json').read_text())['execution_recovery'] == provenance
                    shutil.copyfile(archive, archive_path)
                    shutil.copyfile(receipt_file, receipt_path)
                    shutil.copytree(extracted, destination)
                    event.update(status='archive_collected', archive_sha256=receipt['sha256'], bytes=receipt['bytes'])
            except (OSError, subprocess.TimeoutExpired) as error:
                event.update(status='observation_unavailable', error_type=type(error).__name__)
            # Integrity errors intentionally stop collection; never restart a GPU job.
            with log_path.open('a') as stream:
                stream.write(json.dumps(event)+'\n')
            print(json.dumps(event), flush=True)
            if event['status'] == 'archive_collected':
                break
            if observation + 1 < args.observations:
                time.sleep(15)
        else:
            raise RuntimeError('Observation budget exhausted; inspect live state without restarting')


if __name__ == '__main__':
    main()
