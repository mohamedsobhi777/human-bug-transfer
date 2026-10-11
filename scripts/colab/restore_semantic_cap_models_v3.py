"""Restore exact archived source checkpoints using temporary scoped URLs."""
import hashlib
import json
import tarfile
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

base = Path('/content')
private = base/'private-source-cap-recovery-urls.json'
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

try:
    private.chmod(0o600)
    payload = json.loads(private.read_text())
    assert payload['role'] == 'corrected_source_cap_model_transport'
    assert set(payload['models']) == {'mutation-target','human-full','mutation-full'}
    restored = {}
    for condition, record in payload['models'].items():
        url = urlsplit(record['url'])
        assert url.scheme == 'https' and url.hostname == 'storage.googleapis.com'
        archive = base/f'source-semantic-cap-{condition}-restored.tar.gz'
        if not archive.exists():
            partial = archive.with_suffix('.partial')
            with urlopen(record['url'], timeout=60) as response, partial.open('xb') as stream:
                while chunk := response.read(4*1024*1024):
                    stream.write(chunk)
            assert partial.stat().st_size == record['bytes'] and digest(partial) == record['sha256']
            partial.rename(archive)
        assert archive.stat().st_size == record['bytes'] and digest(archive) == record['sha256']
        destination = base/f'source-semantic-cap-{condition}'
        if not destination.exists():
            with tarfile.open(archive) as tar:
                members = tar.getmembers()
                assert all(m.isfile() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts
                           and Path(m.name).parts[0] == 'result' for m in members)
                destination.mkdir()
                tar.extractall(destination, filter='data')
        result = destination/'result'
        assert digest(result/'complete.json') == record['completion_sha256']
        complete = json.loads((result/'complete.json').read_text())
        assert digest(result/'adapter/adapter_model.safetensors') == complete['adapter_sha256'] == record['adapter_sha256']
        assert digest(result/'report.json') == complete['report_sha256']
        assert digest(result/'training-log.json') == complete['history_sha256']
        restored[condition] = {k:v for k,v in record.items() if k != 'url'}
        print('CORRECTED_CAP_MODEL_RESTORED', condition, record['adapter_sha256'], flush=True)
    (base/'source-cap-models-restored-v3.json').write_text(json.dumps(dict(
        role='corrected_source_cap_models_restored', models=restored), indent=2)+'\n')
except Exception as error:
    print(json.dumps(dict(role='source_cap_restore_failed', error_type=type(error).__name__)), flush=True)
    raise SystemExit(1)
finally:
    private.unlink(missing_ok=True)
