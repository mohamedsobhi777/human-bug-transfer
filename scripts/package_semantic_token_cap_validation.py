"""Package all four verified, frozen inference-only bundles for the shared GPU."""
import hashlib
import json
import tarfile
from pathlib import Path

root = Path('outputs/source-token-caps-semantic-v2')
conditions = ['human-target', 'mutation-target', 'human-full', 'mutation-full']
archive = root/'validation-suite-input.tar.gz'
launch_path = root/'validation-suite-launch.json'
assert not archive.exists() and not launch_path.exists()
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
protocol = Path('configs/source-token-cap-semantic-validation-v2.json')
files, requests = {}, {}
paths = {}
for condition in conditions:
    bundle = root/f'{condition}-inference-input'
    request = json.loads((bundle/'request.json').read_text())
    assert request['role'] == 'corrected_source_token_cap_inference_request'
    assert request['condition'] == condition
    assert request['validation_protocol_sha256'] == digest(protocol)
    assert request['files_sha256'].keys() == {'manifest.json', 'requests.json', 'run.json', 'runner.py'}
    for name, expected in request['files_sha256'].items():
        assert Path(name).name == name and digest(bundle/name) == expected
    requests[condition] = digest(bundle/'request.json')
    for path in sorted(bundle.iterdir()):
        assert path.is_file() and path.name in {*request['files_sha256'], 'request.json'}
        name = condition+'/'+path.name
        paths[name] = path
        files[name] = digest(path)
assert len(files) == 20
with tarfile.open(archive, 'x:gz') as tar:
    for name, path in paths.items(): tar.add(path, arcname=name)
launch = dict(role='corrected_source_token_cap_validation_suite_launch',
              conditions=conditions, validation_protocol_sha256=digest(protocol),
              archive_sha256=digest(archive), files_sha256=files,
              request_sha256=requests,
              launcher_sha256=digest(Path('scripts/colab/run_semantic_token_cap_validation_v2.py')))
launch_path.write_text(json.dumps(launch, indent=2)+'\n')
print(json.dumps(dict(conditions=conditions, files=len(files), archive_sha256=digest(archive))))
