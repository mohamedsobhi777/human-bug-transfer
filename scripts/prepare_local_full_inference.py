"""Prepare both full-token conditions under the frozen runtime-loss amendment."""
import argparse
import json
from pathlib import Path
import shutil
from cexsearch.provenance import sha256_file, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--condition', choices=['human-full', 'mutation-full'], required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
read = lambda path: json.loads(path.read_text())
amendment = Path('configs/source-full-local-recovery-v1.json')
amend = read(amendment)
source = Path('outputs/source-token-caps-v1/inference-bundles')/a.condition
request = read(source/'request.json')
frozen = amend['conditions'][a.condition]
if (sha256_file(source/'request.json') != frozen['original_request_sha256']
    or sha256_file(source.with_suffix('.tar.gz')) != frozen['original_archive_sha256']):
    raise ValueError('Original prepared inference changed')
if (request['role'] != 'source_token_cap_inference_request' or request['condition'] != a.condition
    or request['validation_protocol_sha256'] != amend['original_validation_protocol_sha256']
    or sha256_file(Path('configs/source-token-cap-validation-v1.json')) != amend['original_validation_protocol_sha256']):
    raise ValueError('Wrong frozen validation request')
for name, expected in request['files_sha256'].items():
    if Path(name).name != name or sha256_file(source/name) != expected:
        raise ValueError('Original input changed: '+name)
adapter = Path('outputs/source-token-caps-v1')/a.condition/'result/adapter'
if sha256_file(adapter/'adapter_model.safetensors') != frozen['adapter_sha256']:
    raise ValueError('Frozen checkpoint changed')
text = (source/'runner.py').read_text()
old_root = "Path('/content/icips-episodes')"
old_install = """subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet',
    'transformers==4.57.1', 'accelerate==1.10.1', 'peft==0.17.1'], check=True)"""
new_check = """import importlib.metadata
for package, version in {'transformers':'4.57.1', 'accelerate':'1.10.1', 'peft':'0.17.1', 'torch':'2.11.0+cu130'}.items():
    if importlib.metadata.version(package) != version:
        raise ValueError('Install the pinned local environment: '+package)"""
wrapper = Path('scripts/colab/run_token_cap_inference.py').read_text()
if text.count(old_root) != 1 or text.count(old_install) != 1 or wrapper.count(old_root) != 1:
    raise ValueError('Unexpected frozen runner structure')
if a.output.exists():
    raise ValueError('Refusing to overwrite recovery inputs or responses')
shutil.copytree(source, a.output)
replacement = f'Path({str(a.output.resolve())!r})'
(a.output/'runner.py').write_text(text.replace(old_root, replacement).replace(old_install, new_check))
write_json(a.output/'run.json', dict(adapter_path=str(adapter.resolve()), output_name='result'))
shutil.copyfile(amendment, a.output/'recovery-amendment.json')
request['recovery'] = dict(original_request_sha256=frozen['original_request_sha256'],
    amendment_sha256=sha256_file(amendment), preparer_sha256=sha256_file(Path(__file__)))
for name in ['runner.py', 'run.json', 'recovery-amendment.json']:
    request['files_sha256'][name] = sha256_file(a.output/name)
write_json(a.output/'request.json', request)
(a.output/'launch.py').write_text(wrapper.replace(old_root, replacement))
print(json.dumps(dict(condition=a.condition, request_sha256=sha256_file(a.output/'request.json'),
    launcher_sha256=sha256_file(a.output/'launch.py'), output=str(a.output))))
