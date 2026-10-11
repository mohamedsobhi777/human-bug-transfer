"""Bind corrected, verified source endpoints to the unchanged validation cohort."""
import argparse
import json
import shutil
import tarfile
from pathlib import Path
from cexsearch.episode_io import load_round
from cexsearch.provenance import sha256_file, write_json, git_state

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--condition', choices=['human', 'mutation'], required=True)
p.add_argument('--verification', type=Path, required=True)
p.add_argument('--adapter', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
if a.output.exists():
    raise ValueError('Refusing to overwrite validation inputs')
shared = Path('../counterexample-search-rl')
protocol_path = Path('configs/source-semantic-validation-v2.json')
protocol = json.loads(protocol_path.read_text())
assert protocol['role'] == 'corrected_source_development_validation'
v = json.loads(a.verification.read_text())
frozen = protocol['conditions'][a.condition]
expected_verifier = protocol['training_verifier_sha256']
amendment_path = None
if a.condition == 'mutation':
    amendment_path = Path('configs/source-validation-verifier-amendment-v3.json')
    amendment = json.loads(amendment_path.read_text())
    assert amendment['role'] == 'source_validation_verifier_label_amendment'
    assert amendment['condition'] == a.condition
    assert amendment['parent_protocol_sha256'] == sha256_file(protocol_path)
    assert amendment['original_verifier_sha256'] == expected_verifier
    expected_verifier = amendment['accepted_verifier_sha256']
    assert expected_verifier == sha256_file(Path('scripts/verify_semantic_source_training_v3.py'))
if v['role'] != 'corrected_source_training_verified' or v['condition'] != a.condition:
    raise ValueError('Wrong verified source endpoint')
if v['completion']['optimizer_steps'] != 168 or v['completion']['epoch'] != 3.0:
    raise ValueError('Only the fixed final checkpoint is eligible')
if v['verifier_sha256'] != expected_verifier or not v['exact_gpu_tokenization'] or not v['exact_exposure']:
    raise ValueError('Incomplete endpoint verification')
if v['request_sha256'] != frozen['training_request_sha256']:
    raise ValueError('Different frozen source-training request')
if sha256_file(a.adapter/'adapter_model.safetensors') != v['completion']['adapter_sha256']:
    raise ValueError('Checkpoint differs from verification')
config_path = Path(frozen['training_config_path'])
config = json.loads(config_path.read_text())
if sha256_file(config_path) != frozen['training_config_sha256'] or config != v['training_report']['config']:
    raise ValueError('Different training recipe')
source = Path(protocol['source_round'])
episodes, manifest = load_round(source)
for name in ['manifest', 'requests', 'states']:
    if sha256_file(source/(name+'.json')) != protocol['source_'+name+'_sha256']:
        raise ValueError('Frozen validation input changed')
if len(episodes) != protocol['programs'] or len({e.problem_id for e in episodes}) != protocol['problems']:
    raise ValueError('Validation cohort changed')
if any(e.events for e in episodes) or manifest['round_index'] != 0:
    raise ValueError('Validation must start with fresh episodes')
if manifest['generation_config'] != protocol['generation_config'] or manifest['seed'] != protocol['seed']:
    raise ValueError('Generation protocol changed')
for filename, key in [('scripts/colab/infer_episode_round.py', 'inference_script_sha256'),
                      ('scripts/advance_episodes.py', 'judge_script_sha256')]:
    if sha256_file(shared/filename) != protocol[key]:
        raise ValueError('Shared validation implementation changed')
a.output.mkdir(parents=True)
for name in ['states.json', 'requests.json']:
    shutil.copyfile(source/name, a.output/name)
manifest.update(git=git_state(), source_condition=a.condition,
    parent_validation_manifest_sha256=protocol['source_manifest_sha256'],
    adapter_sha256=v['completion']['adapter_sha256'],
    corrected_training_verification_sha256=sha256_file(a.verification),
    corrected_validation_protocol_sha256=sha256_file(protocol_path))
if amendment_path:
    manifest['training_verifier_amendment_sha256'] = sha256_file(amendment_path)
write_json(a.output/'manifest.json', manifest)
write_json(a.output/'run.json', dict(output_name=f'semantic-source-{a.condition}-result',
    adapter_path=f'/content/icips-source-semantic-v2/{a.condition}/result/adapter'))
shutil.copyfile(shared/'scripts/colab/infer_episode_round.py', a.output/'infer_episode_round.py')
files = {path.name: sha256_file(path) for path in a.output.iterdir() if path.name != 'states.json'}
write_json(a.output/'inference-input-receipt.json', dict(role='corrected_source_validation_input_receipt',
    condition=a.condition, files_sha256=files, protocol_sha256=sha256_file(protocol_path),
    adapter_sha256=v['completion']['adapter_sha256'], preparer_sha256=sha256_file(Path(__file__))))
with tarfile.open(a.output/'inference-input.tar.gz', 'w:gz') as tar:
    for name in ['manifest.json', 'requests.json', 'run.json', 'infer_episode_round.py', 'inference-input-receipt.json']:
        tar.add(a.output/name, arcname=name)
write_json(a.output/'launch.json', dict(role='corrected_source_validation_launch', condition=a.condition,
    archive_sha256=sha256_file(a.output/'inference-input.tar.gz'),
    receipt_sha256=sha256_file(a.output/'inference-input-receipt.json'),
    adapter_sha256=v['completion']['adapter_sha256']))
print('Prepared', a.condition, len(episodes), 'unchanged validation requests')
