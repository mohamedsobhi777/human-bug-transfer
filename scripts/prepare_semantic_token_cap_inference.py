"""Package a verified token-cap checkpoint's frozen inference-only inputs."""
import argparse
import json
import tarfile
from pathlib import Path
from cexsearch.episode_io import load_round
from cexsearch.provenance import sha256_file, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--condition', choices=['human-target', 'mutation-target', 'human-full', 'mutation-full'], required=True)
p.add_argument('--harness', type=Path, default=Path('../counterexample-search-rl'))
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
archive = args.output.with_suffix('.tar.gz')
if args.output.exists() or archive.exists(): raise ValueError('Refusing to overwrite inference inputs')
protocol_path = Path('configs/source-token-cap-semantic-validation-v2.json')
protocol = json.loads(protocol_path.read_text())
frozen = protocol['conditions'][args.condition]
report_path = Path('reports')/f'source-{args.condition}-cap-semantic-v2.json'
training = json.loads(report_path.read_text())
initial = args.harness/f'outputs/episodes-source-{args.condition}-cap-semantic-v2/round-000'
episodes, meta = load_round(initial)
if meta['source_validation_protocol_sha256'] != sha256_file(protocol_path) or meta['source_condition'] != args.condition:
    raise ValueError('Wrong validation protocol or condition')
if meta['training_report_sha256'] != sha256_file(report_path):
    raise ValueError('Training report differs from frozen evaluation')
if training['verification']['verification_script_sha256'] != frozen['training_verifier_sha256']:
    raise ValueError('Wrong training verifier')
if meta['adapter_sha256'] != training['completion']['adapter_sha256']:
    raise ValueError('Wrong evaluation checkpoint')
adapter = Path('outputs/source-token-caps-semantic-v2')/(args.condition+'-downloaded')/'result/adapter/adapter_model.safetensors'
if sha256_file(adapter) != meta['adapter_sha256']:
    raise ValueError('Local checkpoint changed')
for key in ['requests_sha256', 'generation_config', 'seed', 'eligible', 'source_export_manifest_sha256', 'stability_summary_sha256']:
    if meta[key] != protocol[key]: raise ValueError('Common evaluation differs: '+key)
if meta['round_index'] != 0 or meta['active'] != protocol['eligible'] or any(e.events for e in episodes):
    raise ValueError('Expected complete fresh evaluation requests')
runner = args.harness/'scripts/colab/infer_episode_round.py'
if sha256_file(runner) != protocol['inference_script_sha256']:
    raise ValueError('Frozen inference runner changed')
args.output.mkdir(parents=True)
for name in ['requests.json', 'manifest.json']:
    (args.output/name).write_bytes((initial/name).read_bytes())
(args.output/'runner.py').write_bytes(runner.read_bytes())
write_json(args.output/'run.json', dict(
    adapter_path=f'/content/source-semantic-cap-{args.condition}/result/adapter',
    output_name=f'source-{args.condition}-cap-round-000'))
write_json(args.output/'request.json', dict(role='corrected_source_token_cap_inference_request',
    condition=args.condition, validation_protocol_sha256=sha256_file(protocol_path),
    preparer_sha256=sha256_file(Path(__file__)),
    files_sha256={f.name:sha256_file(f) for f in sorted(args.output.iterdir())}))
with tarfile.open(archive, 'w:gz') as stream:
    for path in sorted(args.output.iterdir()): stream.add(path, arcname=path.name)
print(json.dumps(dict(condition=args.condition, requests=len(episodes),
    archive_sha256=sha256_file(archive), checkpoint_sha256=meta['adapter_sha256'])))
