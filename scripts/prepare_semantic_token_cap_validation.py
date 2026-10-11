"""Bind a verified token-cap checkpoint to the unchanged first-attempt cohort."""
import argparse
import json
from pathlib import Path
from cexsearch.episode_io import load_round, save_round
from cexsearch.provenance import git_state, sha256_file

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--condition', required=True)
p.add_argument('--training-report', type=Path, required=True)
p.add_argument('--protocol', type=Path, default=Path('configs/source-token-cap-semantic-validation-v2.json'))
p.add_argument('--reference-round', type=Path, default=Path('../counterexample-search-rl/outputs/episodes-source-human-v1/round-000'))
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
protocol = json.loads(args.protocol.read_text())
if protocol['role'] != 'corrected_source_token_cap_validation_protocol':
    raise ValueError('Wrong evaluation protocol')
frozen = protocol['conditions'][args.condition]
config_path = Path(frozen['config_path'])
if sha256_file(config_path) != frozen['config_sha256']:
    raise ValueError('Frozen training configuration changed')
report = json.loads(args.training_report.read_text())
config = json.loads(config_path.read_text())
if report['config'] != config or report['role'] != 'source_transfer_semantically_corrected_token_cap_training':
    raise ValueError('Wrong training condition')
request = report['source_training_request']
bundle_request = Path('outputs/source-token-caps-semantic-v2')/args.condition/'request.json'
if sha256_file(bundle_request) != frozen['training_request_sha256'] or request != json.loads(bundle_request.read_text()):
    raise ValueError('Training request differs from frozen condition')
verification = report['verification']
if verification['verification_script_sha256'] != frozen['training_verifier_sha256']:
    raise ValueError('Unrecognized training verifier')
if not all(verification[k] is True for k in ['all_completion_hashes_match', 'exact_gpu_token_audit_match', 'exact_training_exposure_match']):
    raise ValueError('Training verification incomplete')
if report['training_exposure'] != config['expected_training_exposure']:
    raise ValueError('Training exposure differs')
if report['completion']['epoch'] != 1.0 or report['completion']['optimizer_steps'] != config['expected_optimizer_steps']:
    raise ValueError('Final checkpoint not complete')
if sha256_file(args.reference_round/'manifest.json') != protocol['reference_round_manifest_sha256']:
    raise ValueError('Reference evaluation round changed')
episodes, meta = load_round(args.reference_round)
for key in ['requests_sha256', 'generation_config', 'seed', 'eligible', 'source_export_manifest_sha256', 'stability_summary_sha256']:
    if meta[key] != protocol[key]:
        raise ValueError('Reference protocol mismatch: '+key)
if meta['round_index'] != 0 or meta['active'] != protocol['eligible'] or any(e.events for e in episodes):
    raise ValueError('Evaluation must start with fresh episodes')
meta.update(adapter_sha256=report['completion']['adapter_sha256'], git=git_state(),
    source_condition=args.condition, training_report_sha256=sha256_file(args.training_report),
    source_validation_protocol_sha256=sha256_file(args.protocol),
    preparation_script_sha256=sha256_file(Path(__file__)))
save_round(args.output, episodes, meta)
if sha256_file(args.output/'requests.json') != protocol['requests_sha256']:
    raise ValueError('Prepared requests differ from common cohort')
print(json.dumps({'condition':args.condition, 'eligible':len(episodes),
    'adapter_sha256':meta['adapter_sha256'], 'manifest_sha256':sha256_file(args.output/'manifest.json')}))
