"""Compare the two frozen source checkpoints after complete first-attempt judging."""
import argparse
import json
from pathlib import Path
from cexsearch.episode_io import load_round
from cexsearch.episode_metrics import compare_episodes
from cexsearch.provenance import git_state, sha256_file, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--human', type=Path, required=True)
p.add_argument('--mutation', type=Path, required=True)
p.add_argument('--protocol', type=Path, default=Path('configs/source-validation-v1.json'))
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
if args.output.exists(): raise ValueError('Refusing to overwrite source comparison')
protocol = json.loads(args.protocol.read_text())
if protocol['role'] != 'source_transfer_validation_protocol' or protocol['initial_attempts'] != 1:
    raise ValueError('Wrong source validation protocol')
conditions = {}
for name, root in [('human', args.human), ('mutation', args.mutation)]:
    episodes, meta = load_round(root)
    frozen = protocol['conditions'][name]
    report_path = Path(f'reports/source-{name}-equal-examples-v1.json')
    if sha256_file(report_path) != frozen['training_report_sha256']:
        raise ValueError('Source training report changed: '+name)
    training = json.loads(report_path.read_text())
    if training['completion']['adapter_sha256'] != frozen['adapter_sha256'] or meta['adapter_sha256'] != frozen['adapter_sha256']:
        raise ValueError('Wrong source checkpoint: '+name)
    if meta['round_index'] != 1 or meta['parent_manifest_sha256'] != frozen['round_manifest_sha256']:
        raise ValueError('Not the frozen complete first attempt: '+name)
    if meta['mode'] != 'feedback' or len(episodes) != protocol['eligible']:
        raise ValueError('Wrong mode or coverage: '+name)
    for key in ['generation_config', 'seed', 'source_export_manifest_sha256', 'stability_summary_sha256']:
        if meta[key] != protocol[key]: raise ValueError('Validation protocol changed: '+key)
    # Only source identity, its data hashes, and measured token exposure may
    # differ between the two independently initialized training recipes.
    recipe = {k:v for k,v in training['config'].items() if k not in {
        'source_kind','expected_dataset_sha256','expected_manifest_sha256','expected_training_exposure'}}
    if training['config']['source_kind'] != name: raise ValueError('Incorrect source condition label')
    if not all(training['verification'][k] for k in ['all_completion_hashes_match','exact_gpu_token_audit_match','exact_training_exposure_match']):
        raise ValueError('Unverified training condition')
    conditions[name] = (episodes, meta, recipe)
if conditions['human'][2] != conditions['mutation'][2]:
    raise ValueError('Training recipes differ beyond the declared source contrast')
human, hm, _ = conditions['human']; mutation, mm, _ = conditions['mutation']
result = compare_episodes(human, mutation, hm, mm,
    token_caps=[128,256,512,1024,2048], attempt_limit=1)
result.update(role='paired_source_transfer_development_comparison',
    control_condition='human', treatment_condition='mutation',
    source_validation_protocol_sha256=sha256_file(args.protocol), source_validation_protocol=protocol,
    human_round_manifest_sha256=sha256_file(args.human/'manifest.json'),
    mutation_round_manifest_sha256=sha256_file(args.mutation/'manifest.json'),
    comparison_script_sha256=sha256_file(Path(__file__)), git=git_state(),
    interpretation='Mutation minus human. Equal examples and per-problem counts, independently initialized checkpoints; unequal training token exposure and possibly unequal bug difficulty. Single seed, development split. Positive-finding audits remain separate.')
write_json(args.output,result)
print(json.dumps(result['final'],indent=2))
