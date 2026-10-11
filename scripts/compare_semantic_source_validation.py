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
p.add_argument('--protocol', type=Path, default=Path('configs/source-semantic-validation-v2.json'))
p.add_argument('--human-audit', type=Path, default=Path('reports/source-human-semantic-validation-findings-audit-v2.json'))
p.add_argument('--mutation-audit', type=Path, default=Path('reports/source-mutation-semantic-validation-findings-audit-v2.json'))
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
if args.output.exists(): raise ValueError('Refusing to overwrite source comparison')
protocol = json.loads(args.protocol.read_text())
if protocol['role'] != 'corrected_source_development_validation' or protocol['generation_config']['initial_attempts'] != 1:
    raise ValueError('Wrong source validation protocol')
conditions = {}
audits = {}
for name, root in [('human', args.human), ('mutation', args.mutation)]:
    episodes, meta = load_round(root)
    frozen = protocol['conditions'][name]
    report_path = Path(f'reports/source-{name}-semantic-equal-examples-verified-v2.json')
    verified = json.loads(report_path.read_text())
    training = verified['training_report']
    if verified['role'] != 'corrected_source_training_verified' or verified['condition'] != name:
        raise ValueError('Wrong corrected training verification')
    if verified['request_sha256'] != frozen['training_request_sha256']:
        raise ValueError('Wrong frozen training request')
    config_path = Path(frozen['training_config_path'])
    if sha256_file(config_path) != frozen['training_config_sha256'] or training['config'] != json.loads(config_path.read_text()):
        raise ValueError('Frozen source recipe changed')
    if verified['completion']['optimizer_steps'] != 168 or verified['completion']['epoch'] != 3.0:
        raise ValueError('Not a fixed final endpoint')
    if meta['adapter_sha256'] != verified['completion']['adapter_sha256']:
        raise ValueError('Wrong corrected checkpoint')
    if meta['corrected_training_verification_sha256'] != sha256_file(report_path) or meta['corrected_validation_protocol_sha256'] != sha256_file(args.protocol):
        raise ValueError('Unbound corrected provenance')
    initial_root = root.parent/'round-000'
    initial_episodes, initial_meta = load_round(initial_root)
    if meta['round_index'] != 1 or meta['parent_manifest_sha256'] != sha256_file(initial_root/'manifest.json'):
        raise ValueError('Not the complete first attempt of this condition')
    if initial_meta['requests_sha256'] != protocol['source_requests_sha256'] or any(e.events for e in initial_episodes):
        raise ValueError('Initial requests or state changed')
    inference_path = Path(f'reports/source-{name}-semantic-inference-verified-v2.json')
    inference = json.loads(inference_path.read_text())
    if inference['role'] != 'corrected_source_validation_inference_verified' or not inference['passed'] or inference['condition'] != name:
        raise ValueError('Missing corrected inference verification')
    for path, digest in inference['files_sha256'].items():
        if sha256_file(Path(path)) != digest:
            raise ValueError('Verified inference artifact changed')
    if meta['mode'] != 'feedback' or len(episodes) != protocol['programs']:
        raise ValueError('Wrong mode or coverage: '+name)
    for key in ['generation_config', 'seed']:
        if meta[key] != protocol[key]: raise ValueError('Validation protocol changed: '+key)
    # Only source identity, its data hashes, and measured token exposure may
    # differ between the two independently initialized training recipes.
    recipe = {k:v for k,v in training['config'].items() if k not in {
        'source_kind','expected_dataset_sha256','expected_manifest_sha256','expected_training_exposure'}}
    expected_kind = {'human':'human', 'mutation':'synthetic_mutation'}[name]
    if training['config']['source_kind'] != expected_kind:
        raise ValueError('Incorrect source condition label')
    if not all(verified[k] is True for k in ['exact_gpu_tokenization','exact_exposure']):
        raise ValueError('Unverified training condition')
    audit_path = args.human_audit if name == 'human' else args.mutation_audit
    audit = json.loads(audit_path.read_text())
    if audit['role'] != 'targeted_model_findings_audit': raise ValueError('Wrong findings audit role')
    if audit['audit_script_sha256'] != sha256_file(Path('../counterexample-search-rl/scripts/audit_first_sft_findings.py')):
        raise ValueError('Independent audit implementation changed')
    judgments = json.loads((root/'judgments.json').read_text())
    audit_input = root.parent/'round-001-audit-inputs'
    for problem in {r['id'] for r in judgments}:
        if json.loads((audit_input/(problem+'.json')).read_text()) != [r for r in judgments if r['id'] == problem]:
            raise ValueError('Audit inputs differ from original judgments')
    positives = {(r['id'],r['source_sha256']):r for r in judgments if r['found']}
    audited = {(r['id'],r['source_sha256']):r for r in audit['findings']}
    if len(audited) != len(audit['findings']) or audited.keys() != positives.keys():
        raise ValueError('Findings audit coverage differs: '+name)
    for key, finding in audited.items():
        if finding['judged_file_sha256'] != sha256_file(audit_input/(key[0]+'.json')):
            raise ValueError('Audited judgment input changed')
        if finding['pool_file_sha256'] != sha256_file(Path('../counterexample-search-rl/outputs/verified-validation-v2')/(key[0]+'-records.json')):
            raise ValueError('Audited candidate pool changed')
        if finding['input'] != positives[key]['input'] or finding['independent_expected_tokens'] != positives[key]['expected'].split():
            raise ValueError('Independent finding differs from judged input/answer')
        if finding['constraints_checked'] is not True or finding['repeat_wrong_answers'] != 20 or len(finding['repeat_events']) != 20:
            raise ValueError('Incomplete semantic or repeat check')
        if any(e['status'] != 'ok' or e['returncode'] != 0 or e['wrong_tokens'] is not True
               or e['stdout'].split() == finding['independent_expected_tokens'] for e in finding['repeat_events']):
            raise ValueError('A repeated finding did not retain a normal-exit wrong answer')
    expected_positives = {(e.problem_id,e.source_sha256) for e in episodes if any(v['found'] for v in e.events)}
    if positives.keys() != expected_positives: raise ValueError('Judgments differ from hashed successful episodes')
    audits[name] = {'positive_findings':len(audited), 'audit_sha256':sha256_file(audit_path),
                   'judgments_sha256':sha256_file(root/'judgments.json')}
    conditions[name] = (episodes, meta, recipe)
if conditions['human'][2] != conditions['mutation'][2]:
    raise ValueError('Training recipes differ beyond the declared source contrast')
human, hm, _ = conditions['human']; mutation, mm, _ = conditions['mutation']
result = compare_episodes(human, mutation, hm, mm,
    token_caps=[128,256,512,1024,2048], attempt_limit=1)
result.update(role='corrected_paired_source_transfer_development_comparison',
    control_condition='human', treatment_condition='mutation',
    source_validation_protocol_sha256=sha256_file(args.protocol), source_validation_protocol=protocol,
    human_round_manifest_sha256=sha256_file(args.human/'manifest.json'),
    mutation_round_manifest_sha256=sha256_file(args.mutation/'manifest.json'),
    comparison_script_sha256=sha256_file(Path(__file__)), git=git_state(),
    verified_findings_audits=audits,
    interpretation='Mutation minus human. Equal examples and per-problem counts, independently initialized checkpoints; unequal training token exposure and possibly unequal bug difficulty. Single seed, development split. Every positive has a linked bounded independent oracle and 20 repeat wrong-answer checks; these do not establish benchmark-wide correctness.')
write_json(args.output,result)
print(json.dumps(result['final'],indent=2))
