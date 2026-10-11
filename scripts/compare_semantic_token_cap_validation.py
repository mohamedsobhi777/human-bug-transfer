"""Compare audited source checkpoints within one frozen training-token cap."""
import argparse
import json
from pathlib import Path
from cexsearch.episode_io import load_round
from cexsearch.episode_metrics import compare_episodes
from cexsearch.provenance import git_state, sha256_file, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--axis', choices=['target','full'], required=True)
p.add_argument('--human', type=Path, required=True)
p.add_argument('--mutation', type=Path, required=True)
p.add_argument('--protocol', type=Path, default=Path('configs/source-token-cap-semantic-validation-v2.json'))
p.add_argument('--human-audit', type=Path, required=True)
p.add_argument('--mutation-audit', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
if args.output.exists(): raise ValueError('Refusing to overwrite source comparison')
protocol = json.loads(args.protocol.read_text())
if protocol['role'] != 'corrected_source_token_cap_validation_protocol' or protocol['initial_attempts'] != 1:
    raise ValueError('Wrong source validation protocol')
conditions = {}
audits = {}
inference_checks = {}
for name, root in [('human', args.human), ('mutation', args.mutation)]:
    episodes, meta = load_round(root)
    condition = name+'-'+args.axis
    frozen = protocol['conditions'][condition]
    report_path = Path(f'reports/source-{condition}-cap-semantic-v2.json')
    if sha256_file(report_path) != meta['training_report_sha256']:
        raise ValueError('Source training report changed: '+name)
    training = json.loads(report_path.read_text())
    config_path = Path(frozen['config_path'])
    if sha256_file(config_path) != frozen['config_sha256'] or training['config'] != json.loads(config_path.read_text()):
        raise ValueError('Training recipe differs from frozen condition')
    if training['verification']['verification_script_sha256'] != frozen['training_verifier_sha256']:
        raise ValueError('Wrong training verifier')
    request_path = Path('outputs/source-token-caps-semantic-v2')/condition/'request.json'
    if sha256_file(request_path) != frozen['training_request_sha256'] or training['source_training_request'] != json.loads(request_path.read_text()):
        raise ValueError('Wrong training request')
    if training['completion']['epoch'] != 1.0 or training['completion']['optimizer_steps'] != training['config']['expected_optimizer_steps']:
        raise ValueError('Incomplete training checkpoint')
    if training['training_exposure'] != training['config']['expected_training_exposure']:
        raise ValueError('Wrong measured training exposure')
    if training['completion']['adapter_sha256'] != meta['adapter_sha256']:
        raise ValueError('Wrong source checkpoint: '+name)
    if meta['round_index'] != 1 or meta['source_condition'] != condition:
        raise ValueError('Not the frozen complete first attempt: '+name)
    if meta['source_validation_protocol_sha256'] != sha256_file(args.protocol):
        raise ValueError('Wrong evaluation protocol')
    initial_path = root.parent/'round-000'
    initial_episodes, initial = load_round(initial_path)
    if meta['parent_manifest_sha256'] != sha256_file(initial_path/'manifest.json'):
        raise ValueError('Evaluation parent differs')
    if initial['requests_sha256'] != protocol['requests_sha256'] or initial['round_index'] != 0 or any(e.events for e in initial_episodes):
        raise ValueError('Evaluation did not start from the frozen common requests')
    for key in ['adapter_sha256', 'source_condition', 'training_report_sha256', 'source_validation_protocol_sha256']:
        if initial[key] != meta[key]:
            raise ValueError('Evaluation provenance changed: '+key)
    if meta['mode'] != 'feedback' or len(episodes) != protocol['eligible']:
        raise ValueError('Wrong mode or coverage: '+name)
    inference_path = Path(f'reports/source-{condition}-cap-semantic-inference-verified-v2.json')
    inference = json.loads(inference_path.read_text())
    if (inference['role'] != 'corrected_token_cap_validation_inference_verified'
        or inference['passed'] is not True or inference['condition'] != condition
        or inference['examples'] != protocol['eligible'] or inference['problems'] != 19):
        raise ValueError('Missing corrected inference verification')
    if inference['files_sha256'].get(str(args.protocol)) != sha256_file(args.protocol):
        raise ValueError('Inference verification uses another protocol')
    verifier_path = Path('scripts/verify_semantic_token_cap_inference.py').resolve()
    if inference['files_sha256'].get(str(verifier_path)) != sha256_file(verifier_path):
        raise ValueError('Inference verifier changed')
    for path, expected in inference['files_sha256'].items():
        if sha256_file(Path(path)) != expected:
            raise ValueError('Verified inference artifact changed')
    result = Path('outputs/source-token-caps-semantic-v2')/f'{condition}-inference-downloaded/result'
    predictions = result/'predictions.jsonl'
    if (inference['files_sha256'].get(str(predictions)) != meta['predictions_sha256']
        or sha256_file(predictions) != meta['predictions_sha256']):
        raise ValueError('Judgments do not refer to the verified predictions')
    inference_checks[name] = dict(verification_sha256=sha256_file(inference_path),
                                 generated_tokens=inference['generated_tokens'],
                                 prompt_tokens=inference['prompt_tokens'],
                                 generation_seconds=inference['generation_seconds'],
                                 truncated=inference['truncated'])
    for key in ['generation_config', 'seed', 'source_export_manifest_sha256', 'stability_summary_sha256']:
        if meta[key] != protocol[key]: raise ValueError('Validation protocol changed: '+key)
    # Only source identity, its data hashes, and measured token exposure may
    # differ between the two independently initialized training recipes.
    recipe = {k:v for k,v in training['config'].items() if k not in {
        'source_kind','expected_dataset_sha256','expected_manifest_sha256','expected_training_exposure',
        'expected_included_examples','expected_optimizer_steps'}}
    expected_kind = {'human':'human', 'mutation':'synthetic_mutation'}[name]
    if training['config']['source_kind'] != expected_kind:
        raise ValueError('Incorrect source condition label')
    if not all(training['verification'][k] for k in ['all_completion_hashes_match','exact_gpu_token_audit_match','exact_training_exposure_match']):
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
        if any(e['status'] != 'ok' or e['returncode'] != 0 or e['wrong_tokens'] is not True or e['stdout'].split() == finding['independent_expected_tokens'] for e in finding['repeat_events']):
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
result.update(role='corrected_paired_source_token_cap_development_comparison', budget_axis=args.axis,
    control_condition='human', treatment_condition='mutation',
    source_validation_protocol_sha256=sha256_file(args.protocol), source_validation_protocol=protocol,
    human_round_manifest_sha256=sha256_file(args.human/'manifest.json'),
    mutation_round_manifest_sha256=sha256_file(args.mutation/'manifest.json'),
    comparison_script_sha256=sha256_file(Path(__file__)), git=git_state(),
    verified_findings_audits=audits,
    verified_inference=inference_checks,
    training_data_correction=dict(
        semantic_protocol_sha256=sha256_file(Path('../counterexample-search-rl/configs/semantic-reward-v2.json')),
        corrected_replication=True,
        note='Fresh corrected-target training; historical source token-cap results are not reused.'),
    interpretation='Mutation minus human. Common token cap within this axis, independently initialized checkpoints; whole-example slack, occurrence counts, optimizer steps and other-axis token exposure differ. All conditions retain the same unique example and problem coverage. Bug difficulty may differ. Single seed, development split. Every positive has a linked bounded independent oracle and 20 repeat wrong-answer checks; these do not establish benchmark-wide correctness.')
write_json(args.output,result)
print(json.dumps(result['final'],indent=2))
