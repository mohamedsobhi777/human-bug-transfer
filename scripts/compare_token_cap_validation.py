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
p.add_argument('--protocol', type=Path, default=Path('configs/source-token-cap-validation-v1.json'))
p.add_argument('--human-audit', type=Path, required=True)
p.add_argument('--mutation-audit', type=Path, required=True)
p.add_argument('--human-inference-verification', type=Path)
p.add_argument('--mutation-inference-verification', type=Path)
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
if args.output.exists(): raise ValueError('Refusing to overwrite source comparison')
protocol = json.loads(args.protocol.read_text())
if protocol['role'] != 'source_token_cap_validation_protocol' or protocol['initial_attempts'] != 1:
    raise ValueError('Wrong source validation protocol')
conditions = {}
audits = {}
recovery_checks = {}
for name, root in [('human', args.human), ('mutation', args.mutation)]:
    episodes, meta = load_round(root)
    condition = name+'-'+args.axis
    frozen = protocol['conditions'][condition]
    report_path = Path(f'reports/source-{condition}-cap-v1.json')
    if sha256_file(report_path) != meta['training_report_sha256']:
        raise ValueError('Source training report changed: '+name)
    training = json.loads(report_path.read_text())
    config_path = Path(frozen['config_path'])
    if sha256_file(config_path) != frozen['config_sha256'] or training['config'] != json.loads(config_path.read_text()):
        raise ValueError('Training recipe differs from frozen condition')
    if training['verification']['verification_script_sha256'] != frozen['training_verifier_sha256']:
        raise ValueError('Wrong training verifier')
    request_path = Path('outputs/source-token-caps-v1')/condition/'request.json'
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
    if args.axis == 'full':
        # Full-cap responses were collected under the separately frozen local
        # recovery amendment. Bind this fact and the lost cost to the analysis.
        verification_path = getattr(args, name+'_inference_verification')
        if verification_path is None:
            raise ValueError('Full-cap comparison requires explicit recovery verification')
        verified = json.loads(verification_path.read_text())
        amendment_path = Path('configs/source-full-local-recovery-v1.json')
        amendment = json.loads(amendment_path.read_text())
        bundle = Path('outputs/source-token-caps-v1')/f'local-{condition}-inference-v1'
        if (verified['role'] != 'verified_local_full_token_inference'
            or verified['condition'] != condition or verified['examples'] != protocol['eligible']
            or verified['amendment_sha256'] != sha256_file(amendment_path)
            or verified['verifier_sha256'] != sha256_file(Path('scripts/verify_local_full_inference.py'))
            or verified['request_sha256'] != sha256_file(bundle/'request.json')
            or verified['metadata_sha256'] != sha256_file(bundle/'result/metadata.json')
            or verified['completion'] != json.loads((bundle/'result/complete.json').read_text())
            or verified['completion']['predictions_sha256'] != meta['predictions_sha256']
            or sha256_file(bundle/'result/predictions.jsonl') != meta['predictions_sha256']
            or verified['gpu'] != amendment['gpu'] or verified['torch'] != amendment['torch']):
            raise ValueError('Full-cap recovery identity or hardware differs')
        expected_lost = amendment['lost_human_full_work'] if name == 'human' else None
        if verified['lost_prior_work'] != expected_lost:
            raise ValueError('Lost inference work was omitted or altered')
        recovery_checks[name] = dict(verification_sha256=sha256_file(verification_path),
            report=verified, cross_axis_limitation=amendment['comparison_limitation'])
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
    judgments = json.loads((root/'judgments.json').read_text())
    positives = {(r['id'],r['source_sha256']):r for r in judgments if r['found']}
    audited = {(r['id'],r['source_sha256']):r for r in audit['findings']}
    if len(audited) != len(audit['findings']) or audited.keys() != positives.keys():
        raise ValueError('Findings audit coverage differs: '+name)
    for key, finding in audited.items():
        if finding['input'] != positives[key]['input'] or finding['independent_expected_tokens'] != positives[key]['expected'].split():
            raise ValueError('Independent finding differs from judged input/answer')
        if finding['constraints_checked'] is not True or finding['repeat_wrong_answers'] != 20 or len(finding['repeat_events']) != 20:
            raise ValueError('Incomplete semantic or repeat check')
        if any(e['status'] != 'ok' or e['returncode'] != 0 or e['wrong_tokens'] is not True for e in finding['repeat_events']):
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
result.update(role='paired_source_token_cap_development_comparison', budget_axis=args.axis,
    control_condition='human', treatment_condition='mutation',
    source_validation_protocol_sha256=sha256_file(args.protocol), source_validation_protocol=protocol,
    human_round_manifest_sha256=sha256_file(args.human/'manifest.json'),
    mutation_round_manifest_sha256=sha256_file(args.mutation/'manifest.json'),
    comparison_script_sha256=sha256_file(Path(__file__)), git=git_state(),
    verified_findings_audits=audits,
    execution_recovery=recovery_checks,
    training_data_correction=dict(
        audit_sha256=sha256_file(Path('reports/prophecy-training-constraint-audit-v1.json')),
        diagnostic_only=True,
        limitation='One invalid 260B human target was included in the human training conditions; corrected-data replication is required. Counts remain independently audited validation findings, not a clean source-effect estimate.'),
    interpretation='Mutation minus human. Common token cap within this axis, independently initialized checkpoints; whole-example slack, occurrence counts, optimizer steps and other-axis token exposure differ. All conditions retain the same unique example and problem coverage. Bug difficulty may differ. Single seed, development split. Every positive has a linked bounded independent oracle and 20 repeat wrong-answer checks; these do not establish benchmark-wide correctness.')
write_json(args.output,result)
print(json.dumps(result['final'],indent=2))
