"""Stage B for the LLM-bug source: validator replay, quota matching and training bundles.

The human and mutation equal-example exports stay byte-identical. For each of their 59
matched problems the LLM source contributes the same number of examples (lowest source
hashes among token-eligible, replay-valid rows, the rule used for the original matching).
Problems where the LLM source falls short are reported; no bundle is written unless
every quota is met, so that the three-way comparison keeps identical coverage.
Run from this repository: uv run --project ../counterexample-search-rl python scripts/finalize_llm_source_v1.py
"""
import collections
import hashlib
import json
import os
import shutil
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
os.chdir(HERE/'../counterexample-search-rl')
from cexsearch.provenance import sha256_file, sha256_text, write_json
from cexsearch.sandbox import Sandbox
from cexsearch.semantic_guards import check_supplement

candidate = Path('outputs/semantic-candidate-llm-v2')
tokens_path = Path('reports/semantic-candidate-llm-token-audit-v3.json')
matching = json.loads(Path('reports/semantic-candidate-matching-v2.json').read_text())
manifest = json.loads((candidate/'manifest.json').read_text())
tokens = json.loads(tokens_path.read_text())
if tokens['dataset_sha256'] != sha256_file(candidate/'train.jsonl') or tokens['export_manifest_sha256'] != sha256_file(candidate/'manifest.json'):
    raise ValueError('Token audit belongs to a different export')
reference_tokens = json.loads(Path('reports/semantic-candidate-human-token-audit-v3.json').read_text())
if {k: tokens[k] for k in ['model', 'revision', 'max_length', 'prompt_variant', 'statement_repairs_sha256']} != \
   {k: reference_tokens[k] for k in ['model', 'revision', 'max_length', 'prompt_variant', 'statement_repairs_sha256']}:
    raise ValueError('Token protocol differs from the human/mutation audits')
rows = [json.loads(line) for line in (candidate/'train.jsonl').read_text().splitlines()]
token_rows = {(r['id'], r['source_sha256']): r for r in tokens['rows']}

# Validator replay plus supplements on every exported witness (as for human/mutation).
groups = collections.defaultdict(list)
for row in rows:
    groups[row['id']].append(row)
header = Path('data/dependencies/testlib/testlib.h').read_text()
replay = {}
for ident, members in sorted(groups.items()):
    problem = json.loads((Path('data/pool')/(ident+'.json')).read_text())
    texts = [json.loads(r['messages'][1]['content'])['input'] for r in members]
    with Sandbox(headers={'testlib.h': header}) as runner:
        if runner.compile(problem['validator']).status != 'compiled':
            raise RuntimeError('Validator compile failed: '+ident)
        events = runner.run_many(texts)
    for row, text, event in zip(members, texts, events):
        guard = check_supplement(ident, text)
        replay[ident, row['source_sha256']] = (event.status == 'ok' and event.returncode == 0
                                               and (not guard['covered'] or guard['valid'] is True))
eligible = collections.defaultdict(list)
for row in rows:
    key = row['id'], row['source_sha256']
    if replay[key] and token_rows[key]['included']:
        eligible[row['id']].append(row)
selected, shortfalls, plan = [], {}, []
for entry in matching['matched']:
    quota = entry['examples_per_source']
    chosen = sorted(eligible[entry['id']], key=lambda r: r['source_sha256'])[:quota]
    if len(chosen) < quota:
        shortfalls[entry['id']] = dict(quota=quota, available=len(chosen))
    selected += chosen
    plan.append(dict(id=entry['id'], quota=quota, llm=[r['source_sha256'] for r in chosen]))
report = dict(role='llm_source_matching_v1', replay_rows=len(replay), replay_failures=sum(not v for v in replay.values()),
              eligible_rows=sum(len(v) for v in eligible.values()), eligible_problems=len(eligible),
              matched_problems=len(matching['matched']), required_examples=sum(e['examples_per_source'] for e in matching['matched']),
              selected_examples=len(selected), shortfalls=shortfalls, plan=plan,
              token_audit_sha256=sha256_file(tokens_path), candidate_manifest_sha256=sha256_file(candidate/'manifest.json'),
              human_mutation_matching_sha256=sha256_file(Path('reports/semantic-candidate-matching-v2.json')),
              script_sha256=hashlib.sha256((HERE/'scripts/finalize_llm_source_v1.py').read_bytes()).hexdigest())
write_json(HERE/'reports/llm-source-matching-v1.json', report)
print({k: v for k, v in report.items() if k != 'plan'})
if shortfalls:
    raise SystemExit('LLM source does not cover every matched quota; see reports/llm-source-matching-v1.json')

# Promote the matched export and derive training bundles from the human v2 bundle recipe.
export = Path('outputs/semantic-training-exports-v2/llm-matched')
if export.exists():
    raise ValueError('Refusing to overwrite promoted LLM export')
export.mkdir()
(export/'train.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in selected))
write_json(export/'manifest.json', dict(role='supervised_training_export', data_review_complete=True,
    examples=len(selected), problems=len({r['id'] for r in selected}), source_counts={'model_generated': len(selected)},
    dataset_sha256=sha256_file(export/'train.jsonl'), candidate_manifest_sha256=sha256_file(candidate/'manifest.json'),
    token_audit_sha256=sha256_file(tokens_path), matching_report_sha256=sha256_file(HERE/'reports/llm-source-matching-v1.json'),
    prompt_variant=tokens['prompt_variant'], statement_repairs_sha256=tokens['statement_repairs_sha256'],
    max_input_bytes=8192, source_matching=True,
    note='LLM-injected bugs matched to the corrected human/mutation equal-example quotas on the same 59 problems.'))
chosen_tokens = [token_rows[r['id'], r['source_sha256']] for r in selected]
exposure = dict(forwards=3*len(selected), examples=3*len(selected),
                input_tokens=3*sum(t['total_tokens'] for t in chosen_tokens), target_tokens=3*sum(t['target_tokens'] for t in chosen_tokens))
human_bundle = HERE/'outputs/source-semantic-equal-examples-v2/human'
human_config = json.loads((human_bundle/'config.json').read_text())
config = dict(human_config, source_kind='model_generated', role='source_transfer_llm_equal_examples_training',
              expected_dataset_sha256=sha256_file(export/'train.jsonl'), expected_manifest_sha256=sha256_file(export/'manifest.json'),
              expected_training_exposure=exposure, corrected_matching_sha256=sha256_file(HERE/'reports/llm-source-matching-v1.json'))
config_path = HERE/'configs/source-llm-equal-examples-v1.json'
config_path.write_text(json.dumps(config, indent=2)+'\n')
root = HERE/'outputs/source-multiseed-v4/training'
old_root = "root = Path('/content/icips-source-semantic-v2/human')"
trainer = (human_bundle/'trainer.py').read_text()
for seed in [20261010, 20261011, 20261012, 20261013, 20261014]:
    name = f'llm-s{seed}'
    job = root/name; job.mkdir()
    remote = f'/content/icips-multiseed-v4/{name}'
    (job/'config.json').write_text(json.dumps(dict(config, seed=seed), indent=2)+'\n')
    (job/'trainer.py').write_text(trainer.replace(old_root, f'root = Path({remote!r})'))
    shutil.copyfile(export/'manifest.json', job/'manifest.json'); shutil.copyfile(export/'train.jsonl', job/'train.jsonl')
    (job/'token-audit.json').write_text(json.dumps([{k: t[k] for k in ['id', 'source_sha256', 'prompt_tokens', 'target_tokens', 'total_tokens', 'included']}
                                                     for t in chosen_tokens], indent=2)+'\n')
    files = {p.name: sha256_file(p) for p in sorted(job.iterdir())}
    (job/'request.json').write_text(json.dumps(dict(role='multiseed_v4_training_request', condition='llm', seed=seed,
        remote_root=remote, files_sha256=files, adaptation='Human v2 recipe with the LLM-source export; seed varies.'), indent=2)+'\n')
print('LLM training bundles written; exposure', exposure)
