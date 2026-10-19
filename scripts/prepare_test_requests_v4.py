"""Build first-attempt test requests in the exact validation format (held-out evaluation).

Prompts use the shared `counterexample_prompt` with the public-pass variant and statement
repairs, and payloads hash exactly like `Episode.request()` for attempt 0. Only programs
that are consistent under repeats are included. This prepares inputs only; inference
requires `model_inference_authorized` in the shared test-construction config.
Run: uv run --project ../counterexample-search-rl python scripts/prepare_test_requests_v4.py
"""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUTPUT = HERE/'outputs/test-k-sample-v4/round-000'
os.chdir(HERE/'../counterexample-search-rl')
from cexsearch.provenance import git_state, sha256_file, sha256_text, write_json
from cexsearch.statements import repair_statement
from cexsearch.training_data import counterexample_prompt

if OUTPUT.exists():
    raise ValueError('Refusing to overwrite test requests')
pool = Path('outputs/verified-test-v1'); stability = Path('outputs/test-stability-v1')
validation_manifest = json.loads(Path('outputs/episodes-sft-repaired-feedback-v1/round-000/manifest.json').read_text())
repairs_path = Path('configs/statement-repairs-v1.json'); repairs = json.loads(repairs_path.read_text())
episodes = json.loads(Path('configs/episodes-v1.json').read_text())
stable = {}
for path in sorted(stability.glob('*.json')):
    data = json.loads(path.read_text())
    if isinstance(data, list):
        for r in data:
            stable[r['id'], r['source_sha256']] = r['status'] == 'consistent_under_repeats'
requests = []
for path in sorted(pool.glob('*-records.json')):
    for record in json.loads(path.read_text()):
        if record['split'] != 'test' or sha256_text(record['source']) != record['source_sha256']:
            raise ValueError('Record provenance mismatch')
        if not stable[record['id'], record['source_sha256']]:
            continue
        prompt = counterexample_prompt(repair_statement(record['id'], record['statement'], repairs), record['source'], 'public_pass')
        payload = {'id': record['id'], 'source_sha256': record['source_sha256'], 'split': 'test', 'attempt': 0,
                   'mode': validation_manifest['mode'], 'max_new_tokens': min(episodes['per_attempt_tokens'], episodes['max_generated_tokens']),
                   'messages': [{'role': 'user', 'content': prompt}]}
        payload['request_sha256'] = sha256_text(json.dumps(payload, sort_keys=True))
        requests.append(payload)
OUTPUT.mkdir(parents=True)
write_json(OUTPUT/'requests.json', requests)
write_json(OUTPUT/'manifest.json', dict(role='test_first_attempt_round', split='test', round_index=0,
    requests_sha256=sha256_file(OUTPUT/'requests.json'), active=len(requests), eligible=len(requests),
    problems=len({r['id'] for r in requests}), generation_config=validation_manifest['generation_config'],
    seed=validation_manifest['seed'], mode=validation_manifest['mode'], pool_summary_sha256=sha256_file(pool/'summary.json'),
    stability_summary_sha256=sha256_file(stability/'summary.json'), statement_repairs_sha256=sha256_file(repairs_path),
    git=git_state()))
print(len(requests), 'test requests on', len({r['id'] for r in requests}), 'problems')
