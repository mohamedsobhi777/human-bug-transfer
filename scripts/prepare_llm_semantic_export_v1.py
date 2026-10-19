"""Stage A for the LLM-bug source: apply the reviewed semantic supplements to its export.

Human and mutation witnesses that failed a supplement were repaired by hand (five cases).
For the new source, rows whose witness fails an implemented supplement are excluded and
counted instead. The output has the candidate-export role the unchanged token audit expects.
Run from this repository: uv run --project ../counterexample-search-rl python scripts/prepare_llm_semantic_export_v1.py
"""
import json
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parent.parent/'../counterexample-search-rl')
from cexsearch.provenance import sha256_file, sha256_text, write_json
from cexsearch.semantic_guards import check_supplement

source = Path('outputs/sft-llm-stable-repaired-v1')
output = Path('outputs/semantic-candidate-llm-v2')
if output.exists():
    raise ValueError('Refusing to overwrite')
manifest = json.loads((source/'manifest.json').read_text())
if manifest['role'] != 'supervised_training_export' or sha256_file(source/'train.jsonl') != manifest['dataset_sha256']:
    raise ValueError('Wrong parent export')
lines, checks, excluded = [], [], []
for line in (source/'train.jsonl').read_text().splitlines():
    row = json.loads(line)
    if row['split'] != 'train' or row['source_kind'] != 'model_generated':
        raise ValueError('Unexpected row')
    text = json.loads(row['messages'][-1]['content'])['input']
    if sha256_text(text) != row['witness_sha256']:
        raise ValueError('Witness hash changed')
    check = check_supplement(row['id'], text)
    checks.append(dict(id=row['id'], source_sha256=row['source_sha256'], **check))
    if check['covered'] and check['valid'] is not True:
        excluded.append(dict(id=row['id'], source_sha256=row['source_sha256'], reason=check))
        continue
    lines.append(line+'\n')
output.mkdir(parents=True)
(output/'train.jsonl').write_text(''.join(lines))
write_json(output/'supplement-checks.json', checks)
write_json(output/'manifest.json', dict(role='candidate_semantically_corrected_export', training_ready=False,
    parent_manifest_sha256=sha256_file(source/'manifest.json'), parent_dataset_sha256=sha256_file(source/'train.jsonl'),
    dataset_sha256=sha256_file(output/'train.jsonl'), rows=len(lines), changes=[], excluded=excluded,
    implemented_supplement_rows=sum(c['covered'] for c in checks), checks_sha256=sha256_file(output/'supplement-checks.json'),
    helper_sha256=sha256_file(Path('src/cexsearch/semantic_guards.py')),
    note='LLM-bug source: supplement-violating witnesses excluded (not repaired). Validator replay, token audit and matching follow.'))
print(dict(rows=len(lines), excluded=len(excluded), supplement_checked=sum(c['covered'] for c in checks)))
