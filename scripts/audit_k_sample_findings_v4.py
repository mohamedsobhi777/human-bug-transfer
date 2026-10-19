"""Independently audit every distinct judge-positive (program, input) from v4 judging.

Each distinct pair is checked once with the shared bounded oracle for its problem
(`audit_first_sft_findings.ORACLES`, statement-derived constraint checks plus an
independent answer) and 20 repeated candidate executions. Inputs outside an oracle's
deliberate size bounds are recorded as `outside_oracle_bounds`, not dropped.
Run with the shared environment from this repository:
  uv run --project ../counterexample-search-rl python scripts/audit_k_sample_findings_v4.py
"""
import concurrent.futures
import hashlib
import importlib.util
import json
import os
from pathlib import Path

SHARED = Path('../counterexample-search-rl').resolve()
EPISODES = SHARED/'outputs/episodes-multiseed-v4'
OUTPUT = (Path(__file__).resolve().parent.parent/'outputs/source-multiseed-v4/findings-audit.json')
os.chdir(SHARED)  # the shared Sandbox and oracles resolve paths from the harness root
spec = importlib.util.spec_from_file_location('oracles', SHARED/'scripts/audit_first_sft_findings.py')
oracles = importlib.util.module_from_spec(spec); spec.loader.exec_module(oracles)
from cexsearch.sandbox import Sandbox
from cexsearch.provenance import sha256_file

pool = {}
for path in (SHARED/'outputs/verified-validation-v2').glob('*-records.json'):
    for record in json.loads(path.read_text()):
        pool[record['source_sha256']] = record
key_of = lambda f: f['source_sha256']+':'+hashlib.sha256(f['input'].encode()).hexdigest()


def audit(finding):
    oracle = oracles.ORACLES[finding['id']]
    try:
        expected = oracle(finding['input'])
    except Exception as error:
        # Bounded oracles assert their size limits and the stated constraints alike.
        return dict(status='outside_oracle_bounds_or_constraint_violation', error=repr(error)[:300])
    if expected != finding['expected'].split():
        return dict(status='oracle_disagrees_with_reference', independent_expected_tokens=expected)
    with Sandbox() as candidate:
        if candidate.compile(pool[finding['source_sha256']]['source']).status != 'compiled':
            return dict(status='candidate_compile_failure')
        repeats = candidate.run_many([finding['input']]*20)
    wrong = sum(r.status == 'ok' and r.returncode == 0 and r.stdout.split() != expected for r in repeats)
    return dict(status='confirmed' if wrong == 20 else 'unstable', repeat_wrong_answers=wrong,
                repeat_statuses=sorted({r.status for r in repeats}))


if __name__ == '__main__':
    previous = json.loads(OUTPUT.read_text())['audits'] if OUTPUT.exists() else {}
    findings = {}
    for judgments in sorted(EPISODES.glob('*/sample-*/round-001/judgments.json')):
        for row in json.loads(judgments.read_text()):
            if row['found']:
                findings.setdefault(key_of(row), row)
    todo = [f for k, f in findings.items() if k not in previous]
    print('distinct positives', len(findings), 'new', len(todo), flush=True)
    with concurrent.futures.ThreadPoolExecutor(8) as executor:
        for finding, result in zip(todo, executor.map(audit, todo)):
            previous[key_of(finding)] = dict(result, id=finding['id'])
    OUTPUT.write_text(json.dumps(dict(role='k_sample_findings_audit_v4',
        oracle_script_sha256=sha256_file(SHARED/'scripts/audit_first_sft_findings.py'),
        audits=previous), indent=1)+'\n')
    counts = {}
    for value in previous.values():
        counts[value['status']] = counts.get(value['status'], 0)+1
    print(counts)
