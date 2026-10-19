"""Measure how easily each bug is exposed: the fraction of a problem's official tests it fails.

Programs are read from verified construction pools (training sources and the validation
cohort). Each program runs on the problem's original private and generated CodeContests
tests (inputs up to 64 KiB); outputs are compared with the stored answers by the supplied
checker. Run from this repository with the shared environment:
  uv run --project ../counterexample-search-rl python scripts/measure_bug_detectability.py
"""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path

SHARED = Path('../counterexample-search-rl').resolve()
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--group', action='append', required=True,
               help='label=comma-separated pool dirs relative to the shared repo, optional @matched-export train.jsonl')
p.add_argument('--output', type=Path, required=True)
p.add_argument('--workers', type=int, default=4)
a = p.parse_args()
output = a.output.resolve()
from hashlib import sha256
script_sha256 = sha256(Path(__file__).read_bytes()).hexdigest()
groups = []
for spec in a.group:
    label, rest = spec.split('=', 1)
    pools, _, matched = rest.partition('@')
    groups.append((label, [SHARED/d for d in pools.split(',')], Path(matched).resolve() if matched else None))
os.chdir(SHARED)
from cexsearch.checking import check_outputs
from cexsearch.provenance import sha256_file
from cexsearch.sandbox import Sandbox

header = Path('data/dependencies/testlib/testlib.h').read_text()
programs = []
for label, pools, matched in groups:
    keep = None
    if matched:
        keep = {(r['id'], r['source_sha256']) for r in map(json.loads, matched.read_text().splitlines())}
    for pool in pools:
        for path in sorted(pool.glob('*-records.json')):
            for record in json.loads(path.read_text()):
                if keep is None or (record['id'], record['source_sha256']) in keep:
                    programs.append(dict(group=label, id=record['id'], source_sha256=record['source_sha256'], source=record['source']))
by_problem = {}
for program in programs:
    by_problem.setdefault(program['id'], []).append(program)


def measure(problem_id):
    problem = json.loads((Path('data/pool')/(problem_id+'.json')).read_text())
    tests = [(i, o) for kind in ['original_private_tests', 'original_generated_tests']
             for i, o in zip(problem[kind]['input'], problem[kind]['output']) if len(i.encode()) <= 65536]
    inputs = [i.rstrip()+'\n' for i, _ in tests]; answers = [o for _, o in tests]
    rows = []
    with Sandbox(headers={'testlib.h': header}) as checker:
        if checker.compile(problem['checker']).status != 'compiled':
            return [dict(p, status='checker_compile_failure') for p in by_problem[problem_id]]
        for program in by_problem[problem_id]:
            with Sandbox() as box:
                if box.compile(program['source']).status != 'compiled':
                    rows.append(dict(program, status='compile_failure')); continue
                runs = [r for c in range(0, len(inputs), 64) for r in box.run_many(inputs[c:c+64])]
            ok = [k for k, r in enumerate(runs) if r.status == 'ok']
            verdicts = [v for c in range(0, len(ok), 64) for v in check_outputs(checker, [inputs[k] for k in ok[c:c+64]],
                        [runs[k].stdout for k in ok[c:c+64]], [answers[k] for k in ok[c:c+64]])]
            wrong = sum(v == 'wrong_answer' for v in verdicts)
            crashed = len(runs)-len(ok)
            rows.append(dict(program, status='measured', tests=len(runs), wrong_answer=wrong, abnormal=crashed,
                             checker_failure=sum(v == 'checker_failure' for v in verdicts),
                             failed_fraction=(wrong+crashed)/len(runs) if runs else None))
    for row in rows:
        row.pop('source')
    return rows


results = []
with concurrent.futures.ThreadPoolExecutor(a.workers) as executor:
    for rows in executor.map(measure, sorted(by_problem)):
        results.extend(rows)
        print(rows[0]['id'], len(rows), flush=True)
output.write_text(json.dumps(dict(role='bug_detectability', groups=[g[0] for g in groups],
    script_sha256=script_sha256,
    rows=results), indent=1)+'\n')
summary = {}
for row in results:
    if row['status'] == 'measured':
        summary.setdefault(row['group'], []).append(row['failed_fraction'])
for group, values in summary.items():
    values.sort()
    print(group, len(values), 'median failed fraction', round(values[len(values)//2], 3), 'mean', round(sum(values)/len(values), 3))
