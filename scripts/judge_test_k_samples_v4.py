"""Judge and audit k-sample test-split inference (held-out evaluation, v4 protocol).

Judging uses the same `VerifiedJudge` and `judge_prediction` as validation, with each
distinct (program, raw input) evaluated once. Hand-written oracles do not exist for test
problems, so each distinct positive is audited by a third accepted solution (not one of
the two judge references) that must agree with the expected answer under the supplied
checker, plus 20 repeated normal-exit wrong-answer executions of the candidate.
Outputs mirror the validation layout so `analyze_multiseed_v4.py --split test` can read them.
"""
import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
SHARED = (HERE/'../counterexample-search-rl').resolve()
INFERENCE = HERE/'outputs/test-k-sample-v4/inference'
ROUND = HERE/'outputs/test-k-sample-v4/round-000'
EPISODES = SHARED/'outputs/episodes-test-v4'
AUDIT = HERE/'outputs/test-k-sample-v4/findings-audit.json'
os.chdir(SHARED)
from cexsearch.checking import check_outputs
from cexsearch.episodes import judge_prediction
from cexsearch.judge import VerifiedJudge
from cexsearch.provenance import sha256_file, sha256_text, write_json
from cexsearch.sandbox import Sandbox

POOL = Path('outputs/verified-test-v1')
header = Path('data/dependencies/testlib/testlib.h').read_text()
lock = threading.Lock()


class Cached:
    def __init__(self, judge, cache, source_sha256):
        self.judge, self.cache, self.source_sha256 = judge, cache, source_sha256

    def evaluate(self, source, test):
        key = self.source_sha256+':'+hashlib.sha256(test.encode()).hexdigest()
        with lock:
            hit = self.cache.get(key)
        if hit is None:
            hit = self.judge.evaluate(source, test)
            with lock:
                self.cache[key] = hit
        return json.loads(json.dumps(hit))


def judge_problem(problem_id, rows_by_sample, cache):
    problem = json.loads((Path('data/pool')/(problem_id+'.json')).read_text())
    if problem['split'] != 'test':
        raise ValueError('Not a test problem')
    records = {r['source_sha256']: r for r in json.loads((POOL/(problem_id+'-records.json')).read_text())}
    references = next(iter(records.values()))['reference_hashes']
    out = {}
    with VerifiedJudge(problem, references, header) as judge:
        for sample, rows in rows_by_sample.items():
            for row in rows:
                record = records[row['source_sha256']]
                if sha256_text(record['source']) != row['source_sha256']:
                    raise ValueError('Candidate provenance mismatch')
                outcome = judge_prediction(Cached(judge, cache, row['source_sha256']), record['source'], row)
                out[sample, row['source_sha256']] = dict(outcome, id=problem_id, source_sha256=row['source_sha256'],
                                                         attempt=0, generated_tokens=row['generated_tokens'])
    return out


def judge_model(name, workers):
    inference = INFERENCE/name
    complete = json.loads((inference/'complete.json').read_text())
    if sha256_file(inference/'predictions.jsonl') != complete['predictions_sha256']:
        raise ValueError('Prediction hash mismatch')
    meta = json.loads((inference/'metadata.json').read_text())
    if meta['round_manifest_sha256'] != sha256_file(ROUND/'manifest.json'):
        raise ValueError('Inference used a different test round')
    rows = [json.loads(line) for line in (inference/'predictions.jsonl').read_text().splitlines()]
    by_problem = collections.defaultdict(lambda: collections.defaultdict(list))
    for row in rows:
        by_problem[row['id']][row['sample']].append(row)
    cache = {}
    results = {}
    with concurrent.futures.ThreadPoolExecutor(workers) as executor:
        for part in executor.map(lambda pid: judge_problem(pid, by_problem[pid], cache), sorted(by_problem)):
            results.update(part)
    for sample in range(meta['samples']):
        output = EPISODES/name/f'sample-{sample}/round-001'
        output.mkdir(parents=True, exist_ok=True)
        judged = [v for (s, _), v in sorted(results.items(), key=lambda kv: (kv[0][0], kv[1]['id'], kv[0][1])) if s == sample]
        write_json(output/'judgments.json', judged)
        found = collections.Counter(); eligible = collections.Counter()
        for row in judged:
            eligible[row['id']] += 1; found[row['id']] += row['found']
        write_json(output/'summary.json', dict(role='test_episode_progress', eligible=len(judged), found=sum(found.values()),
            by_problem={p: dict(eligible=eligible[p], found=found[p]) for p in eligible},
            generated_tokens=sum(r['generated_tokens'] for r in judged),
            status_counts=dict(collections.Counter(r['status'] for r in judged))))
    return sum(r['found'] for r in results.values())


def audit_finding(finding):
    problem = json.loads((Path('data/pool')/(finding['id']+'.json')).read_text())
    records = {r['source_sha256']: r for r in json.loads((POOL/(finding['id']+'-records.json')).read_text())}
    record = records[finding['source_sha256']]
    used = set(record['reference_hashes'])
    third = None
    with Sandbox(headers={'testlib.h': header}) as checker:
        if checker.compile(problem['checker']).status != 'compiled':
            return dict(status='checker_compile_failure')
        for submission in problem['correct_submissions']:
            h = sha256_text(submission['code'])
            if h in used or 'c++' not in submission['language'].lower() and submission['language'].lower() != 'cpp':
                continue
            with Sandbox() as box:
                if box.compile(submission['code']).status != 'compiled':
                    continue
                run = box.run(finding['input'])
            if run.status != 'ok':
                continue
            third = (h, check_outputs(checker, [finding['input']], [run.stdout], [finding['expected']])[0])
            break
        if third is None:
            return dict(status='no_third_reference')
        if third[1] != 'accepted':
            return dict(status='third_reference_disagrees', third_reference_sha256=third[0])
        with Sandbox() as candidate:
            if candidate.compile(record['source']).status != 'compiled':
                return dict(status='candidate_compile_failure')
            repeats = candidate.run_many([finding['input']]*20)
        ok = [r for r in repeats if r.status == 'ok' and r.returncode == 0]
        verdicts = check_outputs(checker, [finding['input']]*len(ok), [r.stdout for r in ok], [finding['expected']]*len(ok)) if ok else []
    wrong = sum(v == 'wrong_answer' for v in verdicts)
    return dict(status='confirmed' if wrong == 20 else 'unstable', repeat_wrong_answers=wrong, third_reference_sha256=third[0])


def audit_all():
    audits = json.loads(AUDIT.read_text())['audits'] if AUDIT.exists() else {}
    findings = {}
    for path in sorted(EPISODES.glob('*/sample-*/round-001/judgments.json')):
        for row in json.loads(path.read_text()):
            if row['found']:
                findings.setdefault(row['source_sha256']+':'+hashlib.sha256(row['input'].encode()).hexdigest(), row)
    todo = [(k, f) for k, f in findings.items() if k not in audits]
    with concurrent.futures.ThreadPoolExecutor(8) as executor:
        for (key, finding), result in zip(todo, executor.map(lambda kf: audit_finding(kf[1]), todo)):
            audits[key] = dict(result, id=finding['id'])
    AUDIT.write_text(json.dumps(dict(role='test_findings_audit_v4', audits=audits,
        script_sha256=hashlib.sha256((HERE/'scripts/judge_test_k_samples_v4.py').read_bytes()).hexdigest()), indent=1)+'\n')
    return collections.Counter(v['status'] for v in audits.values())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('names', nargs='*')
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    names = a.names or sorted(d.name for d in INFERENCE.iterdir() if (d/'complete.json').exists())
    for name in names:
        if (EPISODES/name/'sample-7/round-001/summary.json').exists():
            continue
        print('JUDGED_TEST', name, judge_model(name, a.workers), flush=True)
    print('AUDIT', dict(audit_all()), flush=True)
