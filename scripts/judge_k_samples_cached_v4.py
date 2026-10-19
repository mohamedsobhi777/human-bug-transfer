"""Cached equivalent of `judge_k_samples_v4.py`: same judge, each distinct input judged once.

`advance_episodes.py` compiles the candidate afresh for every response. Here every
(program, raw input) pair is evaluated once with the same `VerifiedJudge.evaluate`
and `parse_input` and reused across samples and models through a persistent cache.
Rounds are written in the same format as `advance_episodes.py`.
`--verify` re-judges rounds already produced by the unchanged script and requires
identical judgments (excluding wall-clock fields).
"""
import argparse
import collections
import concurrent.futures
import hashlib
import json
import os
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARED = (HERE.parent/'../counterexample-search-rl').resolve()
CACHE = (HERE.parent/'outputs/source-multiseed-v4/judge-cache.jsonl')
import sys
sys.path.insert(0, str(HERE))
os.chdir(HERE.parent)  # judge_k_samples_v4 resolves its paths from this repository
from judge_k_samples_v4 import prepare, POOL, INFERENCE, EPISODES
os.chdir(SHARED)  # the shared judge reads data/ and configs/ relative to the harness root
from cexsearch.episode_io import load_round, save_round
from cexsearch.episodes import judge_prediction
from cexsearch.judge import VerifiedJudge
from cexsearch.provenance import git_state, sha256_file, sha256_text, write_json

lock = threading.Lock()
cache = {}
if CACHE.exists():
    for line in CACHE.read_text().splitlines():
        entry = json.loads(line)
        cache[entry['key']] = entry['result']
header = Path('data/dependencies/testlib/testlib.h')
split_manifest = {r['id']: r for r in json.loads(Path('configs/problem-splits-v1.json').read_text())}


class CachingJudge:
    """Wraps VerifiedJudge.evaluate with a (source, raw input) cache."""
    def __init__(self, judge, source_sha256):
        self.judge, self.source_sha256 = judge, source_sha256

    def evaluate(self, source, test):
        key = self.source_sha256+':'+hashlib.sha256(test.encode()).hexdigest()
        with lock:
            if key in cache:
                return json.loads(json.dumps(cache[key]))
        result = self.judge.evaluate(source, test)
        with lock:
            cache[key] = result
            with CACHE.open('a') as stream:
                stream.write(json.dumps(dict(key=key, result=result))+'\n')
        return json.loads(json.dumps(result))


def judge_problem(problem_id, keys, predictions_by_sample):
    problem_path = Path('data/pool')/(problem_id+'.json')
    if split_manifest[problem_id]['split'] != 'validation' or sha256_file(problem_path) != split_manifest[problem_id]['record_sha256']:
        raise ValueError('Problem record changed or not validation')
    problem = json.loads(problem_path.read_text())
    records = {r['source_sha256']: r for r in json.loads((POOL/(problem_id+'-records.json')).read_text())}
    references = records[keys[0][1]]['reference_hashes']
    outcomes = {}
    with VerifiedJudge(problem, references, header.read_text()) as judge:
        for key in keys:
            record = records[key[1]]
            if record['split'] != 'validation' or sha256_text(record['source']) != key[1]:
                raise ValueError('Candidate provenance mismatch')
            wrapped = CachingJudge(judge, key[1])
            for sample, predictions in predictions_by_sample.items():
                started = time.monotonic()
                outcomes[sample, key] = (judge_prediction(wrapped, record['source'], predictions[key]), time.monotonic()-started)
    return outcomes


def judge_model(name, jobs, workers):
    if not jobs:
        return []
    round0 = jobs[0][2]
    rounds = {sample: load_round(round0) for _, sample, *_ in jobs}
    predictions_by_sample = {}
    for _, sample, _, results, _ in jobs:
        complete = json.loads((results/'complete.json').read_text())
        if complete['predictions_sha256'] != sha256_file(results/'predictions.jsonl'):
            raise ValueError('Prediction hash mismatch')
        rows = [json.loads(line) for line in (results/'predictions.jsonl').read_text().splitlines()]
        predictions_by_sample[sample] = {(r['id'], r['source_sha256']): r for r in rows}
    episodes, metadata = rounds[jobs[0][1]]
    active = sorted((e.problem_id, e.source_sha256) for e in episodes if not e.done)
    for predictions in predictions_by_sample.values():
        if set(predictions) != set(active):
            raise ValueError('Predictions must cover exactly the active candidates')
    outcomes = {}
    with concurrent.futures.ThreadPoolExecutor(workers) as executor:
        futures = [executor.submit(judge_problem, pid, [k for k in active if k[0] == pid], predictions_by_sample)
                   for pid in sorted({k[0] for k in active})]
        for future in futures:
            outcomes.update(future.result())
    written = []
    for _, sample, round_dir, results, output in jobs:
        episodes, meta = rounds[sample]
        by_key = {(e.problem_id, e.source_sha256): e for e in episodes}
        complete = json.loads((results/'complete.json').read_text())
        judged = []
        for key in active:
            prediction = predictions_by_sample[sample][key]
            if prediction['request_sha256'] != by_key[key].request()['request_sha256']:
                raise ValueError('Conversation mismatch')
            outcome, seconds = outcomes[sample, key]
            by_key[key].record(prediction, outcome)
            judged.append(dict(outcome, id=key[0], source_sha256=key[1], attempt=prediction['attempt'], judging_seconds=seconds))
        save_round(output, episodes, dict(meta, git=git_state(), round_index=meta['round_index']+1,
            parent_manifest_sha256=sha256_file(round_dir/'manifest.json'), predictions_sha256=complete['predictions_sha256'],
            judged_by='judge_k_samples_cached_v4'))
        write_json(output/'judgments.json', judged)
        events = [event for e in episodes for event in e.events]
        by_problem = {}
        for e in episodes:
            row = by_problem.setdefault(e.problem_id, {'eligible': 0, 'found': 0})
            row['eligible'] += 1; row['found'] += any(x['found'] for x in e.events)
        write_json(output/'summary.json', {'role': 'validation_episode_progress', 'rounds_completed': meta['round_index']+1,
            'eligible': len(episodes), 'found': sum(v['found'] for v in by_problem.values()),
            'active': sum(not e.done for e in episodes), 'by_problem': by_problem,
            'generated_tokens': sum(e['generated_tokens'] for e in events), 'prompt_tokens': sum(e['prompt_tokens'] for e in events),
            'generation_seconds': sum(e['seconds'] for e in events),
            'status_counts': dict(collections.Counter(e['status'] for e in events)),
            'executions': dict(sum((collections.Counter(e['executions']) for e in events), collections.Counter())),
            'note': 'Cumulative development evaluation, conditional on construction and stability screening. Oracle failures earn no discovery credit. Independent semantic and repeat audits remain required for positive findings.'})
        written.append((name, sample, sum(v['found'] for v in by_problem.values())))
    return written


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('names', nargs='*')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--verify', help='model whose rounds were judged by advance_episodes.py; re-judge into a scratch dir and compare')
    a = p.parse_args()
    if a.verify:
        import shutil, tempfile
        scratch = Path(tempfile.mkdtemp(prefix='cached-judge-verify-'))
        source = EPISODES/a.verify
        jobs = []
        for sample_dir in sorted(source.glob('sample-*')):
            if (sample_dir/'round-001/summary.json').exists():
                sample = int(sample_dir.name.split('-')[1])
                jobs.append((a.verify, sample, source/'round-000', sample_dir/'results', scratch/sample_dir.name/'round-001'))
        judge_model(a.verify, jobs, a.workers)
        strip = lambda rows: [{k: v for k, v in r.items() if k not in {'judging_seconds', 'candidate'}} |
                              {'candidate': {k: v for k, v in r.get('candidate', {}).items() if k != 'seconds'}} for r in rows]
        for _, sample, _, _, output in jobs:
            reference = json.loads((source/f'sample-{sample}/round-001/judgments.json').read_text())
            mine = json.loads((output/'judgments.json').read_text())
            print('sample', sample, 'identical' if strip(reference) == strip(mine) else 'DIFFERENT', flush=True)
        shutil.rmtree(scratch)
    else:
        names = a.names or sorted(d.name for d in INFERENCE.iterdir() if (d/'complete.json').exists())
        for name in names:
            for row in judge_model(name, prepare(name), a.workers):
                print('JUDGED', *row, flush=True)
