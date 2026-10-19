"""Judge every sample of completed v4 k-sample inference with the unchanged episode judge.

For each model, a model-specific copy of the frozen validation round is created (only the
adapter hash differs), each sample index becomes its own first-attempt result directory,
and the shared `advance_episodes.py` judges it. Completed samples are skipped.
Run from this repository with the shared environment:
  uv run --project ../counterexample-search-rl python scripts/judge_k_samples_v4.py [names...]
"""
import argparse
import concurrent.futures
import json
import subprocess
from pathlib import Path
from cexsearch.episode_io import load_round, save_round
from cexsearch.provenance import sha256_file, write_json

SHARED = Path('../counterexample-search-rl').resolve()
COHORT = SHARED/'outputs/episodes-sft-repaired-feedback-v1/round-000'
POOL = SHARED/'outputs/verified-validation-v2'
INFERENCE = Path('outputs/source-multiseed-v4/inference').resolve()
EPISODES = SHARED/'outputs/episodes-multiseed-v4'
FIELDS = ['id', 'source_sha256', 'attempt', 'request_sha256', 'status', 'prompt_tokens',
          'generated_tokens', 'seconds', 'response', 'truncated', 'seed']


def prepare(name):
    inference = INFERENCE/name
    meta = json.loads((inference/'metadata.json').read_text())
    complete = json.loads((inference/'complete.json').read_text())
    if sha256_file(inference/'predictions.jsonl') != complete['predictions_sha256']:
        raise ValueError(f'{name}: prediction hash mismatch')
    episodes, manifest = load_round(COHORT)
    if meta['round_manifest_sha256'] != sha256_file(COHORT/'manifest.json'):
        raise ValueError(f'{name}: inference used a different cohort')
    root = EPISODES/name
    round0 = root/'round-000'
    if not round0.exists():
        keep = {k: v for k, v in manifest.items() if k not in
                {'role', 'states_sha256', 'requests_sha256', 'eligible', 'active'}}
        save_round(round0, episodes, dict(keep, adapter_sha256=meta['adapter_sha256'],
            parent_validation_manifest_sha256=sha256_file(COHORT/'manifest.json'),
            protocol='source-multiseed-v4', k_sample_inference_metadata_sha256=sha256_file(inference/'metadata.json')))
    rows = [json.loads(line) for line in (inference/'predictions.jsonl').read_text().splitlines()]
    jobs = []
    for sample in range(meta['samples']):
        output = root/f'sample-{sample}/round-001'
        if (output/'summary.json').exists():
            continue
        if output.exists():
            raise ValueError(f'{output}: partial judging output; inspect before rerunning')
        results = root/f'sample-{sample}/results'
        results.mkdir(parents=True, exist_ok=True)
        chosen = [{k: r[k] for k in FIELDS if k in r} for r in rows if r['sample'] == sample]
        if len(chosen) != complete['examples']:
            raise ValueError(f'{name}: sample {sample} incomplete')
        (results/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in chosen))
        write_json(results/'metadata.json', dict(role='episode_round_inference',
            requests_sha256=manifest['requests_sha256'], manifest_sha256=sha256_file(round0/'manifest.json'),
            adapter_sha256=meta['adapter_sha256'], parameters=meta['parameters'], round_index=0,
            seed=manifest['seed'], sample=sample, k_sample_predictions_sha256=complete['predictions_sha256']))
        write_json(results/'complete.json', dict(examples=len(chosen),
            predictions_sha256=sha256_file(results/'predictions.jsonl')))
        jobs.append((name, sample, round0, results, output))
    return jobs


def judge(job):
    name, sample, round0, results, output = job
    log = output.parent/'judging.log'
    with log.open('w') as stream:
        subprocess.run(['uv', 'run', 'python', 'scripts/advance_episodes.py', '--round', str(round0),
                        '--results', str(results), '--pool', str(POOL), '--output', str(output)],
                       cwd=SHARED, check=True, stdout=stream, stderr=subprocess.STDOUT)
    return name, sample, json.loads((output/'summary.json').read_text())['found']


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('names', nargs='*')
    p.add_argument('--workers', type=int, default=8)
    a = p.parse_args()
    names = a.names or sorted(d.name for d in INFERENCE.iterdir() if (d/'complete.json').exists())
    jobs = [job for name in names for job in prepare(name)]
    print('Judging', len(jobs), 'sample rounds', flush=True)
    with concurrent.futures.ThreadPoolExecutor(a.workers) as pool:
        for name, sample, found in pool.map(judge, jobs):
            print('JUDGED', name, sample, found, flush=True)
