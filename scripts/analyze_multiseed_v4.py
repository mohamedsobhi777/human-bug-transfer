"""Frozen v4 analysis: per-model k-sample discovery and the multiseed source contrasts.

Implements `configs/source-multiseed-v4.json`: problem-mean per-sample discovery (primary),
problem-mean pass@k, a two-level bootstrap (problems paired across sources, then seeds
within source) and an exact problem-level sign-flip test. Each metric is computed twice:
from judge-verified discoveries and from audit-confirmed discoveries only.
"""
import argparse
import collections
import itertools
import json
from pathlib import Path
import numpy as np

SHARED = Path('../counterexample-search-rl')
EPISODES = SHARED/'outputs/episodes-multiseed-v4'
AUDIT = Path('outputs/source-multiseed-v4/findings-audit.json')
SEED = 20261010


def load_model(name, audits, EPISODES=EPISODES):
    """Return {problem: array[programs, samples]} for verified and audited discovery."""
    samples = sorted(EPISODES.glob(f'{name}/sample-*/round-001/judgments.json'))
    if not samples:
        return None
    verified = collections.defaultdict(dict); audited = collections.defaultdict(dict)
    stats = collections.Counter(); tokens = 0
    for path in samples:
        j = int(path.parent.parent.name.split('-')[1])
        for row in json.loads(path.read_text()):
            stats[row['status']] += 1
            verified[row['id']].setdefault(row['source_sha256'], {})[j] = row['found']
            ok = row['found'] and audits.get(row['source_sha256']+':'+_digest(row['input']), {}).get('status') == 'confirmed' \
                if row['found'] else False
            audited[row['id']].setdefault(row['source_sha256'], {})[j] = ok
        summary = json.loads((path.parent/'summary.json').read_text())
        tokens += summary['generated_tokens']
    k = len(samples)
    to_array = lambda table: {p: np.array([[progs[s][j] for j in range(k)] for s in sorted(progs)], dtype=float)
                              for p, progs in sorted(table.items())}
    return dict(verified=to_array(verified), audited=to_array(audited), k=k, statuses=dict(stats), generated_tokens=tokens)


def _digest(text):
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def rates(model, kind):
    """Per-problem per-sample rate and per-problem pass@k rate."""
    table = model[kind]
    return (np.array([table[p].mean() for p in table]), np.array([table[p].max(axis=1).mean() for p in table]))


def contrast(per_seed_a, per_seed_b, rng, draws=10000):
    """per_seed_*: array[seeds, problems]. Returns mean(b)-mean(a) with two-level bootstrap."""
    point = per_seed_b.mean() - per_seed_a.mean()
    problems = per_seed_a.shape[1]
    stats = np.empty(draws)
    for i in range(draws):
        p = rng.integers(0, problems, problems)
        sa = rng.integers(0, per_seed_a.shape[0], per_seed_a.shape[0])
        sb = rng.integers(0, per_seed_b.shape[0], per_seed_b.shape[0])
        stats[i] = per_seed_b[np.ix_(sb, p)].mean() - per_seed_a[np.ix_(sa, p)].mean()
    differences = per_seed_b.mean(axis=0) - per_seed_a.mean(axis=0)
    signs = np.array(list(itertools.product([-1, 1], repeat=problems)))
    null = (signs*differences).mean(axis=1)
    p_value = float((np.abs(null) >= abs(differences.mean())-1e-12).mean())
    seed_a, seed_b = per_seed_a.mean(axis=1), per_seed_b.mean(axis=1)
    return dict(difference=float(point), bootstrap_95=[float(x) for x in np.percentile(stats, [2.5, 97.5])],
                sign_flip_p=p_value, seeds_a=seed_a.tolist(), seeds_b=seed_b.tolist(),
                between_seed_sd_a=float(seed_a.std(ddof=1)) if len(seed_a) > 1 else None,
                between_seed_sd_b=float(seed_b.std(ddof=1)) if len(seed_b) > 1 else None,
                problems_b_better=int((differences > 0).sum()), problems_a_better=int((differences < 0).sum()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('reports/source-multiseed-v4-analysis.json'))
    p.add_argument('--split', choices=['validation', 'test'], default='validation')
    a = p.parse_args()
    if a.split == 'test':
        EPISODES = SHARED/'outputs/episodes-test-v4'
        AUDIT = Path('outputs/test-k-sample-v4/findings-audit.json')
    audits = json.loads(AUDIT.read_text())['audits'] if AUDIT.exists() else {}
    names = sorted(d.name for d in EPISODES.iterdir() if d.is_dir()) if EPISODES.exists() else []
    models = {n: m for n in names if (m := load_model(n, audits, EPISODES))}
    report = dict(role='source_multiseed_v4_analysis', split=a.split, models={}, contrasts={})
    for name, model in models.items():
        row = dict(samples=model['k'], statuses=model['statuses'], generated_tokens=model['generated_tokens'])
        for kind in ['verified', 'audited']:
            per_sample, pass_k = rates(model, kind)
            row[kind] = dict(per_sample_rate=float(per_sample.mean()), pass_at_k=float(pass_k.mean()),
                             discoveries=int(sum(t.sum() for t in model[kind].values())))
        report['models'][name] = row
    groups = collections.defaultdict(list)
    for name in models:
        if '-s' in name:
            groups[name.split('-s')[0]].append(name)
    rng = np.random.default_rng(SEED)
    pairs = [('human', 'mutation')] + [(x, 'llm') for x in ['human', 'mutation'] if 'llm' in groups]
    for a_name, b_name in pairs:
        if not groups.get(a_name) or not groups.get(b_name):
            continue
        for kind in ['verified', 'audited']:
            for metric, index in [('per_sample_rate', 0), ('pass_at_k', 1)]:
                stack = lambda g: np.array([rates(models[n], kind)[index] for n in sorted(groups[g])])
                report['contrasts'][f'{b_name}-minus-{a_name}/{kind}/{metric}'] = dict(
                    contrast(stack(a_name), stack(b_name), rng), seeds=[len(groups[a_name]), len(groups[b_name])])
    a.output.write_text(json.dumps(report, indent=2)+'\n')
    for name, row in report['models'].items():
        print(f"{name:22s} k={row['samples']} rate={row['verified']['per_sample_rate']:.4f} "
              f"pass@k={row['verified']['pass_at_k']:.4f} audited_rate={row['audited']['per_sample_rate']:.4f}")
    for key, value in report['contrasts'].items():
        print(key, round(value['difference'], 4), [round(x, 4) for x in value['bootstrap_95']], 'p=', value['sign_flip_p'])
