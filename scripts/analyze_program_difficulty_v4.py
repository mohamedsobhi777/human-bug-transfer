"""Per-program view of the v4 validation results: discovery versus how hard each bug is to expose.

Detectability is the fraction of official CodeContests tests on which the held-out program
fails (`reports/bug-detectability-v1.json`). For each model family (base, human seeds,
mutation seeds) the per-program audited discovery rate averages over samples and seeds.
Descriptive only; the frozen v4 analysis remains the primary result.
Run: uv run --project ../counterexample-search-rl python scripts/analyze_program_difficulty_v4.py
"""
import collections
import json
from pathlib import Path
import numpy as np
from analyze_multiseed_v4 import AUDIT, EPISODES, load_model

audits = json.loads(AUDIT.read_text())['audits']
detect = {(r['id'], r['source_sha256']): r['failed_fraction'] for r in json.loads(Path('reports/bug-detectability-v1.json').read_text())['rows']
          if r['group'] == 'validation' and r['status'] == 'measured'}
families = collections.defaultdict(list)
for d in sorted(EPISODES.iterdir()):
    if (d/'sample-7/round-001/judgments.json').exists():
        families[d.name.split('-s')[0] if '-s2' in d.name else d.name].append(d.name)
rates = {}
for family, names in families.items():
    per = collections.defaultdict(list)
    for name in names:
        for path in sorted((EPISODES/name).glob('sample-*/round-001/judgments.json')):
            for row in json.loads(path.read_text()):
                ok = row['found'] and audits.get(row['source_sha256']+':'+__import__('hashlib').sha256(row['input'].encode()).hexdigest(), {}).get('status') == 'confirmed'
                per[row['id'], row['source_sha256']].append(float(ok))
    rates[family] = {k: float(np.mean(v)) for k, v in per.items()}
programs = sorted(set.intersection(*[set(r) for r in rates.values()]) & set(detect))
x = np.array([detect[p] for p in programs])
edges = np.quantile(x, [1/3, 2/3])
band = np.digitize(x, edges)
report = dict(role='program_difficulty_v4', programs=len(programs), tercile_edges=edges.tolist(), families={})
for family, table in sorted(rates.items()):
    y = np.array([table[p] for p in programs])
    rank = lambda v: np.argsort(np.argsort(v))
    report['families'][family] = dict(models=families[family], mean_rate=float(y.mean()),
        rate_by_detectability_tercile=[float(y[band == b].mean()) for b in range(3)],
        programs_ever_found=int((y > 0).sum()),
        spearman_rate_vs_detectability=float(np.corrcoef(rank(x), rank(y))[0, 1]))
if 'human' in rates and 'mutation' in rates:
    h = np.array([rates['human'][p] for p in programs]); m = np.array([rates['mutation'][p] for p in programs])
    report['human_vs_mutation'] = dict(found_by_human_only=int(((h > 0) & (m == 0)).sum()), found_by_mutation_only=int(((m > 0) & (h == 0)).sum()),
        found_by_both=int(((h > 0) & (m > 0)).sum()), found_by_neither=int(((h == 0) & (m == 0)).sum()),
        mean_difference_by_tercile=[float((m-h)[band == b].mean()) for b in range(3)],
        programs_per_tercile=[int((band == b).sum()) for b in range(3)])
Path('reports/program-difficulty-v4.json').write_text(json.dumps(report, indent=2)+'\n')
for f, r in report['families'].items():
    print(f'{f:16s} rate={r["mean_rate"]:.3f} terciles={[round(v, 3) for v in r["rate_by_detectability_tercile"]]} '
          f'found={r["programs_ever_found"]} rho={r["spearman_rate_vs_detectability"]:.2f}')
print(report.get('human_vs_mutation'))
