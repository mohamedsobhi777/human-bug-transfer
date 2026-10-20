"""Secondary v4 contrasts: single-seed token-cap models (mutation minus human) at k=8.

Problem bootstrap and sign-flip test from analyze_multiseed_v4.contrast; with one seed per
source the interval covers problem and sampling variation but not training-seed variance.
Run: PYTHONPATH=scripts uv run --project ../counterexample-search-rl python scripts/analyze_token_caps_v4.py --split test
"""
import argparse
import json
from pathlib import Path
import numpy as np
import analyze_multiseed_v4 as v4

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--split', choices=['validation', 'test'], default='validation')
a = p.parse_args()
episodes, audit = v4.EPISODES, v4.AUDIT
if a.split == 'test':
    episodes, audit = v4.SHARED/'outputs/episodes-test-v4', Path('outputs/test-k-sample-v4/findings-audit.json')
audits = json.loads(audit.read_text())['audits']
rng = np.random.default_rng(v4.SEED)
out = {}
for cap in ['target', 'full']:
    h = v4.load_model(f'human-{cap}', audits, episodes); m = v4.load_model(f'mutation-{cap}', audits, episodes)
    for metric, i in [('per_sample_rate', 0), ('pass_at_k', 1)]:
        c = v4.contrast(np.array([v4.rates(h, 'audited')[i]]), np.array([v4.rates(m, 'audited')[i]]), rng)
        c.update(human=float(v4.rates(h, 'audited')[i].mean()), mutation=float(v4.rates(m, 'audited')[i].mean()))
        out[f'{cap}/{metric}'] = c
        print(cap, metric, 'H=%.2f M=%.2f' % (100*c['human'], 100*c['mutation']), round(100*c['difference'], 2),
              [round(100*x, 2) for x in c['bootstrap_95']], 'p=', round(c['sign_flip_p'], 3))
suffix = '' if a.split == 'validation' else '-test'
Path(f'reports/token-cap-k-sample-contrasts-v4{suffix}.json').write_text(json.dumps(dict(role='token_cap_k_sample_contrasts_v4',
    split=a.split, note='single seed per source: problem bootstrap only, no seed variance', contrasts=out), indent=2)+'\n')
