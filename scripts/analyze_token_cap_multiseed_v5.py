"""Frozen v5 analysis: multiseed token-cap source contrasts (configs/token-cap-multiseed-v5.json).

Reuses the v4 loaders, rates and two-level bootstrap / sign-flip contrast unchanged. For each
split and cap, mutation minus human is computed over the four new seeds (primary on test,
target cap) and over all five seeds including the already-known seed-20261010 models.
Run from this repository with PYTHONPATH=scripts.
"""
import json
from pathlib import Path
import numpy as np
import analyze_multiseed_v4 as v4

PROTOCOL = json.loads(Path('configs/token-cap-multiseed-v5.json').read_text())
SPLITS = {'validation': (v4.SHARED/'outputs/episodes-multiseed-v4', Path('outputs/source-multiseed-v4/findings-audit.json')),
          'test': (v4.SHARED/'outputs/episodes-test-v4', Path('outputs/test-k-sample-v4/findings-audit.json'))}
NEW = [f's{seed}' for seed in PROTOCOL['new_seeds']]
PRIMARY = 'test/target/new_seeds/audited/per_sample_rate'

report = dict(role='token_cap_multiseed_v5_analysis', primary=PRIMARY, models={}, contrasts={})
rng = np.random.default_rng(v4.SEED)
for split, (episodes, audit_path) in SPLITS.items():
    audits = json.loads(audit_path.read_text())['audits']
    models = {}
    for cap in ['target', 'full']:
        for source in ['human', 'mutation']:
            names = [f'{source}-{cap}']+[f'{source}-{cap}-{s}' for s in NEW]
            for name in names:
                model = v4.load_model(name, audits, episodes)
                if model is None or model['k'] != 8:
                    raise ValueError(f'{split}: {name} missing or incomplete')
                models[name] = model
                row = dict(generated_tokens=model['generated_tokens'], statuses=model['statuses'])
                for kind in ['verified', 'audited']:
                    per_sample, pass_k = v4.rates(model, kind)
                    row[kind] = dict(per_sample_rate=float(per_sample.mean()), pass_at_k=float(pass_k.mean()))
                report['models'][f'{split}/{name}'] = row
        for subset, seeds in [('new_seeds', NEW), ('all_seeds', [None]+NEW)]:
            group = lambda source: [f'{source}-{cap}'+(f'-{s}' if s else '') for s in seeds]
            for kind in ['verified', 'audited']:
                for metric, index in [('per_sample_rate', 0), ('pass_at_k', 1)]:
                    stack = lambda source: np.array([v4.rates(models[n], kind)[index] for n in group(source)])
                    report['contrasts'][f'{split}/{cap}/{subset}/{kind}/{metric}'] = v4.contrast(stack('human'), stack('mutation'), rng)
Path('reports/token-cap-multiseed-v5-analysis.json').write_text(json.dumps(report, indent=2)+'\n')
for key, value in report['contrasts'].items():
    if '/audited/' in key:
        print(f"{key:55s} {100*value['difference']:+6.2f} [{100*value['bootstrap_95'][0]:+.2f}, {100*value['bootstrap_95'][1]:+.2f}] "
              f"p={value['sign_flip_p']:.3f} human={np.round(100*np.array(value['seeds_a']),2).tolist()} mutation={np.round(100*np.array(value['seeds_b']),2).tolist()}")
