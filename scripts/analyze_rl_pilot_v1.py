"""Apply the frozen decision rule of the RLOO learning-rate pilot (counterexample-search-rl/configs/online-rloo-lr-pilot-v1.json).

For each learning rate: RLOO endpoint minus SFT initialization, and RLOO minus its matched success-NLL
control, on the audited per-sample rate (problem bootstrap and sign-flip test, single seed), plus the
training reward and adapter movement per round. Writes counterexample-search-rl/reports/rloo-lr-pilot-v1.json.
Run: PYTHONPATH=scripts uv run --project ../counterexample-search-rl python scripts/analyze_rl_pilot_v1.py
"""
import json
from pathlib import Path
import numpy as np
import analyze_multiseed_v4 as v4

audits = json.loads(v4.AUDIT.read_text())['audits']
rng = np.random.default_rng(v4.SEED)
pilot_root = v4.SHARED/'outputs/online-rloo-lr-pilot-v1'
models = {n: v4.load_model(n, audits) for n in ['rlpilot-init', 'rlpilot-rloo-lr1e5', 'rlpilot-nll-lr1e5', 'rlpilot-rloo-lr5e5', 'rlpilot-nll-lr5e5']}
report = dict(role='rloo_lr_pilot_v1_result', models={}, contrasts={}, training={}, decision={})
for name, m in models.items():
    per_sample, pass_k = v4.rates(m, 'audited')
    report['models'][name] = dict(per_sample_rate=float(per_sample.mean()), pass_at_k=float(pass_k.mean()), generated_tokens=m['generated_tokens'])
for tag, lr in [('1e5', '1e-05'), ('5e5', '5e-05')]:
    for other in ['rlpilot-init', f'rlpilot-nll-lr{tag}']:
        for metric, i in [('per_sample_rate', 0), ('pass_at_k', 1)]:
            c = v4.contrast(np.array([v4.rates(models[other], 'audited')[i]]), np.array([v4.rates(models[f'rlpilot-rloo-lr{tag}'], 'audited')[i]]), rng)
            report['contrasts'][f'rloo-lr{tag}-minus-{other}/{metric}'] = c
    rounds = []
    for index in range(8):
        row = dict(round=index)
        for branch in ['rloo', 'success_nll']:
            r = json.loads((pilot_root/f'lr-{lr}/round-{index:03d}/{branch}/report.json').read_text())
            row[branch] = dict(status=r['update']['status'], relative_delta=r['adapter_relative_delta'],
                               reward_rate=r['selection']['successful_sequences']/max(1, r['selection']['eligible_sequences']),
                               groups=r['selection']['group_categories'])
        rounds.append(row)
    report['training'][lr] = rounds
    beats = lambda key: report['contrasts'][key]['bootstrap_95'][0] > 0
    report['decision'][lr] = dict(beats_init=beats(f'rloo-lr{tag}-minus-rlpilot-init/per_sample_rate'),
                                  beats_nll=beats(f'rloo-lr{tag}-minus-rlpilot-nll-lr{tag}/per_sample_rate'))
report['proceed'] = any(d['beats_init'] and d['beats_nll'] for d in report['decision'].values())
out = v4.SHARED/'reports/rloo-lr-pilot-v1.json'
out.write_text(json.dumps(report, indent=2)+'\n')
for n, m in report['models'].items():
    print(f"{n:22s} rate={100*m['per_sample_rate']:.2f} pass@8={100*m['pass_at_k']:.1f}")
for k, c in report['contrasts'].items():
    print(k, round(100*c['difference'], 2), [round(100*x, 2) for x in c['bootstrap_95']], 'p=', round(c['sign_flip_p'], 3))
for lr, rounds in report['training'].items():
    print(lr, 'reward by round', [round(r['rloo']['reward_rate'], 3) for r in rounds])
print('decision', report['decision'], 'PROCEED' if report['proceed'] else 'DO_NOT_PROCEED')
