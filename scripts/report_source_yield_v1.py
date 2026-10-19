"""Construction funnel of the three training-bug sources under the same verified pool builder.

Reads the shared pool summaries (training split, all 78 training problems) and the LLM
generation receipts. No new execution; this only aggregates recorded counts.
Run: python3 scripts/report_source_yield_v1.py
"""
import hashlib
import json
from pathlib import Path

shared = Path('../counterexample-search-rl/outputs')
pools = {'human': ['verified-pool-v1', 'verified-pool-rest-v1'],
         'mutation': ['verified-mutations-v2', 'verified-mutations-rest-v1'],
         'llm': ['verified-llm-bugs-v2']}
keys = ['candidates_considered', 'candidate_compile_failure', 'public_wrong_answer', 'public_execution_failure',
        'sample_passing_candidates', 'no_wrong_answer_witness']
report = dict(role='bug_source_construction_yield_v1', sources={}, pool_summaries_sha256={})
for source, names in pools.items():
    total = dict.fromkeys(keys, 0); retained = 0; problems = set()
    for name in names:
        path = shared/name/'summary.json'
        summary = json.loads(path.read_text())
        report['pool_summaries_sha256'][name] = hashlib.sha256(path.read_bytes()).hexdigest()
        for k in keys:
            total[k] += summary['counts'].get(k, 0)
        for record in shared.joinpath(name).glob('*-records.json'):
            rows = json.loads(record.read_text())
            retained += len(rows); problems |= {r['id'] for r in rows}
    total.update(retained_bugs=retained, problems_with_bugs=len(problems),
                 witness_rate_among_sample_passing=retained/total['sample_passing_candidates'],
                 compile_rate=1-total['candidate_compile_failure']/total['candidates_considered'])
    report['sources'][source] = total
for version in ['v1', 'v2']:
    receipt = Path(f'outputs/llm-bug-source-{version}/generation-complete.json')
    proposals = json.loads(Path(f'outputs/llm-bug-source-{version}/proposals/summary.json').read_text())
    report[f'llm_generation_{version}'] = dict(json.loads(receipt.read_text()), proposal_counts=proposals['counts'],
                                               construction_cost=proposals['construction_cost'])
report['note'] = ('Human candidates are contestant submissions judged incorrect; mutation and LLM candidates edit one verified '
                  'accepted parent per problem. Counts are candidates the builder scanned (up to 80 per problem).')
Path('reports/bug-source-yield-v1.json').write_text(json.dumps(report, indent=2)+'\n')
for s, t in report['sources'].items():
    print(s, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in t.items()})
