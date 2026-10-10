"""Audit common coverage of completed, verified source pools (no model metrics)."""
import argparse
import hashlib
import json
from pathlib import Path


def load_pool(root, kind):
    if not (root / 'summary.json').exists():
        raise ValueError(f'Incomplete pool: {root}')
    records = {}
    for path in sorted(root.glob('*-records.json')):
        report = json.loads((root / path.name.replace('-records', '')).read_text())
        if report['status'] not in ['verified', 'no_retained_bugs']:
            raise ValueError(f'Unverified task: {path}')
        for record in json.loads(path.read_text()):
            if record['split'] != 'train' or record['source_kind'] != kind:
                raise ValueError('Source kind or partition mismatch')
            if hashlib.sha256(record['source'].encode()).hexdigest() != record['source_sha256']:
                raise ValueError('Source hash mismatch')
            if not record['input'] or len(set(record['reference_hashes'])) < 2:
                raise ValueError('Missing witness or independent references')
            records.setdefault(record['id'], []).append(record)
    return records


def audit(human, mutation):
    common = sorted(human.keys() & mutation.keys())
    matched = []
    for problem in common:
        quota = min(len(human[problem]), len(mutation[problem]))
        sources = {}
        for name, pool in [('human', human), ('synthetic_mutation', mutation)]:
            selected = sorted(pool[problem], key=lambda r: r['source_sha256'])[:quota]
            sources[name] = [r['source_sha256'] for r in selected]
        matched.append({'id': problem, 'examples_per_source': quota, 'sources': sources})
    return {
        'role': 'training_source_coverage_audit',
        'human_problems': len(human), 'mutation_problems': len(mutation),
        'common_problems': len(common),
        'matched_examples_per_source': sum(r['examples_per_source'] for r in matched),
        'human_only': sorted(human.keys() - mutation.keys()),
        'mutation_only': sorted(mutation.keys() - human.keys()),
        'selection': 'Within each common problem, lowest source hashes up to the smaller source count.',
        'limitations': ['Two-source coverage only; model-generated source is absent.',
                       'Equal examples do not match token counts or bug difficulty.',
                       'No training or transfer effect has been measured.'],
        'matched': matched,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--human', type=Path, required=True)
    parser.add_argument('--mutation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = audit(load_pool(args.human, 'human'), load_pool(args.mutation, 'synthetic_mutation'))
    report['input_summary_hashes'] = {
        kind: hashlib.sha256((root / 'summary.json').read_bytes()).hexdigest()
        for kind, root in [('human', args.human), ('synthetic_mutation', args.mutation)]
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print('common problems:', report['common_problems'], 'matched per source:', report['matched_examples_per_source'])
