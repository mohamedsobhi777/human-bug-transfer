"""Audit common coverage of completed, verified source pools (no model metrics)."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_pool(root, kind):
    if not (root / 'summary.json').exists():
        raise ValueError(f'Incomplete pool: {root}')
    summary = json.loads((root/'summary.json').read_text())
    metadata = json.loads((root/'metadata.json').read_text())
    if (metadata['split'] != 'train' or summary['role'] != 'training_pool_construction'
            or summary['problems_attempted'] != len(metadata['selected_ids'])):
        raise ValueError('Incomplete training-pool accounting')
    records = {}; seen = set()
    for problem in metadata['selected_ids']:
        report = json.loads((root/(problem+'.json')).read_text())
        if report['status'] != 'verified': continue
        path = root/(problem+'-records.json'); items = json.loads(path.read_text())
        if {r['source_sha256'] for r in items} != {r['source_sha256'] for r in report['bugs']}:
            raise ValueError('Verified report and records differ')
        for record in items:
            key = (record['id'], record['source_sha256'])
            if record['id'] != problem or key in seen:
                raise ValueError('Duplicate or misplaced candidate')
            seen.add(key)
            if record['split'] != 'train' or record['source_kind'] != kind:
                raise ValueError('Source kind or partition mismatch')
            if hashlib.sha256(record['source'].encode()).hexdigest() != record['source_sha256']:
                raise ValueError('Source hash mismatch')
            if not record['input'] or len(set(record['reference_hashes'])) < 2:
                raise ValueError('Missing witness or independent references')
            records.setdefault(record['id'], []).append(record)
    if len(seen) != summary.get('retained_bugs', summary.get('retained_human_bugs')):
        raise ValueError('Retained source count mismatch')
    return records


def load_pools(roots, kind):
    merged = {}
    for root in roots:
        records = load_pool(root, kind)
        if merged.keys() & records.keys(): raise ValueError('Overlapping problem batches')
        merged.update(records)
    return merged


def filter_stable(pool, audit_root, roots):
    summary = json.loads((audit_root/'summary.json').read_text())
    metadata = json.loads((audit_root/'metadata.json').read_text())
    expected = {(digest(root/'metadata.json'), digest(root/'summary.json')) for root in roots}
    actual = {(r['metadata_sha256'], r['summary_sha256']) for r in metadata['pools']}
    if expected != actual: raise ValueError('Stability pool provenance mismatch')
    if summary['audit_errors'] or summary['programs_audited'] != summary['programs_expected']:
        raise ValueError('Incomplete stability audit')
    audited = {}
    for path in audit_root.glob('*.json'):
        rows = json.loads(path.read_text())
        if not isinstance(rows, list): continue
        for row in rows:
            key = row['id'], row['source_sha256']
            if key in audited or row['split'] != 'train': raise ValueError('Duplicate or held-out audit source')
            audited[key] = row
    candidates = {(r['id'], r['source_sha256']): r for records in pool.values() for r in records}
    if audited.keys() != candidates.keys() or len(audited) != summary['programs_audited']:
        raise ValueError('Stability candidate sets differ')
    if any(audited[k]['source_kind'] != candidates[k]['source_kind'] for k in candidates):
        raise ValueError('Stability source kinds differ')
    retained = {}
    for key, row in candidates.items():
        if audited[key]['status'] == 'consistent_under_repeats':
            retained.setdefault(row['id'], []).append(row)
    return retained


def filter_token_eligible(pool, report):
    if report['role'] != 'training_token_audit': raise ValueError('Not a training token audit')
    candidates = {(r['id'], r['source_sha256']): r for records in pool.values() for r in records}
    tokens = {}
    for row in report['rows']:
        key = row['id'], row['source_sha256']
        if key in tokens or row['split'] != 'train': raise ValueError('Duplicate or held-out token record')
        if (row['total_tokens'] != row['prompt_tokens']+row['target_tokens']
                or row['included'] != (row['total_tokens'] <= report['max_length'])):
            raise ValueError('Inconsistent token accounting')
        tokens[key] = row
    if candidates.keys() != tokens.keys(): raise ValueError('Token audit candidate sets differ')
    if any(tokens[k]['source_kind'] != candidates[k]['source_kind'] for k in candidates):
        raise ValueError('Token audit source kinds differ')
    retained = {}
    for key, row in candidates.items():
        if tokens[key]['included']: retained.setdefault(row['id'], []).append(row)
    if sum(map(len, retained.values())) != report['included_examples']:
        raise ValueError('Token audit included count differs')
    return retained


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
    parser.add_argument('--human', type=Path, action='append', required=True)
    parser.add_argument('--mutation', type=Path, action='append', required=True)
    parser.add_argument('--human-stability', type=Path)
    parser.add_argument('--mutation-stability', type=Path)
    parser.add_argument('--human-token-audit', type=Path)
    parser.add_argument('--mutation-token-audit', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if bool(args.human_stability) != bool(args.mutation_stability):
        parser.error('Apply stability filtering symmetrically to both sources')
    if bool(args.human_token_audit) != bool(args.mutation_token_audit):
        parser.error('Apply token eligibility filtering symmetrically')
    human = load_pools(args.human, 'human'); mutation = load_pools(args.mutation, 'synthetic_mutation')
    if args.human_stability:
        human = filter_stable(human, args.human_stability, args.human)
        mutation = filter_stable(mutation, args.mutation_stability, args.mutation)
    token_audits = None
    if args.human_token_audit:
        token_audits = [json.loads(path.read_text()) for path in [args.human_token_audit, args.mutation_token_audit]]
        for key in ['model', 'revision', 'max_length', 'prompt_variant', 'statement_repairs_sha256']:
            if token_audits[0][key] != token_audits[1][key]: raise ValueError('Token protocol differs: '+key)
        human = filter_token_eligible(human, token_audits[0])
        mutation = filter_token_eligible(mutation, token_audits[1])
    report = audit(human, mutation)
    report['stability_filtered'] = bool(args.human_stability)
    report['token_eligibility_filtered'] = bool(token_audits)
    if token_audits:
        report['token_audit_sha256'] = {str(path): digest(path) for path in [args.human_token_audit, args.mutation_token_audit]}
        report['selected_token_counts'] = {}
        for kind, token_audit in zip(['human', 'synthetic_mutation'], token_audits):
            selected = {(r['id'], h) for r in report['matched'] for h in r['sources'][kind]}
            chosen = [r for r in token_audit['rows'] if (r['id'], r['source_sha256']) in selected]
            report['selected_token_counts'][kind] = {key: sum(r[key] for r in chosen)
                for key in ['prompt_tokens', 'target_tokens', 'total_tokens']}
    report['input_summary_hashes'] = {
        str(root): digest(root/'summary.json') for root in args.human+args.mutation
    }
    if args.human_stability:
        report['stability_files_sha256'] = {str(path): digest(path)
            for root in [args.human_stability, args.mutation_stability] for path in sorted(root.glob('*.json'))}
    if args.output.exists(): raise ValueError('Refusing to overwrite matching report')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print('common problems:', report['common_problems'], 'matched per source:', report['matched_examples_per_source'])
