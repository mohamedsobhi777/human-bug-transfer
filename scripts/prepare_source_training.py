"""Validate the frozen paired cohorts and package the pinned shared trainer."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--harness', type=Path, default=Path('../counterexample-search-rl'))
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
if args.output.exists(): raise ValueError('Refusing to overwrite training bundles')
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_text())
pin = read(Path('configs/source-study.json'))['shared_harness_commit']
head = subprocess.check_output(['git', '-C', str(args.harness), 'rev-parse', 'HEAD'], text=True).strip()
if head != pin: raise ValueError('Shared harness revision differs from frozen pin')
subprocess.run(['git', '-C', str(args.harness), 'diff', '--quiet', 'HEAD'], check=True)
selection_path = Path('reports/matched-sources-token-eligible-v1.json')
selection = read(selection_path); prepared = {}; common = None
for label, kind in [('human', 'human'), ('mutation', 'synthetic_mutation')]:
    config_path = Path(f'configs/source-{label}-equal-examples-v1.json'); config = read(config_path)
    audit_path = Path(f'reports/matched-{label}-token-audit-v1.json'); audit = read(audit_path)
    export = args.harness/f'outputs/sft-matched-{label}-v1'; manifest = read(export/'manifest.json')
    if digest(export/'train.jsonl') != config['expected_dataset_sha256'] or digest(export/'manifest.json') != config['expected_manifest_sha256']:
        raise ValueError('Training export changed')
    if audit['dataset_sha256'] != config['expected_dataset_sha256'] or audit['export_manifest_sha256'] != config['expected_manifest_sha256']:
        raise ValueError('Token audit belongs to another export')
    if audit['included_examples'] != 221 or audit['excluded_examples'] or audit['included_problems'] != 59:
        raise ValueError('Token audit does not cover the frozen cohort')
    if manifest['matched_selection'] != {'sha256': digest(selection_path), 'source_kind': kind}:
        raise ValueError('Matched selection differs')
    cohort = [json.loads(line) for line in (export/'train.jsonl').read_text().splitlines()]
    actual = {(r['id'], r['source_sha256']) for r in cohort}
    expected = {(r['id'], h) for r in selection['matched'] for h in r['sources'][kind]}
    if len(cohort) != 221 or actual != expected or len(actual) != len(cohort):
        raise ValueError('Frozen source identities differ')
    if any(r['split'] != 'train' or r['source_kind'] != kind for r in cohort):
        raise ValueError('Wrong split or training source')
    shared = {k: manifest[k] for k in ['split_manifest_sha256', 'statement_repairs_sha256',
                                     'prompt_variant', 'heldout_source_hashes_digest', 'quarantine_sha256']}
    shared['counts_by_problem'] = dict(Counter(r['id'] for r in cohort))
    if common is not None and shared != common: raise ValueError('Source conditions are not matched')
    common = shared
    expected_exposure = dict(forwards=663, examples=663, input_tokens=3*audit['one_epoch_full_tokens'],
                             target_tokens=3*audit['one_epoch_target_tokens'])
    if config['epochs'] != 3 or config['expected_training_exposure'] != expected_exposure:
        raise ValueError('Frozen exposure differs from token audit')
    prepared[label] = (config_path, audit_path, export)
configs = [read(v[0]) for v in prepared.values()]
ignore = {'source_kind', 'expected_dataset_sha256', 'expected_manifest_sha256', 'expected_training_exposure'}
if {k:v for k,v in configs[0].items() if k not in ignore} != {k:v for k,v in configs[1].items() if k not in ignore}:
    raise ValueError('Optimization settings differ between sources')
args.output.mkdir(parents=True)
for label, (config_path, audit_path, export) in prepared.items():
    target = args.output/label; target.mkdir()
    for name, source in [('config.json', config_path), ('manifest.json', export/'manifest.json'),
                         ('train.jsonl', export/'train.jsonl'),
                         ('trainer.py', args.harness/'scripts/colab/train_sft.py')]:
        (target/name).write_bytes(source.read_bytes())
    request = dict(role='source_training_request', condition=label, shared_harness_commit=pin,
        matched_selection_sha256=digest(selection_path), token_audit_sha256=digest(audit_path),
        files_sha256={f.name:digest(f) for f in target.iterdir()})
    (target/'request.json').write_text(json.dumps(request, indent=2)+'\n')
    with tarfile.open(args.output/(label+'.tar.gz'), 'w:gz') as archive:
        for f in sorted(target.iterdir()): archive.add(f, arcname=f.name)
    print(label, '221 examples, 59 tasks; bundle', digest(target/'request.json'))
