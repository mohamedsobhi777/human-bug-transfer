"""Freeze whole-example target/full-token-cap cohorts using promoted corrected exports."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from bugtransfer.token_budget import capped_occurrences

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--harness',type=Path,default=Path('../counterexample-search-rl'))
p.add_argument('--output',type=Path,required=True)
p.add_argument('--report',type=Path,required=True)
a=p.parse_args()
read=lambda p:json.loads(p.read_text())
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')
if a.output.exists() or a.report.exists():raise ValueError('Refusing to overwrite preparation')
trainer=a.harness/'scripts/colab/train_sft.py'
expected_trainer='48771ea88559bd360d0eb8059de89936de8f97af16235e7c853a9ac3d1d17707'
if digest(trainer)!=expected_trainer:raise ValueError('Shared trainer differs from verified recipe')
selection_path=a.harness/'reports/semantic-candidate-matching-v2.json';selection=read(selection_path)
semantic_path=a.harness/'configs/semantic-reward-v2.json';semantic=read(semantic_path)
for name,expected in semantic['files_sha256'].items():
    if digest(a.harness/name)!=expected:raise ValueError('Semantic review evidence changed: '+name)

cohorts={};shared=None
for label,kind in [('human','human'),('mutation','synthetic_mutation')]:
    export=a.harness/f'outputs/semantic-training-exports-v2/{label}-matched';original=read(export/'manifest.json')
    recipe=read(Path(f'configs/source-{label}-equal-examples-semantic-v2.json'))
    audit_path=a.harness/f'reports/semantic-candidate-{label}-token-audit-v3.json';audit=read(audit_path)
    if digest(export/'train.jsonl')!=recipe['expected_dataset_sha256'] or digest(export/'manifest.json')!=recipe['expected_manifest_sha256']:
        raise ValueError('Original export changed')
    if original.get('data_review_complete') is not True or digest(export/'manifest.json') not in semantic['allowed_source_manifest_sha256']:
        raise ValueError('Corrected data gates incomplete')
    if digest(audit_path)!=original['token_audit_sha256']:raise ValueError('Corrected token audit changed')
    if digest(selection_path)!=recipe['corrected_matching_sha256']:raise ValueError('Corrected selection changed')
    rows=[json.loads(line) for line in (export/'train.jsonl').read_text().splitlines()]
    keys=[(r['id'],r['source_sha256']) for r in rows]
    expected={(r['id'],h) for r in selection['matched'] for h in r['sources'][label]}
    if len(rows)!=221 or len(set(keys))!=221 or set(keys)!=expected:raise ValueError('Wrong original source identities')
    if any(r['split']!='train' or r['source_kind']!=kind for r in rows):raise ValueError('Wrong source or split')
    indexed={(r['id'],r['source_sha256']):r for r in audit['rows']}
    if not set(keys)<=indexed.keys() or not all(indexed[k]['included'] for k in keys):raise ValueError('Wrong corrected audit coverage')
    costs=[indexed[key] for key in keys]
    common={k:original[k] for k in ['split_manifest_sha256','statement_repairs_sha256','prompt_variant','repair_overlay_sha256','review_coverage_sha256','semantic_helper_sha256','max_input_bytes']}
    common['problem_counts']=dict(Counter(r['id'] for r in rows))
    if shared is not None and common!=shared:raise ValueError('Source cohorts differ in shared properties')
    shared=common;cohorts[label]=(rows,costs,original,recipe,export,audit_path)
config_paths=[Path(f'configs/source-{label}-{axis}-cap-semantic-v2.json') for label in cohorts for axis in ['target','full']]
if any(p.exists() for p in config_paths):raise ValueError('Budget configs already exist')
a.output.mkdir(parents=True);conditions={}
for label,(rows,costs,original,recipe,export,audit_path) in cohorts.items():
    for axis,field,budget in [('target','target_tokens',80000),('full','total_tokens',1000000)]:
        name=f'{label}-{axis}';destination=a.output/name;destination.mkdir()
        schedule=capped_occurrences(costs,field=field,budget=budget,seed=20261010)
        indices=[o['index'] for o in schedule['occurrences']]
        selected=[rows[i] for i in indices];selected_audit=[costs[i] for i in indices]
        if len(set(indices))!=221 or len({r['id'] for r in selected})!=59:raise ValueError('Budget lost original unique coverage')
        assert 0<=schedule['slack']<schedule['next_cost']
        (destination/'train.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in selected))
        write(destination/'occurrences.json',schedule)
        write(destination/'token-audit-expected.json',selected_audit)
        exposure=dict(forwards=len(selected),examples=len(selected),input_tokens=sum(r['total_tokens'] for r in selected_audit),target_tokens=sum(r['target_tokens'] for r in selected_audit))
        manifest=dict(role='supervised_training_export',examples=len(selected),dataset_sha256=digest(destination/'train.jsonl'),
            original_export_manifest_sha256=digest(export/'manifest.json'),original_dataset_sha256=digest(export/'train.jsonl'),
            matched_selection=dict(sha256=digest(selection_path),source_kind={'human':'human','mutation':'synthetic_mutation'}[label]),unique_examples=221,unique_problems=59,
            data_review_complete=True,semantic_reward_protocol_sha256=digest(semantic_path),
            budget_axis=axis,budget=budget,used=schedule['used'],slack=schedule['slack'],
            occurrence_schedule_sha256=digest(destination/'occurrences.json'),**shared)
        write(destination/'manifest.json',manifest)
        config=dict(recipe,role='source_transfer_semantically_corrected_token_cap_training',epochs=1,save_strategy='no',
            expected_dataset_sha256=digest(destination/'train.jsonl'),expected_manifest_sha256=digest(destination/'manifest.json'),
            expected_included_examples=len(selected),expected_excluded_examples=0,expected_training_exposure=exposure,
            expected_optimizer_steps=math.ceil(len(selected)/recipe['gradient_accumulation']),budget_axis=axis,budget=budget,
            selection_rule='Final one-epoch checkpoint on frozen whole-example token-cap multiset. Original base initialization; no new validation-dependent selection. Common caps do not imply equal realized tokens or compute.')
        write(destination/'config.json',config);write(Path(f'configs/source-{label}-{axis}-cap-semantic-v2.json'),config)
        (destination/'trainer.py').write_bytes(trainer.read_bytes())
        (destination/'selector.py').write_bytes(Path('src/bugtransfer/token_budget.py').read_bytes())
        request=dict(role='corrected_source_token_cap_training_request',condition=name,source_label=label,budget_axis=axis,
            shared_harness_commit=subprocess.check_output(['git','-C',str(a.harness),'rev-parse','HEAD'],text=True).strip(),
            original_token_audit_sha256=digest(audit_path),matched_selection_sha256=digest(selection_path),
            corrected_parent_manifest_sha256=digest(export/'manifest.json'),semantic_reward_protocol_sha256=digest(semantic_path),
            files_sha256={f.name:digest(f) for f in destination.iterdir()})
        write(destination/'request.json',request)
        with tarfile.open(a.output/(name+'.tar.gz'),'x:gz') as t:
            for f in sorted(destination.iterdir()):t.add(f,arcname=f.name)
        conditions[name]=dict(exposure=exposure,unique_examples=221,unique_problems=59,budget=budget,
            used=schedule['used'],slack=schedule['slack'],next_cost=schedule['next_cost'],
            optimizer_steps=config['expected_optimizer_steps'],request_sha256=digest(destination/'request.json'))
        print(name,conditions[name],flush=True)
write(a.report,dict(role='prepared_corrected_source_token_cap_conditions',conditions=conditions,
    trainer_sha256=expected_trainer,selector_sha256=digest(Path('src/bugtransfer/token_budget.py')),
    preparation_script_sha256=digest(Path(__file__)),note='Corrected-data replication of the previously frozen 80,000 target-token and 1,000,000 full-token caps, with unchanged selector, seed and trainer. Frozen intended exposure only. No training or transfer result yet; common caps leave different measured token counts and optimizer steps.'))
