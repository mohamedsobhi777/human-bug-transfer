"""Freeze paired corrected source bundles and record the root-only adaptation."""
import json,hashlib,subprocess,tarfile
from pathlib import Path
from collections import Counter

h=Path('../counterexample-search-rl');root=Path('outputs/source-semantic-equal-examples-v2')
if root.exists():raise ValueError('Refusing to overwrite corrected source bundles')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text())
selection_path=h/'reports/semantic-candidate-matching-v2.json';selection=read(selection_path)
head=subprocess.check_output(['git','-C',str(h),'rev-parse','HEAD'],text=True).strip()
prepared=[];shared=None
for label in ['human','mutation']:
 config_path=Path(f'configs/source-{label}-equal-examples-semantic-v2.json');config=read(config_path)
 if head!=config['shared_harness_commit']:raise ValueError('Shared harness pin changed')
 if sha(h/'scripts/colab/train_sft.py')!=config['shared_trainer_sha256']:raise ValueError('Trainer changed')
 if sha(selection_path)!=config['corrected_matching_sha256']:raise ValueError('Matching changed')
 source=h/f'outputs/semantic-training-exports-v2/{label}-matched';manifest=read(source/'manifest.json')
 if sha(source/'manifest.json')!=config['expected_manifest_sha256'] or sha(source/'train.jsonl')!=config['expected_dataset_sha256']:raise ValueError('Export changed')
 if manifest['role']!='supervised_training_export' or not manifest['data_review_complete']:raise ValueError('Data gates incomplete')
 rows=[json.loads(line) for line in (source/'train.jsonl').read_text().splitlines()]
 expected={(r['id'],s) for r in selection['matched'] for s in r['sources'][label]}
 if len(rows)!=221 or {(r['id'],r['source_sha256']) for r in rows}!=expected:raise ValueError('Selected source identities changed')
 if any(r['split']!='train' or r['source_kind']!=config['source_kind'] for r in rows):raise ValueError('Wrong source/split')
 token_path=h/f'reports/semantic-candidate-{label}-token-audit-v3.json';audit=read(token_path)
 if sha(token_path)!=manifest['token_audit_sha256']:raise ValueError('Token audit changed')
 indexed={(r['id'],r['source_sha256']):r for r in audit['rows']}
 selected=[indexed[r['id'],r['source_sha256']] for r in rows]
 if not all(r['included'] for r in selected):raise ValueError('Ineligible source')
 exposure=dict(forwards=663,examples=663,input_tokens=3*sum(r['total_tokens'] for r in selected),target_tokens=3*sum(r['target_tokens'] for r in selected))
 if exposure!=config['expected_training_exposure']:raise ValueError('Exposure mismatch')
 ignore={'source_kind','expected_dataset_sha256','expected_manifest_sha256','expected_training_exposure'}
 matching=dict(settings={k:v for k,v in config.items() if k not in ignore},counts=dict(Counter(r['id'] for r in rows)),prompt_variant=manifest['prompt_variant'],statement_repairs_sha256=manifest['statement_repairs_sha256'],split_manifest_sha256=manifest['split_manifest_sha256'])
 if shared is not None and matching!=shared:raise ValueError('Pair differs beyond source condition')
 shared=matching
 original=(h/'scripts/colab/train_sft.py').read_text();old="root = Path('/content/icips-sft')"
 if original.count(old)!=1:raise ValueError('Unexpected trainer root')
 remote=f'/content/icips-source-semantic-v2/{label}'
 adapted=original.replace(old,f'root = Path({remote!r})')
 prepared.append((label,config_path,source,adapted,selected,remote))
root.mkdir(parents=True)
receipts={}
for label,config_path,source,adapted,selected,remote in prepared:
 target=root/label;target.mkdir()
 for name,p in [('config.json',config_path),('manifest.json',source/'manifest.json'),('train.jsonl',source/'train.jsonl')]: (target/name).write_bytes(p.read_bytes())
 (target/'trainer.py').write_text(adapted)
 (target/'token-audit.json').write_text(json.dumps(selected,indent=2)+'\n')
 request=dict(role='corrected_source_training_request',condition=label,remote_root=remote,shared_harness_commit=head,original_trainer_sha256=sha(h/'scripts/colab/train_sft.py'),adaptation='Exactly one root-path literal replacement; all optimization/tokenization code unchanged.',files_sha256={p.name:sha(p) for p in sorted(target.iterdir())})
 (target/'request.json').write_text(json.dumps(request,indent=2)+'\n')
 with tarfile.open(root/(label+'.tar.gz'),'w:gz') as tar:
  for p in sorted(target.iterdir()):tar.add(p,arcname=p.name)
 receipts[label]=dict(request_sha256=sha(target/'request.json'),archive_sha256=sha(root/(label+'.tar.gz')),training_exposure=read(config_path)['expected_training_exposure'])
report=dict(role='corrected_source_training_bundles_prepared',conditions=receipts,examples_per_condition=221,problems=59,optimizer_steps_per_condition=168,trainer_adaptation='Root path only',training_started=False,preparer_sha256=sha(Path(__file__)))
Path('reports/source-semantic-equal-examples-prepared-v2.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
