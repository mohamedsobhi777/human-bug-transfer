"""Independently verify the corrected matched-source endpoint, exposure and LoRA tensors."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
from cexsearch.provenance import sha256_file, write_json

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--bundle',type=Path,required=True)
p.add_argument('--result',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
if a.output.exists():raise ValueError('Refusing to overwrite verification')
read=lambda p:json.loads(p.read_text())
request=read(a.bundle/'request.json')
if request['role']!='corrected_source_training_request':raise ValueError('Wrong request')
prepared=read(Path('reports/source-semantic-equal-examples-prepared-v2.json'))
if sha256_file(a.bundle/'request.json')!=prepared['conditions'][request['condition']]['request_sha256']:raise ValueError('Request differs from frozen preparation')
for name,digest in request['files_sha256'].items():
    if Path(name).name!=name or sha256_file(a.bundle/name)!=digest:raise ValueError('Changed training input')
config=read(a.bundle/'config.json');manifest=read(a.bundle/'manifest.json')
report=read(a.result/'report.json');complete=read(a.result/'complete.json')
for name,key in [('adapter/adapter_model.safetensors','adapter_sha256'),('report.json','report_sha256'),('training-log.json','history_sha256')]:
    if sha256_file(a.result/name)!=complete[key]:raise ValueError('Changed completed artifact')
if report['config']!=config or report['manifest']!=manifest:raise ValueError('Different recipe or manifest')
if sha256_file(a.bundle/'train.jsonl')!=config['expected_dataset_sha256'] or report['dataset_sha256']!=config['expected_dataset_sha256']:raise ValueError('Different dataset')
if sha256_file(a.bundle/'manifest.json')!=config['expected_manifest_sha256']:raise ValueError('Different manifest')
original=Path('../counterexample-search-rl/scripts/colab/train_sft.py').read_bytes()
if __import__('hashlib').sha256(original).hexdigest()!=request['original_trainer_sha256'] or request['original_trainer_sha256']!=config['shared_trainer_sha256']:raise ValueError('Different shared trainer')
expected_trainer=original.replace(b'/content/icips-sft',request['remote_root'].encode())
if (a.bundle/'trainer.py').read_bytes()!=expected_trainer:raise ValueError('Trainer changes beyond root path')
expected_source_kind={'human':'human','mutation':'synthetic_mutation'}[request['condition']]
if config['source_kind']!=expected_source_kind or not manifest['data_review_complete']:raise ValueError('Wrong condition or unreviewed data')
if request['remote_root']!=f"/content/icips-source-semantic-v2/{request['condition']}":raise ValueError('Wrong training root')
if sha256_file(Path(f"configs/source-{request['condition']}-equal-examples-semantic-v2.json"))!=sha256_file(a.bundle/'config.json'):raise ValueError('Different frozen configuration')
if (report['included_examples'],report['excluded_examples'],report['included_problems'])!=(221,0,59):raise ValueError('Unexpected coverage')
if complete['optimizer_steps']!=168 or complete['epoch']!=3.0:raise ValueError('Not the fixed final endpoint')
if report['training_exposure']!=config['expected_training_exposure']:raise ValueError('Exposure mismatch')
if not math.isfinite(report['metrics']['train_loss']) or report['seconds']<=0:raise ValueError('Invalid loss or timing')
if 'A100' not in report['gpu'] or report['torch']!='2.11.0+cu130':raise ValueError('Unexpected runtime')
if report['packages']!={'transformers':'4.57.1','peft':'0.17.1','accelerate':'1.10.1'}:raise ValueError('Unexpected packages')
expected=read(a.bundle/'token-audit.json')
if len(expected)!=221 or len({(r['id'],r['source_sha256']) for r in expected})!=221:raise ValueError('Invalid matched token audit')
fields=['id','source_sha256','prompt_tokens','target_tokens','total_tokens','included']
observed=read(a.result/'token-audit.json')
if [{k:r[k] for k in fields} for r in expected]!=observed:raise ValueError('GPU tokenization mismatch')
history=read(a.result/'training-log.json');loss_rows=[r for r in history if 'loss' in r]
if [r['step'] for r in loss_rows]!=list(range(1,169)) or any(not math.isfinite(r['loss']) for r in loss_rows):raise ValueError('Incomplete/nonfinite training history')
adapter=read(a.result/'adapter/adapter_config.json')
if adapter['r']!=16 or adapter['lora_alpha']!=32 or adapter['lora_dropout']!=0.05 or adapter['bias']!='none' or adapter['task_type']!='CAUSAL_LM':raise ValueError('Different LoRA configuration')
tensors=load_file(str(a.result/'adapter/adapter_model.safetensors'))
# Shapes follow the pinned Qwen3-4B architecture: hidden2560, intermediate9728,
# 32 query heads/8 KV heads, head dimension128, 36 transformer blocks.
shapes={}
for i in range(36):
    for group,module,inp,out in [('self_attn','q_proj',2560,4096),('self_attn','k_proj',2560,1024),('self_attn','v_proj',2560,1024),('self_attn','o_proj',4096,2560),('mlp','gate_proj',2560,9728),('mlp','up_proj',2560,9728),('mlp','down_proj',9728,2560)]:
        stem=f'base_model.model.model.layers.{i}.{group}.{module}'
        shapes[stem+'.lora_A.weight']=(16,inp);shapes[stem+'.lora_B.weight']=(out,16)
if set(tensors)!=set(shapes):raise ValueError('Missing or unexpected adapter tensors')
if any(v.shape!=shapes[k] or not np.isfinite(v).all() for k,v in tensors.items()):raise ValueError('Wrong shape or nonfinite weights')
if report['trainable_parameters'] != sum(v.size for v in tensors.values()):raise ValueError('Trainable parameter accounting mismatch')
nonzero=sum(bool(np.any(v)) for k,v in tensors.items() if '.lora_B.' in k)
if nonzero!=252 or nonzero!=report['adapter_B_nonzero_tensors']:raise ValueError('Incomplete adapter update')
write_json(a.output,dict(role='corrected_source_training_verified',condition=request['condition'],training_report=report,completion=complete,request_sha256=sha256_file(a.bundle/'request.json'),exact_gpu_tokenization=True,exact_exposure=True,finite_adapter_tensors=len(tensors),nonzero_lora_B_tensors=nonzero,token_audit_sha256=sha256_file(a.result/'token-audit.json'),history_steps=len(loss_rows),verifier_sha256=sha256_file(Path(__file__)),note='Training endpoint verification only. Independent common validation and source comparison remain outstanding.'))
print('Verified corrected source training:',request['condition'],'168 steps,504 finite tensors,exact exposure and GPU tokenization')
