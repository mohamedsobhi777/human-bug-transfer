"""Verify a completed token-cap run without collapsing duplicate occurrences."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--bundle', type=Path, required=True)
p.add_argument('--result', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
args = p.parse_args()
if args.output.exists(): raise ValueError('Refusing to overwrite verification')
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_text())
request = read(args.bundle/'request.json')
if request['role'] != 'corrected_source_token_cap_training_request': raise ValueError('Wrong training request')
for name, expected in request['files_sha256'].items():
    if Path(name).name != name or digest(args.bundle/name) != expected:
        raise ValueError('Prepared training input changed: '+name)
config = read(args.bundle/'config.json'); report = read(args.result/'report.json')
prepared = read(Path('reports/source-token-caps-semantic-prepared-v2.json'))
if digest(args.bundle/'request.json') != prepared['conditions'][request['condition']]['request_sha256']:
    raise ValueError('Request differs from frozen corrected preparation')
if digest(args.bundle/'config.json') != digest(Path(f"configs/source-{request['condition']}-cap-semantic-v2.json")):
    raise ValueError('Frozen corrected configuration changed')
manifest = read(args.bundle/'manifest.json')
semantic_path = Path('../counterexample-search-rl/configs/semantic-reward-v2.json')
semantic = read(semantic_path)
if not manifest.get('data_review_complete') or manifest['original_export_manifest_sha256'] not in semantic['allowed_source_manifest_sha256']:
    raise ValueError('Unreviewed corrected parent export')
if manifest['semantic_reward_protocol_sha256'] != digest(semantic_path) or request['semantic_reward_protocol_sha256'] != digest(semantic_path):
    raise ValueError('Corrected review protocol changed')
if request['corrected_parent_manifest_sha256'] != manifest['original_export_manifest_sha256']:
    raise ValueError('Wrong corrected parent identity')
if digest(args.bundle/'trainer.py') != config['shared_trainer_sha256']:
    raise ValueError('Shared numerical trainer changed')
expected_kind = {'human':'human','mutation':'synthetic_mutation'}[request['source_label']]
if config['source_kind'] != expected_kind:
    raise ValueError('Wrong source kind')
if config['required_gpu'] not in report['gpu'] or report['torch'] != config['required_torch']:
    raise ValueError('Wrong runtime')
if report['packages'] != {'transformers':'4.57.1','peft':'0.17.1','accelerate':'1.10.1'}:
    raise ValueError('Wrong package versions')

complete = read(args.result/'complete.json')
for name, key in [('adapter/adapter_model.safetensors', 'adapter_sha256'),
                   ('report.json', 'report_sha256'), ('training-log.json', 'history_sha256')]:
    if digest(args.result/name) != complete[key]: raise ValueError('Completed result changed: '+name)
if report['config'] != config or report['manifest'] != read(args.bundle/'manifest.json'):
    raise ValueError('Training result refers to another recipe or export')
if report['dataset_sha256'] != config['expected_dataset_sha256']:
    raise ValueError('Training dataset differs')
if config['role'] != 'source_transfer_semantically_corrected_token_cap_training': raise ValueError('Wrong budget recipe')
if (report['included_examples'], report['excluded_examples'], report['included_problems']) != (config['expected_included_examples'], 0, 59):
    raise ValueError('Training coverage differs')
if complete['optimizer_steps'] != config['expected_optimizer_steps'] or complete['epoch'] != 1.0:
    raise ValueError('Final one-epoch checkpoint not completed')
if report['training_exposure'] != config['expected_training_exposure']:
    raise ValueError('Actual training tokens differ from frozen exposure')
if not math.isfinite(report['metrics']['train_loss']): raise ValueError('Nonfinite training loss')
expected_audit = read(args.bundle/'token-audit-expected.json')
observed_audit = read(args.result/'token-audit.json')
fields = ['id', 'source_sha256', 'prompt_tokens', 'target_tokens', 'total_tokens', 'included']
project = lambda rows: [{k:r[k] for k in fields} for r in rows]
if len(observed_audit) != config['expected_included_examples'] or project(observed_audit) != project(expected_audit):
    raise ValueError('GPU ordered occurrence audit differs from frozen audit')
if len({(r['id'], r['source_sha256']) for r in observed_audit}) != 221:
    raise ValueError('Unique example coverage differs')
if len({r['id'] for r in observed_audit}) != 59:
    raise ValueError('Unique problem coverage differs')
expected_exposure = dict(forwards=len(expected_audit), examples=len(expected_audit),
    input_tokens=sum(r['total_tokens'] for r in expected_audit),
    target_tokens=sum(r['target_tokens'] for r in expected_audit))
if expected_exposure != config['expected_training_exposure']:
    raise ValueError('Frozen token audit and exposure disagree')
if math.ceil(len(expected_audit)/config['gradient_accumulation']) != config['expected_optimizer_steps']:
    raise ValueError('Frozen optimizer step count differs')
tensors = load_file(str(args.result/'adapter/adapter_model.safetensors'))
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

history = read(args.result/'training-log.json')
loss_rows = [r for r in history if 'loss' in r]
if [r['step'] for r in loss_rows] != list(range(1,config['expected_optimizer_steps']+1)) or any(not math.isfinite(r['loss']) for r in loss_rows):
    raise ValueError('Incomplete or nonfinite training history')
adapter = read(args.result/'adapter/adapter_config.json')
if adapter['r'] != 16 or adapter['lora_alpha'] != 32 or adapter['lora_dropout'] != .05 or adapter['bias'] != 'none':
    raise ValueError('Wrong LoRA recipe')

if not tensors or any(not np.isfinite(v).all() for v in tensors.values()):
    raise ValueError('Missing or nonfinite adapter tensors')
nonzero_b = sum(bool(np.any(v)) for k, v in tensors.items() if '.lora_B.' in k)
if nonzero_b != 252 or nonzero_b != report['adapter_B_nonzero_tensors']:
    raise ValueError('Adapter did not update as reported')
report.update(completion=complete, source_training_request=request,
    verification=dict(all_completion_hashes_match=True, exact_gpu_token_audit_match=True,
        exact_training_exposure_match=True, finite_adapter_tensors=len(tensors),
        nonzero_lora_B_tensors=nonzero_b, token_audit_sha256=digest(args.result/'token-audit.json'),
        verification_script_sha256=digest(Path(__file__))))
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(dict(condition=request['condition'], steps=complete['optimizer_steps'],
    exposure=report['training_exposure'], verification=report['verification']), indent=2))
