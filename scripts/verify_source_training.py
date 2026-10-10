"""Verify a completed source condition against its frozen cohort, recipe, and token audit."""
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
if request['role'] != 'source_training_request': raise ValueError('Wrong training request')
for name, expected in request['files_sha256'].items():
    if Path(name).name != name or digest(args.bundle/name) != expected:
        raise ValueError('Prepared training input changed: '+name)
config = read(args.bundle/'config.json'); report = read(args.result/'report.json')
complete = read(args.result/'complete.json')
for name, key in [('adapter/adapter_model.safetensors', 'adapter_sha256'),
                   ('report.json', 'report_sha256'), ('training-log.json', 'history_sha256')]:
    if digest(args.result/name) != complete[key]: raise ValueError('Completed result changed: '+name)
if report['config'] != config or report['manifest'] != read(args.bundle/'manifest.json'):
    raise ValueError('Training result refers to another recipe or export')
if report['dataset_sha256'] != config['expected_dataset_sha256']:
    raise ValueError('Training dataset differs')
if (report['included_examples'], report['excluded_examples'], report['included_problems']) != (221, 0, 59):
    raise ValueError('Training coverage differs')
if complete['optimizer_steps'] != 168 or complete['epoch'] != 3.0:
    raise ValueError('Final three-epoch checkpoint not completed')
if report['training_exposure'] != config['expected_training_exposure']:
    raise ValueError('Actual training tokens differ from frozen exposure')
if not math.isfinite(report['metrics']['train_loss']): raise ValueError('Nonfinite training loss')
audit_path = Path(f"reports/matched-{request['condition']}-token-audit-v1.json")
if digest(audit_path) != request['token_audit_sha256']: raise ValueError('Reference token audit changed')
expected_audit = read(audit_path)['rows']; observed_audit = read(args.result/'token-audit.json')
fields = ['id', 'source_sha256', 'prompt_tokens', 'target_tokens', 'total_tokens', 'included']
indexed = lambda rows: {(r['id'], r['source_sha256']): {k:r[k] for k in fields} for r in rows}
if len(observed_audit) != 221 or indexed(observed_audit) != indexed(expected_audit):
    raise ValueError('GPU tokenization differs from frozen audit')
tensors = load_file(str(args.result/'adapter/adapter_model.safetensors'))
if not tensors or any(not np.isfinite(v).all() for v in tensors.values()):
    raise ValueError('Missing or nonfinite adapter tensors')
nonzero_b = sum(bool(np.any(v)) for k, v in tensors.items() if '.lora_B.' in k)
if not nonzero_b or nonzero_b != report['adapter_B_nonzero_tensors']:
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
