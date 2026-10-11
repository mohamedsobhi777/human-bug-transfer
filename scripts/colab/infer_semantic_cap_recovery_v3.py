"""Recover unavailable validation responses without replacing a saved response.

The original inference script remains frozen. This runner retains its numerical
generation call and per-request seed rule, adding explicit prefix provenance.
Existing output directories prohibit a second execution of the same bundle.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def request_seed(manifest, request):
    key = request['id'], request['source_sha256']
    return (manifest['seed'] + int(hashlib.sha256(''.join(key).encode()).hexdigest()[:8], 16)
            + request['attempt'] * 1_000_003) % 2**32


def check_inputs(root, expected_request):
    assert digest(root/'recovery-request.json') == expected_request
    recovery = read(root/'recovery-request.json')
    assert recovery['role'] == 'corrected_source_cap_recovery_request'
    condition = recovery['condition']
    assert condition in ('mutation-target', 'human-full', 'mutation-full')
    for name, expected in recovery['files_sha256'].items():
        assert Path(name).name == name and digest(root/name) == expected
    assert digest(Path(__file__)) == recovery['files_sha256']['recovery_runner.py']
    original = read(root/'request.json')
    amendment = read(root/'amendment.json')
    protocol = read(root/'protocol.json')
    assert original['role'] == 'corrected_source_token_cap_inference_request'
    assert original['condition'] == condition
    assert amendment['role'] == 'corrected_source_token_cap_execution_recovery'
    assert amendment['parent_protocol_sha256'] == digest(root/'protocol.json')
    assert amendment['runtime_loss_report_sha256'] == digest(root/'runtime-loss.json')
    assert original['validation_protocol_sha256'] == digest(root/'protocol.json')
    assert protocol['inference_script_sha256'] == digest(root/'runner.py')
    for name, expected in original['files_sha256'].items():
        assert Path(name).name == name and digest(root/name) == expected
    manifest = read(root/'manifest.json')
    requests = read(root/'requests.json')
    run = read(root/'run.json')
    assert manifest['role'] == 'validation_episode_round'
    assert manifest['source_condition'] == condition
    assert manifest['source_validation_protocol_sha256'] == digest(root/'protocol.json')
    assert manifest['requests_sha256'] == digest(root/'requests.json') == protocol['requests_sha256']
    assert manifest['generation_config'] == protocol['generation_config']
    assert manifest['seed'] == protocol['seed'] and manifest['round_index'] == 0
    assert len(requests) == manifest['active'] == protocol['eligible'] == 112
    assert Path(run['output_name']).name == run['output_name']
    assert run['adapter_path'] == f'/content/source-semantic-cap-{condition}/result/adapter'
    seen = set()
    for request in requests:
        assert set(request) == {'id', 'source_sha256', 'split', 'attempt', 'mode',
                                'max_new_tokens', 'messages', 'request_sha256'}
        payload = {k: v for k, v in request.items() if k != 'request_sha256'}
        assert hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest() == request['request_sha256']
        key = request['id'], request['source_sha256']
        assert key not in seen and request['split'] == 'validation' and request['attempt'] == 0
        seen.add(key)
        assert 0 < request['max_new_tokens'] <= manifest['generation_config']['max_new_tokens']
    raw = (root/'prefix.jsonl').read_bytes()
    assert not raw or raw.endswith(b'\n')
    prefix = [json.loads(line) for line in raw.splitlines()]
    expected_rows = 71 if condition == 'mutation-target' else 0
    assert len(prefix) == recovery['preserved_rows'] == expected_rows
    if condition == 'mutation-target':
        assert digest(root/'prefix.jsonl') == amendment['conditions'][condition]['prefix_sha256']
    else:
        assert raw == b''
    for prediction, request in zip(prefix, requests):
        for key in ('id', 'source_sha256', 'attempt', 'request_sha256'):
            assert prediction[key] == request[key]
        assert prediction['seed'] == request_seed(manifest, request)
    return recovery, amendment, manifest, requests, run, raw, prefix


def check_prefix_tokens(prefix, requests, params, tokenizer):
    for row, request in zip(prefix, requests):
        text = tokenizer.apply_chat_template(request['messages'], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        prompt_tokens = len(tokenizer(text)['input_ids'])
        assert row['prompt_tokens'] == prompt_tokens
        cap = request['max_new_tokens']
        if prompt_tokens + cap > params['max_context_tokens']:
            assert row['status'] == 'context_limit'
            assert row['generated_tokens'] == row['seconds'] == 0 and row['response'] == ''
        else:
            assert row['status'] == 'generated'
            assert type(row['generated_tokens']) is int and 1 <= row['generated_tokens'] <= cap
            assert row['truncated'] == (row['generated_tokens'] == cap)
            assert math.isfinite(row['seconds']) and row['seconds'] > 0
            assert isinstance(row['response'], str)


def infer(root, expected_request):
    recovery, amendment, manifest, requests, run, prefix_raw, prefix = check_inputs(root, expected_request)
    params = manifest['generation_config']
    assert params['enable_thinking'] is False
    output = root/run['output_name']
    assert not output.exists(), 'Existing output must be inspected, never rerun'
    import torch
    import transformers
    import accelerate
    import peft
    from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
    from peft import PeftModel
    assert torch.__version__ == '2.11.0+cu130'
    assert torch.cuda.get_device_name() == 'NVIDIA A100-SXM4-40GB'
    assert transformers.__version__ == '4.57.1'
    assert accelerate.__version__ == '1.10.1' and peft.__version__ == '0.17.1'
    adapter = Path(run['adapter_path'])
    adapter_hash = digest(adapter/'adapter_model.safetensors')
    assert adapter_hash == manifest['adapter_sha256']
    tokenizer = AutoTokenizer.from_pretrained(params['model'], revision=params['revision'], token=False)
    check_prefix_tokens(prefix, requests, params, tokenizer)
    output.mkdir(exist_ok=False)
    model = AutoModelForCausalLM.from_pretrained(params['model'], revision=params['revision'],
        torch_dtype=torch.bfloat16, device_map='auto', attn_implementation='sdpa', token=False)
    model = PeftModel.from_pretrained(model, str(adapter))
    model.eval()
    provenance = dict(role='corrected_source_cap_inference_recovery', condition=recovery['condition'],
        amendment_sha256=digest(root/'amendment.json'), original_request_sha256=digest(root/'request.json'),
        recovery_request_sha256=expected_request, recovery_runner_sha256=digest(Path(__file__)),
        prefix_sha256=digest(root/'prefix.jsonl'), preserved_rows=len(prefix),
        regenerated_rows=len(requests)-len(prefix), lost_work=amendment['conditions'][recovery['condition']],
        note='Original saved responses are retained byte-for-byte. Remaining responses use original request seeds on matching hardware/software. Equivalence to unavailable original responses is unproven; lost compute remains additional expenditure.')
    (output/'recovery.json').write_text(json.dumps(provenance, indent=2)+'\n')
    (output/'prefix.jsonl').write_bytes(prefix_raw)
    metadata = {'role': 'episode_round_inference', 'requests_sha256': manifest['requests_sha256'],
        'manifest_sha256': digest(root/'manifest.json'), 'adapter_sha256': adapter_hash,
        'parameters': params, 'round_index': manifest['round_index'], 'seed': manifest['seed'],
        'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
        'execution_recovery': provenance,
        'packages': dict(transformers=transformers.__version__, accelerate=accelerate.__version__, peft=peft.__version__)}
    (output/'metadata.json').write_text(json.dumps(metadata, indent=2))
    with (output/'predictions.jsonl').open('xb') as stream:
        stream.write(prefix_raw)
        stream.flush()
        for index, request in enumerate(requests):
            if index < len(prefix):
                continue
            text = tokenizer.apply_chat_template(request['messages'], tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            batch = tokenizer(text, return_tensors='pt').to(model.device)
            prompt_tokens = batch['input_ids'].shape[1]
            seed = request_seed(manifest, request)
            row = {k: request[k] for k in ['id', 'source_sha256', 'attempt', 'request_sha256']}
            row.update(prompt_tokens=prompt_tokens, generated_tokens=0, seconds=0.0, response='', seed=seed)
            if prompt_tokens+request['max_new_tokens'] > params['max_context_tokens']:
                row['status'] = 'context_limit'
            else:
                set_seed(seed); torch.cuda.synchronize(); started = time.monotonic()
                with torch.inference_mode():
                    result = model.generate(**batch, max_new_tokens=request['max_new_tokens'], do_sample=True,
                        temperature=params['temperature'], top_p=params['top_p'], top_k=params['top_k'],
                        pad_token_id=tokenizer.eos_token_id)
                torch.cuda.synchronize(); ids = result[0, prompt_tokens:]
                row.update(status='generated', generated_tokens=len(ids), seconds=time.monotonic()-started,
                    response=tokenizer.decode(ids, skip_special_tokens=True), truncated=len(ids)==request['max_new_tokens'])
            stream.write((json.dumps(row)+'\n').encode()); stream.flush()
            print(index+1, '/', len(requests), request['id'], row['status'], row['generated_tokens'], flush=True)
    complete = dict(examples=len(requests), predictions_sha256=digest(output/'predictions.jsonl'),
        recovery_sha256=digest(output/'recovery.json'), prefix_sha256=digest(output/'prefix.jsonl'))
    (output/'complete.json').write_text(json.dumps(complete, indent=2))
    print('CORRECTED_CAP_RECOVERY_INFERENCE_COMPLETE', recovery['condition'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--expected-request', required=True)
    args = parser.parse_args()
    infer(args.input, args.expected_request)
