"""Draw k first-attempt samples per validation program for one model (v4 protocol).

Same chat template, sampling settings and per-request seed formula as the shared
`infer_episode_round.py`; the k samples come from `num_return_sequences` chunks
sized to fit the shared GPU. Output rows carry `sample` and `chunk` indices. Completed requests are
skipped on restart, so an interrupted run resumes without regenerating them.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--round', type=Path, required=True)
p.add_argument('--adapter', type=Path)
p.add_argument('--samples', type=int, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--token-budget', type=int, default=26000)
a = p.parse_args()
digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
manifest = json.loads((a.round/'manifest.json').read_text())
requests = json.loads((a.round/'requests.json').read_text())
if manifest['round_index'] != 0 or digest(a.round/'requests.json') != manifest['requests_sha256']:
    raise ValueError('Expected an unmodified first-attempt validation round')
split = manifest.get('split', 'validation')
if split == 'test':
    gate = json.loads(Path('../counterexample-search-rl/configs/test-construction-v1.json').read_text())
    if not gate['model_inference_authorized']:
        raise ValueError('Model inference on the test split is not authorized')
elif split != 'validation':
    raise ValueError('Unknown split')
params = manifest['generation_config']
if params['enable_thinking']:
    raise ValueError('Non-thinking protocol only')
adapter_hash = digest(a.adapter/'adapter_model.safetensors') if a.adapter else None
a.output.mkdir(parents=True, exist_ok=True)
metadata = dict(role='k_sample_inference_v4', samples=a.samples, adapter_sha256=adapter_hash,
                round_manifest_sha256=digest(a.round/'manifest.json'), requests_sha256=manifest['requests_sha256'],
                parameters=params, seed=manifest['seed'], merged_adapter=bool(a.adapter), gpu=torch.cuda.get_device_name(), torch=torch.__version__)
meta_path = a.output/'metadata.json'
if meta_path.exists():
    if json.loads(meta_path.read_text()) != metadata:
        raise ValueError('Existing partial output used different settings')
else:
    meta_path.write_text(json.dumps(metadata, indent=2)+'\n')
predictions = a.output/'predictions.jsonl'
done = set()
if predictions.exists():
    lines = predictions.read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    for row in rows:
        done.add(row['request_sha256'])
    counts = {h: sum(r['request_sha256'] == h for r in rows) for h in done}
    if any(c != a.samples for c in counts.values()):
        raise ValueError('Partial request group in existing predictions')
tokenizer = AutoTokenizer.from_pretrained(params['model'], revision=params['revision'], token=False)
model = AutoModelForCausalLM.from_pretrained(params['model'], revision=params['revision'],
    torch_dtype=torch.bfloat16, device_map='cuda', attn_implementation='sdpa', token=False)
if a.adapter:
    from peft import PeftModel
    # Merged for speed (unmerged all-linear LoRA roughly doubles per-token cost);
    # every v4 adapter is evaluated the same way.
    model = PeftModel.from_pretrained(model, str(a.adapter)).merge_and_unload()
model.eval()
stop = model.generation_config.eos_token_id
stop = set(stop if isinstance(stop, list) else [stop])
with predictions.open('a') as stream:
    for index, request in enumerate(requests):
        if request['request_sha256'] in done:
            continue
        payload = {k: v for k, v in request.items() if k != 'request_sha256'}
        if hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest() != request['request_sha256']:
            raise ValueError('Conversation hash mismatch')
        if request['split'] != split or request['attempt'] != 0:
            raise ValueError('Only first-attempt requests of the round split are allowed')
        key = request['id'], request['source_sha256']
        text = tokenizer.apply_chat_template(request['messages'], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        batch = tokenizer(text, return_tensors='pt').to(model.device)
        prompt_tokens = batch['input_ids'].shape[1]
        seed = (manifest['seed']+int(hashlib.sha256(''.join(key).encode()).hexdigest()[:8], 16)) % 2**32
        base = {k: request[k] for k in ['id', 'source_sha256', 'attempt', 'request_sha256']}
        if prompt_tokens+request['max_new_tokens'] > params['max_context_tokens']:
            rows = [dict(base, sample=j, status='context_limit', prompt_tokens=prompt_tokens, generated_tokens=0,
                         seconds=0.0, response='', seed=seed) for j in range(a.samples)]
        else:
            # Samples are drawn in chunks sized to a KV-cache token budget (the GPU is shared);
            # chunk c uses seed+c. An out-of-memory chunk is retried at half size, same seed.
            chunk = max(1, min(a.samples, a.token_budget//(prompt_tokens+request['max_new_tokens'])))
            rows = []; chunk_index = 0
            while len(rows) < a.samples:
                size = min(chunk, a.samples-len(rows)); chunk_seed = (seed+chunk_index) % 2**32
                set_seed(chunk_seed); torch.cuda.synchronize(); started = time.monotonic()
                try:
                    with torch.inference_mode():
                        result = model.generate(**batch, max_new_tokens=request['max_new_tokens'], do_sample=True,
                            temperature=params['temperature'], top_p=params['top_p'], top_k=params['top_k'],
                            num_return_sequences=size, pad_token_id=tokenizer.eos_token_id)
                except torch.OutOfMemoryError:
                    if chunk == 1:
                        raise
                    chunk = max(1, chunk//2); torch.cuda.empty_cache()
                    continue
                torch.cuda.synchronize(); elapsed = time.monotonic()-started
                for j in range(size):
                    ids = result[j, prompt_tokens:].tolist()
                    # Finished sequences are padded with EOS; keep through the first stop token,
                    # which the single-sequence runner also counts as generated.
                    content = ids[:next((i+1 for i, t in enumerate(ids) if t in stop), len(ids))]
                    rows.append(dict(base, sample=len(rows), status='generated', prompt_tokens=prompt_tokens,
                        generated_tokens=len(content), seconds=elapsed/size,
                        response=tokenizer.decode(content, skip_special_tokens=True),
                        truncated=len(content) == request['max_new_tokens'], seed=chunk_seed, chunk=chunk_index))
                del result; chunk_index += 1
        for row in rows:
            stream.write(json.dumps(row)+'\n')
        stream.flush()
        print(index+1, '/', len(requests), request['id'], [r['generated_tokens'] for r in rows], flush=True)
rows = [json.loads(line) for line in predictions.read_text().splitlines()]
if len(rows) != len(requests)*a.samples:
    raise ValueError('Incomplete predictions')
(a.output/'complete.json').write_text(json.dumps(dict(examples=len(requests), samples=a.samples,
    predictions_sha256=digest(predictions)), indent=2)+'\n')
print('K_SAMPLE_INFERENCE_COMPLETE', a.output, flush=True)
