"""Generate LLM bug-injection samples with vLLM (Colab GPU). Upload requests.jsonl and
the protocol to /content/llm-bugs first. Writes /content/llm-bugs/generations.jsonl."""
import hashlib
import json
import time
from pathlib import Path
from vllm import LLM, SamplingParams

root = Path('/content/llm-bugs')
protocol = json.loads((root/'llm-bug-source-v2.json').read_text())
settings = protocol['generator']
rows = [json.loads(line) for line in (root/'requests.jsonl').read_text().splitlines()]
output = root/'generations.jsonl'
if output.exists():
    raise ValueError('Refusing to overwrite generations')
llm = LLM(model=settings['model'], max_model_len=12288, gpu_memory_utilization=0.9, seed=settings['seed'],
          dtype='float16', enable_prefix_caching=True)
tokenizer = llm.get_tokenizer()
prompts = [tokenizer.apply_chat_template([{'role': 'user', 'content': r['prompt']}], tokenize=False,
           add_generation_prompt=True, enable_thinking=settings['enable_thinking']) for r in rows]
params = [SamplingParams(n=settings['samples_per_parent'], temperature=settings['temperature'],
          top_p=settings['top_p'], top_k=settings['top_k'], max_tokens=settings['max_new_tokens'],
          seed=(settings['seed']+int(hashlib.sha256(r['id'].encode()).hexdigest()[:8], 16)) % 2**32) for r in rows]
started = time.monotonic()
results = llm.generate(prompts, params)
elapsed = time.monotonic()-started
with output.open('x') as stream:
    for row, result in zip(rows, results):
        for index, completion in enumerate(result.outputs):
            stream.write(json.dumps(dict(id=row['id'], parent_sha256=row['parent_sha256'], prompt_sha256=row['prompt_sha256'],
                sample=index, prompt_tokens=len(result.prompt_token_ids), generated_tokens=len(completion.token_ids),
                finish_reason=completion.finish_reason, text=completion.text))+'\n')
import vllm, torch
(root/'generation-complete.json').write_text(json.dumps(dict(role='llm_bug_generation_complete', requests=len(rows),
    samples=sum(len(r.outputs) for r in results), seconds=elapsed, vllm=vllm.__version__, torch=torch.__version__,
    gpu=torch.cuda.get_device_name(), generations_sha256=hashlib.sha256(output.read_bytes()).hexdigest()), indent=2))
print('LLM_BUG_GENERATION_COMPLETE', elapsed, flush=True)
