"""Build LLM bug-injection requests from the mutation source's verified parents."""
import hashlib
import json
from pathlib import Path

shared = Path('../counterexample-search-rl')
output = Path('outputs/llm-bug-source-v2/requests.jsonl')
protocol_path = Path('configs/llm-bug-source-v2.json')
protocol = json.loads(protocol_path.read_text())
template_path = Path(protocol['prompt_template'])
template = template_path.read_text()
sha = lambda text: hashlib.sha256(text.encode()).hexdigest()
if output.exists():
    raise ValueError('Refusing to overwrite requests')
parents = []
for summary in ['outputs/mutation-proposals-v1/summary.json', 'outputs/mutation-proposals-rest-v1/summary.json']:
    parents += json.loads(Path(summary).read_text())['problems']
splits = {r['id']: r for r in json.loads((shared/'configs/problem-splits-v1.json').read_text())}
rows = []
for parent in sorted(parents, key=lambda r: r['id']):
    meta = splits[parent['id']]
    if meta['split'] != 'train':
        raise ValueError('Parent from a held-out problem')
    path = shared/'data/pool'/(parent['id']+'.json')
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta['record_sha256']:
        raise ValueError('Problem record changed')
    problem = json.loads(path.read_text())
    source = next(x['code'] for x in problem['correct_submissions'] if sha(x['code']) == parent['parent_sha256'])
    prompt = template.replace('{statement}', problem['description'].strip()).replace('{numbered_source}', '\n'.join(f'{i:>4}| {line}' for i, line in enumerate(source.rstrip().split('\n'), 1)))
    rows.append(dict(id=parent['id'], split='train', parent_sha256=parent['parent_sha256'],
                     prompt=prompt, prompt_sha256=sha(prompt)))
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(''.join(json.dumps(r)+'\n' for r in rows))
receipt = dict(role='llm_bug_requests_v2', requests=len(rows), requests_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
               protocol_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
               template_sha256=hashlib.sha256(template_path.read_bytes()).hexdigest(),
               preparer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(output.parent/'requests-receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
print(receipt)
