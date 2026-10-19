"""Turn LLM bug-injection generations into unverified source proposals for the pool builder."""
import argparse
import collections
import hashlib
import json
import re
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--generations', type=Path, default=Path('outputs/llm-bug-source-v1/generations.jsonl'))
p.add_argument('--output', type=Path, default=Path('outputs/llm-bug-source-v1/proposals'))
a = p.parse_args()
sha = lambda text: hashlib.sha256(text.encode()).hexdigest()
if a.output.exists():
    raise ValueError('Refusing to overwrite proposals')
requests = {r['id']: r for r in map(json.loads, Path('outputs/llm-bug-source-v1/requests.jsonl').read_text().splitlines())}
shared = Path('../counterexample-search-rl/data/pool')
parents = {}
for problem_id, request in requests.items():
    problem = json.loads((shared/(problem_id+'.json')).read_text())
    parents[problem_id] = next(x['code'] for x in problem['correct_submissions'] if sha(x['code']) == request['parent_sha256'])
fence = re.compile(r'```(?:cpp|c\+\+|C\+\+)?[ \t]*\n(.*?)```', re.S)
proposals = collections.defaultdict(list); seen = set(); counts = collections.Counter(); cost = collections.Counter()
for line in a.generations.read_text().splitlines():
    g = json.loads(line)
    request = requests[g['id']]
    if g['parent_sha256'] != request['parent_sha256'] or g['prompt_sha256'] != request['prompt_sha256']:
        raise ValueError('Generation provenance mismatch')
    cost['generated_tokens'] += g['generated_tokens']; cost['samples'] += 1
    blocks = fence.findall(g['text'])
    if not blocks:
        counts['no_code_block'] += 1; continue
    source = blocks[-1].strip('\n')+'\n'
    if source.strip() == parents[g['id']].strip():
        counts['unchanged_parent'] += 1; continue
    key = g['id'], sha(source)
    if key in seen:
        counts['duplicate'] += 1; continue
    seen.add(key); counts['proposals'] += 1
    proposals[g['id']].append(dict(source_kind='model_generated', parent_sha256=g['parent_sha256'],
        source_sha256=sha(source), source=source, status='unverified_proposal', id=g['id'], split='train',
        generator=dict(protocol='configs/llm-bug-source-v1.json', sample=g['sample'],
                       prompt_sha256=g['prompt_sha256'], generated_tokens=g['generated_tokens'],
                       finish_reason=g['finish_reason'])))
cost['prompt_tokens'] = sum(json.loads(l)['prompt_tokens'] for l in a.generations.read_text().splitlines())
a.output.mkdir(parents=True)
for problem_id, rows in proposals.items():
    (a.output/(problem_id+'.json')).write_text(json.dumps(rows, indent=2)+'\n')
summary = dict(role='unverified_source_proposals', source_kind='model_generated', counts=dict(counts),
               construction_cost=dict(cost), generations_sha256=hashlib.sha256(a.generations.read_bytes()).hexdigest(),
               problems=[dict(id=k, proposals=len(v), parent_sha256=v[0]['parent_sha256']) for k, v in sorted(proposals.items())])
(a.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
print(json.dumps({k: summary[k] for k in ['counts', 'construction_cost']}, indent=2), len(proposals), 'problems')
