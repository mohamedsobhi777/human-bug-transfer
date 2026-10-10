"""Inventory training-source availability using a hash manifest from the shared harness.

No source is relabeled synthetic. Missing source categories are reported as absent.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('--manifest',type=Path,required=True)
parser.add_argument('--output',type=Path,default=Path('reports/source-audit.json'))
args=parser.parse_args()
rows=json.loads(args.manifest.read_text())
items=[]
for r in rows:
    correct={p['sha256'] for p in r['programs']['solutions'] if p['language']==2}
    incorrect={p['sha256'] for p in r['programs']['incorrect_solutions'] if p['language']==2}
    items.append(dict(problem=r['name'],correct_cpp=len(correct),incorrect_cpp=len(incorrect),
        conflicting_label_hashes=len(correct & incorrect),
        paired_pool_available=bool(correct and incorrect)))
summary={
 'role':'development_only',
 'manifest_sha256':hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
 'problems':len(items),
 'problems_with_correct_and_incorrect_cpp':sum(x['paired_pool_available'] for x in items),
 'problems_with_conflicting_cpp_labels':sum(x['conflicting_label_hashes']>0 for x in items),
 'conflicting_cpp_labels_within_problem':sum(x['conflicting_label_hashes'] for x in items),
 'deduplicated_within_problem_correct_cpp':sum(x['correct_cpp'] for x in items),
 'deduplicated_within_problem_incorrect_cpp':sum(x['incorrect_cpp'] for x in items),
 'synthetic_mutation_programs':0,
 'model_generated_programs':0,
 'execution_validated_by_this_audit':False,
 'per_problem':items}
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k!='per_problem'},indent=2))
