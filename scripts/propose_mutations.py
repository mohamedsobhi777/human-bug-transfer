"""Generate AST mutations only from reference sources verified by the shared harness."""
import argparse,json,hashlib,random,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from bugtransfer.mutations import propose

p=argparse.ArgumentParser();p.add_argument('--verified-pool',type=Path,required=True)
p.add_argument('--problem-pool',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--per-problem',type=int,default=80);args=p.parse_args()
args.output.mkdir(parents=True,exist_ok=False);summary=[]
for path in sorted(args.verified_pool.glob('*.json')):
 r=json.loads(path.read_text())
 if not isinstance(r,dict) or r.get('status')!='verified':continue
 if r['split']!='train':raise RuntimeError('Refusing nontraining source')
 problem=json.loads((args.problem_pool/(r['id']+'.json')).read_text())
 parent=next(x['code'] for x in problem['correct_submissions'] if hashlib.sha256(x['code'].encode()).hexdigest()==r['reference_hashes'][0])
 mutations=propose(parent);random.Random(20261010).shuffle(mutations)
 mutations=mutations[:args.per_problem]
 for m in mutations:m.update(id=r['id'],split='train')
 (args.output/(r['id']+'.json')).write_text(json.dumps(mutations,indent=2)+'\n')
 summary.append({'id':r['id'],'unverified_mutations':len(mutations),'parent_sha256':r['reference_hashes'][0]})
(args.output/'summary.json').write_text(json.dumps({'role':'unverified_source_proposals','problems':summary},indent=2)+'\n')
print('problems',len(summary),'proposals',sum(r['unverified_mutations'] for r in summary))
