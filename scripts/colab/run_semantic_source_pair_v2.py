"""Train both frozen corrected source conditions sequentially on one A100."""
import gc,hashlib,json,runpy,tarfile
from pathlib import Path
import torch

assert 'A100' in torch.cuda.get_device_name() and torch.__version__=='2.11.0+cu130'
receipts={
 'human':('d63600f60fdce2b22a1d48ba4607133d29a09f513af04f188a79270203c61364','0176120b0b452a565b97a94c0416096304c77f31e834f09982680199b77b698b'),
 'mutation':('42bd9370fe4d04a47888b1ffb31adc022147879791cddf8a2757c3c3bb8d79f7','ce94d87456b5bd9d8e473795742043e988a41dd550574c1f47a39130a7b5dde5')}
for kind,(archive_hash,request_hash) in receipts.items():
 archive=Path(f'/content/icips-source-semantic-{kind}-v2.tar.gz')
 assert hashlib.sha256(archive.read_bytes()).hexdigest()==archive_hash
 root=Path(f'/content/icips-source-semantic-v2/{kind}')
 if root.exists():raise ValueError('Refusing to reuse source training root')
 root.mkdir(parents=True)
 with tarfile.open(archive) as tar:
  assert {m.name for m in tar.getmembers()}=={'config.json','manifest.json','train.jsonl','trainer.py','token-audit.json','request.json'}
  assert all(m.isfile() for m in tar.getmembers())
  tar.extractall(root,filter='data')
 assert hashlib.sha256((root/'request.json').read_bytes()).hexdigest()==request_hash
 request=json.loads((root/'request.json').read_text())
 assert request['condition']==kind and request['remote_root']==str(root)
 for name,digest in request['files_sha256'].items():
  assert Path(name).name==name and hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
 gc.collect();torch.cuda.empty_cache()
 print('SOURCE_TRAINING_START',kind,flush=True)
 runpy.run_path(str(root/'trainer.py'),run_name='__main__')
 complete=json.loads((root/'result/complete.json').read_text())
 assert complete['optimizer_steps']==168 and complete['epoch']==3.0
 fields=['id','source_sha256','prompt_tokens','target_tokens','total_tokens','included']
 expected=[{k:r[k] for k in fields} for r in json.loads((root/'token-audit.json').read_text())]
 assert expected==json.loads((root/'result/token-audit.json').read_text())
 report=json.loads((root/'result/report.json').read_text())
 assert report['included_examples']==221 and report['excluded_examples']==0 and report['included_problems']==59
 for name,key in [('adapter/adapter_model.safetensors','adapter_sha256'),('report.json','report_sha256'),('training-log.json','history_sha256')]:
  assert hashlib.sha256((root/'result'/name).read_bytes()).hexdigest()==complete[key]
 output=Path(f'/content/icips-source-semantic-{kind}-v2-result.tar.gz')
 if output.exists():raise ValueError('Refusing to overwrite source result archive')
 with tarfile.open(output,'w:gz') as tar:
  for p in sorted((root/'result').rglob('*')):
   if p.is_file() and 'checkpoints' not in p.relative_to(root/'result').parts:
    tar.add(p,arcname='result/'+str(p.relative_to(root/'result')))
 print('SOURCE_TRAINING_ARCHIVED',json.dumps(dict(condition=kind,path=str(output),bytes=output.stat().st_size,sha256=hashlib.sha256(output.read_bytes()).hexdigest(),completion=complete)),flush=True)
 print('Source endpoint saved; local independent verification and validation still required.',flush=True)
 gc.collect();torch.cuda.empty_cache()
