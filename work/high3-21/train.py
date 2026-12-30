from pathlib import Path
import sys,os,json,subprocess,hashlib,time
import pandas as pd
W=Path(os.environ['W']); I=Path(os.environ['I'])/'manifest.json'
G=Path(os.environ['G']);old=Path(os.environ['original']).parent
for i in range(240):
 if I.exists():break
 time.sleep(5)
assert I.exists()
for split in ['train','validation']:
 a,b=[pd.read_parquet(f/'data'/(split+'_assignments.parquet')).set_index('segment_id').group_id.sort_index() for f in [G.parent.parent/'1#20261216_150400#42',G.parent]]
 assert a.index.equals(b.index) and a[a.str.startswith('h0')].equals(b[b.str.startswith('h0')])
 print(split,b.value_counts())
base=json.loads((old/'expected.json').read_text())
base['options']['bidirectional_groups']=sorted(b[b.str.startswith('h2')].unique())
assert len(base['options']['bidirectional_groups'])==3
for path in [G,I]:
 stale=next(x for x in base['inputs'] if path.parents[2].name in x)
 del base['inputs'][stale]
 base['inputs'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
(W/'expected.json').write_text(json.dumps(base,indent=2))
args=json.load(open('scripts/args.json'))
for k,v in dict(json.load(open('work/tune20/winner.json')),input=str(I)).items():args[args.index('--'+k.replace('_','-'))+1]=str(v)
cmd=[sys.executable,'-u','scripts/tune20_scheduler.py','--workspace',str(W),'--seed','42','--',*args]
print(cmd)
subprocess.run(cmd,check=True)
trained=Path(json.load(open(W/'w32-s4/publication.json'))['manifest'])
assert len(list((trained.parent/'models').glob('*/best.pt')))==7
(W/'trained.txt').write_text(str(trained))
subprocess.run(['bash',str(W/'run.sh')],check=True,env=dict(os.environ,dir=str(W),key='high3-21',nproc='12',CUDA_VISIBLE_DEVICES=''))
