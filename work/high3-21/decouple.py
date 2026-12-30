import os,glob,numpy as np,pandas as pd
from src.modules.evaluate.metrics import ranking_metrics
from pathlib import Path
def read(path):
 val='calibrate' in path
 root=Path(__file__).parent
 m=Path((root/('calibrated.txt' if val else 'evaluated.txt')).read_text().strip())
 table='val_scores' if val else 'segment_results'
 df=pd.read_parquet(m.parent/'data'/(table+'.parquet'))
 return df
v=read('6_calibrate/*');t=read('8_evaluate/*')
for df in [v,t]:
 for g,b in df.groupby('group_id'):
  ref=v[(v.group_id==g)&(v.segment_label==0)]
  for c,k in [('point_logit','P'),('classifier_score','H')]:
   df.loc[b.index,k]=np.searchsorted(np.sort(ref[c]),b[c])/len(ref)
 assert np.isfinite(df[['H','P','score','classifier_score','point_logit']]).all().all()
 df['OR']=df[['H','P']].max(axis=1)
a,b=[d.groupby('flight_id')[['segment_label','H','P','score','classifier_score','point_logit','OR']].max() for d in (v,t)]
assert not len(a.index.intersection(b.index))
y=b.segment_label.eq(1);norm=a.segment_label.eq(0)

import itertools,json
from src.modules.detect.fusion import joint_scores
from src.modules.evaluate.metrics import binary_metrics
from pathlib import Path
save=Path(__file__).parent
def swap(d):
 return d.rename(columns={'classifier_score':'point_logit','point_logit':'classifier_score'})
def peaks(d,col):
 return d.groupby('flight_id')[col].max().to_numpy(float)
groups=sorted(v.group_id.unique())
assert set(groups)==set(t.group_id) and 0<len(groups)<=7
print(groups)
vx=a.segment_label.to_numpy(bool); tx=y.to_numpy(bool)
import json
j=json.loads((save/'results.json').read_text())
r=next(r for r in j['rows'] if r['method']=='D' and r['cap']==.05)
w=dict(zip(groups,r['params']))
for d in (v,t):
 u=d.group_id.map(w)
 d['s']=u*d.H+(1-u)*d.P
 d['high']=d.group_id.str.startswith('h2_')
assert groups==j['groups']
def stats(d):
 y=d.segment_label.eq(1); z=d.hit
 tp=(y&z).sum();fp=(~y&z).sum();tn=(~y&~z).sum();fn=(y&~z).sum()
 return [tp,tn,fp,fn,*[round(100*x,2) for x in [(tp+tn)/len(y),tp/(tp+fp),tp/y.sum(),2*tp/(y.sum()+z.sum()),fp/(~y).sum()]]]
rows=[]
def record(name,cap,d,q=None):
 rows.append([name,cap,q,*stats(d)])
 print(name,cap,q,*stats(d))
def cut(z,c):return np.sort(z)[-1-int(len(z)*c)]
for c in [.01,.05,.10]:
 qs={g:cut(d.s,c) for g,d in v[v.segment_label==0].groupby('group_id')}
 for d in (v,t):d['hit']=d.s>d.group_id.map(qs)
 for g,d in v.groupby('group_id'):
  assert d.loc[d.segment_label==0,'hit'].mean()<=c
  rows.append(['val_'+g,c,qs[g],*stats(d)])
 record('segments',c,t)
 if c==.05:
  seg=t.groupby('flight_id').hit.max()
  for g,d in t.groupby('group_id'):record(g,c,d,qs[g])
 for mode in ['fixed','D']:
  rc=next(x for x in j['rows'] if x['method']=='D' and x['cap']==c)
  for d in (v,t):
   u=d.group_id.map(dict(zip(groups,rc['params'])))
   d['z']=d.s if mode=='fixed' else u*d.H+(1-u)*d.P
  f,h=[d.groupby('flight_id')[['segment_label','z']].max() for d in (v,t)]
  q=cut(f.z[f.segment_label==0],c)
  for d in (f,h):d['hit']=d.z>q
  assert stats(f)[2]<=int(c*norm.sum())
  record(mode+'val',c,f,q)
  record(mode,c,h,q)
  if mode=='D':
   assert stats(h)[0]==rc['tp'] and stats(h)[2]==rc['fp']
   record('coupled',c,t.assign(hit=t.z>q))
   h.to_csv(save/f'decouple_f{int(c*100)}.csv')
for c in [1,5,10]:
 h=pd.read_csv(save/f'decouple_f{c}.csv',index_col=0)
 assert h.index.equals(seg.index)
 print(c,'segment only,flight only',sum(seg&~h.hit),sum(~seg&h.hit))
pd.DataFrame(rows,columns='unit cap threshold tp tn fp fn acc prec recall f1 far'.split()).to_csv(save/'decouple.csv',index=False)
