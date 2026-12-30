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
grids=np.arange(5)/4
def grid(df,f):
 idx=f.index.get_indexer(df.flight_id)
 mats=[]
 for g in groups:
  sel=df.group_id.eq(g).to_numpy()
  mat=np.full((len(grids),len(f)),-1.)
  for row,w in zip(mat,grids):
   np.maximum.at(row,idx[sel],(w*df.H[sel]+(1-w)*df.P[sel]).to_numpy())
  mats.append(mat)
 return mats
vg=grid(v,a);tg=grid(t,b)
def mix(mats,weights):return np.maximum.reduce([mat[i] for mat,i in zip(mats,weights)])
def cutoff(z,k):
 return float(np.sort(z[~vx])[-1-k])
def opt(candidates,k):
 best=None
 for param,z,penalty in candidates:
  q=cutoff(z,k)
  pred=z>q
  key=(sum_np(pred&vx),-sum_np(pred&~vx),-penalty)
  if best is None or key>best[0]:best=(key,param,q)
 return best[1:]
sum_np=np.count_nonzero
av,at=[peaks(joint_scores(swap(df),swap(v),3.),'score') for df in (v,t)]
def weighted(df,w):
 return peaks(df.assign(z=w*df.H+(1-w)*df.P),'z')
cv=[(i,weighted(v,i/20),abs(i-10)) for i in range(21)]
def candidates():
 for c in itertools.product(range(5),repeat=len(groups)):
  yield c,mix(vg,c),sum(abs(i-2) for i in c)
rows=[]
for cap in [.01,.05,.1]:
 k=int(cap*norm.sum())
 def report(method,val,test,q,params=None):
  va=val>q; p=test>q
  vf=sum_np(va&~vx); assert vf<=k
  r=dict(cap=cap,method=method,params=params,threshold=q,val_fp=vf,val_tp=sum_np(va&vx),**binary_metrics(tx.astype(int),p.astype(int)),**ranking_metrics(tx.astype(int),test))
  print(cap,method,r['val_tp'],vf,r['tp'],r['fp'],*[round(100*r[x],2) for x in ('recall','f1','false_positive_rate','auroc')],params)
  rows.append(r)
 for n,z,u in [('joint',a.score.values,b.score.values),('head',a.classifier_score.values,b.classifier_score.values),('OR',a.OR.values,b.OR.values),('A',av,at)]:
  report(n,z,u,cutoff(z,k))
 opts=[]
 for i,j in itertools.product(range(k+1),repeat=2):
  h=cutoff(a.H.values,i);p=cutoff(a.P.values,j)
  val=np.maximum(a.H.values-h,a.P.values-p)
  fp=sum_np((val>0)&~vx)
  if fp<=k:opts.append(((sum_np((val>0)&vx),-fp,-abs(i-j)),i,j,h,p,val))
 _,i,j,h,p,val=max(opts,key=lambda x:x[0])
 report('B',val,np.maximum(b.H.values-h,b.P.values-p),0.,[i,j,h,p])
 i,q=opt(cv,k)
 report('C',cv[i][1],weighted(t,i/20),q,i/20)
 c,q=opt(candidates(),k)
 report('D',mix(vg,c),mix(tg,c),q,[i/4 for i in c])
(save/'results.json').write_text(json.dumps(dict(groups=groups,rows=rows),indent=2,default=lambda x:x.item()))


