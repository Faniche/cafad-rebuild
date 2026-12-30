from pathlib import Path
import numpy as np,pandas as pd,json,sys
def evaluate(path):
 d=pd.read_parquet(Path(path).parent/'data/val_scores.parquet').reset_index(drop=True)
 ids,idx=np.unique(d.flight_id,return_inverse=True)
 y=d.segment_label.to_numpy(bool)
 flight=np.zeros(len(ids),bool);np.logical_or.at(flight,idx,y)
 fold=np.empty(len(ids),int);r=np.random.default_rng(42)
 for val in [False,True]:
  a=r.permutation(np.where(flight==val)[0]);fold[a]=np.arange(len(a))%4
 fold=fold[idx];g=d.group_id.values;groups=sorted(set(g))
 z=d[['classifier_score','point_logit']].values.astype(float)
 assert np.isfinite(z).all()
 def fit(cands,sel):
  best=None
  for w,s in cands:
   a=s[sel];b=y[sel];o=np.argsort(-a);v=a[o]
   valid=np.r_[np.flatnonzero(np.diff(v)!=0)+1,len(v)]
   tp=np.cumsum(b[o])[valid-1];gain=2*tp-valid
   j=np.argmax(gain);k=valid[j]
   key=(int(gain[j]),int(tp[j]))
   if best is None or key>best[0]:
    q=float(v[k]) if k<len(v) else float(np.nextafter(v[-1],-np.inf))
    if key[0]<0:q=float(v[0]);key=(0,0)
    best=key,w,q,s>q
  return best[3],dict(weight=best[1],threshold=best[2])
 preds={};params={}
 for f in [0,1,2,3,-1]:
  tr=fold!=f;ev=~tr
  out=np.empty_like(z)
  for k in groups:
   sel=g==k;ref=z[sel & tr & ~y]
   assert len(ref)>0
   for j in range(2):out[sel,j]=np.searchsorted(np.sort(ref[:,j]),z[sel,j])/len(ref)
  h,p=out.T
  def add(name,a,par):
   if f==-1:params[name]=par
   else:preds.setdefault(name,np.zeros(len(y),bool))[ev]=a[ev]
  linear=[(i/10,i/10*h+(1-i/10)*p) for i in range(11)]
  for name,s in [('head',h),('point',p),('OR',np.maximum(h,p)),('AND',np.minimum(h,p)),('mean',(h+p)/2)]:
   add(name,*fit([(None,s)],tr))
  add('linear',*fit(linear,tr))
  add('tail',*fit([(i/10,-i/10*np.log(1-h+1e-5)-(1-i/10)*np.log(1-p+1e-5)) for i in range(11)],tr))
  pr=np.zeros(len(y),bool);pars={}
  for k in groups:
   sel=g==k;v,pars[str(k)]=fit(linear,tr&sel);pr[sel]=v[sel]
  add('expert',pr,pars)
 res={}
 for name,a in preds.items():
  tp=int((a&y).sum());fp=int((a&~y).sum());fn=int((~a&y).sum());tn=int((~a&~y).sum())
  res[name]=dict(tp=tp,fp=fp,fn=fn,tn=tn,correct=tp+tn,acc=100*(tp+tn)/len(y),recall=100*tp/(tp+fn),precision=100*tp/max(1,tp+fp),far=100*fp/(fp+tn),f1=200*tp/(2*tp+fp+fn),params=params[name])
 return res
if __name__=='__main__':print(json.dumps(evaluate(sys.argv[1]),indent=1))
