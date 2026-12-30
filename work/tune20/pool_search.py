import json,os,sys,subprocess,logging,fcntl,shutil,time
from pathlib import Path
from segment_fusion import evaluate
R=Path.cwd()
W=R/'work/tune20'
lock=(W/'active.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(filename)s:%(lineno)d %(levelname)s pid=%(process)d tid=%(thread)d %(message)s')
log=logging.getLogger('tuning')
base=json.loads((R/'scripts/baseline.json').read_text())
keys='v2_width v2_stride learning_rate dropout point_loss_weight d_model branch_layers patch_size'.split()
start={k:base['options'][k] for k in keys}
def save(path,obj):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)
def one(conf):
 if conf==start:return 'base',json.loads((W/'base-segment.json').read_text())
 assert set(conf)==set(keys)
 tag='_'.join(str(conf[k]) for k in keys)
 out=W/tag;out.mkdir(exist_ok=True)
 dest=out/'segment.json'
 if dest.exists():return tag,json.loads(dest.read_text())
 assert shutil.disk_usage(W).free>80*1024**3
 spec={**base,'options':{**base['options'],**conf}}
 save(out/'expected.json',spec)
 args=json.loads((R/'scripts/args.json').read_text())
 for k,v in conf.items():args[args.index('--'+k.replace('_','-'))+1]=str(v)
 env=dict(os.environ,TMPDIR=str(out),PYTHONPATH=str(R),nproc='24',data_proc_usage='100%',seed='42',
          CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES', '0,3,1'))
 pub=out/('w%d-s%d'%(conf['v2_width'],conf['v2_stride']))/'publication.json'
 if not pub.exists():
  with (out/'publish.log').open('a') as fp:
   subprocess.run([sys.executable,'-u','scripts/tune20_scheduler.py','--workspace',str(out),'--seed','42','--merge-only','--',*args],env=env,stdout=fp,stderr=subprocess.STDOUT,check=True)
 trained=Path(json.loads(pub.read_text())['manifest'])
 assert trained.is_file() and len(list((trained.parent/'models').glob('*/best.pt')))==5
 (out/'trained.txt').write_text(str(trained))
 env.update(nproc='10',dir=str(out),key=tag,d=trained.parents[1].name,CUDA_VISIBLE_DEVICES='')
 with (out/'score.log').open('a') as fp:
  subprocess.run(['bash',str(W/'pool_val.sh')],env=env,stdout=fp,stderr=subprocess.STDOUT,check=True)
 scores=evaluate((out/'calibrated.txt').read_text().strip())
 save(dest,scores)
 log.info('完成配置=%s 片段验证=%s',tag,scores['expert'])
 return tag,scores
def tagof(c):return '_'.join(str(c[k]) for k in keys)
def legacy():
 try:return b'scripts/tune20_scheduler.py' in Path('/proc/42705/cmdline').read_bytes()
 except FileNotFoundError:return False
def stage(configs,stage_id):
 waiting={};jobs=[]
 marker=W/'score-waiting'
 marker.unlink(missing_ok=True)
 for c in configs:
  tag=tagof(c); out=W/tag
  if c==start or (out/'segment.json').exists():continue
  out.mkdir(exist_ok=True)
  root=out/('w%d-s%d'%(c['v2_width'],c['v2_stride']))
  waiting[tag]=(c,root)
  if (root/'publication.json').exists() or (tag.startswith('32_4_') and stage_id==0 and legacy()):continue
  save(out/'expected.json',{**base,'options':{**base['options'],**c}})
  jobs.append(dict(conf=c,tag=tag))
 save(W/'pool.json',jobs)
 log.info('阶段=%s 共享队列=%s 等待验证=%s',stage_id,jobs,list(waiting))
 assert shutil.disk_usage(W).free>80*1024**3
 proc=None
 if jobs:
  env=dict(os.environ,TMPDIR=str(W),PYTHONPATH=str(R),nproc='24',data_proc_usage='100%',CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES', '0,3,1'))
  with (W/f'pool-{stage_id}.log').open('a') as fp:
   proc=subprocess.Popen([sys.executable,'-u','scripts/dual_pool.py','--workspace',str(W),'--seed','42','--',*json.loads((R/'scripts/args.json').read_text())],env=env,stdout=fp,stderr=subprocess.STDOUT)
 errors=[]
 while waiting:
  alive=proc is not None and proc.poll() is None
  for tag,(conf,root) in list(waiting.items()):
   if tag.startswith('32_4_') and stage_id==0 and legacy():continue
   if not (root/'publication.json').exists() and len(list(root.glob('h*/done.json')))!=5:continue
   try:
    log.info('专家齐全，启动合并与验证=%s',tag)
    marker.touch()
    one(conf)
   except Exception:
    log.exception('验证失败=%s',tag);errors.append(tag)
   finally:
    marker.unlink(missing_ok=True)
    del waiting[tag]
  if not alive and not legacy():break
  if waiting:time.sleep(3)
 rc=proc.wait() if proc else 0
 if waiting or errors or rc:raise RuntimeError((list(waiting),errors,rc))
def run():
 best=start;history=[]
 for key,choices in [('window',[(16,4),(32,4),(16,8),(32,8)]),('learning_rate',[0.00005,0.0002]),('dropout',[0.1,0.25]),('point_loss_weight',[0.5,2.0]),('d_model',[128,384]),('branch_layers',[4,8]),('patch_size',[8,32]),('window',[(16,4),(32,4),(16,8),(32,8)])]:
  configs=[best]
  for val in choices:
   c=dict(best)
   if key=='window': c.update(v2_width=val[0],v2_stride=val[1])
   else:c[key]=val
   if c not in configs:configs.append(c)
  stage(configs,len(history))
  results=[]
  for c in configs:
   tag,s=one(c);u=s['expert'];results.append((c,tag,u))
  best,tag,u=max(results,key=lambda x:(x[2]['correct'],x[2]['f1'],-x[2]['fp']))
  history.append(dict(key=key,selected=tag,options=results))
  save(W/'selection.json',history)
  log.info('完成参数=%s 固定=%s 验证正确片段数=%s',key,best,u['correct'])
 save(W/'winner.json',best)
try:run()
except Exception:log.exception('Dual调参中止，保留已完成配置');raise

