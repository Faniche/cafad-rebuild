"""ablation19_cache.py | 2026-12-19 | 5.21 继承标签消融的专家输入预计算和复用 | Codex。"""
import os, sys, logging, time, pickle, hashlib, shlex, fcntl
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import deque
from multiprocessing import get_context
from tempfile import TemporaryDirectory
from src.modules.train import api, parallel as p, prepared_sequences as ps

ROOT = Path(__file__).resolve().parent
CACHE = ROOT.parent/'work/fixed-v1'
LOG = logging.getLogger('fixed')
GiB = 1024**3

def directory(src, group, args):
    """隔离不同输入谱系、文件版本与特征算法，允许仅网络不同的实验复用。"""
    src = Path(src).resolve()
    assert args.segment_evidence and args.point_architecture == 'parallel' and args.point_loss_weight > 0
    assert not args.spike_loss_weight and not args.pair_weight and args.screen_artifact_policy == 'keep'
    files = [src, *sorted((src.parent/'data').glob('*.parquet')),
             *sorted((src.parent/'data/experts'/('group_id='+group)).glob('*.parquet'))]
    group_m = api.read_upstream(src,'group',expected_module='inject')
    segment = api.read_upstream(group_m,'segment',expected_module='group')
    split = api.read_upstream(segment,'split',expected_module='segment')
    for m in (group_m,segment,split):
        files.extend([m,*sorted((m.parent/'data').glob('*.parquet'))])
    key = hashlib.sha256(repr((args.altitude_input_policy,args.screen_artifact_policy,
        [(str(f),f.stat().st_size,f.stat().st_mtime_ns) for f in files])).encode())
    for name in ('data','api','parallel','batching','prepared_sequences','point_kinematics','drift_features'):
        code=Path(p.__file__).with_name(name+'.py').read_bytes()
        # 代码变化生成新缓存键。旧实验的 API 快照不能作为当前输入的身份。
        key.update(code)
    return CACHE/key.hexdigest()[:20]/group

class Frame:
    """训练按索引读取数值和标疑位置，组批只需要原始长度和标志。"""
    def __init__(self,length,attrs):
        self.length,self.attrs=length,attrs
    def __len__(self):
        return self.length

def install():
    """只在本轮新启动的专家子进程内安装缓存入口，读取失败仍能训练。"""
    original=p._run_segment_decoder
    def fast(state,group,expert,seed,fold=None):
        if fold is not None:
            # 全量统计量包含留出航班，折内任务一律按本折重新计算。
            return original(state,group,expert,seed,fold)
        from src.modules.train.mixer import JOINT
        if state.device.type=='cuda':
            p.torch.cuda.set_per_process_memory_fraction(0.75, state.device)
            state.logger.info('group=%s device=%s PyTorch allocator cap=75%% for shared GPU',group,state.device)
        start=time.monotonic()
        try:
            dest=directory(state.args.input,group,state.args)
            with (dest/'index.pkl').open('rb') as inp:
                train,originals,stats,entries,sizes=pickle.load(inp)
            if any((dest/n).stat().st_size!=size for n,size in sizes.items()):
                raise ValueError('incomplete chunk')
            expected=state.assignments.loc[state.assignments.group_id.eq(group)]
            expected=expected[expected.segment_id.isin(state.segment_metadata.loc[state.segment_metadata.points.ge(2),'segment_id'])]
            if not train[['segment_id','segment_label']].equals(expected[['segment_id','segment_label']]):
                raise ValueError('training order or labels changed')
            prepared=ps.PreparedSequences(not JOINT,False,state.args.host_prefetch)
            frames={}
            for k,(name,item,attrs) in entries.items():
                prepared.entries[k]=(dest/name,item)
                frames[k]=Frame(item.length,attrs)
        except Exception:
            state.logger.exception('cache unavailable group=%s; use original loader',group)
            return original(state,group,expert,seed)
        state.logger.info('fixed cache hit group=%s segments=%s path=%s elapsed=%.3fs',group,len(frames),dest,time.monotonic()-start)
        # 只回退准备阶段的错误，已经开始的权重更新不能自动重放。
        result=p.train_segment_decoder(group,expert,train,frames,originals,stats,state.args,seed,
            state.output/group,state.logger,state.device,None,prepared,set())
        result['screen_artifact_only_targets']=0
        return result
    p._run_segment_decoder=fast

