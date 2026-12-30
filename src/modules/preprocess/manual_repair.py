# manual_repair.py | 2026-12-10 | 迁入 S1–S5 轨迹整理与审计入口 | Codex
"""manual_repair.py | 2026-12-07 | 人工轨迹整理第一步 | Codex。"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import logging
from logging.handlers import QueueHandler, QueueListener
import multiprocessing as mp
import os
from pathlib import Path
import re
import shutil
import time
from urllib.parse import quote

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
from src.utils.env import Env
from src.utils.logging_utils import setup_project_logging
from src.utils.strings import PathUtils

COLS = ('纬度','经度','水平高度','气压高度','航向','速度','call号','icao号','时间')
NA_TOKENS = ('', '-1', '-1.0', '-1.00', '-999', '-999.0', '-9999', '-9999.0')
MIN_POINTS = 50
TOL = (0.000001, 0.000001, 0.1, 0.1, 0.1, 0.1)
LOG = logging.getLogger('manual_repair')
DAY_PATTERN = re.compile(r'm(?:2[1-7])\Z')


def sql_path(path: Path) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def filename_code(value: str) -> str:
    return quote(value, safe='').replace('_', '%5F').replace('~', '%7E') if value else '~'


def init_worker(queue: object) -> None:
    try:
        LOG.handlers.clear()
        LOG.addHandler(QueueHandler(queue))
        LOG.setLevel(logging.INFO)
        LOG.propagate = False
    except Exception:
        LOG.exception('工作进程日志初始化失败')
        raise


def partition_input(source: Path, destination: Path, workers: int, bucket_count: int) -> None:
    names = ','.join(f'"{name}"' for name in COLS)
    LOG.info('原始 CSV 分桶开始：输入=%s；保留原始字段字符串；桶=%d；DuckDB线程=%d',source,bucket_count,workers)
    started = time.monotonic()
    with duckdb.connect() as db:
        db.execute(f'SET threads={workers}')
        db.execute("SET memory_limit='12GB'")
        db.execute('SET preserve_insertion_order=false')
        db.execute(f'SET partitioned_write_max_open_files={bucket_count}')
        query = f"""
            SELECT *, hash(ident, callsign) % {bucket_count} AS bucket
            FROM (
                SELECT {names}, upper(trim("icao号")) AS ident, upper(trim("call号")) AS callsign
                FROM read_csv({sql_path(source)}, header=true, all_varchar=true, strict_mode=true,
                              ignore_errors=true,
                              force_not_null=[{','.join(repr(c) for c in COLS)}],
                              delim=',', quote='"', escape='"', auto_detect=true)
            )
        """
        db.execute(f"COPY ({query}) TO {sql_path(destination)} (FORMAT PARQUET, PARTITION_BY (bucket), COMPRESSION ZSTD)")
    LOG.info('原始 CSV 分桶完成：输出=%s；耗时=%.1fs',destination,time.monotonic()-started)


def near_pair(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    if a[6:8] != b[6:8]:
        return False
    for i, tolerance in enumerate(TOL):
        if a[i] == b[i]:
            continue
        if a[i] in NA_TOKENS or b[i] in NA_TOKENS:
            return False
        try:
            left, right = float(a[i]), float(b[i])
        except ValueError:
            return False
        if i < 2 and (left == 0 or right == 0):
            return False
        if i == 4 and left >= 0 and right >= 0:
            delta = abs((left - right + 180) % 360 - 180)
        else:
            delta = abs(left - right)
        if not delta <= tolerance:
            return False
    return True


TIME_PATTERN = r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?: \d{1,3})?$'


def write_group(table: pa.Table, output: Path, day: str, identity: tuple[str,str]) -> dict[str, int | str]:
    icao, call = identity
    total_in = len(table)
    timestamp = table['时间'].to_numpy()
    # 原始文件存在截断记录（时间字段只剩 "2024-0" 等），此处剔除并计入对账。
    ok_time = pc.match_substring_regex(pc.cast(table['时间'], pa.string()), TIME_PATTERN).to_numpy()
    invalid_rows = int((~ok_time).sum())
    if invalid_rows:
        table = table.filter(pa.array(ok_time))
        timestamp = table['时间'].to_numpy()
    if len(timestamp) > 1 and (timestamp[1:] < timestamp[:-1]).any():
        raise ValueError(f'组内时间逆序：{icao}/{call}')
    if not len(timestamp):
        return dict(file='',icao=icao,call=call,input_rows=total_in,output_rows=0,short_rows=0,
                    exact_duplicates=0,near_duplicates=0,conflicting_timestamps=0,
                    invalid_time_rows=invalid_rows,first_time='',last_time='')
    equal = np.flatnonzero(timestamp[1:] == timestamp[:-1])
    selected = np.ones(len(table), dtype=bool)
    exact = near = conflicts = 0
    if len(equal):
        breaks = np.r_[0, np.flatnonzero(np.diff(equal) != 1)+1, len(equal)]
        for start, stop in zip(breaks[:-1], breaks[1:]):
            begin, end = int(equal[start]), int(equal[stop-1])+2
            columns = [table[name].slice(begin,end-begin).to_pylist() for name in COLS[:-1]]
            retained: list[tuple[str, ...]] = []
            seen: set[tuple[str,...]] = set()
            for offset, row in enumerate(zip(*columns)):
                if row in seen:
                    exact += 1
                elif any(near_pair(row, other) for other in retained):
                    near += 1
                else:
                    retained.append(row)
                    seen.add(row)
                    continue
                seen.add(row)
                selected[begin+offset] = False
            conflicts += len(retained) > 1
    stem = f'{day}_{filename_code(icao)}_{filename_code(call)}_0'
    target = output / f'{stem}.csv'
    points = table.select(COLS)
    if exact or near:
        points = points.filter(pa.array(selected))
    short_rows = len(points) if len(points) < MIN_POINTS else 0
    if not short_rows:
        with target.open('xb') as handle:
            pacsv.write_csv(points, handle)
    return dict(file=target.name,icao=icao,call=call,input_rows=total_in,output_rows=len(points)-short_rows,
                short_rows=short_rows,
                exact_duplicates=exact,near_duplicates=near,conflicting_timestamps=conflicts,
                invalid_time_rows=invalid_rows,
                first_time=str(timestamp[0]),last_time=str(timestamp[-1]))


INDEX_FIELDS = ('file','icao','call','input_rows','output_rows','exact_duplicates','near_duplicates',
                'conflicting_timestamps','invalid_time_rows','first_time','last_time')


def sorted_groups(reader: pa.RecordBatchReader):
    pending: list[pa.RecordBatch] = []
    active: tuple[str,str] | None = None
    for batch in reader:
        icao = batch.column(9).to_numpy(zero_copy_only=False)
        call = batch.column(10).to_numpy(zero_copy_only=False)
        split = np.r_[0,np.flatnonzero((icao[1:] != icao[:-1])|(call[1:] != call[:-1]))+1,len(batch)]
        for lo, hi in zip(split[:-1],split[1:]):
            key = str(icao[lo]),str(call[lo])
            if pending and active != key:
                yield active, pa.Table.from_batches(pending)
                pending = []
            active = key
            pending.append(batch.slice(int(lo),int(hi-lo)))
    if pending:
        yield active, pa.Table.from_batches(pending)


def process_bucket(folder: Path, output: Path, scratch: Path, day: str) -> dict:
    totals: Counter = Counter()
    started = time.monotonic()
    try:
        spill = scratch / f'duck-{folder.name}'
        spill.mkdir()
        chunks = tuple(folder.glob('*.parquet'))
        expected = sum(pq.ParquetFile(f).metadata.num_rows for f in chunks)
        LOG.info('分桶处理开始：对象=%s；输入分片=%d；预期行=%d',folder.name,len(chunks),expected)
        names = ','.join(f'"{c}"' for c in COLS)
        order = ','.join(f'"{c}"' for c in (*COLS[8:],*COLS[:8]))
        with duckdb.connect() as db, (scratch/f'{folder.name}.manifest').open('x',encoding='utf-8',newline='') as index:
            db.execute('SET threads=1')
            db.execute("SET memory_limit='3GB'")
            db.execute('SET preserve_insertion_order=false')
            db.execute(f'SET temp_directory={sql_path(spill)}')
            reader = db.execute(f'SELECT {names},ident,callsign FROM read_parquet({sql_path(folder/"*.parquet")}, hive_partitioning=false) ORDER BY ident,callsign,{order}').to_arrow_reader(batch_size=131072)
            writer = csv.DictWriter(index,INDEX_FIELDS)
            for identity, table in sorted_groups(reader):
                if not identity[1]:
                    totals['input_rows'] += len(table)
                    totals['missing_callsign_rows'] += len(table)
                    totals['missing_callsign_groups'] += 1
                    continue
                row=write_group(table,output,day,identity)
                for name in INDEX_FIELDS[3:9]:
                    totals[name]+=row[name]
                if row['short_rows'] or not row['file']:
                    if row['short_rows']:
                        totals['short_rows'] += row['short_rows']
                        totals['short_groups'] += 1
                    continue
                writer.writerow({name:row[name] for name in INDEX_FIELDS})
                totals['groups']+=1
                if totals['groups'] % 200 == 0:
                    LOG.info('分桶进度：对象=%s；已写组=%d；已读=%d/%d；保留=%d',folder.name,totals['groups'],totals['input_rows'],expected,totals['output_rows'])
        accounted = sum(totals[name] for name in (
            'output_rows', 'exact_duplicates', 'near_duplicates', 'missing_callsign_rows', 'short_rows',
            'invalid_time_rows'
        ))
        if totals['input_rows'] != expected or expected != accounted:
            raise ValueError(f'分桶行数无法对账：预期={expected}，实际={dict(totals)}')
        LOG.info('分桶完成：对象=%s；统计=%s；耗时=%.1fs',folder.name,dict(totals),time.monotonic()-started)
        return dict(ok=True, bucket=folder.name, counts=dict(totals))
    except Exception:
        LOG.exception('分桶处理失败：对象=%s；已处理=%s',folder.name,dict(totals))
        return dict(ok=False, bucket=folder.name, counts=dict(totals))


def step1(day: str, source: Path, expected: int, parallelism: int, root: Path) -> None:
    started=time.monotonic()
    parent = root/'data'/'data_manual_repair'/day
    target, pending = parent/'s1', parent/'s1.pending'
    if not parent.is_dir() or target.exists() or pending.exists():
        raise FileExistsError(f'日期目录缺失、已有结果或暂存未清理：{parent}')
    parent.joinpath('s1.pending').mkdir()
    try:
        output=pending/'trajectories'
        output.mkdir()
        scratch=pending/'work'
        scratch.mkdir()
        buckets=scratch/'buckets'
        partition_input(source,buckets,parallelism,2*parallelism)
        tasks=sorted(buckets.glob('bucket=*'))
        if not tasks:
            raise ValueError('未生成可处理的数据分桶')
        totals: Counter = Counter()
        failed=[]
        ctx=mp.get_context('spawn')
        with ctx.Manager() as manager:
            queue=manager.Queue()
            listener=QueueListener(queue,*LOG.handlers,respect_handler_level=True)
            listener.start()
            try:
                with ProcessPoolExecutor(min(parallelism,len(tasks)),mp_context=ctx,initializer=init_worker,initargs=(queue,)) as pool:
                    jobs={pool.submit(process_bucket,folder,output,scratch,day):folder.name for folder in tasks}
                    for future in as_completed(jobs):
                        try:
                            result=future.result()
                            if result['ok']:
                                totals.update(result['counts'])
                            else:
                                failed.append(jobs[future])
                        except Exception:
                            failed.append(jobs[future])
                            LOG.exception('工作进程未返回完整结果：对象=%s',jobs[future])
            finally:
                listener.stop()
        skipped_rows = expected - totals['input_rows']
        if failed or totals['input_rows'] > expected or skipped_rows > max(1000, expected//1000):
            raise ValueError(f'结果未发布：失败桶={failed}；预期行={expected}；实际读入={totals["input_rows"]}；跳过坏行={skipped_rows}')
        if skipped_rows:
            LOG.warning('s1 跳过结构性坏行：%d 行（%.4f%%），原始文件存在截断/错列记录', skipped_rows, 100*skipped_rows/expected)
        if sum(1 for _ in output.glob('*.csv'))!=totals['groups']:
            raise ValueError('轨迹文件数与组数不一致')
        with (pending/'manifest.csv').open('x',encoding='utf-8',newline='') as index:
            writer=csv.writer(index)
            writer.writerow(INDEX_FIELDS)
            for folder in tasks:
                with (scratch/f'{folder.name}.manifest').open(encoding='utf-8',newline='') as part:
                    shutil.copyfileobj(part,index)
        # 只清理本次运行新建的中间文件，最终目录只保留轨迹和索引。
        shutil.rmtree(scratch)
        pending.rename(target)
        LOG.info('s1 发布成功：输入=%s；输出=%s；统计=%s；总耗时=%.1fs',source,target,dict(totals),time.monotonic()-started)
    except Exception:
        LOG.exception('s1 失败，保留暂存目录供复核：%s',pending)
        raise


STEP2_SUMMARY = (
    'file','icao','call','points','adjacent_pairs','zero_interval_pairs','positive_interval_pairs',
    'mean_interval_s','p99_interval_s','median_interval_s','max_interval_s',
    'valid_position_pairs','max_3d_distance_m','pairs_ge_10km','pairs_ge_100km',
)
STEP2_EDGES = (
    'file','rank','from_observation','to_observation','from_time','to_time','interval_s',
    'distance_3d_m','distance_horizontal_m','height_change_m',
    'from_latitude','from_longitude','from_geometric_height_m','from_barometric_height_m',
    'to_latitude','to_longitude','to_geometric_height_m','to_barometric_height_m',
)


def raw_edge_distances(
    lat: np.ndarray, lon: np.ndarray, height: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(height)
    valid &= (np.abs(lat) <= 90) & (np.abs(lon) <= 180) & ((lat != 0) | (lon != 0))
    phi, lam = np.radians(lat), np.radians(lon)
    sin_phi, cos_phi = np.sin(phi), np.cos(phi)
    # 采用原始几何高度投影至 WGS84 地心直角坐标，求相邻点的三维直线弦长。
    e2 = 6.69437999014e-3
    normal = 6378137.0 / np.sqrt(1.0 - e2*sin_phi*sin_phi)
    rho = (normal + height)*cos_phi
    xyz = (rho*np.cos(lam), rho*np.sin(lam), (normal*(1.0-e2)+height)*sin_phi)
    dist = np.hypot(np.hypot(np.diff(xyz[0]), np.diff(xyz[1])), np.diff(xyz[2]))
    arc = np.sin(np.diff(phi)*.5)**2 + cos_phi[:-1]*cos_phi[1:]*np.sin(np.diff(lam)*.5)**2
    horizontal = 12742017.6*np.arcsin(np.sqrt(np.clip(arc,0,1)))
    mask = valid[:-1]&valid[1:]
    return np.where(mask,dist,np.nan), np.where(mask,horizontal,np.nan)


def summarize_trajectory(
    source: Path, record: dict[str,str], histogram: Counter,
) -> tuple[tuple, list[tuple]]:
    fields=('时间','纬度','经度','水平高度','气压高度')
    frame = pacsv.read_csv(source,read_options=pacsv.ReadOptions(use_threads=False),
                           convert_options=pacsv.ConvertOptions(
                               include_columns=fields,column_types={k:pa.float64() if k!='时间' else pa.string() for k in fields}))
    if len(frame) != int(record['output_rows']):
        raise ValueError(f'点数与 s1 索引不符：{source}，实际={len(frame)}，预期={record["output_rows"]}')
    raw=frame['时间'].to_numpy()
    parsed=np.asarray(np.char.replace(raw.astype(str),' ', 'T',count=1))
    parsed=np.char.replace(parsed,' ','.')
    ms=parsed.astype('datetime64[ms]').astype('int64')
    gaps=np.diff(ms)
    if (ms == np.iinfo('int64').min).any() or (gaps<0).any():
        raise ValueError(f'时间戳无效或逆序：{source}')
    positive=gaps[gaps>0]
    if positive.size:
        p50,p99=np.percentile(positive,[50,99])/1000
        mean=float(np.mean(positive))/1000
        vals,counts=np.unique(positive,return_counts=True)
        histogram.update(dict(zip(vals.tolist(),counts.tolist())))
    else:
        mean=p50=p99=''
    lat,lon,height,baro=(frame[k].to_numpy() for k in fields[1:])
    dist,horiz=raw_edge_distances(lat,lon,height)
    available=np.flatnonzero(np.isfinite(dist))
    top=available
    if len(top)>5:
        cutoff=np.partition(dist[top],len(top)-5)[len(top)-5]
        higher=top[dist[top]>cutoff]
        top=np.r_[higher,top[dist[top]==cutoff][:5-len(higher)]]
    top=top[np.lexsort((top,-dist[top]))]
    maximum=round(float(dist[top[0]]),3) if len(top) else ''
    summary=(source.name,record['icao'],record['call'],len(frame),len(gaps),len(gaps)-len(positive),len(positive),
             round(mean,6) if mean!='' else '',round(p99,6) if p99!='' else '',round(p50,6) if p50!='' else '',
             float(positive.max())/1000 if positive.size else '',len(available),maximum,
             int(np.count_nonzero(dist>=10000)),int(np.count_nonzero(dist>=100000)))
    edges=[(source.name,rank,int(i)+1,int(i)+2,raw[i],raw[i+1],float(gaps[i])/1000,
            round(float(dist[i]),3),round(float(horiz[i]),3),round(float(height[i+1]-height[i]),3),
            lat[i],lon[i],height[i],baro[i],lat[i+1],lon[i+1],height[i+1],baro[i+1])
           for rank,i in enumerate(top,1)]
    return summary,edges


def summarize_step2_batch(
    batch_id: int, folder: Path, records: list[dict[str,str]],
) -> tuple[int,list[tuple],list[tuple],Counter,list[str]]:
    started=time.monotonic()
    histogram: Counter=Counter()
    summaries,edges,errors=[],[],[]
    for index,record in enumerate(records,1):
        source=folder/record['file']
        try:
            row,top=summarize_trajectory(source,record,histogram)
            summaries.append(row)
            edges.extend(top)
        except Exception:
            LOG.exception('s2 轨迹统计失败：批次=%d；批内索引=%d；输入=%s',batch_id,index,source)
            errors.append(record['file'])
    LOG.info('s2 批次处理完成：批次=%d；成功=%d/%d；失败=%d；点数=%d；耗时=%.1fs',
             batch_id,len(summaries),len(records),len(errors),sum(r[3] for r in summaries),time.monotonic()-started)
    return batch_id,summaries,edges,histogram,errors


def pooled_stats(histogram: Counter) -> tuple[int,float,float,float,float]:
    values=np.asarray(sorted(histogram),dtype=np.int64)
    counts=np.asarray([histogram[int(v)] for v in values],dtype=np.int64)
    cumulative=np.cumsum(counts)
    n=int(cumulative[-1])
    ranks=np.array([.5,.99])*(n-1)
    lo=values[np.searchsorted(cumulative,np.floor(ranks),side='right')]
    hi=values[np.searchsorted(cumulative,np.ceil(ranks),side='right')]
    p50,p99=(lo+(hi-lo)*(ranks-np.floor(ranks)))/1000
    return n,round(float(np.dot(values,counts)/n/1000),6),round(float(p50),6),round(float(p99),6),float(values[-1])/1000


def step2(day: str, parallelism: int, root: Path) -> None:
    started=time.monotonic()
    day_root=root/'data'/'data_manual_repair'/day
    source=day_root/'s1'
    output,pending=day_root/'s2',day_root/'s2.pending'
    folder=source/'trajectories'
    with (source/'manifest.csv').open(encoding='utf-8',newline='') as stream:
        records=list(csv.DictReader(stream))
    names={r['file'] for r in records}
    if not names or len(names)!=len(records) or names!={p.name for p in folder.glob('*.csv')}:
        raise ValueError('s1 索引与 CSV 文件不一致')
    if output.exists() or pending.exists():
        raise FileExistsError(f's2 输出或暂存目录已存在：{day_root}')
    pending.mkdir()
    expected=sum(int(r['output_rows']) for r in records)
    chunks=[records[i:i+80] for i in range(0,len(records),80)]
    LOG.info('s2 开始：输入=%s；输出=%s；轨迹=%d；点数=%d；进程=%d；批次=%d；保留原始高度；零间隔单列；每轨迹最大距离边最多5条；初筛不拆轨',
             source,output,len(records),expected,min(parallelism,len(chunks)),len(chunks))
    context=mp.get_context('spawn')
    histogram: Counter=Counter()
    failed,summary_rows,edge_rows=[],[],[]
    with context.Manager() as manager:
        queue=manager.Queue()
        listener=QueueListener(queue,*LOG.handlers,respect_handler_level=True)
        listener.start()
        try:
            with ProcessPoolExecutor(min(parallelism,len(chunks)),mp_context=context,
                                     initializer=init_worker,initargs=(queue,)) as pool:
                jobs={pool.submit(summarize_step2_batch,i,folder,c):i for i,c in enumerate(chunks,1)}
                for job in as_completed(jobs):
                    try:
                        i,s,e,h,errors=job.result()
                        summary_rows.extend(s)
                        edge_rows.extend(e)
                        histogram.update(h)
                        failed.extend(errors)
                    except Exception:
                        failed.append(f'批次 {jobs[job]}')
                        LOG.exception('s2 工作进程未返回完整结果：批次=%d',jobs[job])
        finally:
            listener.stop()
    points=sum(r[3] for r in summary_rows)
    positive=sum(r[6] for r in summary_rows)
    zeros=sum(r[5] for r in summary_rows)
    edges=sum(r[4] for r in summary_rows)
    if failed or points!=expected or len(summary_rows)!=len(records) or edges!=points-len(records) or sum(histogram.values())!=positive or edges!=positive+zeros:
        raise ValueError(f's2 无法对账：失败={failed[:20]}，输入点={expected}，实际点={points}，边={edges}')
    for name,columns,rows in (
        ('trajectory_summary.csv',STEP2_SUMMARY,sorted(summary_rows,key=lambda row:row[0])),
        ('top5_edges.csv',STEP2_EDGES,sorted(edge_rows,key=lambda row:(row[0],row[1]))),
    ):
        with (pending/name).open('x',encoding='utf-8',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(columns)
            writer.writerows(rows)
    means=np.asarray([r[7] for r in summary_rows if r[7]!=''],dtype=float)
    p99s=np.asarray([r[8] for r in summary_rows if r[8]!=''],dtype=float)
    with (pending/'overall.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(('scope','n','mean_s','median_s','p99_s','max_s'))
        writer.writerow(('positive_intervals',*pooled_stats(histogram)))
        histogram[0]+=zeros
        writer.writerow(('all_intervals_including_zero',*pooled_stats(histogram)))
        for scope,values in (('trajectory_interval_means',means),('trajectory_interval_p99s',p99s)):
            writer.writerow((scope,len(values),np.mean(values),np.median(values),np.percentile(values,99),np.max(values)))
    pending.rename(output)
    LOG.info('s2 发布成功：输入=%s；输出=%s；轨迹=%d；点=%d；相邻边=%d；正时间边=%d；零间隔=%d；距离边不少于10km=%d、不少于100km=%d；耗时=%.1fs',
             source,output,len(records),points,edges,positive,zeros,sum(r[13] for r in summary_rows),sum(r[14] for r in summary_rows),time.monotonic()-started)


GAP_CUT_MS = 30 * 60 * 1000
SPLIT_FIELDS = ('file','source_file','icao','call','ordinal','source_first_row','source_last_row',
                'points','first_time','last_time','preceding_gap_s')


def split_trajectory(source: Path, output: Path, row: dict[str, str]) -> list[tuple]:
    count = int(row['points'])
    stem = source.stem
    if not stem.endswith('_0'):
        raise ValueError(f's1 文件名缺少初始序号：{source.name}')
    if float(row['max_interval_s'] or 0) <= GAP_CUT_MS / 1000:
        if count >= MIN_POINTS:
            shutil.copyfile(source, output / source.name)
        return [(source.name,source.name,row['icao'],row['call'],0,1,count,count,
                 row['first_time'],row['last_time'],'')]
    table = pacsv.read_csv(source,read_options=pacsv.ReadOptions(use_threads=False),
                          convert_options=pacsv.ConvertOptions(
                              include_columns=COLS,column_types={name:pa.string() for name in COLS},
                              strings_can_be_null=False))
    if len(table) != count:
        raise ValueError(f'源文件点数与索引不符：{source.name}')
    raw = table['时间'].to_numpy()
    parsed = np.char.replace(np.char.replace(raw.astype(str),' ','T',count=1),' ','.')
    ms = parsed.astype('datetime64[ms]').astype('int64')
    gaps = np.diff(ms)
    if (ms == np.iinfo('int64').min).any() or (gaps < 0).any():
        raise ValueError(f'源文件时间无效或逆序：{source.name}')
    if gaps.max() / 1000 != float(row['max_interval_s']):
        raise ValueError(f'源文件最大间隔与初筛不符：{source.name}')
    breaks = np.r_[0,np.flatnonzero(gaps > GAP_CUT_MS)+1,count]
    manifest = []
    for ordinal,(left,right) in enumerate(zip(breaks[:-1],breaks[1:])):
        lo,hi = int(left),int(right)
        name = f'{stem[:-2]}_{ordinal}.csv'
        if hi-lo >= MIN_POINTS:
            with (output / name).open('xb') as stream:
                pacsv.write_csv(table.slice(lo,hi-lo),stream)
        manifest.append((name,source.name,row['icao'],row['call'],ordinal,lo+1,hi,hi-lo,raw[lo],raw[hi-1],
                         float(gaps[lo-1])/1000 if lo else ''))
    return manifest


def split_gap_batch(batch: int, source: Path, output: Path, records: list[dict[str,str]]) -> tuple[list[tuple],list[str]]:
    results,errors = [],[]
    started = time.monotonic()
    for row in records:
        try:
            results.extend(split_trajectory(source / row['file'],output,row))
        except Exception:
            LOG.exception('s2 切轨失败：批次=%d；输入=%s',batch,row['file'])
            errors.append(row['file'])
    LOG.info('s2 切轨批次完成：批次=%d；输入=%d；输出=%d；失败=%d；耗时=%.1fs',
             batch,len(records),len(results),len(errors),time.monotonic()-started)
    return results,errors


def split_step2_gaps(day: str, parallelism: int, root: Path) -> None:
    started = time.monotonic()
    base = root/'data'/'data_manual_repair'/day
    source,output = base/'s1'/'trajectories',base/'s2'
    with (base/'s1'/'manifest.csv').open(encoding='utf-8',newline='') as stream:
        s1 = {row['file']:row for row in csv.DictReader(stream)}
    with (output/'trajectory_summary.csv').open(encoding='utf-8',newline='') as stream:
        records = list(csv.DictReader(stream))
    names = {row['file'] for row in records}
    if not records or len(names)!=len(records) or names!=s1.keys() or names!={p.name for p in source.glob('*.csv')}:
        raise ValueError('s1 文件及索引与 s2 切前统计不一致')
    for row in records:
        prior = s1[row['file']]
        if row['points'] != prior['output_rows']:
            raise ValueError(f'切前统计点数与 s1 不符：{row["file"]}')
        row.update(first_time=prior['first_time'],last_time=prior['last_time'])
    pending,target = output/'trajectories.pending',output/'trajectories'
    index,temporary = output/'split_manifest.csv',output/'split_manifest.csv.pending'
    if any(p.exists() for p in (target,index,temporary)):
        raise FileExistsError(f's2 切轨产物已存在：{output}')
    pending.mkdir()
    chunks = [records[i:i+80] for i in range(0,len(records),80)]
    context = mp.get_context('spawn')
    workers = min(parallelism,len(chunks))
    LOG.info('s2 开始切轨：输入=%s；轨迹=%d；工作进程=%d；相邻间隔严格大于30分钟；切后最少点数=%d',
             source,len(records),workers,MIN_POINTS)
    rows,failed = [],[]
    with context.Manager() as manager:
        queue = manager.Queue()
        listener = QueueListener(queue,*LOG.handlers,respect_handler_level=True)
        listener.start()
        try:
            with ProcessPoolExecutor(workers,mp_context=context,initializer=init_worker,initargs=(queue,)) as pool:
                jobs = {pool.submit(split_gap_batch,i,source,pending,chunk):i for i,chunk in enumerate(chunks,1)}
                for job in as_completed(jobs):
                    try:
                        result,errors = job.result()
                        rows.extend(result)
                        failed.extend(errors)
                    except Exception:
                        LOG.exception('s2 切轨工作进程未返回：批次=%d',jobs[job])
                        failed.append(str(jobs[job]))
        finally:
            listener.stop()
    counts = Counter()
    for row in rows:
        counts[row[1]] += row[7]
    expected = {r['file']:int(r['points']) for r in records}
    kept = [row for row in rows if row[7] >= MIN_POINTS]
    short = [row for row in rows if row[7] < MIN_POINTS]
    files = {p.name for p in pending.glob('*.csv')}
    if failed or counts!=expected or len(files)!=len(kept) or files!={r[0] for r in kept}:
        raise ValueError(f's2 切轨验收失败：失败对象={failed[:20]}，已输出文件={len(files)}')
    with temporary.open('x',encoding='utf-8',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(SPLIT_FIELDS)
        writer.writerows(sorted(kept,key=lambda row:(row[1],row[4])))
    pending.rename(target)
    temporary.rename(index)
    cut = [row for row in rows if row[4]]
    LOG.info('s2 切轨发布成功：切前=%d；切后候选=%d；实际导出=%d；受影响原文件=%d；断点=%d；最长断档=%.3fs；保留点数=%d；短片段=%d；跳过点数=%d；输出=%s；耗时=%.1fs',
             len(records),len(rows),len(kept),len({r[1] for r in cut}),len(cut),max((r[10] for r in cut),default=0),
             sum(r[7] for r in kept),len(short),sum(r[7] for r in short),target,time.monotonic()-started)


TAXI_INTERVAL_MS = 1410
AIRPORT_RADIUS_M = 2000.0
EARTH_RADIUS_M = 6371008.8
AIRPORT_REFERENCE = None
STEP3_FIELDS = ('file','input_rows','output_rows','removed_rows','taxi_candidate_rows','airborne_evidence',
                'status')


def unit_position(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    phi,lam = np.radians(lat),np.radians(lon)
    return np.column_stack((np.cos(phi)*np.cos(lam),np.cos(phi)*np.sin(lam),np.sin(phi)))


def airport_reference(folder: Path) -> tuple:
    from scipy.spatial import cKDTree

    airports,runways = folder/'airports.csv',folder/'runways.csv'
    with airports.open(encoding='utf-8',newline='') as stream:
        entries = [row for row in csv.DictReader(stream)
                   if row['type'] in ('large_airport','medium_airport','small_airport')
                   and row['latitude_deg'] and row['longitude_deg']]
    indices = {row['id']:i for i,row in enumerate(entries)}
    positions = [(float(row['latitude_deg']),float(row['longitude_deg'])) for row in entries]
    heights = np.array([float(row['elevation_ft'])*.3048 if row['elevation_ft'] else np.nan for row in entries])
    identifiers = list(range(len(entries)))
    columns = ('le_latitude_deg','le_longitude_deg','he_latitude_deg','he_longitude_deg')
    with runways.open(encoding='utf-8',newline='') as stream:
        for row in csv.DictReader(stream):
            if row['closed']!='0' or row['airport_ref'] not in indices or not all(row[k] for k in columns):
                continue
            lat,lon,end_lat,end_lon = (float(row[k]) for k in columns)
            positions.extend((lat+w*(end_lat-lat),lon+w*((end_lon-lon+180)%360-180)) for w in np.linspace(0,1,21))
            identifiers.extend([indices[row['airport_ref']]]*21)
    LOG.info('s3 机场参考：输入=%s 和 %s；机场=%d；参考位置=%d',airports,runways,len(entries),len(positions))
    return cKDTree(unit_position(*np.asarray(positions).T)),np.asarray(identifiers),heights


def init_taxi_worker(queue: object, reference: tuple) -> None:
    global AIRPORT_REFERENCE
    init_worker(queue)
    try:
        AIRPORT_REFERENCE = reference
    except Exception:
        LOG.exception('s3 工作进程加载机场参考失败')
        raise


def taxi_candidates(t: np.ndarray, values: tuple[np.ndarray, ...]) -> np.ndarray:
    lat,lon,geo,baro,reported = values
    valid = np.isfinite(lat)&np.isfinite(lon)&(abs(lat)<=90)&(abs(lon)<=180)&((lat!=0)|(lon!=0))
    tree,airport_ids,heights = AIRPORT_REFERENCE
    potential = valid & np.isfinite(geo) & np.isfinite(baro) & (geo<=np.nanmax(heights)+120) & (reported>=0) & (reported<=35)
    idx = np.flatnonzero(potential)
    xyz = unit_position(lat,lon)
    distance,nearest = tree.query(xyz[idx])
    apt = airport_ids[nearest]
    elevation = heights[apt]
    near = distance <= 2*np.sin(AIRPORT_RADIUS_M/(2*EARTH_RADIUS_M))
    altitude_ok = np.isfinite(elevation) & ((geo[idx]==0)|(abs(geo[idx]-elevation)<=120))
    altitude_ok &= (baro[idx]==0)|(abs(baro[idx]-elevation)<=250)
    station = np.full(len(t),-1)
    station[idx[near&altitude_ok]] = apt[near&altitude_ok]
    centers = np.flatnonzero(station>=0)
    left = np.searchsorted(t,t[centers]-2000,side='right')-1
    right = np.searchsorted(t,t[centers]+2000,side='left')
    ok = (left>=0)&(right<len(t))
    centers,left,right = centers[ok],left[ok],right[ok]
    dt0,dt1 = t[centers]-t[left],t[right]-t[centers]
    v0 = np.linalg.norm(xyz[centers]-xyz[left],axis=1)*EARTH_RADIUS_M*1000/dt0
    v1 = np.linalg.norm(xyz[centers]-xyz[right],axis=1)*EARTH_RADIUS_M*1000/dt1
    motion = (dt0<=8000)&(dt1<=8000)&(v0<=35)&(v1<=35)&(np.maximum(v0,v1)>=1)
    motion &= (station[left]==station[centers])&(station[right]==station[centers])
    taxi = np.full(len(t),-1)
    taxi[centers[motion]] = station[centers[motion]]
    # 保留时间戳冲突、观测跳变、断档及其两侧，供后续修复复核。
    gaps = np.diff(t)
    d = np.linalg.norm(np.diff(xyz,axis=0),axis=1)*EARTH_RADIUS_M
    edge_break = (gaps==0)|(gaps>8000)|~valid[:-1]|~valid[1:]|(d>100+gaps*.06)
    bad = np.flatnonzero(edge_break)
    taxi[bad] = -1
    taxi[bad+1] = -1
    return taxi


def thin_taxi(t: np.ndarray, taxi: np.ndarray) -> np.ndarray:
    keep = np.ones(len(t),dtype=bool)
    cuts = np.r_[0,np.flatnonzero(taxi[1:]!=taxi[:-1])+1,len(t)]
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        if taxi[lo]<0 or hi-lo<3:
            continue
        previous = int(lo)
        for j in range(lo+1,hi-1):
            if t[j]-t[previous]<TAXI_INTERVAL_MS:
                keep[j] = False
            else:
                previous = j
    return keep


def thin_trajectory(source: Path, target: Path, count: int) -> tuple:
    frame = pacsv.read_csv(source,read_options=pacsv.ReadOptions(use_threads=False),
                          convert_options=pacsv.ConvertOptions(
                              include_columns=COLS,column_types={x:pa.string() for x in COLS},
                              strings_can_be_null=False))
    if len(frame)!=count:
        raise ValueError(f'读入点数与 s2 不符：{source}')
    numeric = [pc.cast(pc.if_else(pc.equal(frame[k],''),None,frame[k]),pa.float64()).to_numpy() for k in ('纬度','经度','水平高度','气压高度','速度')]
    raw = frame['时间'].to_numpy()
    t = np.char.replace(np.char.replace(raw.astype(str),' ','T',count=1),' ','.').astype('datetime64[ms]').astype('int64')
    if (t==np.iinfo('int64').min).any() or (np.diff(t)<0).any():
        raise ValueError(f'时间无效或逆序：{source}')
    taxi = taxi_candidates(t,tuple(numeric))
    keep = thin_taxi(t,taxi)
    airborne = bool(np.any(numeric[2]>=3000))
    removed = int((~keep).sum())
    status = 'thinned' if removed else 'no_removal'
    if count-removed < MIN_POINTS:
        removed = 0
        status = 'preserve_minimum_points'
    if removed:
        if not keep[0] or not keep[-1] or (taxi[~keep]<0).any():
            raise ValueError(f'抽稀触及非滑行点或文件端点：{source}')
        with target.open('xb') as stream:
            pacsv.write_csv(frame.filter(pa.array(keep)),stream)
    else:
        shutil.copyfile(source,target)
    return (source.name,count,count-removed,removed,int((taxi>=0).sum()),int(airborne),status)


def taxi_batch(batch: int, source: Path, target: Path, records: list[dict[str,str]]) -> tuple[list[tuple],list[str]]:
    rows,failed = [],[]
    started = time.monotonic()
    for item in records:
        name = item['file']
        try:
            rows.append(thin_trajectory(source/name,target/name,int(item['points'])))
        except Exception:
            LOG.exception('s3 轨迹处理失败：批次=%d；输入=%s',batch,name)
            failed.append(name)
    LOG.info('s3 滑行抽稀批次完成：批次=%d；成功=%d/%d；失败=%d；移除点=%d；耗时=%.1fs',
             batch,len(rows),len(records),len(failed),sum(r[3] for r in rows),time.monotonic()-started)
    return rows,failed


def step3(day: str, parallelism: int, root: Path, airport_dir: Path) -> None:
    started=time.monotonic()
    base=root/'data'/'data_manual_repair'/day
    source=base/'s2'/'trajectories'
    output,pending=base/'s3',base/'s3.pending'
    with (base/'s2'/'split_manifest.csv').open(encoding='utf-8',newline='') as stream:
        records=list(csv.DictReader(stream))
    names={r['file'] for r in records}
    if not records or len(names)!=len(records) or names!={p.name for p in source.glob('*.csv')}:
        raise ValueError('s2 文件与切轨索引不一致')
    if output.exists():
        raise FileExistsError(output)
    pending.mkdir()
    target=pending/'trajectories'
    target.mkdir()
    reference=airport_reference(airport_dir)
    batches=[records[i:i+80] for i in range(0,len(records),80)]
    workers=min(parallelism,len(batches))
    LOG.info('s3 开始：输入=%s；轨迹=%d；进程=%d；滑行最小间隔=%dms；机场范围=%.0fm；保留所有非滑行点',
             source,len(records),workers,TAXI_INTERVAL_MS,AIRPORT_RADIUS_M)
    rows,failed=[],[]
    context=mp.get_context('spawn')
    with context.Manager() as manager:
        queue=manager.Queue()
        listener=QueueListener(queue,*LOG.handlers,respect_handler_level=True)
        listener.start()
        try:
            with ProcessPoolExecutor(workers,mp_context=context,initializer=init_taxi_worker,initargs=(queue,reference)) as pool:
                jobs={pool.submit(taxi_batch,i,source,target,b):i for i,b in enumerate(batches,1)}
                for job in as_completed(jobs):
                    try:
                        batch,errors=job.result()
                        rows.extend(batch)
                        failed.extend(errors)
                    except Exception:
                        LOG.exception('s3 工作进程未返回：批次=%d',jobs[job])
                        failed.append(str(jobs[job]))
        finally:
            listener.stop()
    points,kept,removed=(sum(r[j] for r in rows) for j in (1,2,3))
    if failed or len(rows)!=len(records) or points!=sum(int(r['points']) for r in records) or points!=kept+removed or names!={p.name for p in target.glob('*.csv')}:
        raise ValueError(f's3 无法对账：失败对象={failed[:20]}，输入={points}，保留={kept}，删除={removed}')
    with (pending/'manifest.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(STEP3_FIELDS)
        writer.writerows(sorted(rows))
    pending.rename(output)
    mixed=[r for r in rows if r[3] and r[5]]
    LOG.info('s3 发布成功：输出=%s；轨迹=%d；输入点=%d；保留点=%d；移除滑行点=%d；有高空观测且抽稀的轨迹=%d；其移除点=%d；耗时=%.1fs',
             output,len(rows),points,kept,removed,len(mixed),sum(r[3] for r in mixed),time.monotonic()-started)


R = 6371008.8
REF = {}
FLOORS = {'edge_horizontal_rate': 270., 'edge_geo_rate': 25., 'edge_baro_rate': 25.,
          'horizontal': 500., 'geo': 65., 'baro': 65.}
def angular(x: np.ndarray) -> np.ndarray:
    return (x+180.)%360.-180.

def east_north(lat0: np.ndarray, lon0: np.ndarray, lat1: np.ndarray, lon1: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    return (R*np.radians(angular(lon1-lon0))*np.cos(np.radians((lat1+lat0)/2)),
            R*np.radians(lat1-lat0))

def regime(rate: np.ndarray, speed: np.ndarray) -> np.ndarray:
    return np.where(speed<35, 3, np.where(rate>2, 1, np.where(rate< -2, 2, 0)))

def limit(key: str, heights: np.ndarray, phases: np.ndarray) -> np.ndarray:
    out=np.full(len(heights),max(REF['all'][key][-1],FLOORS[key]))
    finite=np.isfinite(heights)
    layer=np.where(finite,np.floor(heights/100),0).astype(int)
    packed=layer*4+phases
    for code in np.unique(packed[finite]):
        mask=finite&(packed==code)
        band,phase=divmod(int(code),4)
        groups=(REF['phase'].get(f'{band}:{phase}',{}),REF['band'].get(str(band),{}),REF['all'])
        for group in groups:
            value=group.get(key)
            if value and (value[0]>=10000 or group is REF['all']):
                out[mask]=max(FLOORS[key],float(value[-1]))
                break
    return out

def horizontal(a: np.ndarray,b: np.ndarray) -> np.ndarray:
    return np.hypot(*east_north(a[:,0],a[:,1],b[:,0],b[:,1]))

def proposals(t: np.ndarray,x: np.ndarray,protected: np.ndarray) -> tuple[list[tuple],int]:
    if len(t)<5:return [],0
    gaps=np.diff(t)
    edge_dt=np.where((gaps>0.)&(gaps<=10.),gaps,np.nan)
    edge_pos=horizontal(x[:-1],x[1:])/edge_dt
    edge_geo=np.abs(np.diff(x[:,2]))/edge_dt
    edge_baro=np.abs(np.diff(x[:,3]))/edge_dt
    severe=(edge_pos>270.)|(edge_geo>25.)|(edge_baro>25.)
    starts=np.flatnonzero(severe)+1
    suggestions=[]
    for length in (1,2,3):
        s=starts[(starts>=2)&(starts+length+1<len(t))]
        if not len(s):continue
        left=s-1; right=s+length
        span=t[right]-t[left]
        width=np.arange(-2,length+2)
        timed=np.diff(t[s[:,None]+width],axis=1)
        stable_time=(span<=10.)&(span>0.)&(timed>0.).all(axis=1)&(timed<=10.).all(axis=1)
        # 采用锚点跨度估计工况，排除待修观测对参考阈值的影响。
        dt=np.where(stable_time,span,np.nan)
        phase=regime((x[right,2]-x[left,2])/dt,(x[left,5]+x[right,5])/2)
        height=x[left,2].copy()
        height[(height==0)&(x[left,3]==0)]=np.nan
        fraction=(t[s[:,None]+np.arange(length)]-t[left,None])/dt[:,None]
        base=x[left,None,:]+fraction[...,None]*(x[right,None,:]-x[left,None,:])
        base[:,:,1]=angular(x[left,None,1]+fraction*angular(x[right,1]-x[left,1])[:,None])
        block=x[s[:,None]+np.arange(length)]
        edges=(left,right-1)
        support=(left-1,right)
        for cols, metric, net, raw, min_dev in [
            ((0,1),'edge_horizontal_rate','horizontal',edge_pos,140.),
            ((2,),'edge_geo_rate','geo',edge_geo,45.),
            ((3,),'edge_baro_rate','baro',edge_baro,45.),
        ]:
            rate=limit(metric,height,phase)
            bound=limit(net,height,phase)
            if cols==(0,1):
                delta=horizontal(x[left],x[right])
                dev=np.hypot(*east_north(base[:,:,0],base[:,:,1],block[:,:,0],block[:,:,1]))
                valid_position=lambda y: np.isfinite(y[...,0])&np.isfinite(y[...,1])&(np.abs(y[...,0])<=90)&(np.abs(y[...,1])<=180)
                usable=valid_position(x[left])&valid_position(x[right])&valid_position(block).all(axis=1)
            else:
                col=cols[0]
                delta=np.abs(x[right,col]-x[left,col])
                dev=np.abs(block[:,:,col]-base[:,:,col])
                usable=~(((x[left,2]==0)&(x[left,3]==0))|((x[right,2]==0)&(x[right,3]==0)))
            if len(cols)==1:
                ground = protected[s[:,None]+np.arange(length)]
                usable &= ~((block[:,:,cols[0]]==0)&ground).any(axis=1)
            jump=min_dev+0.2*bound
            ok=(stable_time&np.isfinite(height)&usable&(np.minimum(raw[edges[0]],raw[edges[1]])>rate)
                &(np.maximum(raw[support[0]],raw[support[1]])<=rate)&(delta/dt<=rate)
                &(delta<=bound)&(np.min(dev,axis=1)>jump))
            for i in np.flatnonzero(ok):
                suggestions.append((int(s[i]),length,cols,base[i],metric,float(rate[i]),float(np.min(dev[i])),float(delta[i])))
    # 相同字段保留最短的可解释修复；若位置和高度同时坏，分别审计。
    fixed={}; used=set()
    for s,length,cols,base,metric,rate,dev,delta in sorted(suggestions,key=lambda v:(v[1],-v[6])):
        rows=np.arange(s,s+length)
        if any((int(i),c) in used for i in range(s-2,s+length+2) for c in cols):
            continue
        for j in rows:
            for c in cols:
                fixed[int(j),c]=(float(base[j-s,c]),metric,rate,dev,delta)
                used.add((int(j),c))
    return [(j,c,*values) for (j,c),values in fixed.items()], int(severe.sum())

STEP4_FIELDS = ('file','points','repaired_points','unresolved_points','unchanged_points',
                'latitude_changes','longitude_changes','geometric_changes','barometric_changes',
                'protected_ground_zeros','repeated_position_conflict')
STEP4_AUDIT = ('file','source_row','timestamp','field','original','repaired','rule','threshold','deviation','bridge')
REPEATED_JUMP_COUNT = 10


def init_repair_worker(queue: object, reference: dict, airports: tuple) -> None:
    global REF, AIRPORT_REFERENCE
    init_worker(queue)
    try:
        REF, AIRPORT_REFERENCE = reference, airports
    except Exception:
        LOG.exception('s4 工作进程加载修复参考失败')
        raise


def ground_zero_mask(x: np.ndarray) -> np.ndarray:
    lat,lon,geo,baro,_,speed = x.T
    valid = np.isfinite(lat)&np.isfinite(lon)&(abs(lat)<=90)&(abs(lon)<=180)&((lat!=0)|(lon!=0))
    indices = np.flatnonzero(valid&((geo==0)|(baro==0)))
    mask = np.zeros(len(x),dtype=bool)
    if not indices.size:
        return mask
    tree,ids,heights = AIRPORT_REFERENCE
    chord,index = tree.query(unit_position(lat[indices],lon[indices]))
    field = heights[ids[index]]
    near = chord <= 2*np.sin(AIRPORT_RADIUS_M/(2*EARTH_RADIUS_M))
    low = ((geo[indices]==0)|(abs(geo[indices]-field)<=120))
    low &= ((baro[indices]==0)|(abs(baro[indices]-field)<=250))
    # 双零场面报文常缺地速；有双侧空中证据的点仍交给短窗判定。
    plausible = near&low&(speed[indices]<=35)
    mask[indices[plausible]] = True
    return mask


def large_jump_mask(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    lat,lon = x[:,0],x[:,1]
    valid = np.isfinite(lat)&np.isfinite(lon)&(abs(lat)<=90)&(abs(lon)<=180)&((lat!=0)|(lon!=0))
    xyz = unit_position(lat,lon)
    chord = np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    gap = np.diff(t)
    return (gap>=0)&(gap<=10000)&valid[:-1]&valid[1:]&(chord>2*np.sin(100000/(2*EARTH_RADIUS_M)))


def repair_trajectory(source: Path, target: Path, count: int) -> tuple[tuple,list[tuple]]:
    frame = pacsv.read_csv(source,read_options=pacsv.ReadOptions(use_threads=False),
                          convert_options=pacsv.ConvertOptions(
                              include_columns=COLS,column_types={k:pa.string() for k in COLS},strings_can_be_null=False))
    if len(frame)!=count:
        raise ValueError(f'读入点数与 s3 不符：{source}')
    raw = frame['时间'].to_numpy()
    t = np.char.replace(np.char.replace(raw.astype(str),' ','T',count=1),' ','.').astype('datetime64[ms]').astype('int64')
    if (t==np.iinfo('int64').min).any() or (np.diff(t)<0).any():
        raise ValueError(f'时间无效或逆序：{source}')
    x = np.column_stack([pc.cast(pc.if_else(pc.equal(frame[k],''),None,frame[k]),pa.float64()).to_numpy()
                         for k in COLS[:6]])
    state = np.ones(len(frame),dtype=np.int8)
    audit = []
    changes = [[],[],[],[]]
    protected = ground_zero_mask(x)
    before = large_jump_mask(t,x)
    repeated = int(before.sum()) >= REPEATED_JUMP_COUNT
    if not repeated:
        fixes,_ = proposals((t-t[0])*0.001,x,protected)
        for row,col,new,metric,rate,residual,bridge in fixes:
            value = f'{new:.9f}'
            if float(value)==x[row,col]:
                continue
            audit.append((source.name,row+1,raw[row],COLS[col],frame[COLS[col]][row].as_py(),value,
                          metric,rate,residual,bridge))
            changes[col].append((row,value))
            state[row] = 0
            x[row,col] = float(value)
    remaining = np.flatnonzero(large_jump_mask(t,x))
    # 未解位置跳变不能判断哪侧出错，两端都保留原观测并标明待复核。
    state[remaining] = -1
    state[remaining+1] = -1
    invalid = ~np.isfinite(x[:,0])|~np.isfinite(x[:,1])|(abs(x[:,0])>90)|(abs(x[:,1])>180)
    invalid |= (x[:,0]==0)&(x[:,1]==0)
    state[invalid] = -1
    for col,repairs in enumerate(changes):
        if not repairs:
            continue
        repairs.sort()
        mask = np.zeros(len(frame),dtype=bool)
        indices,values = zip(*repairs)
        mask[list(indices)] = True
        array = pc.replace_with_mask(frame[COLS[col]].combine_chunks(),pa.array(mask),pa.array(values))
        frame = frame.set_column(col,COLS[col],array)
    # CSV 写入器需要显式的 state 列，原有观测字段继续按原字符串写出。
    with target.open('xb') as stream:
        pacsv.write_csv(frame.append_column('state',pa.array(state)),stream)
    fixed,bad,unchanged = (int(np.count_nonzero(state==v)) for v in (0,-1,1))
    return (source.name,count,fixed,bad,unchanged,*(len(v) for v in changes),int(protected.sum()),int(repeated)),audit


def repair_batch(batch: int, source: Path, target: Path, records: list[dict[str,str]]) -> tuple:
    rows,changes,failed = [],[],[]
    started = time.monotonic()
    for item in records:
        name=item['file']
        try:
            row,audit=repair_trajectory(source/name,target/name,int(item['output_rows']))
            rows.append(row)
            changes.extend(audit)
        except Exception:
            LOG.exception('s4 轨迹处理失败：批次=%d；输入=%s',batch,name)
            failed.append(name)
    LOG.info('s4 地理字段修复批次完成：批次=%d；成功=%d/%d；失败=%d；字段改动=%d；待复核点=%d；耗时=%.1fs',
             batch,len(rows),len(records),len(failed),len(changes),sum(r[3] for r in rows),time.monotonic()-started)
    return rows,changes,failed


def step4(day: str, parallelism: int, root: Path, airport_dir: Path, reference_path: Path) -> None:
    import json
    started=time.monotonic()
    base=root/'data'/'data_manual_repair'/day
    source=base/'s3'/'trajectories'
    output,pending=base/'s4',base/'s4.pending'
    with (base/'s3'/'manifest.csv').open(encoding='utf-8',newline='') as stream:
        records=list(csv.DictReader(stream))
    names={r['file'] for r in records}
    if not records or len(records)!=len(names) or names!={p.name for p in source.glob('*.csv')}:
        raise ValueError('s3 文件与抽稀索引不一致')
    reference=json.loads(reference_path.read_text(encoding='utf-8'))
    if reference['failed_traces']:
        raise ValueError('ADSB.lol 参考统计有失败轨迹')
    airports=airport_reference(airport_dir)
    if output.exists():
        raise FileExistsError(output)
    pending.mkdir()
    target=pending/'trajectories'
    target.mkdir()
    chunks=[records[i:i+80] for i in range(0,len(records),80)]
    workers=min(parallelism,len(chunks))
    LOG.info('s4 开始：输入=%s；输出=%s；参考=%s；轨迹=%d；进程=%d；双侧锚点至多10秒且最多修3点；反复远跳不插值',
             source,output,reference_path,len(records),workers)
    rows,changes,failed=[],[],[]
    context=mp.get_context('spawn')
    with context.Manager() as manager:
        queue=manager.Queue()
        listener=QueueListener(queue,*LOG.handlers,respect_handler_level=True)
        listener.start()
        try:
            with ProcessPoolExecutor(workers,mp_context=context,initializer=init_repair_worker,
                                     initargs=(queue,reference,airports)) as pool:
                jobs={pool.submit(repair_batch,i,source,target,c):i for i,c in enumerate(chunks,1)}
                for job in as_completed(jobs):
                    try:
                        batch,audit,errors=job.result()
                        rows.extend(batch)
                        changes.extend(audit)
                        failed.extend(errors)
                    except Exception:
                        LOG.exception('s4 工作进程未返回：批次=%d',jobs[job])
                        failed.append(str(jobs[job]))
        finally:
            listener.stop()
    totals=[sum(r[j] for r in rows) for j in range(1,len(STEP4_FIELDS))]
    if (failed or len(rows)!=len(records) or totals[0]!=sum(int(r['output_rows']) for r in records)
            or totals[0]!=sum(totals[1:4]) or len(changes)!=sum(totals[4:8]) or names!={p.name for p in target.glob('*.csv')}):
        raise ValueError(f's4 无法对账：失败对象={failed[:20]}，统计={totals}')
    for name,header,items in (('manifest.csv',STEP4_FIELDS,rows),('repair_audit.csv',STEP4_AUDIT,changes)):
        with (pending/name).open('x',encoding='utf-8',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(header)
            writer.writerows(sorted(items))
    pending.rename(output)
    LOG.info('s4 发布成功：轨迹=%d；输出=%s；统计=%s；耗时=%.1fs',
             len(rows),output,dict(zip(STEP4_FIELDS[1:],totals)),time.monotonic()-started)


SPEED_BANDS = {}
SPEED_FIELDS = ('file','points','comparable_edges','outside_before','outside_after','candidate_points',
                'speed_changes','rejected_candidates','state_minus1','state_zero','state_one')
SPEED_AUDIT = ('file','source_row','time','old_speed_mps','new_speed_mps','incoming_mps','outgoing_mps')


def init_speed_worker(queue: object, bands: dict) -> None:
    global SPEED_BANDS
    init_worker(queue)
    try:
        SPEED_BANDS = bands
    except Exception:
        LOG.exception('s5 速度参考装载失败')
        raise


def edge_speed_bounds(geo: np.ndarray, baro: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    ground_points = (geo==0)&(baro==0)&(reference<20)
    ground = ground_points[:-1]&ground_points[1:]
    bands = np.floor((geo[:-1]+geo[1:])/200)
    bands[ground] = -9999
    valid = np.isfinite(bands)&(ground|((geo[:-1]!=0)&(geo[1:]!=0)))
    low,high = np.full(len(bands),np.nan),np.full(len(bands),np.nan)
    for band in np.unique(bands[valid]):
        if int(band) in SPEED_BANDS:
            select = valid&(bands==band)
            low[select],high[select] = SPEED_BANDS[int(band)]
    return low,high


def speed_anchors(t: np.ndarray, lat: np.ndarray, lon: np.ndarray, valid: np.ndarray) -> tuple:
    xyz = unit_position(lat,lon)
    left = np.searchsorted(t,t-2000,side='right')-1
    right = np.searchsorted(t,t+2000,side='left')
    candidates = np.flatnonzero(valid&(left>=0)&(right<len(t)))
    l,r = left[candidates],right[candidates]
    dt0,dt1 = t[candidates]-t[l],t[r]-t[candidates]
    blocked_prefix = np.r_[0,np.cumsum(~valid)]
    ok = (dt0<=8000)&(dt1<=8000)&(blocked_prefix[r+1]==blocked_prefix[l])
    i,l,r = candidates[ok],l[ok],r[ok]
    incoming,outgoing = np.full(len(t),np.nan),np.full(len(t),np.nan)
    for target,neighbor in ((incoming,l),(outgoing,r)):
        chord = np.linalg.norm(xyz[i]-xyz[neighbor],axis=1)
        target[i] = 2*EARTH_RADIUS_M*np.arcsin(np.clip(chord*.5,0,1))*1000/abs(t[i]-t[neighbor])
    ref = (incoming+outgoing)*.5
    trusted = (ref>=2)&(ref<=350)&(abs(incoming-outgoing)<=np.maximum(5,.25*ref))
    return np.where(trusted,ref,np.nan),incoming,outgoing


def displacement_residual(speed: np.ndarray, dt: np.ndarray, observed: np.ndarray) -> np.ndarray:
    expected = (speed[:-1]+speed[1:])*.5*dt
    return 1-observed/np.where(expected>0,expected,np.nan)


def guard_speed_updates(old: np.ndarray, proposed: np.ndarray, dt: np.ndarray, usable: np.ndarray,
                        spatial: np.ndarray, horizontal: np.ndarray) -> np.ndarray:
    before_s = displacement_residual(old,dt,spatial)
    before_h = displacement_residual(old,dt,horizontal)
    old_step = np.abs(np.diff(old))
    for check_residual,passes in ((True,3),(False,4)):
        for _ in range(passes):
            jump = np.abs(np.diff(proposed))
            reject = (dt<=1)&(jump>=10)&(jump>50*dt)&(jump>old_step+5)
            if check_residual:
                reject |= (usable
                           &(abs(displacement_residual(proposed,dt,spatial))>abs(before_s)+.03)
                           &(abs(displacement_residual(proposed,dt,horizontal))>abs(before_h)+.05))
            bad = np.flatnonzero(reject)
            if not bad.size:
                break
            proposed[bad] = old[bad]
            proposed[bad+1] = old[bad+1]
    jump = np.abs(np.diff(proposed))
    if ((dt<=1)&(jump>=10)&(jump>50*dt)&(jump>old_step+5)).any():
        return old.copy()
    return proposed


def speed_plan(t: np.ndarray, x: tuple[np.ndarray,...], state: np.ndarray) -> tuple:
    lat,lon,geo,baro,speed = x
    valid = (state!=-1)&np.isfinite(lat)&np.isfinite(lon)
    valid &= (abs(lat)<=90)&(abs(lon)<=180)&((lat!=0)|(lon!=0))
    spatial,horizontal = raw_edge_distances(lat,lon,geo)
    ref,incoming,outgoing = speed_anchors(t,lat,lon,valid)
    low,high = edge_speed_bounds(geo,baro,ref)
    dt = np.diff(t)*.001
    old = displacement_residual(speed,dt,spatial)
    old_horizontal = displacement_residual(speed,dt,horizontal)
    usable = (dt>=.4)&(dt<=15)&valid[:-1]&valid[1:]&np.isfinite(old)&np.isfinite(low)
    usable &= (speed[:-1]>=0)&(speed[1:]>=0)
    outside = usable&((old<low)|(old>high))
    report = (speed[:-1]+speed[1:])*.5
    mismatch = outside&(abs(old_horizontal)>.15)&(abs(report-horizontal/np.where(dt>0,dt,np.nan))>6)
    touched = np.r_[mismatch,False]|np.r_[False,mismatch]
    candidate = touched&valid&np.isfinite(ref)&(speed>=0)&(abs(speed-ref)>=np.maximum(7,.18*ref))
    proposed = speed.copy()
    if candidate.any():
        proposed[candidate] = np.round(ref[candidate],9)
        proposed = guard_speed_updates(speed,proposed,dt,usable,spatial,horizontal)
    new = displacement_residual(proposed,dt,spatial)
    outside_after = usable&((new<low)|(new>high))
    return proposed,incoming,outgoing,tuple(int(mask.sum()) for mask in (usable,outside,outside_after,candidate))


def fix_speed_file(source: Path, target: Path, points: int) -> tuple:
    fields = (*COLS,'state')
    frame = pacsv.read_csv(source,read_options=pacsv.ReadOptions(use_threads=False),
                          convert_options=pacsv.ConvertOptions(include_columns=fields,
                              column_types={k:pa.string() for k in fields},strings_can_be_null=False))
    if len(frame)!=points:
        raise ValueError(f'点数与 s4 不符：{source}')
    raw = frame['时间'].to_numpy()
    t = np.char.replace(np.char.replace(raw.astype(str),' ','T',count=1),' ','.').astype('datetime64[ms]').astype('int64')
    if (t==np.iinfo('int64').min).any() or (np.diff(t)<0).any():
        raise ValueError(f'时间无效或逆序：{source}')
    state = pc.cast(frame['state'],pa.int8()).to_numpy().copy()
    if not np.isin(state,[-1,0,1]).all():
        raise ValueError(f's4 状态值不合法：{source}')
    x = tuple(pc.cast(pc.if_else(pc.equal(frame[k],''),None,frame[k]),pa.float64()).to_numpy()
              for k in ('纬度','经度','水平高度','气压高度','速度'))
    proposed,incoming,outgoing,counts = speed_plan(t,x,state)
    changed = np.flatnonzero(np.isfinite(proposed)&(proposed!=x[-1]))
    if (state[changed]==-1).any():
        raise ValueError(f'速度更新触及待复核点：{source}')
    values = [f'{proposed[i]:.9f}' for i in changed]
    if len(changed):
        mask = np.zeros(len(frame),dtype=bool)
        mask[changed] = True
        array=pc.replace_with_mask(frame['速度'].combine_chunks(),pa.array(mask),pa.array(values))
        frame=frame.set_column(frame.schema.get_field_index('速度'),'速度',array)
        state[changed]=0
        frame=frame.set_column(frame.schema.get_field_index('state'),'state',pa.array(state))
        with target.open('xb') as stream:
            pacsv.write_csv(frame,stream)
    else:
        shutil.copyfile(source,target)
    audit=[(source.name,int(i)+1,raw[i],x[-1][i],v,incoming[i],outgoing[i]) for i,v in zip(changed,values)]
    return (source.name,points,*counts,len(changed),counts[-1]-len(changed),
            *(int((state==s).sum()) for s in (-1,0,1))),audit


def speed_batch(batch: int, source: Path, output: Path, records: list[dict[str,str]]) -> tuple:
    rows,audit,failed = [],[],[]
    started=time.monotonic()
    for record in records:
        file=record['file']
        try:
            row,entries=fix_speed_file(source/file,output/file,int(record['points']))
            rows.append(row)
            audit.extend(entries)
        except Exception:
            LOG.exception('s5 修速失败：批次=%d；输入=%s',batch,file)
            failed.append(file)
    LOG.info('s5 批次完成：批次=%d；成功=%d/%d；实际修速=%d；失败=%d；耗时=%.1fs',
             batch,len(rows),len(records),len(audit),len(failed),time.monotonic()-started)
    return rows,audit,failed


def step5(day: str, parallelism: int, root: Path, speed_reference: Path) -> None:
    import json
    started=time.monotonic()
    base=root/'data'/'data_manual_repair'/day
    source=base/'s4'/'trajectories'
    output,pending=base/'s5',base/'s5.pending'
    direct={int(k):tuple(v['bounds']) for k,v in json.loads(speed_reference.read_text(encoding='utf-8')).items()
            if k=='-9999' or v['n']>=10000}
    if -9999 not in direct or len(direct)<2:
        raise ValueError('速度参考缺少地面或空中高度层')
    bands=direct.copy()
    heights=sorted(direct.keys()-{-9999})
    for band in range(heights[0]-3,heights[-1]+4):
        nearest=min(heights,key=lambda v:abs(v-band))
        if band not in bands and abs(nearest-band)<=3:
            bands[band]=direct[nearest]
    with (base/'s4'/'manifest.csv').open(encoding='utf-8',newline='') as stream:
        records=list(csv.DictReader(stream))
    names={r['file'] for r in records}
    if not records or len(names)!=len(records) or names!={p.name for p in source.glob('*.csv')}:
        raise ValueError('s4 轨迹与索引不一致')
    if output.exists():
        raise FileExistsError(output)
    pending.mkdir()
    target=pending/'trajectories'
    target.mkdir()
    batches=[records[i:i+80] for i in range(0,len(records),80)]
    workers=min(parallelism,len(batches))
    LOG.info('s5 开始：输入=%s；输出=%s；参考=%s；轨迹=%d；并发=%d；速度单位=m/s；双侧位移窗口=2至8秒',
             source,output,speed_reference,len(records),workers)
    rows,failed=[],[]
    audited=0
    context=mp.get_context('spawn')
    with (pending/'speed_audit.csv').open('x',encoding='utf-8',newline='') as stream, context.Manager() as manager:
        journal=csv.writer(stream)
        journal.writerow(SPEED_AUDIT)
        queue=manager.Queue()
        listener=QueueListener(queue,*LOG.handlers,respect_handler_level=True)
        listener.start()
        try:
            with ProcessPoolExecutor(workers,mp_context=context,initializer=init_speed_worker,
                                     initargs=(queue,bands)) as pool:
                jobs={pool.submit(speed_batch,i,source,target,batch):i for i,batch in enumerate(batches,1)}
                for job in as_completed(jobs):
                    try:
                        results,audit,errors=job.result()
                        rows.extend(results)
                        failed.extend(errors)
                        journal.writerows(audit)
                        audited+=len(audit)
                    except Exception:
                        LOG.exception('s5 工作进程未返回：批次=%d',jobs[job])
                        failed.append(str(jobs[job]))
        finally:
            listener.stop()
    totals={k:sum(r[i] for r in rows) for i,k in enumerate(SPEED_FIELDS) if i}
    if (failed or len(rows)!=len(records) or names!={p.name for p in target.glob('*.csv')}
            or totals['points']!=sum(int(r['points']) for r in records)
            or totals['points']!=sum(totals[k] for k in ('state_minus1','state_zero','state_one'))
            or totals['state_minus1']!=sum(int(r['unresolved_points']) for r in records)
            or audited!=totals['speed_changes']):
        raise ValueError(f's5 对账失败：错误对象={failed[:20]}；统计={totals}')
    with (pending/'manifest.csv').open('x',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(SPEED_FIELDS)
        writer.writerows(sorted(rows))
    pending.rename(output)
    LOG.info('s5 发布成功：输出=%s；轨迹=%d；修速轨迹=%d；统计=%s；耗时=%.1fs',
             output,len(rows),sum(r[6]>0 for r in rows),totals,time.monotonic()-started)


CONTINUITY_FIELDS = (
    'file','points','zero_time_pairs','invalid_position_points','state_minus1_points',
    'max_gap_s','gaps_gt_30min','max_horizontal_m','max_3d_m',
    'zero_time_horizontal_ge_100m','short_horizontal_ge_100km','short_unflagged_ge_100km',
    'horizontal_speed_screen','horizontal_speed_screen_unflagged','vertical_rate_screen',
    'dual_altitude_zero_transitions','max_horizontal_from_row','max_horizontal_to_row','max_horizontal_gap_s',
    'max_horizontal_from_time','max_horizontal_to_time',
)


def check_continuity(source: Path, expected: dict[str,str]) -> tuple:
    fields = ('纬度','经度','水平高度','气压高度','时间','state')
    types = {name:pa.float64() for name in fields[:4]}
    types.update({'时间':pa.string(),'state':pa.int8()})
    table = pacsv.read_csv(source,read_options=pacsv.ReadOptions(use_threads=False),
                          convert_options=pacsv.ConvertOptions(include_columns=fields,column_types=types))
    if len(table)!=int(expected['points']):
        raise ValueError(f's5 点数与索引不符：{source}')
    raw = table['时间'].to_numpy()
    t = np.char.replace(np.char.replace(raw.astype(str),' ','T',count=1),' ','.').astype('datetime64[ms]').astype('int64')
    dt = np.diff(t)*.001
    state = table['state'].to_numpy()
    if (dt<0).any() or (t==np.iinfo('int64').min).any() or not np.isin(state,[-1,0,1]).all():
        raise ValueError(f'时间戳或状态无效：{source}')
    marked = state==-1
    if int(marked.sum())!=int(expected['state_minus1']):
        raise ValueError(f's5 状态与索引不符：{source}')
    lat,lon,geo,baro = (table[name].to_numpy() for name in fields[:4])
    ok = np.isfinite(lat)&np.isfinite(lon)&(abs(lat)<=90)&(abs(lon)<=180)&((lat!=0)|(lon!=0))
    spatial,_ = raw_edge_distances(lat,lon,geo)
    xyz = unit_position(lat,lon)
    chord = np.linalg.norm(np.diff(xyz,axis=0),axis=1)
    h = np.where(ok[:-1]&ok[1:], 2*EARTH_RADIUS_M*np.arcsin(np.clip(chord/2,0,1)),np.nan)
    finite = np.isfinite(h)
    possible = (dt>=.4)&(dt<=10)&finite
    too_fast = possible&(h>=100)&(h>350*dt)
    unmarked = ~marked[:-1]&~marked[1:]
    far = (dt<=10)&(h>=100000)
    vertical = np.zeros(len(dt),dtype=bool)
    for height in (geo,baro):
        d = abs(np.diff(height))
        valid = (height[:-1]!=0)&(height[1:]!=0)&np.isfinite(d)
        vertical |= (dt>=.4)&(dt<=10)&valid&(d>=100)&(d>100*dt)
    zero = (geo==0)&(baro==0)
    zero_change = (dt<=10)&(zero[:-1]!=zero[1:])
    edge = ()
    if finite.any():
        j = int(np.nanargmax(h))
        edge = (float(h[j]),j+1,j+2,float(dt[j]),str(raw[j]),str(raw[j+1]))
    else:
        edge = ('','','','','','')
    return (source.name,len(table),int((dt==0).sum()),int((~ok).sum()),int(marked.sum()),
            float(dt.max()),int((dt>1800).sum()),edge[0],float(np.nanmax(spatial)) if np.isfinite(spatial).any() else '',
            int(((dt==0)&(h>=100)).sum()),int(far.sum()),int((far&unmarked).sum()),
            int(too_fast.sum()),int((too_fast&unmarked).sum()),int(vertical.sum()),int(zero_change.sum()),*edge[1:])


def continuity_batch(batch: int, source: Path, records: list[dict[str,str]]) -> tuple:
    rows,failed = [],[]
    started = time.monotonic()
    for record in records:
        name = record['file']
        try:
            rows.append(check_continuity(source/name,record))
        except Exception:
            LOG.exception('连续性审计失败：批次=%d；输入=%s',batch,name)
            failed.append(name)
    LOG.info('连续性审计批次完成：批次=%d；成功=%d/%d；失败=%d；百公里短跳=%d；耗时=%.1fs',
             batch,len(rows),len(records),len(failed),sum(r[10] for r in rows),time.monotonic()-started)
    return rows,failed


def audit_continuity(day: str, parallelism: int, root: Path) -> None:
    started = time.monotonic()
    base = root/'data'/'data_manual_repair'/day/'s5'
    source,report = base/'trajectories',base/'continuity_audit.csv'
    if report.exists():
        raise FileExistsError(report)
    with (base/'manifest.csv').open(encoding='utf-8',newline='') as stream:
        records = list(csv.DictReader(stream))
    names = {r['file'] for r in records}
    if not records or len(names)!=len(records) or names!={p.name for p in source.glob('*.csv')}:
        raise ValueError('s5 文件与索引不一致')
    batch = [records[i:i+80] for i in range(0,len(records),80)]
    workers = min(parallelism,len(batch))
    LOG.info('开始连续性审计：输入=%s；轨迹=%d；进程=%d；短跳阈值=10秒内水平至少100公里；速度筛查=0.4至10秒且水平位移至少100米和反推速度超过350m/s',
             source,len(records),workers)
    rows,failed = [],[]
    ctx = mp.get_context('spawn')
    with ctx.Manager() as manager:
        queue = manager.Queue()
        listener = QueueListener(queue,*LOG.handlers,respect_handler_level=True)
        listener.start()
        try:
            with ProcessPoolExecutor(workers,mp_context=ctx,initializer=init_worker,initargs=(queue,)) as pool:
                jobs = {pool.submit(continuity_batch,i,source,part):i for i,part in enumerate(batch,1)}
                for job in as_completed(jobs):
                    try:
                        result,errors = job.result()
                        rows.extend(result)
                        failed.extend(errors)
                    except Exception:
                        LOG.exception('连续性审计未返回：批次=%d',jobs[job])
                        failed.append(str(jobs[job]))
        finally:
            listener.stop()
    if failed or len(rows)!=len(records) or sum(r[1] for r in rows)!=sum(int(r['points']) for r in records):
        raise ValueError(f'连续性审计无法对账：失败对象={failed[:20]}；已检查轨迹={len(rows)}')
    sums = {CONTINUITY_FIELDS[i]:(sum(r[i] for r in rows),sum(r[i]>0 for r in rows))
            for i in (2,3,4,6,9,10,11,12,13,14,15)}
    temp = report.with_suffix('.csv.pending')
    with temp.open('x',encoding='utf-8',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(CONTINUITY_FIELDS)
        writer.writerows(sorted(rows))
    temp.rename(report)
    LOG.info('连续性审计完成：轨迹=%d；点=%d；统计各项(记录数或边数,涉及轨迹数)=%s；输出=%s；耗时=%.1fs',
             len(rows),sum(r[1] for r in rows),sums,report,time.monotonic()-started)


STEP6_FIELDS = ('file','input_points','output_points','dropped_points','resolved_times','repaired_points',
                'state_minus1','state_zero','state_one','same_time_conflicts_before','same_time_conflicts_after',
                'far_before','far_after','high_speed_screen_after','nonzero_vertical_screen_after',
                'zero_height_transition_after','retained_due_to_minimum')
STEP6_AUDIT = ('file','s5_row','time','action','field','old','new','retained_s5_row')
def main() -> None:
    parser=argparse.ArgumentParser(description='轨迹手工整理，支持 s1 至 s5')
    parser.add_argument('day',help='数据日标记，例如 m21')
    parser.add_argument('source',type=Path,nargs='?',help='未经修复的原始日 CSV')
    parser.add_argument('--expected-rows',type=int)
    parser.add_argument('--step',type=int,choices=(1,2,3,4,5),default=1)
    parser.add_argument('--split-gaps',action='store_true',help='基于现有 s2 初筛切开超过30分钟的断档')
    parser.add_argument('--airport-dir',type=Path,help='s3 的机场和跑道 CSV 目录')
    parser.add_argument('--height-reference',type=Path,help='s4 使用的 ADSB.lol 多字段参考 JSON')
    parser.add_argument('--speed-reference',type=Path,help='s5 使用的 ADSB.lol 位移速度参考 JSON')
    parser.add_argument('--audit-continuity',action='store_true',help='逐条只读检查 s5 布局中的轨迹')
    parser.add_argument('--workers',type=int,default=12)
    parser.add_argument('--console',action='store_true')
    args=parser.parse_args()
    root=PathUtils.get_project_root()
    _, log_path=setup_project_logging(project_root=root,name=LOG.name,console=args.console)
    try:
        if not DAY_PATTERN.fullmatch(args.day) or args.workers<1:
            raise ValueError('日期、预期行数或工作进程参数不合法')
        Env.load()
        visible=getattr(os, 'process_cpu_count', os.cpu_count)() or 1
        budget=min(Env.data_process_workers(),visible)
        workers=min(args.workers,budget)
        if args.audit_continuity:
            if args.step != 5 or args.split_gaps or any(v is not None for v in (args.source,args.expected_rows,args.airport_dir,args.height_reference,args.speed_reference)):
                raise ValueError('--audit-continuity 只需日期和 --step 5')
            audit_continuity(args.day,workers,root)
            return
        if args.step == 5:
            if any(value is not None for value in (args.source,args.expected_rows,args.airport_dir,args.height_reference)) or args.split_gaps or args.speed_reference is None:
                raise ValueError('s5 直接读取 s4，需指定 --speed-reference')
            step5(args.day,workers,root,args.speed_reference.resolve(strict=True))
            return
        if args.speed_reference is not None:
            raise ValueError('--speed-reference 需要配合 --step 5')
        if args.step == 4:
            if args.source is not None or args.expected_rows is not None or args.split_gaps or args.airport_dir is None or args.height_reference is None:
                raise ValueError('s4 直接读取 s3，需指定 --airport-dir 与 --height-reference')
            step4(args.day,workers,root,args.airport_dir.resolve(strict=True),args.height_reference.resolve(strict=True))
            return
        if args.height_reference is not None:
            raise ValueError('--height-reference 需要配合 --step 4')
        if args.step == 3:
            if args.source is not None or args.expected_rows is not None or args.split_gaps or args.airport_dir is None:
                raise ValueError('s3 直接读取 s2，需指定 --airport-dir')
            step3(args.day,workers,root,args.airport_dir.resolve(strict=True))
            return
        if args.airport_dir is not None:
            raise ValueError('--airport-dir 需要配合 --step 3')
        if args.step == 2:
            if args.source is not None or args.expected_rows is not None:
                raise ValueError('s2 直接通过日期读取 s1，不接受源文件或预期行参数')
            if args.split_gaps:
                split_step2_gaps(args.day,workers,root)
            else:
                step2(args.day,workers,root)
            return
        if args.split_gaps:
            raise ValueError('--split-gaps 需要配合 --step 2')
        if args.source is None or args.expected_rows is None or args.expected_rows < 1:
            raise ValueError('s1 必须提供源文件和正数预期行数')
        source=args.source.resolve(strict=True)
        with source.open(encoding='utf-8-sig',newline='') as stream:
            if tuple(next(csv.reader(stream))) != COLS:
                raise ValueError(f'源文件表头不匹配：{source}')
        LOG.info('s1 启动：日期=%s；原始输入=%s；日志=%s；可见CPU=%d；总配额=%d；实际并发=%d；每进程读取线程=1；去重后最少点数=%d；同时间戳容差=%s',
                 args.day,source,log_path,visible,budget,workers,MIN_POINTS,TOL)
        step1(args.day,source,args.expected_rows,workers,root)
    except Exception:
        LOG.exception('人工整理本阶段退出')
        raise SystemExit(1)


if __name__=='__main__':
    main()
