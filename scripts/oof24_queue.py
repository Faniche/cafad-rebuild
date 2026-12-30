"""oof24_queue.py | 2026-12-24 | 验证集逐步选优后运行七天主实验、外部验证和五项消融 | Codex."""
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import mean, stdev

import pandas as pd

from oof24_stage import Candidate, ROOT, WORK, LOG, SEEDS, guarded_json
from oof24_report import export_results
from src.app.artifacts import write_json


def ranking(rows: list[dict]) -> tuple[float, float, float, float]:
    """正常验证航班的 5% 预算为约束。先轨迹召回，再片段召回、低误报和低跨种子波动。"""
    if not rows or any(r['flight']['far'] > .05 for r in rows):
        raise ValueError('验证结果缺失或超出航班误报预算')
    recall = [r['flight']['recall'] for r in rows]
    return (mean(recall), mean(r['segment']['recall'] for r in rows),
            -mean(r['flight']['far'] for r in rows), -stdev(recall) if len(rows) > 1 else 0.)


def tune(batch, plan: dict) -> tuple[Candidate, list[Candidate]]:
    incumbent = Candidate()
    seeds = plan['selection_seeds']
    all_runs, records = [], []
    for i, step in enumerate(plan['stages'], 1):
        configs = [incumbent, *(replace(incumbent, **a) for a in step['alternatives'])]
        trials = {c: [replace(c, seed=s) for s in seeds] for c in configs}
        runs = [c for group in trials.values() for c in group]
        LOG.info('选参阶段 %d %s，当前=%s，候选=%s，种子=%s', i, step['name'], incumbent.key,
                 [c.key for c in configs], seeds)
        vals = batch(runs, test=False)
        # 验证真值必须覆盖同一批次的航班和片段，不能用漏评分带来的分母变化选优。
        if len({tuple((v[l]['tp']+v[l]['fn'], v[l]['fp']+v[l]['tn']) for l in ('flight', 'segment'))
                for v in vals.values()}) != 1:
            raise ValueError(f'验证分母发生变化：{step}')
        ranks = {c: ranking([vals[r.key] for r in group]) for c, group in trials.items()}
        winner = max(configs, key=ranks.get)
        guarded_json(WORK / f'choice_{i}.json', dict(stage=step, seeds=seeds, origin=incumbent.key,
                     ranks={k.key: list(v) for k, v in ranks.items()}, winner=winner.key))
        for c, group in trials.items():
            for r in group:
                row = vals[r.key]
                records.append(dict(stage=i, parameter=step['name'], selected=c == winner, **asdict(r),
                                    key=r.key, source=row['source'], threshold=row['threshold'],
                                    **{f'{l}_{k}': v for l in ('flight','segment') for k, v in row[l].items()}))
        pd.DataFrame(records).to_csv(WORK / 'sensitivity_val.csv', index=False)
        LOG.info('验证选优完成 %s，胜出=%s，指标=%s', step['name'], winner.key, ranks[winner])
        incumbent = winner
        all_runs.extend(runs)
    guarded_json(WORK / 'winner.json', asdict(incumbent))
    return incumbent, list(dict.fromkeys(all_runs))


def run(batch, cross_days) -> None:
    plan = json.loads((ROOT / 'configs/oof24_plan.json').read_text('utf-8'))
    guarded_json(WORK / 'protocol.json', plan)
    if not (Candidate(width=16).root / 'validation.json').is_file():
        raise RuntimeError('首组尚未通过校准验收，请先检查首组正式日志')
    winner, sweep = tune(batch, plan)
    main = [replace(winner, seed=s) for s in SEEDS]
    scores = batch(main, test=False)
    selected = max(main, key=lambda c: ranking([scores[c.key]]))
    guarded_json(WORK / 'source21.json', dict(model=asdict(selected), selected_by='val_flight_far_05',
                                           validation={c.key: scores[c.key] for c in main}))
    LOG.info('锁定参数及跨日模型，5 月 21 日源模型=%s', selected.key)

    # 锁定后才读测试指标。所有候选均保留，控制组与主结果都引用同一份正式清单。
    def complete(name, runs):
        LOG.info('进入 %s，配置数=%d', name, len(runs))
        batch(runs, test=True)
        export_results(WORK, name, runs)
        guarded_json(WORK / f'{name}_complete.json', dict(runs=[c.key for c in runs]))
        LOG.info('已完成 %s，配置数=%d', name, len(runs))

    # 主实验额外种子仅进入主表与配对消融，避免选参胜者和其他候选的重复次数不同。
    complete('sensitivity', sweep)
    days = [replace(winner, data=f'm{d}', seed=42) for d in range(22, 28)]
    complete('daily', main + days)
    cross_days([selected, *days])
    guarded_json(WORK / 'cross_complete.json', dict(pairs=42, sources=[c.key for c in [selected, *days]]))
    complete('resplit', [winner, *(replace(winner, data=f'split{s}') for s in SEEDS[1:])])
    complete('icao', [replace(winner, data='icao')])
    # 最后再训练五项消融，直接复用逐日主实验中已评估的五个同种子对照。
    ablated = [replace(c, component=name) for name in plan['components'] for c in main]
    complete('ablation', main + ablated)
    write_json(WORK / 'complete.json', dict(parameters=asdict(winner), source21=selected.key))
    LOG.info('全部正式实验已结束')
