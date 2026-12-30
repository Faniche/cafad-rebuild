"""trajectory_repair_model.py, 2026-12-07, 整段轨迹修复实验，Codex。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from collections import deque
import csv
import datetime as dt
import gzip
import json
import logging
from logging.handlers import QueueHandler, QueueListener
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LOG = logging.getLogger(__name__)
FIELDS = ('纬度', '经度', '水平高度', '气压高度', '速度', '航向', '航向')
GROUPS = ('position', 'geometric_altitude', 'barometric_altitude', 'speed', 'track')
CHANNELS = np.array([0, 0, 1, 2, 3, 4, 4])
SCALE = np.array([120, 120, 40, 40, 15, .25, .25], np.float32)


def number(value: object) -> float:
    try:
        v = float(value)
        return v if np.isfinite(v) else np.nan
    except (ValueError, TypeError):
        return np.nan


def project(data: np.ndarray) -> tuple[np.ndarray, float]:
    """将经纬度和角度转换为局部米坐标及圆周向量。"""
    lat, lon, geo, baro, speed, heading = data.T
    factor = max(.03, float(np.cos(np.deg2rad(np.nanmedian(lat))))) * 111195
    lon = np.rad2deg(np.unwrap(np.deg2rad(np.where(np.isfinite(lon), lon, np.nanmedian(lon)))))
    angle = np.deg2rad(heading)
    values = np.column_stack((lat * 111195, lon * factor, geo, baro, speed, np.sin(angle), np.cos(angle)))
    values[~np.isfinite(data[:, 1]), 1] = np.nan
    return values, factor


def context(t: np.ndarray, x: np.ndarray, ground: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """以时间戳两侧为锚，用整段轨迹提供上下文。"""
    n = len(t)
    left = np.maximum(np.searchsorted(t, t, side='left') - 1, 0)
    right = np.minimum(np.searchsorted(t, t, side='right'), n - 1)
    dl = t - t[left]
    dr = t[right] - t
    a = (dl / np.maximum(dl + dr, 1e-6))[:, None]
    pair = (dl > 0) & (dr > 0)
    base = (1 - a) * x[left] + a * x[right]
    base[~pair] = np.nan
    valid = np.isfinite(x) & np.isfinite(base)
    collision = np.searchsorted(t, t, side='right') - np.searchsorted(t, t)
    residual = np.nan_to_num(np.where(valid, (x - base) / SCALE, 0)).clip(-100, 100)
    trend = np.nan_to_num((x[right] - x[left]) / SCALE).clip(-30, 30)
    span = np.log1p(np.column_stack((dl, dr))).clip(0, 10)
    feature = np.column_stack((residual, valid, trend, span, ground, collision > 1,
                              np.nan_to_num(x[:, 2:5] / [10000, 10000, 250]).clip(-3, 4)))
    return feature.astype(np.float32), base, valid


def decode(reference: dict) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    rows = []
    breaks = [0]
    last = None
    for p in reference.get('trace', []):
        if len(p) < 7:
            continue
        ts = number(p[0])
        lat, lon = number(p[1]), number(p[2])
        if not np.isfinite(ts + lat + lon) or abs(lat) > 90 or abs(lon) > 180 or (p[6] & 1):
            continue
        if last is not None and ts <= last:
            continue
        if last is not None and (ts - last > 90 or p[6] & 2):
            breaks.append(len(rows))
        last = ts
        ground = p[3] == 'ground'
        baro = number(None if ground or p[6] & 8 else p[3])
        geo = number(p[10]) if len(p) > 10 else np.nan
        if not np.isfinite(geo) and p[6] & 8:
            geo = number(p[3])
        rows.append((ts, lat, lon, geo * .3048, baro * .3048,
                     number(p[4]) * .514444, number(None if ground else p[5]), ground))
    result = []
    for lo, hi in zip(breaks, breaks[1:] + [len(rows)]):
        if 24 <= hi - lo <= 3072:
            arr = np.array(rows[lo:hi])
            x, _ = project(arr[:, 1:7])
            result.append((arr[:, 0], x, arr[:, -1]))
    return result


def prepare_trace(name, key, payload):
    try:
        samples = decode(json.loads(gzip.decompress(payload) if payload.startswith(b'\x1f\x8b') else payload))
        rng = np.random.default_rng(np.random.SeedSequence([42, key]))
        return name, [synthesize(sample, rng) for sample in samples], None
    except (ValueError, TypeError, IndexError, OSError) as exc:
        return name, [], f'{type(exc).__name__}: {exc}'


def read_archive(parts, workers):
    sets = [[], [], []]
    points = [0, 0, 0]
    aircraft = [set(), set(), set()]
    files = errors = 0

    def collect(future, split):
        nonlocal errors
        name, samples, error = future.result()
        if error is not None:
            errors += 1
            LOG.warning('归档轨迹解析失败：条目=%s；原因=%s', name, error)
        if samples:
            aircraft[split].add(name)
            sets[split].extend(samples)
            points[split] += sum(len(sample[0]) for sample in samples)

    LOG.info('开始扫描完整归档：分卷=%s；预计算进程=%d；最大在途任务=%d',parts,workers,2*workers)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        with subprocess.Popen(['cat', *map(str, parts)], stdout=subprocess.PIPE) as proc:
            pending = deque()
            with tarfile.open(fileobj=proc.stdout, mode='r|*') as tar:
                for entry in tar:
                    basename = entry.name.rsplit('/', 1)[-1]
                    hex_id = basename.removeprefix('trace_full_').split('.')[0]
                    if not entry.isfile() or not basename.startswith('trace_full_') or len(hex_id) != 6:
                        continue
                    try:
                        key = (int(hex_id, 16) * 2654435761) & 0xffffffff
                    except ValueError:
                        continue
                    member = tar.extractfile(entry)
                    if member is None:
                        raise OSError(f'归档条目不可读：{entry.name}')
                    slot = key // 7 % 10
                    split = 0 if slot < 8 else slot - 7
                    pending.append((pool.submit(prepare_trace, hex_id, key, member.read()), split))
                    files += 1
                    if len(pending) >= 2*workers:
                        collect(*pending.popleft())
                    if files % 5000 == 0:
                        LOG.info('全量归档进度：轨迹文件=%d；各分区片段=%s；失败=%d',files,list(map(len,sets)),errors)
            while pending:
                collect(*pending.popleft())
            while proc.stdout.read(1024 * 1024):
                pass
            if proc.wait():
                raise RuntimeError('读取归档分卷失败')
    if not all(sets) or any(aircraft[i] & aircraft[j] for i,j in ((0,1),(0,2),(1,2))):
        raise ValueError('归档分区为空或 ICAO 跨分区')
    LOG.info('归档验收：轨迹文件=%d；解析失败=%d；ICAO=%s；整段=%s；组批点数=%s',
             files,errors,list(map(len,aircraft)),list(map(len,sets)),points)
    return [sorted(subset,key=lambda sample: len(sample[0])) for subset in sets]


def synthesize(sample: tuple[np.ndarray, np.ndarray, np.ndarray], rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    t, x, ground = sample
    n = len(t)
    noisy = x.copy()
    labels = np.zeros((n, len(GROUPS)), dtype=bool)
    for group in range(len(GROUPS)):
        cols = np.flatnonzero(CHANNELS == group)
        available = np.flatnonzero(np.isfinite(x[:, cols]).all(1) & (np.arange(n) >= 2) & (np.arange(n) < n - 2))
        if not len(available):
            continue
        start = rng.choice(available)
        width = int(rng.choice((1, 1, 1, 2, 3, 5)))
        idx = np.intersect1d(np.arange(start, start + width), available)
        noise = rng.uniform(1.5, 15, len(cols)) * rng.choice((-1, 1), len(cols))
        if group == 4:
            angle = np.arctan2(noisy[idx, 5], noisy[idx, 6]) + rng.uniform(.25, 2.8) * rng.choice((-1, 1))
            noisy[idx, 5] = np.sin(angle)
            noisy[idx, 6] = np.cos(angle)
        else:
            noisy[np.ix_(idx, cols)] += SCALE[cols] * noise
        labels[idx, group] = True
    if n > 30:
        j = int(rng.integers(2, n - 2))
        candidate = x[j].copy()
        candidate[:2] += rng.uniform(100, 5000, 2) * rng.choice((-1, 1), 2)
        loc = j if rng.random() < .5 else j + 1
        t, noisy, x, ground, labels = (np.insert(arr, loc, val, axis=0) for arr, val in
                                      ((t, t[j]), (noisy, candidate), (x, x[j]), (ground, ground[j]),
                                       (labels, np.array([True, False, False, False, False]))))
    feat, base, valid = context(t, noisy, ground)
    targets = (x - base) / SCALE
    overlap = np.isfinite(targets) & valid
    return feat, labels, np.nan_to_num(targets).clip(-100, 100).astype(np.float32), overlap


class RepairModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(28, 48)
        self.layers = nn.ModuleList(nn.Conv1d(48, 48, 3, padding=d, dilation=d) for d in (1, 2, 4, 8, 16, 32))
        self.head = nn.Linear(96, 12)

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.project(features).transpose(1, 2)
        mask = mask[:, None]
        for layer in self.layers:
            h = (h + F.gelu(layer(h * mask))) * mask
        pooled = (h.sum(2) / mask.sum(2).clamp_min(1)).unsqueeze(2).expand_as(h)
        return self.head(torch.cat((h, pooled), dim=1).transpose(1, 2))


def host_batch(samples: list[tuple[np.ndarray, ...]]) -> tuple[torch.Tensor, ...]:
    count = len(samples)
    size = max(len(s[0]) for s in samples)
    arrays = [np.zeros((count, size, s.shape[1]), dtype=s.dtype) for s in samples[0]]
    mask = np.zeros((count, size), dtype=bool)
    for i, sample in enumerate(samples):
        mask[i, :len(sample[0])] = True
        for out, source in zip(arrays, sample):
            out[i, :len(source)] = source
    return tuple(torch.from_numpy(a) for a in [*arrays, mask])


def batch(samples, device):
    return tuple(a.to(device) for a in host_batch(samples))


def train_batches(samples, starts, device, executor):
    def prepare(i):
        return tuple(t.pin_memory() if device.type == 'cuda' else t for t in host_batch(samples[i:i+24]))
    iterator = iter(starts)
    future = executor.submit(prepare, next(iterator))
    for index in iterator:
        tensors = future.result()
        future = executor.submit(prepare, index)
        yield tuple(a.to(device, non_blocking=device.type == 'cuda') for a in tensors)
    yield tuple(a.to(device, non_blocking=device.type == 'cuda') for a in future.result())


@torch.inference_mode()
def score(model: RepairModel, dataset: list, device: torch.device) -> tuple[np.ndarray, ...]:
    pred, label, estimates, target, eligible = [], [], [], [], []
    for i in range(0, len(dataset), 16):
        f, y, truth, valid, mask = batch(dataset[i:i + 16], device)
        result = model(f, mask)[mask].cpu().numpy()
        pred.append(result[:, :5])
        estimates.append(result[:, 5:])
        label.append(y[mask].cpu().numpy())
        target.append(truth[mask].cpu().numpy())
        eligible.append(valid[mask].cpu().numpy())
    return tuple(np.concatenate(s) for s in (pred, label, estimates, target, eligible))


def train(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(42)
    torch.manual_seed(42)
    device = torch.device(args.device)
    torch.set_float32_matmul_precision('high')
    workers = args.workers
    LOG.info('修复训练配置：全量归档；epochs=%d；batch=24；device=%s；seed=42；workers=%d；精度=FP32',
             args.epochs,device,workers)
    sets = read_archive([Path(part) for part in args.parts], workers)
    train_set, val_set, test_set = sets
    model = RepairModel().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    mapping = torch.as_tensor(CHANNELS, device=device)
    with ThreadPoolExecutor(max_workers=1) as executor:
        for epoch in range(args.epochs):
            started = time.monotonic()
            model.train()
            totals = torch.zeros(3, device=device)
            starts = rng.permutation(np.arange(0, len(train_set), 24))
            for f, y, truth, valid, mask in train_batches(train_set, starts, device, executor):
                out = model(f, mask)
                cls = F.binary_cross_entropy_with_logits(out[..., :5], y.float(), reduction='none')
                cls = (cls * torch.where(y, 10., 1.) * mask[..., None]).sum() / (mask.sum() * 5)
                weight = valid * torch.where(y[..., mapping], 4., .1)
                reg = (F.smooth_l1_loss(out[..., 5:], truth, reduction='none') * weight).sum() / weight.sum().clamp_min(1)
                loss = cls + .25 * reg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
                opt.step()
                totals += torch.stack((loss.detach(), cls.detach(), reg.detach()))
            LOG.info('整段训练；epoch=%d/%d；轨迹=%d；批次=%d；总/判别/重建损失=%s；耗时=%.1fs',
                     epoch + 1, args.epochs, len(train_set), len(starts), (totals / len(starts)).tolist(), time.monotonic() - started)
    model.eval()
    p, y, *_ = score(model, val_set, device)
    thresholds = [float(np.quantile(p[~y[:, g], g], .9995)) for g in range(len(GROUPS))]
    p, y, estimates, target, eligible = score(model, test_set, device)
    stats = {}
    for g, name in enumerate(GROUPS):
        alarms = p[:, g] > thresholds[g]
        m = eligible & (CHANNELS == g) & (y[:, g] & alarms)[:, None]
        stats[name] = dict(threshold=thresholds[g], positives=int(y[:, g].sum()),
                           tp=int((alarms & y[:, g]).sum()), fp=int((alarms & ~y[:, g]).sum()),
                           negatives=int((~y[:, g]).sum()),
                           model_mae_normalized=float(np.mean(np.abs((estimates - target)[m]))) if m.any() else None,
                           interpolation_mae_normalized=float(np.mean(np.abs(target[m]))) if m.any() else None)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict(), 'thresholds': thresholds}, args.output / 'model.pt')
    meta = dict(epochs=args.epochs, sequences=list(map(len, sets)), points=[sum(len(s[0]) for s in subset) for subset in sets], test=stats)
    (args.output / 'evaluation.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    LOG.info('留出集结果=%s；权重=%s', json.dumps(meta), args.output / 'model.pt')


def read_csv(path: Path) -> tuple[list[str], list[dict], np.ndarray, np.ndarray, np.ndarray]:
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        headers = list(reader.fieldnames or [])
        rows = list(reader)
    if not rows:
        raise ValueError(f'轨迹无记录 {path}')
    parsed = []
    for index, row in enumerate(rows, 2):
        value = row['时间'].strip()
        try:
            if value.count(' ') == 2:
                parsed.append(dt.datetime.strptime(value, '%Y-%m-%d %H:%M:%S %f'))
            elif '/' in value:
                parsed.append(dt.datetime.strptime(value, '%Y/%m/%d %H:%M:%S' if value.count(':') == 2 else '%Y/%m/%d %H:%M'))
            else:
                parsed.append(dt.datetime.fromisoformat(value))
        except ValueError as exc:
            raise ValueError(f'时间格式无法解析 {path}:{index} {value!r}') from exc
    time_ms = np.array(parsed, dtype='datetime64[ms]').astype(np.int64)
    idx = np.argsort(time_ms, kind='stable')
    time_ms = time_ms[idx]
    t = (time_ms - time_ms[0]) / 1000
    rows = [rows[i] for i in idx]
    values = np.array([[number(r[k]) for k in (*FIELDS[:5], FIELDS[-1])] for r in rows])
    return headers, rows, t, values, idx


def load_model(path: Path, device: torch.device) -> tuple[RepairModel, np.ndarray]:
    saved = torch.load(path, map_location=device, weights_only=True)
    model = RepairModel().to(device).eval()
    model.load_state_dict(saved['model'])
    return model, np.array(saved['thresholds'])


def reconstruct_runs(times: np.ndarray, x: np.ndarray, ground: np.ndarray,
                     suspects: np.ndarray, inherited: np.ndarray,
                     window_seconds: float) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """用可疑段两侧各三条观测验证接缝，再按真实时间重建。"""
    repaired = x.copy()
    accepted = np.zeros_like(suspects)
    reasons: dict[str, int] = {}
    excluded = suspects.any(axis=1) | inherited
    for group in range(len(GROUPS)):
        cols = np.flatnonzero(CHANNELS == group)
        edges = np.flatnonzero(np.diff(np.r_[False, suspects[:, group], False]))
        for first, end in zip(edges[::2], edges[1::2]):
            lo, hi = first - 3, end + 3
            reason = 'missing_trusted_anchors'
            if lo >= 0 and hi <= len(times):
                anchors = np.r_[lo:first, end:hi]
                span = times[end] - times[first - 1]
                dt = np.diff(times[lo:hi])
                trusted = (not excluded[anchors].any() and np.isfinite(x[np.ix_(anchors, cols)]).all()
                           and np.all(dt >= .1) and times[hi - 1] - times[lo] <= window_seconds
                           and np.all(ground[lo:hi] == ground[first]))
                if trusted:
                    values = x[np.ix_(np.arange(lo, hi), cols)].copy()
                    a = (times[first:end] - times[first - 1]) / span
                    if group == 4:
                        heading = np.unwrap(np.arctan2(values[:, 0], values[:, 1]))
                        heading[3:-3] = (1 - a) * heading[2] + a * heading[-3]
                        values[3:-3] = np.column_stack((np.sin(heading[3:-3]), np.cos(heading[3:-3])))
                        rates = np.abs(np.diff(heading) / dt)
                        plausible = np.all(rates <= 20)
                    else:
                        values[3:-3] = (1 - a[:, None]) * values[2] + a[:, None] * values[-3]
                        rates = np.diff(values, axis=0) / dt[:, None]
                        if group == 0:
                            speed_limit = 65 if ground[first] else 350
                            plausible = (np.all(np.linalg.norm(rates, axis=1) <= speed_limit)
                                         and np.linalg.norm(rates[2] - rates[:2].mean(axis=0)) <= 35
                                         and np.linalg.norm(rates[-3] - rates[-2:].mean(axis=0)) <= 35)
                        elif group == 3:
                            positions = repaired[lo:hi, :2]
                            motion = np.linalg.norm(np.diff(positions, axis=0), axis=1) / dt
                            anchor_motion = np.r_[motion[:2], motion[-2:]]
                            anchor_speed = (values[:-1, 0] + values[1:, 0]) * .5
                            anchor_speed = np.r_[anchor_speed[:2], anchor_speed[-2:]]
                            plausible = (not (suspects[lo:hi, 0] & ~accepted[lo:hi, 0]).any()
                                         and np.isfinite(motion).all()
                                         and np.all(np.abs(anchor_motion - anchor_speed) <= np.maximum(8, .25 * anchor_motion)))
                            point_motion = .5 * (motion[2:-3] + motion[3:-2])
                            values[3:-3, 0] = point_motion
                            plausible &= (np.all((values >= 0) & (values <= 350))
                                          and np.all(np.abs(np.diff(values[:, 0]) / dt) <= 12))
                        else:
                            plausible = (np.all((values >= -500) & (values <= 16000))
                                         and np.all(np.abs(rates) <= 40)
                                         and abs(rates[2, 0] - rates[:2, 0].mean()) <= 15
                                         and abs(rates[-3, 0] - rates[-2:, 0].mean()) <= 15)
                    reason = 'kinematic_check_failed'
                    if plausible:
                        repaired[np.ix_(np.arange(first, end), cols)] = values[3:-3]
                        accepted[first:end, group] = True
                        reason = 'reconstructed'
            key = f'{GROUPS[group]}:{reason}'
            reasons[key] = reasons.get(key, 0) + 1
    return repaired, accepted, reasons


@torch.inference_mode()
def repair_trajectory(source: Path, folder: Path, model: RepairModel, threshold: np.ndarray,
                      device: torch.device, ground_track: bool, min_suspect_run: int, window_seconds: float) -> dict[str, int]:
    started = time.monotonic()
    headers, rows, t, raw, source_rows = read_csv(source)
    folder.mkdir(parents=True, exist_ok=True)
    cuts = np.r_[0, np.flatnonzero(np.diff(t) > 1800) + 1, len(t)]
    manifest = []
    for segment, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
        obs = raw[lo:hi]
        x, factor = project(obs)
        times = t[lo:hi]
        ground = (np.nan_to_num(obs[:, 2], nan=-999) == 0) & (obs[:, 4] <= 45)
        feat, base, valid = context(times, x, ground)
        output = model(torch.from_numpy(feat[None]).to(device), torch.ones((1, len(obs)), dtype=torch.bool, device=device))[0].cpu().numpy()
        scores = output[:, :5]
        alarms = ~(scores <= threshold)
        advisory = alarms[:, 4].copy() if not ground_track else np.zeros(len(obs), dtype=bool)
        if not ground_track:
            alarms[:, 4] = False
        states = np.ones(len(obs), dtype=int)
        invalid = (~np.isfinite(obs[:, :2]).all(1) | (np.abs(obs[:, 0]) > 90) | (np.abs(obs[:, 1]) > 180))
        hard_jump = np.zeros(len(obs), dtype=bool)
        severe_edges = np.flatnonzero((np.diff(times) <= 10) & (np.linalg.norm(np.diff(x[:, :2], axis=0), axis=1) >= 100_000))
        hard_jump[severe_edges] = True
        hard_jump[severe_edges + 1] = True
        states[invalid] = -1
        states[~np.isfinite(output).all(1)] = -1
        left = np.maximum(np.searchsorted(times, times, side='left') - 1, 0)
        right = np.minimum(np.searchsorted(times, times, side='right'), len(times) - 1)
        reliable_anchors = ~invalid[left] & ~invalid[right]
        speed = obs[:, 4]
        lower = np.minimum(speed[left], speed[right])
        upper = np.maximum(speed[left], speed[right])
        tolerance = np.maximum(5, .15 * base[:, 4])
        dl, dr = times - times[left], times[right] - times
        reference_ok = reliable_anchors & ~invalid & ~hard_jump & (lower >= 0) & (upper <= 350)
        reference_ok &= (upper - lower <= tolerance) & (dl >= .4) & (dl <= 10) & (dr >= .4) & (dr <= 10)
        force_speed = reference_ok & (~np.isfinite(speed) | (speed < lower - tolerance) | (speed > upper + tolerance))
        inherited = np.array([number(row.get('state', 1)) not in (0, 1) for row in rows[lo:hi]])
        suspects = alarms.copy()
        suspects[:, 0] |= invalid | hard_jump
        suspects[:, 3] |= force_speed
        same_time = np.diff(times) == 0
        duplicate_time = np.r_[same_time, False] | np.r_[False, same_time]
        failed_score = ~np.isfinite(output).all(axis=1) | duplicate_time
        reconstructed, accepted, decisions = reconstruct_runs(
            times, x, ground, suspects, inherited | failed_score, window_seconds)
        field_group = dict(zip(FIELDS, (GROUPS[index] for index in CHANNELS)))
        pending = []
        field_count = dict.fromkeys(GROUPS, 0)
        newly_suspect = kept = replaced = 0
        with (folder / f'{source.stem}_seg{segment}.csv').open('w', encoding='utf-8', newline='') as f, \
                (folder / f'audit_seg{segment}.jsonl').open('w', encoding='utf-8') as audit:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(headers + ['state'])))
            writer.writeheader()
            for j, original in enumerate(rows[lo:hi]):
                row = original.copy()
                old = number(original.get('state', 1))
                previous_state = int(old) if old in (-1, 0, 1) else -1
                is_suspect = failed_score[j] or (inherited[j] and not suspects[j].any())
                is_suspect |= bool((suspects[j] & ~accepted[j]).any())
                changed = {}
                flagged = [GROUPS[g] for g in np.flatnonzero(suspects[j])]
                advisory_track = bool(advisory[j] and scores[j, 4] > threshold[4])
                for g in np.flatnonzero(accepted[j]):
                    cols = np.flatnonzero(CHANNELS == g)
                    values = reconstructed[j, cols]
                    if g == 0:
                        values = [values[0] / 111195, ((values[1] / factor + 180) % 360) - 180]
                    elif g == 4:
                        values = [np.rad2deg(np.arctan2(*values)) % 360]
                    for key, val in zip(dict.fromkeys(FIELDS[c] for c in cols), values):
                        row[key] = format(val, '.10g')
                        changed[key] = [original[key], row[key]]
                state = -1 if is_suspect else (0 if changed or previous_state == 0 else 1)
                row['state'] = state
                states[j] = state
                pending.append((row, previous_state, changed, flagged, advisory_track))
            boundaries = np.flatnonzero(np.diff(np.r_[False, states == -1, False]))
            run_lengths = boundaries[1::2] - boundaries[::2]
            short_lengths = run_lengths[run_lengths < min_suspect_run]
            short_counts = np.bincount(short_lengths, minlength=min_suspect_run)
            for j, (row, previous_state, changed, flagged, advisory_track) in enumerate(pending):
                state = int(states[j])
                writer.writerow(row)
                kept += int(not changed and state != -1)
                replaced += int(bool(changed))
                newly_suspect += int(previous_state != -1 and state == -1)
                for group in {field_group[field] for field in changed}:
                    field_count[group] += 1
                if changed or flagged or advisory_track or states[j] != previous_state or hard_jump[j]:
                    audit.write(json.dumps(dict(source_csv_line=int(source_rows[lo + j]) + 2,
                                                row=int(lo + j), timestamp=row['时间'], state=state,
                                                forced_speed=bool(force_speed[j] and accepted[j, 3]), hard_jump=bool(hard_jump[j]),
                                                unverified_track_alert=advisory_track,
                                                flagged=flagged, changes=changed),
                                           ensure_ascii=False) + '\n')
        info = dict(segment=segment, first_row=int(lo), end_row_exclusive=int(hi),
                    preceding_gap_s=float(t[lo] - t[lo - 1]) if lo else None,
                    suspect=int((states < 0).sum()), newly_suspect=newly_suspect,
                    short_suspect_runs=int(len(short_lengths)), short_suspect_points=int(short_lengths.sum()),
                    forced_speed=int((force_speed & accepted[:, 3]).sum()),
                    rebuild_window_seconds=window_seconds, rebuild_decisions=decisions,
                    **{f"suspect_runs_len_{n}": int(short_counts[n]) for n in range(1, min_suspect_run)},
                    min_suspect_run=min_suspect_run,
                    kept=kept, replaced=replaced, changed_by_field=field_count,
                    hard_jump_edges=len(severe_edges), duplicate_timestamp_points=int(duplicate_time.sum()))
        manifest.append(info)
        LOG.info('整段修复；输入=%s；设备=%s；结果=%s；输出=%s；累计耗时=%.3fs',
                 source, device, info, folder, time.monotonic() - started)
    (folder / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return {
        'points': len(rows), 'segments': len(manifest),
        **{key: sum(info[key] for info in manifest) for key in
           ('suspect', 'newly_suspect', 'replaced', 'kept', 'hard_jump_edges', 'short_suspect_runs', 'short_suspect_points', 'forced_speed')},
        **{key: sum(info[key] for info in manifest)
           for key in (f'suspect_runs_len_{n}' for n in range(1, min_suspect_run))},
    }


def repair(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    model, threshold = load_model(args.output / 'model.pt', device)
    repair_trajectory(args.input, args.output / 'repaired_first_ms' / args.input.stem,
                      model, threshold, device, args.ground_track, args.min_suspect_run, args.rebuild_window_seconds)


WORKER_MODEL = None


def start_repair_worker(messages: mp.Queue, devices: mp.Queue, checkpoint: Path) -> None:
    global WORKER_MODEL
    root = logging.getLogger()
    root.handlers = [QueueHandler(messages)]
    root.setLevel(logging.INFO)
    device = None
    try:
        torch.set_num_threads(1)
        device = torch.device(devices.get(timeout=10))
        model, threshold = load_model(checkpoint, device)
        WORKER_MODEL = (model, threshold, device)
        LOG.info('整段修复工作进程就绪；设备=%s；模型=%s；Torch 线程=1', device, checkpoint)
    except Exception:
        LOG.exception('整段修复工作进程初始化失败；设备=%s；模型=%s', device, checkpoint)


def repair_file(index: int, total: int, source: Path, destination: Path, ground_track: bool, min_suspect_run: int, window_seconds: float) -> dict[str, int] | None:
    try:
        if WORKER_MODEL is None:
            raise RuntimeError('工作进程未成功加载修复模型')
        model, threshold, device = WORKER_MODEL
        LOG.debug('开始修复；序号=%d/%d；输入=%s；设备=%s', index, total, source, device)
        with tempfile.TemporaryDirectory(dir=destination, prefix='.repair-') as directory:
            staged = Path(directory) / source.stem
            result = repair_trajectory(source, staged, model, threshold, device, ground_track, min_suspect_run, window_seconds)
            staged.rename(destination / source.stem)
        return result
    except Exception:
        LOG.exception('单条轨迹修复失败；序号=%d/%d；输入=%s；输出=%s', index, total, source, destination)
        return None


def repair_directory(args: argparse.Namespace) -> None:
    paths = sorted(args.input.glob('*.csv'), key=lambda path: -path.stat().st_size)
    if not paths:
        raise ValueError(f'未找到轨迹 CSV：{args.input}')
    devices = [device.strip() for device in args.devices.split(',') if device.strip()]
    if not devices or args.workers_per_device < 1:
        raise ValueError('必须指定设备，且每台设备的工作进程数须大于 0')
    available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    workers = min(len(paths), len(devices) * args.workers_per_device, max(1, int(available * .8)))
    args.destination.mkdir(parents=True, exist_ok=False)
    context = mp.get_context('spawn')
    totals = dict.fromkeys(('points', 'segments', 'suspect', 'newly_suspect', 'kept', 'replaced', 'hard_jump_edges', 'short_suspect_runs', 'short_suspect_points', 'forced_speed'), 0)
    totals.update(dict.fromkeys((f'suspect_runs_len_{n}' for n in range(1, args.min_suspect_run)), 0))
    failed = []
    started = time.monotonic()
    LOG.info('全量修复开始；输入=%s；轨迹=%d；模型=%s；输出=%s；CPU=%d；使用上限=80%%；设备=%s；进程=%d',
             args.input, len(paths), args.output / 'model.pt', args.destination, available, devices, workers)
    messages = context.Queue()
    device_queue = context.Queue()
    for i in range(workers):
        device_queue.put(devices[i % len(devices)])
    listener = QueueListener(messages, *logging.getLogger().handlers, respect_handler_level=True)
    listener.start()
    try:
        with ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=start_repair_worker,
                                 initargs=(messages, device_queue, args.output / 'model.pt')) as pool:
            futures = {pool.submit(repair_file, i, len(paths), path, args.destination, args.ground_track, args.min_suspect_run, args.rebuild_window_seconds): path
                       for i, path in enumerate(paths, 1)}
            for completed, future in enumerate(as_completed(futures), 1):
                try:
                    result = future.result()
                except Exception:
                    LOG.exception('工作进程退出或任务未返回；输入=%s', futures[future])
                    result = None
                if result is None:
                    failed.append(futures[future].name)
                else:
                    for key, value in result.items():
                        totals[key] += value
                if completed % 128 == 0 or completed == len(paths):
                    LOG.info('全量修复进度；完成=%d/%d；成功=%d；失败=%d；输出点=%d；耗时=%.1fs',
                             completed, len(paths), completed - len(failed), len(failed), totals['points'],
                             time.monotonic() - started)
    finally:
        listener.stop()
        messages.close()
        device_queue.close()
    summary = dict(input=str(args.input), checkpoint=str(args.output / 'model.pt'), tracks=len(paths),
                   succeeded=len(paths) - len(failed), failed=failed, workers=workers,
                   min_suspect_run=args.min_suspect_run, elapsed_s=time.monotonic() - started,
                   **totals)
    (args.destination / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    LOG.info('全量修复结束；结果=%s', json.dumps(summary, ensure_ascii=False))
    if failed:
        raise RuntimeError(f'全量修复部分完成，有 {len(failed)} 条失败，详见 summary.json')


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--log-dir', required=True, type=Path)
    p.add_argument('--device', default='cuda:0')
    commands = p.add_subparsers(dest='command', required=True)
    fit = commands.add_parser('train')
    fit.add_argument('--epochs', type=int, default=6)
    fit.add_argument('--workers', type=int, required=True)
    fit.add_argument('parts', nargs='+')
    apply = commands.add_parser('repair')
    apply.add_argument('input', type=Path)
    apply.add_argument('--ground-track', action='store_true')
    full = commands.add_parser('repair-directory')
    full.add_argument('input', type=Path)
    full.add_argument('--destination', required=True, type=Path)
    full.add_argument('--devices', required=True)
    full.add_argument('--workers-per-device', type=int, default=1)
    full.add_argument('--ground-track', action='store_true')
    for command in (apply, full):
        command.add_argument('--min-suspect-run', type=int, default=5)
        command.add_argument('--rebuild-window-seconds', type=float, default=30)
    args = p.parse_args()
    if getattr(args, 'min_suspect_run', 2) < 2:
        p.error('--min-suspect-run >= 2')
    if not 0 < getattr(args, 'rebuild_window_seconds', 30) < float('inf'):
        p.error('--rebuild-window-seconds must be finite and positive')
    args.log_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.log_dir / f"run-{dt.datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}.log"
    logging.basicConfig(filename=log_path, encoding='utf-8', level=logging.INFO,
                        datefmt='%Y-%m-%d %H:%M:%S%z',
                        format='%(asctime)s %(filename)s:%(lineno)d %(levelname)s pid=%(process)d tid=%(thread)d %(message)s')
    try:
        {'train': train, 'repair': repair, 'repair-directory': repair_directory}[args.command](args)
    except Exception:
        LOG.exception('阶段=%s；输入=%s；运行失败；输出目录=%s', args.command, getattr(args, 'input', getattr(args, 'parts', None)), args.output)
        raise


if __name__ == '__main__':
    main()
