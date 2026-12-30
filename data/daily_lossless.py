"""Lossless streaming codec for the 9-field daily ADS-B CSV. CPython 3.10+.

    python daily_lossless.py pack adsbrawdata_0521.csv 0521.adsc
    python daily_lossless.py unpack 0521.adsc restored_0521.csv

ADSC01 is a custom format. Keep this script with the compressed files.
Use a local filesystem supporting hard links. Existing files are never replaced.
The block checksum protects data integrity. Only unpack trusted archives.
"""
import argparse
import hashlib
import io
import lzma
import math
import os
import tempfile
import struct
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

MAGIC = b'ADSC01\r\n'
LENGTH = struct.Struct('<I')
STREAMS = 19
FRAME = struct.Struct('<II32s')
SCALE = 1 << 17


def put(s, x):
    z = x * 2 if x >= 0 else -2*x-1
    while z >= 128:
        s.append(128 | (z & 127))
        z >>= 7
    s.append(z)


def get(s):
    z = shift = 0
    while True:
        b = next(s)
        z |= (b & 127) << shift
        if b < 128:
            return (z >> 1) ^ -(z & 1)
        shift += 7


def grid_text(n, d):
    return repr(n * (90.0 / d) / SCALE).encode()


def longitude_zone(lat):
    if abs(lat) >= 87.0:
        return 1
    return int(math.tau / math.acos(1 - (1 - math.cos(math.pi/30)) /
                                     math.cos(math.radians(lat))**2))


def position(v, latitude, guess):
    try:
        value = float(v)
        if abs(value) <= 180:
            for d in ((60, 59) if latitude else (guess, guess-1, guess+1)):
                if 1 <= d <= 60:
                    n = round(value * (SCALE/90) * d)
                    if grid_text(n, d) == v:
                        return n, d
    except (ValueError, OverflowError):
        pass
    return 0, 0


def predict(n, d, new_d):
    return (n*new_d + d//2)//d


# Fixed-point arctan avoids dependence on a particular platform's libm.
@lru_cache(131072)
def angle_num(a, b):
    unit = 1 << 96
    pi = 248902613312231085230521944622
    a, b = abs(a), abs(b)
    if a > b:
        return pi//2 - angle_num(b, a)
    if 2*a > b:
        return pi//4 - angle_num(b-a, b+a)
    x = a*unit//b
    sq = x*x//unit
    total = 0
    k = 1
    while x:
        v = x//k
        total += v if k % 4 == 1 else -v
        x = x*sq//unit
        k += 2
    return total


@lru_cache(131072)
def velocity_text(u, v):
    if u:
        a = angle_num(abs(v), abs(u)) / (1 << 96)
        angle = (90.0 if u > 0 else 270.0) - math.copysign(a, u*v)*180/3.141592653
    else:
        angle = 180.0 if v < 0 else 0.0
    speed = math.sqrt(u*u + v*v)*1.852/3.6
    return repr(angle).encode(), repr(speed).encode()


@lru_cache(131072)
def velocity(h, s):
    try:
        r = math.radians(float(h))
        speed = float(s) * 3600/1852
        if 0 <= speed < 4096:
            u, v = round(math.sin(r)*speed), round(math.cos(r)*speed)
            if velocity_text(u, v) == (h, s):
                return u, v
    except (ValueError, OverflowError):
        pass
    return None


@lru_cache(16384)
def alt_text(n, mode):
    x = (n * 25 * 0.3048) if mode == 0 else n*7.62
    if mode >= 2:
        x = math.nextafter(n*25*0.3048, math.inf if mode == 2 else -math.inf)
    return repr(x).encode()


@lru_cache(16384)
def altitude(raw):
    try:
        n = round(float(raw)/7.62)
        for mode in range(4):
            if alt_text(n, mode) == raw:
                return n, mode
    except (ValueError, OverflowError):
        pass
    return None


def encode_group(rows, out):
    prev = [None]*7
    last = [(0, 1), (0, 1)]
    u = v = 0
    zone = 0
    heights = [0, 0]
    for row in rows:
        flags = 0
        if row[0] != prev[0] or row[1] != prev[1]:
            flags |= 1
            n, d = position(row[0], True, 60)
            y, e = position(row[1], False, zone + d - 60)
            if not e and d:
                zone = longitude_zone(float(row[0]))
                y, e = position(row[1], False, zone + d - 60)
            for i, (num, den) in enumerate(((n, d), (y, e))):
                code = (den + 61 - d) if i and den else den
                out[5+i].append(code | (128 if num % 4 else 0))
                if den:
                    p = predict(*last[i],den)
                    put(out[7+i], num - p if num%4 else num//4 - (p+2)//4)
                    last[i] = num, den
                else:
                    out[15].extend(row[i]+b'\n')
        for i in (0,1):
            if row[i+2] != prev[i+2]:
                flags |= 2 << i
                height = altitude(row[i+2])
                if height is None:
                    out[16].append(4)
                    out[15].extend(row[i+2]+b'\n')
                else:
                    n, mode = height
                    out[16].append(mode)
                    put(out[9+i], n-heights[i])
                    heights[i] = n
        if row[6] != prev[6]:
            flags |= 16
            out[11].extend(row[6]+b'\n')
        if row[4] != prev[4] or row[5] != prev[5]:
            flags |= 8
            pair = velocity(row[4], row[5])
            if pair is None:
                flags |= 32
                out[15].extend(row[4]+b'\n'+row[5]+b'\n')
            else:
                put(out[12], pair[0]-u)
                put(out[13], pair[1]-v)
                u,v = pair
        out[4].append(flags)
        prev = row


def decode_group(size, it):
    curr = [None]*7
    last = [(0, 1), (0, 1)]
    u = v = 0
    heights = [0, 0]
    for _ in range(size):
        flags = next(it[4])
        if flags & 1:
            for i in range(2):
                code = next(it[5+i])
                d = code & 127
                if i == 0:
                    latitude_d = d
                elif d:
                    d = d + latitude_d - 61
                if d:
                    p = predict(*last[i], d)
                    delta = get(it[7+i])
                    n = (p + delta) if code & 128 else ((p+2)//4 + delta)*4
                    last[i] = n, d
                    curr[i] = grid_text(n,d)
                else:
                    curr[i] = next(it[15])
        for i in (0,1):
            if flags & (2 << i):
                m = next(it[16])
                if m == 4:
                    curr[i+2] = next(it[15])
                else:
                    heights[i] += get(it[9+i])
                    curr[i+2] = alt_text(heights[i],m)
        if flags & 16:
            curr[6] = next(it[11])
        if flags & 8:
            if flags & 32:
                curr[4],curr[5] = next(it[15]),next(it[15])
            else:
                u += get(it[12])
                v += get(it[13])
                curr[4],curr[5] = velocity_text(u,v)
        yield b','.join(curr)


def stamp(ms):
    sec, milli = divmod(ms, 1000)
    minute, sec = divmod(sec, 60)
    hour, minute = divmod(minute, 60)
    return f'{hour:02}:{minute:02}:{sec:02} {milli:03}'.encode()


def put_time(out, ts, prefix, prev, count):
    put(out[17], count)
    if len(ts) == 23 and ts[:11] == prefix:
        try:
            ms = ((int(ts[11:13])*60 + int(ts[14:16]))*60 +
                  int(ts[17:19]))*1000 + int(ts[20:23])
            if ms != prev and stamp(ms) == ts[11:]:
                put(out[3], ms-prev)
                return ms
        except ValueError:
            pass
    put(out[3], 0)
    out[18].extend(ts+b'\n')
    return prev


# The ICAO index stream restores original row order. Numeric grid and
# velocity codes are used only on exact text matches. Outliers stay literal.
def transform(data):
    out = [bytearray() for _ in range(STREAMS)]
    groups = defaultdict(list)
    order = []
    last_time = None
    prefix = None
    prev_ms = -1
    run = 0
    for line in data.split(b'\n'):
        fields = line.split(b',')
        # Preserve headers, partial lines and other timestamp layouts verbatim.
        if len(fields) != 9 or len(fields[8].rstrip(b'\r')) != 23:
            order.append(None)
            out[14].extend(line+b'\n')
            continue
        key, ts = fields[7:]
        groups[key].append(fields[:7])
        order.append(key)
        if ts == last_time:
            run += 1
        else:
            if prefix is None:
                prefix = ts[:11]
                out[18].extend(prefix+b'\n')
            if last_time is not None:
                prev_ms = put_time(out, last_time, prefix, prev_ms, run)
            last_time, run = ts, 1
    if run:
        put_time(out, last_time, prefix, prev_ms, run)
    if len(groups) >= 65536:
        return b'R'+data
    lookup = {None:0}
    for k,rows in groups.items():
        lookup[k] = len(lookup)
        out[0].extend(k+b'\n'+LENGTH.pack(len(rows)))
        encode_group(rows, out)
    for k in order:
        i = lookup[k]
        out[1].append(i >> 8)
        out[2].append(i & 255)
    return b'G'+b''.join(LENGTH.pack(len(s))+s for s in out)


# The decoder never has to infer the aircraft, grid, date or row order.
def restore(buf):
    if buf[:1] == b'R':
        return buf[1:]
    if buf[:1] != b'G':
        raise ValueError('Unknown transform')
    src = io.BytesIO(buf[1:])
    streams = [src.read(LENGTH.unpack(src.read(4))[0]) for _ in range(STREAMS)]
    it = [iter(s.split(b'\n')) if i in (11,14,15,18) else iter(s)
          for i,s in enumerate(streams)]
    meta = io.BytesIO(streams[0])
    prefix = next(it[18])
    ms, run = -1, 0
    keys,groups = [None],[None]
    while meta.tell() < len(streams[0]):
        keys.append(meta.readline()[:-1])
        n = LENGTH.unpack(meta.read(4))[0]
        groups.append(iter(list(decode_group(n,it))))
    lines = []
    for hi,lo in zip(it[1],it[2]):
        idx = (hi << 8) | lo
        if idx == 0:
            lines.append(next(it[14]))
            continue
        if not run:
            run = get(it[17])
            delta = get(it[3])
            ms += delta
            ts = prefix+stamp(ms) if delta else next(it[18])
        run -= 1
        lines.append(b','.join((next(groups[idx]),keys[idx],ts)))
    return b'\n'.join(lines)


BLOCK = 96 * 1024**2
FILTERS = [dict(id=lzma.FILTER_LZMA2, preset=6, pb=0, lc=4)]


def pack(src, dst):
    dst.write(MAGIC)
    digest = hashlib.sha256()
    index = 0
    while True:
        raw = src.read(BLOCK)
        if not raw:
            break
        index += 1
        start = time.monotonic()
        packed = lzma.compress(transform(raw), filters=FILTERS)
        # Verify from the compressed bytes before committing any frame.
        if restore(lzma.decompress(packed)) != raw:
            raise ValueError(f'Block {index} did not round-trip')
        dst.write(FRAME.pack(len(raw), len(packed), hashlib.sha256(raw).digest()))
        dst.write(packed)
        digest.update(raw)
        print(f'Block {index} verified, {len(raw)} -> {len(packed)} bytes '
              f'in {time.monotonic()-start:.2f} s', flush=True)
    dst.write(FRAME.pack(0, 0, digest.digest()))
    return digest.hexdigest()


def unpack(src, dst):
    if src.read(len(MAGIC)) != MAGIC:
        raise ValueError('Unexpected archive format')
    digest = hashlib.sha256()
    while True:
        header = src.read(FRAME.size)
        if len(header) != FRAME.size:
            raise ValueError('Missing or truncated block header')
        n, m, expected = FRAME.unpack(header)
        if not n and not m:
            if src.read(1) or digest.digest() != expected:
                raise ValueError('Invalid archive footer or SHA-256')
            return digest.hexdigest()
        if not 0 < n <= BLOCK or not 0 < m <= BLOCK*2:
            raise ValueError('Invalid block length')
        packed = src.read(m)
        if len(packed) != m:
            raise ValueError('Truncated block')
        raw = restore(lzma.decompress(packed, memlimit=128*1024**2))
        if len(raw) != n or hashlib.sha256(raw).digest() != expected:
            raise ValueError('Unpacked bytes failed size or SHA-256 check')
        digest.update(raw)
        dst.write(raw)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=['pack', 'unpack'])
    cli.add_argument('source', type=Path)
    cli.add_argument('target', type=Path)
    args = cli.parse_args()
    if args.target.exists() or args.target.is_symlink():
        raise FileExistsError(args.target)
    if not args.source.is_file():
        raise FileNotFoundError(args.source)
    action = pack if args.action == 'pack' else unpack
    tmp = tempfile.NamedTemporaryFile(dir=args.target.parent, prefix='.adsc-', delete=False)
    try:
        with tmp, args.source.open('rb') as src:
            before = os.fstat(src.fileno())
            digest = action(src, tmp)
            after = os.fstat(src.fileno())
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise RuntimeError('Input changed while reading')
            tmp.flush()
            os.fsync(tmp.fileno())
        os.link(tmp.name, args.target)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    print(f'CSV SHA-256 {digest}', flush=True)


if __name__ == '__main__':
    main()
