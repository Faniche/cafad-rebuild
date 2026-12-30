"""schema.py | 2026-11-17 | 预处理字段及原始列映射 | Codex."""
from typing import Mapping

CANONICAL_COLUMNS = (
    'record_id', 'source_row_index', 'flight_id', 'icao', 'call', 'time_ns',
    'longitude_deg', 'latitude_deg', 'geometric_altitude_m', 'barometric_altitude_m',
    'heading_deg', 'speed_mps', 'injected_label',
)
ALIASES: dict[str, tuple[str, ...]] = {
    'icao': ('icao号', 'icao', 'icao24', 'aircraft_id'),
    'call': ('call号', 'call', 'callsign'),
    'time': ('时间', 'time', 'timestamp'),
    'longitude': ('经度', 'longitude', 'lon'),
    'latitude': ('纬度', 'latitude', 'lat'),
    'geometric_altitude': ('水平高度', 'geometric_altitude', 'gnss_altitude', 'altitude'),
    'barometric_altitude': ('气压高度', 'barometric_altitude', 'baro_altitude'),
    'heading': ('航向', 'heading', 'track', 'course'),
    'speed': ('速度', 'speed', 'groundspeed'),
}

RAW_FIELDS = tuple(ALIASES)


def resolve_columns(columns: list[str], overrides: Mapping[str, str]) -> dict[str, str]:
    """根据显式列名或唯一别名选取九个必需原始字段。"""
    selected: dict[str, str] = {}
    for logical_name, aliases in ALIASES.items():
        candidates = [overrides[logical_name]] if logical_name in overrides else [name for name in aliases if name in columns]
        if len(candidates) != 1 or candidates[0] not in columns:
            raise ValueError(f'无法唯一识别 {logical_name} 列；请使用 --{logical_name.replace("_", "-")}-column 显式指定')
        selected[logical_name] = candidates[0]
    if len(set(selected.values())) != len(selected):
        raise ValueError('每个逻辑字段必须来自不同的输入列')
    return selected
