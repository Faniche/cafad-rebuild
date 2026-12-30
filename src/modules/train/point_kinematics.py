"""point_kinematics.py | 2026-12-01 | 通用逐点头的因果变化率和运动学一致性特征 | Codex。"""
from collections.abc import Sequence
import math

import torch
from torch import Tensor
from torch.nn import functional as F

EARTH_RADIUS_M = 6_371_000.
MIN_STEP_SECONDS = .1
MAX_STEP_SECONDS = 20.
# 东、北、双高度速度，地速加速度，航向角速度，三维位移，地速残差，双高度速率残差。
POINT_KINEMATIC_SCALES = (100., 100., 10., 10., 2., 5., 100., 10., 5.)
POINT_KINEMATIC_WIDTH = len(POINT_KINEMATIC_SCALES) + 1


def point_geometry(mean: Sequence[float], std: Sequence[float]) -> Tensor:
    """恢复物理差值需要五个标准差，以及纬度和地速的中心。"""
    return torch.tensor([*std, mean[1], mean[4]], dtype=torch.float32)


@torch.no_grad()
def kinematic_point_features(values: Tensor, times: Tensor, valid: Tensor, geometry: Tensor) -> Tensor:
    """生成九项物理特征和有效标志。首点、补齐和异常采样间隔置空。"""
    dt = times.diff(dim=1)
    valid_steps = valid & dt.ge(MIN_STEP_SECONDS) & dt.le(MAX_STEP_SECONDS)
    seconds = dt.clamp_min(MIN_STEP_SECONDS)
    lon, lat, geo, baro, speed = (values[..., :5].diff(dim=1) * geometry[:5]).unbind(dim=-1)
    # 仅跨日界线时折回，避免对微小经度差做平移后损失精度。
    lon = torch.where(lon.abs().gt(180.), lon - lon.sign() * 360., lon)
    mid_lat = (values[:, 1:, 1] + values[:, :-1, 1]) * (.5 * geometry[1]) + geometry[5]
    metres_per_degree = EARTH_RADIUS_M * math.pi / 180.
    east = lon * metres_per_degree * torch.cos(torch.deg2rad(mid_lat))
    north = lat * metres_per_degree
    ground = torch.hypot(east, north)
    reported_speed = (values[:, 1:, 4] + values[:, :-1, 4]) * (.5 * geometry[4]) + geometry[6]

    heading_sin, heading_cos = values[..., 5:].unbind(dim=-1)
    cross = heading_sin[:, 1:] * heading_cos[:, :-1] - heading_cos[:, 1:] * heading_sin[:, :-1]
    dot = heading_cos[:, 1:] * heading_cos[:, :-1] + heading_sin[:, 1:] * heading_sin[:, :-1]
    turn = torch.rad2deg(torch.atan2(cross, dot))
    features = torch.stack((east / seconds, north / seconds, geo / seconds, baro / seconds,
                            speed / seconds, turn / seconds, torch.hypot(ground, geo),
                            ground / seconds - reported_speed, (geo - baro) / seconds), dim=-1)
    features.div_(features.new_tensor(POINT_KINEMATIC_SCALES)).asinh_()
    features.masked_fill_(~valid_steps[..., None], 0.)
    encoded = torch.cat((features, valid_steps[..., None].to(features.dtype)), dim=-1)
    return F.pad(encoded, (0, 0, 1, 0))
