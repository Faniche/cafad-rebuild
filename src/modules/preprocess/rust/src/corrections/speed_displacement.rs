//! speed_displacement.rs | 2026-12-05 | 按几何高度和位移一致性修复地速 | Codex
use std::collections::BTreeMap;

use serde_json::Value;

use crate::{Error, Observation};
use super::{distance, SECOND};

pub const REFERENCE_ID: &str = "adsblol-20240527-prod-0-height100";
const PROFILE: &str = include_str!("adsblol_20240527_speed_reference.json");
const GROUND: i32 = -9999;
const MIN_REFERENCE: u64 = 10_000;
const REFERENCE_NS: i64 = 2 * SECOND;
const MAX_REFERENCE_NS: i64 = 8 * SECOND;

pub struct Reference(BTreeMap<i32, (f64, f64)>);

impl Reference {
    pub fn load() -> Result<Self, Error> {
        let data: BTreeMap<i32, Value> = serde_json::from_str(PROFILE)?;
        let mut direct = BTreeMap::new();
        for (&band, row) in &data {
            let count = row["n"].as_u64().ok_or("速度参考缺少样本数")?;
            if band == GROUND || count >= MIN_REFERENCE {
                let low = row["bounds"][0].as_f64().ok_or("速度参考缺少偏差下界")?;
                let high = row["bounds"][1].as_f64().ok_or("速度参考缺少偏差上界")?;
                if low > high { return Err("速度参考偏差区间上下界颠倒".into()); }
                direct.insert(band, (low, high));
            }
        }
        if !direct.contains_key(&GROUND) || direct.len() < 2 {
            return Err("速度参考缺少地面或有效高度层".into());
        }
        let mut bands = direct.clone();
        for &band in data.keys().filter(|band| !direct.contains_key(band)) {
            let nearest = direct.iter().filter(|(key, _)| **key != GROUND)
                .min_by_key(|(key, _)| key.abs_diff(band));
            if let Some((&key, &limits)) = nearest.filter(|(key, _)| key.abs_diff(band) <= 3) {
                debug_assert_ne!(key, GROUND);
                bands.insert(band, limits);
            }
        }
        Ok(Self(bands))
    }
}

fn horizontal_references(rows: &[Observation]) -> Vec<Option<f64>> {
    let mut left = 0;
    let mut right = 0;
    rows.iter().enumerate().map(|(i, point)| {
        while left < i && point.time.saturating_sub(rows[left].time) >= REFERENCE_NS { left += 1; }
        right = right.max(i + 1);
        while right < rows.len() && rows[right].time.saturating_sub(point.time) < REFERENCE_NS { right += 1; }
        let a = *rows.get(left.checked_sub(1)?)?;
        let b = *rows.get(right)?;
        let da = point.time.saturating_sub(a.time);
        let db = b.time.saturating_sub(point.time);
        if da > MAX_REFERENCE_NS || db > MAX_REFERENCE_NS { return None; }
        let incoming = distance(a, *point) / (da as f64 / SECOND as f64);
        let outgoing = distance(*point, b) / (db as f64 / SECOND as f64);
        let mean = (incoming + outgoing) / 2.0;
        ((2.0..=350.0).contains(&mean) && (incoming - outgoing).abs() <= 5.0_f64.max(0.25 * mean))
            .then_some(mean)
    }).collect()
}

fn ecef(point: Observation) -> [f64; 3] {
    let (sin_lat, cos_lat) = point.lat.to_radians().sin_cos();
    let (sin_lon, cos_lon) = point.lon.to_radians().sin_cos();
    let e2 = 6.6943799901413165e-3;
    let radius = 6_378_137.0 / (1.0 - e2 * sin_lat * sin_lat).sqrt();
    [(radius + point.geo) * cos_lat * cos_lon, (radius + point.geo) * cos_lat * sin_lon,
     (radius * (1.0 - e2) + point.geo) * sin_lat]
}

fn relative_error(a: f64, b: f64, dt: f64, observed: f64) -> f64 {
    let expected = (a + b) / 2.0 * dt;
    if expected > 0.0 { (expected - observed) / expected } else { f64::NAN }
}

struct Edge {
    dt: f64,
    spatial: f64,
    horizontal: f64,
    old_spatial: f64,
    old_horizontal: f64,
    usable: bool,
    outside: bool,
}

fn edges(rows: &[Observation], references: &[Option<f64>], profile: &Reference) -> Vec<Edge> {
    let mut xyz = ecef(rows[0]);
    rows.windows(2).enumerate().map(|(i, pair)| {
        let (a, b) = (pair[0], pair[1]);
        let next = ecef(b);
        let spatial = (0..3).map(|dimension| (xyz[dimension] - next[dimension]).powi(2)).sum::<f64>().sqrt();
        xyz = next;
        let horizontal = distance(a, b);
        let dt = b.time.saturating_sub(a.time) as f64 / SECOND as f64;
        let ground = a.geo == 0.0 && a.baro == 0.0 && b.geo == 0.0 && b.baro == 0.0
            && references[i].is_some_and(|r| r < 20.0) && references[i + 1].is_some_and(|r| r < 20.0);
        let band = if ground { GROUND } else { ((a.geo + b.geo) / 200.0).floor() as i32 };
        let limits = profile.0.get(&band);
        let old_spatial = relative_error(a.speed, b.speed, dt, spatial);
        let old_horizontal = relative_error(a.speed, b.speed, dt, horizontal);
        let usable = (0.4..=15.0).contains(&dt) && old_spatial.is_finite()
            && limits.is_some() && (ground || (a.geo != 0.0 && b.geo != 0.0));
        let outside = usable && limits.is_some_and(|&(low, high)| old_spatial < low || old_spatial > high);
        Edge { dt, spatial, horizontal, old_spatial, old_horizontal, usable, outside }
    }).collect()
}

fn introduces_jump(edge: &Edge, before: [f64; 2], after: [f64; 2]) -> bool {
    let difference = (after[1] - after[0]).abs();
    edge.dt <= 1.0 && difference >= 10.0 && difference / edge.dt > 50.0
        && difference > (before[1] - before[0]).abs() + 5.0
}

fn rejects(edge: &Edge, before: [f64; 2], after: [f64; 2], check_residuals: bool) -> bool {
    if introduces_jump(edge, before, after) { return true; }
    check_residuals && edge.usable && before != after
        && relative_error(after[0], after[1], edge.dt, edge.horizontal).abs() > edge.old_horizontal.abs() + 0.05
        && relative_error(after[0], after[1], edge.dt, edge.spatial).abs() > edge.old_spatial.abs() + 0.03
}

fn reject_unsafe_changes(rows: &[Observation], edges: &[Edge], proposed: &mut [f64]) {
    let mut blocked = vec![false; rows.len()];
    for (check_residuals, iterations) in [(true, 3), (false, 4)] {
        for _ in 0..iterations {
            blocked.fill(false);
            for (i, edge) in edges.iter().enumerate() {
                if rejects(edge, [rows[i].speed, rows[i + 1].speed], [proposed[i], proposed[i + 1]], check_residuals) {
                    blocked[i] = true;
                    blocked[i + 1] = true;
                }
            }
            if !blocked.contains(&true) { break; }
            for (i, speed) in proposed.iter_mut().enumerate() {
                if blocked[i] { *speed = rows[i].speed; }
            }
        }
    }
    // 取消相邻候选后可能暴露新边界。无法消除时恢复该航班的原速度。
    if edges.iter().enumerate().any(|(i, edge)| {
        introduces_jump(edge, [rows[i].speed, rows[i + 1].speed], [proposed[i], proposed[i + 1]])
    }) {
        for (speed, point) in proposed.iter_mut().zip(rows) { *speed = point.speed; }
    }
}

pub fn plan(rows: &[Observation], profile: &Reference, flight_id: &str) -> Vec<(usize, f64)> {
    if rows.len() < 5 { return Vec::new(); }
    let references = horizontal_references(rows);
    let edges = edges(rows, &references, profile);
    let mut touched = vec![false; rows.len()];
    let mut outside = 0;
    let mut inconsistent = 0;
    for (i, edge) in edges.iter().enumerate() {
        if !edge.outside { continue; }
        outside += 1;
        let reported = (rows[i].speed + rows[i + 1].speed) / 2.0;
        if edge.old_horizontal.abs() > 0.15 && (reported - edge.horizontal / edge.dt).abs() > 6.0 {
            inconsistent += 1;
            touched[i] = true;
            touched[i + 1] = true;
        }
    }
    if outside == 0 { return Vec::new(); }
    let mut proposals = 0;
    let mut proposed: Vec<_> = rows.iter().enumerate().map(|(i, point)| {
        if let Some(reference) = references[i].filter(|&r| touched[i] && (point.speed - r).abs() >= 7.0_f64.max(0.18 * r)) {
            proposals += 1;
            reference
        } else { point.speed }
    }).collect();
    if proposals > 0 { reject_unsafe_changes(rows, &edges, &mut proposed); }
    let changes: Vec<_> = proposed.into_iter().enumerate().filter(|&(i, speed)| speed != rows[i].speed).collect();
    tracing::debug!("位移速度修正：航班={flight_id}；点数={}；超参考区间的边={outside}；水平不一致的边={inconsistent}；候选点={proposals}；拒绝点={}；实际修正点={}",
        rows.len(), proposals - changes.len(), changes.len());
    changes
}
