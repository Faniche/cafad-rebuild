//! corrections.rs | 2026-11-25 | 在有序航班内修复速度和零高度并保留证据 | Codex
pub mod speed_displacement;

use crate::Observation;

const SECOND: i64 = 1_000_000_000;

#[derive(Clone, Copy)]
pub enum SpeedRepair<'a> {
    Disabled,
    MixedUnits,
    Displacement(&'a speed_displacement::Reference),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SpeedCorrection {
    MixedUnits,
    Displacement,
}

pub struct Correction {
    pub index: usize,
    pub original: Observation,
    pub speed_reference: Option<f64>,
    pub speed_correction: Option<SpeedCorrection>,
    pub geometric_invalid: bool,
    pub barometric_invalid: bool,
}

fn distance(a: Observation, b: Observation) -> f64 {
    let dlat = (b.lat - a.lat).to_radians() / 2.0;
    let dlon = (b.lon - a.lon).to_radians() / 2.0;
    let h = dlat.sin().powi(2) + a.lat.to_radians().cos() * b.lat.to_radians().cos() * dlon.sin().powi(2);
    12_742_000.0 * h.clamp(0.0, 1.0).sqrt().asin()
}

fn position_speed(a: Observation, b: Observation) -> Option<f64> {
    let elapsed = b.time.saturating_sub(a.time);
    if !(SECOND / 2..=3 * SECOND).contains(&elapsed) { return None; }
    let speed = distance(a, b) / (elapsed as f64 / SECOND as f64);
    (3.0..=350.0).contains(&speed).then_some(speed)
}

fn height_value(
    rows: &[Observation], i: usize, previous: Option<usize>, next: Option<usize>,
    height: fn(Observation) -> f64, other: f64,
) -> (f64, bool) {
    let original = height(rows[i]);
    if original != 0.0 { return (original, false); }
    let time = rows[i].time;
    let before = previous.map(|p| (height(rows[p]), time.saturating_sub(rows[p].time)));
    let after = next.map(|p| (height(rows[p]), rows[p].time.saturating_sub(time)));
    let bracket = before.zip(after).filter(|((_, a), (_, b))| *a <= 10 * SECOND && *b <= 10 * SECOND);
    let invalid = other.abs() > 100.0 || bracket.is_some_and(|((a, _), (b, _))| a.abs() > 100.0 && b.abs() > 100.0);
    if !invalid { return (original, false); }
    let filled = if let Some(((a, da), (b, db))) = bracket {
        a + (b - a) * da as f64 / (da + db) as f64
    } else if let Some((a, _)) = before.filter(|(_, dt)| *dt <= 2 * SECOND) {
        a
    } else if let Some((b, _)) = after.filter(|(_, dt)| *dt <= 2 * SECOND) {
        b
    } else { original };
    (filled, true)
}

pub fn apply(rows: &mut [Observation], speed: SpeedRepair<'_>, repair_altitude: bool, flight_id: &str) -> Vec<Correction> {
    let repair_speed = matches!(speed, SpeedRepair::MixedUnits);
    let audit = repair_heights_and_units(rows, repair_speed, repair_altitude);
    match speed {
        SpeedRepair::Displacement(profile) => apply_displacement(rows, profile, flight_id, audit),
        _ => audit,
    }
}

fn repair_heights_and_units(rows: &mut [Observation], repair_speed: bool, repair_altitude: bool) -> Vec<Correction> {
    if !repair_speed && !repair_altitude { return Vec::new(); }
    let mut next_geo = 0;
    let mut next_baro = 0;
    let mut previous_geo = None;
    let mut previous_baro = None;
    let mut past = 0;
    let mut future = 0;
    let mut audit = Vec::new();
    for i in 0..rows.len() {
        let original = rows[i];
        let mut geometric_invalid = false;
        let mut barometric_invalid = false;
        if repair_altitude || repair_speed {
            next_geo = next_geo.max(i + 1);
            while next_geo < rows.len() && rows[next_geo].geo == 0.0 { next_geo += 1; }
            next_baro = next_baro.max(i + 1);
            while next_baro < rows.len() && rows[next_baro].baro == 0.0 { next_baro += 1; }
            let (geo, bad_geo) = height_value(rows, i, previous_geo, (next_geo < rows.len()).then_some(next_geo), |p| p.geo, original.baro);
            let (baro, bad_baro) = height_value(rows, i, previous_baro, (next_baro < rows.len()).then_some(next_baro), |p| p.baro, original.geo);
            geometric_invalid = bad_geo;
            barometric_invalid = bad_baro;
            if original.geo != 0.0 { previous_geo = Some(i); }
            if original.baro != 0.0 { previous_baro = Some(i); }
            if repair_altitude {
                rows[i].geo = geo;
                rows[i].baro = baro;
            }
        }
        let mut speed_corrected = false;
        let mut speed_reference = None;
        if repair_speed {
            // 两个游标沿同一有序轨迹移动，不建立第二份排序或窗口表。
            while past < i && original.time.saturating_sub(rows[past].time) >= SECOND / 2 { past += 1; }
            future = future.max(i + 1);
            while future < rows.len() && rows[future].time.saturating_sub(original.time) < SECOND / 2 { future += 1; }
            let a = past.checked_sub(1).and_then(|j| position_speed(rows[j], original));
            let b = rows.get(future).and_then(|point| position_speed(original, *point));
            speed_reference = match (a, b) {
                (Some(a), Some(b)) => Some((a + b) / 2.0),
                _ => a.or(b),
            };
            let speed = original.speed;
            let candidate = speed / 3.6;
            speed_corrected = speed_reference.is_some_and(|r| {
                (speed / 5.0 - (speed / 5.0).round()).abs() < 1e-9
                    && (speed - r).abs() > 25.0_f64.max(0.5 * r)
                    && (candidate - r).abs() <= 5.0_f64.max(0.25 * r)
                    && (candidate - r).abs() < (speed - r).abs()
            });
            if speed_corrected { rows[i].speed = candidate; }
        }
        if speed_corrected || geometric_invalid || barometric_invalid {
            audit.push(Correction { index: i, original, speed_reference,
                speed_correction: speed_corrected.then_some(SpeedCorrection::MixedUnits), geometric_invalid, barometric_invalid });
        }
    }
    audit
}

fn apply_displacement(
    rows: &mut [Observation], profile: &speed_displacement::Reference, flight_id: &str,
    altitude_audit: Vec<Correction>,
) -> Vec<Correction> {
    let changes = speed_displacement::plan(rows, profile, flight_id);
    if changes.is_empty() { return altitude_audit; }
    let mut merged = Vec::with_capacity(altitude_audit.len() + changes.len());
    let mut altitude = altitude_audit.into_iter().peekable();
    for (index, speed) in changes {
        while altitude.peek().is_some_and(|entry| entry.index < index) {
            merged.extend(altitude.next());
        }
        // 同一点如果也修了高度，继续使用高度修复前的完整观测作为原值。
        let mut entry = if altitude.peek().is_some_and(|entry| entry.index == index) {
            altitude.next().unwrap()
        } else {
            Correction { index, original: rows[index], speed_reference: None,
                speed_correction: None, geometric_invalid: false, barometric_invalid: false }
        };
        entry.speed_reference = Some(speed);
        entry.speed_correction = Some(SpeedCorrection::Displacement);
        rows[index].speed = speed;
        merged.push(entry);
    }
    merged.extend(altitude);
    merged
}
