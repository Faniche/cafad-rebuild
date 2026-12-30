//! rules.rs | 2026-11-17 | UTC 日内时空单元与航班连续片段 | Codex

const DAY_NS: i64 = 86_400_000_000_000;
const EARTH_RADIUS_KM: f64 = 6371.0088;

#[derive(Clone, Debug)]
pub struct Rules {
    pub altitude_bounds_m: [f64; 2],
    pub time_seconds: [u32; 3],
    pub grid_degrees: [f64; 3],
}

#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub time_ns: i64,
    pub longitude_deg: f64,
    pub latitude_deg: f64,
    pub altitude_m: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cell {
    pub height_band: u8,
    pub time_bucket: u32,
    pub longitude_cell: i32,
    pub latitude_cell: i32,
}

#[derive(Clone, Debug)]
pub struct Segment {
    pub cell: Cell,
    pub start_index: usize,
    pub end_index_exclusive: usize,
    pub start: Point,
    pub end: Point,
    pub span_km: f64,
}

impl Rules {
    pub fn validate(&self) -> Result<(), &'static str> {
        let [lower, upper] = self.altitude_bounds_m;
        // 同一高度可同时作为两条边界，此时不会生成中档。
        if !lower.is_finite() || !upper.is_finite() || lower < 0.0 || lower > upper {
            return Err("高度边界须满足 0 ≤ 下界 ≤ 上界");
        }
        if self.time_seconds.iter().any(|&width| width == 0 || width > 86_400) {
            return Err("时间桶宽度应在 1 至 86400 秒之间");
        }
        if self.grid_degrees.iter().any(|width| !width.is_finite() || *width <= 0.0) {
            return Err("经纬度网格宽度无效");
        }
        Ok(())
    }

    pub fn cell(&self, point: Point) -> Result<Cell, &'static str> {
        if !point.altitude_m.is_finite() || !point.longitude_deg.is_finite() || !point.latitude_deg.is_finite()
            || !(-180.0..=180.0).contains(&point.longitude_deg) || !(-90.0..=90.0).contains(&point.latitude_deg) {
            return Err("轨迹点坐标或高度无效");
        }
        let band = if point.altitude_m < self.altitude_bounds_m[0] { 0 }
            else if point.altitude_m < self.altitude_bounds_m[1] { 1 } else { 2 };
        let width = self.grid_degrees[band];
        let x = ((point.longitude_deg + 180.0) / width).floor();
        let y = ((point.latitude_deg + 90.0) / width).floor();
        if x > i32::MAX as f64 || y > i32::MAX as f64 { return Err("网格编号超出范围"); }
        Ok(Cell { height_band: band as u8,
            time_bucket: (point.time_ns.rem_euclid(DAY_NS) / (self.time_seconds[band] as i64 * 1_000_000_000)) as u32,
            longitude_cell: x as i32, latitude_cell: y as i32 })
    }
}

fn distance_km(a: Point, b: Point) -> f64 {
    let (lat1, lat2) = (a.latitude_deg.to_radians(), b.latitude_deg.to_radians());
    let dlat = (lat2 - lat1) / 2.0;
    let dlon = (b.longitude_deg - a.longitude_deg).to_radians() / 2.0;
    let h = dlat.sin().powi(2) + lat1.cos() * lat2.cos() * dlon.sin().powi(2);
    2.0 * EARTH_RADIUS_KM * h.clamp(0.0, 1.0).sqrt().asin()
}

/// 输入按航班内时间及稳定记录 ID 排序；索引相对于该航班，区间左闭右开。
pub fn split_flight(points: &[Point], rules: &Rules) -> Result<Vec<Segment>, &'static str> {
    rules.validate()?;
    let Some(&first) = points.first() else { return Ok(Vec::new()); };
    let mut cell = rules.cell(first)?;
    let mut segments = Vec::new();
    let mut start = 0;
    for index in 1..points.len() {
        if points[index].time_ns < points[index - 1].time_ns { return Err("航班点未按时间排序"); }
        let next = rules.cell(points[index])?;
        // 同一周期单元跨午夜仍须断开，防止片段跨越 UTC 日边界。
        if next != cell || points[index].time_ns.div_euclid(DAY_NS) != points[index - 1].time_ns.div_euclid(DAY_NS) {
            let a = points[start]; let b = points[index - 1];
            segments.push(Segment { cell, start_index: start, end_index_exclusive: index,
                start: a, end: b, span_km: distance_km(a, b) });
            start = index; cell = next;
        }
    }
    let a = points[start]; let b = points[points.len() - 1];
    segments.push(Segment { cell, start_index: start, end_index_exclusive: points.len(),
        start: a, end: b, span_km: distance_km(a, b) });
    Ok(segments)
}

/// 仅压缩片段边界。首段不足时继承后段单元，其他短段继承前段单元。
pub fn merge_short_segments(segments: &mut Vec<Segment>, minimum: usize) {
    let mut kept = 0;
    for i in 0..segments.len() {
        if kept > 0 {
            let (prefix, rest) = segments.split_at_mut(i);
            let prev = &mut prefix[kept - 1];
            let next = &rest[0];
            let forward = prev.end_index_exclusive - prev.start_index < minimum;
            let short = next.end_index_exclusive - next.start_index < minimum;
            if (forward || short) && prev.end.time_ns.div_euclid(DAY_NS) == next.start.time_ns.div_euclid(DAY_NS) {
                if forward { prev.cell = next.cell; }
                prev.end_index_exclusive = next.end_index_exclusive;
                prev.end = next.end;
                prev.span_km = distance_km(prev.start, prev.end);
                continue;
            }
        }
        segments.swap(kept, i);
        kept += 1;
    }
    segments.truncate(kept);
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rules() -> Rules { Rules { altitude_bounds_m: [3000.0, 6000.0], time_seconds: [7200, 14400, 28800], grid_degrees: [0.5, 3.0, 12.0] } }
    fn point(seconds: i64) -> Point { Point { time_ns: seconds * 1_000_000_000, longitude_deg: 120.0, latitude_deg: 30.0, altitude_m: 1000.0 } }
    #[test]
    fn utc_boundaries_repeat_daily() {
        let r = rules();
        assert_eq!(r.cell(point(7199)).unwrap().time_bucket, 0);
        assert_eq!(r.cell(point(7200)).unwrap().time_bucket, 1);
        assert_eq!(r.cell(point(86_400 + 7200)).unwrap().time_bucket, 1);
        assert_eq!(r.cell(point(-1)).unwrap().time_bucket, 11);
    }
    #[test]
    fn contiguous_intervals() {
        let segments = split_flight(&[point(7199), point(7200), point(7201)], &rules()).unwrap();
        assert_eq!(segments.iter().map(|s| (s.start_index, s.end_index_exclusive)).collect::<Vec<_>>(), vec![(0, 1), (1, 3)]);
    }
    #[test]
    fn midnight_splits_even_when_one_bucket_per_day() {
        let mut r = rules(); r.time_seconds = [86_400; 3];
        let segments = split_flight(&[point(86_399), point(86_400)], &r).unwrap();
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[0].cell, segments[1].cell);
    }
}
