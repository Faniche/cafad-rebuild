//! parallel.rs | 2026-11-17 | 有界航班批次并行切分 | Codex
use crate::rules::{split_flight, Point, Rules, Segment};
use std::thread;

/// 仅并行处理调用方提供的一个航班批次，不复制航班点；输出保持输入顺序。
pub fn split_batch(flights: &[Vec<Point>], rules: &Rules, workers: usize) -> Result<Vec<Vec<Segment>>, String> {
    if workers == 0 { return Err("线程配额必须大于零".into()); }
    if flights.is_empty() { return Ok(Vec::new()); }
    let size = flights.len().div_ceil(workers.min(flights.len()));
    thread::scope(|scope| {
        let handles: Vec<_> = flights.chunks(size).map(|chunk| scope.spawn(move || {
            chunk.iter().map(|points| split_flight(points, rules).map_err(str::to_owned))
                .collect::<Result<Vec<_>, _>>()
        })).collect();
        let mut output = Vec::with_capacity(flights.len());
        for handle in handles {
            output.extend(handle.join().map_err(|_| "航班切分线程异常终止".to_owned())??);
        }
        Ok(output)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn batch_keeps_flight_order_and_checks_thread_budget() {
        let rules = Rules { altitude_bounds_m: [3000.0, 6000.0], time_seconds: [7200, 14400, 28800], grid_degrees: [0.5, 3.0, 12.0] };
        let point = Point { time_ns: 0, longitude_deg: 120.0, latitude_deg: 30.0, altitude_m: 100.0 };
        let flights = vec![vec![point], vec![point, Point { time_ns: 7200 * 1_000_000_000, ..point }]];
        let result = split_batch(&flights, &rules, 2).unwrap();
        assert_eq!(result.iter().map(Vec::len).collect::<Vec<_>>(), vec![1, 2]);
        assert!(split_batch(&flights, &rules, 0).is_err());
    }
}
