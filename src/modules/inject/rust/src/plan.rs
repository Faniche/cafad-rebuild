//! plan.rs | 2026-11-17 | 训练片段及测试航班事件计划 | Codex
use sha2::{Digest, Sha256};

pub const EVENT_TYPES: [&str; 6] = ["gaussian_point", "reported_fixed_offset", "reported_progressive_drift",
    "reported_local_perturbation", "true_local_maneuver", "motion_transfer"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Region {
    pub segment_id: Option<String>,
    pub start_index: usize,
    pub end_index_exclusive: usize,
    pub precheck_abnormal: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventPlan {
    pub segment_id: Option<String>,
    pub event_type: &'static str,
    pub start_index: usize,
    pub end_index_exclusive: usize,
    pub support: [usize; 2],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentTypeMode { Same, Mixed }

#[derive(Debug)]
pub struct PlanConfig {
    pub minimum_points: usize,
    pub event_length: [usize; 2],
    pub context_points: usize,
    pub weights: [f64; 6],
    pub segment_events: usize,
    pub segment_type_mode: SegmentTypeMode,
}

impl PlanConfig {
    pub fn required_points(&self) -> Result<usize, String> {
        let context = self.context_points.checked_mul(2).ok_or("上下文点数溢出")?;
        Ok(self.event_length[1].checked_add(context).ok_or("最低点数溢出")?.max(self.minimum_points))
    }
}

/// 对每条航班独立派生随机流，执行次序和线程数量不影响结果。
struct FlightRandom { key: [u8; 32], counter: u64 }
impl FlightRandom {
    fn new(seed: u64, flight_id: &str) -> Self {
        Self { key: Sha256::digest(format!("{seed}|inject|{flight_id}").as_bytes()).into(), counter: 0 }
    }
    fn next(&mut self) -> u64 {
        let mut digest = Sha256::new(); digest.update(self.key); digest.update(self.counter.to_be_bytes());
        self.counter = self.counter.checked_add(1).expect("航班随机流耗尽");
        u64::from_be_bytes(digest.finalize()[..8].try_into().expect("SHA-256 长度固定"))
    }
    fn integer(&mut self, limit: usize) -> usize {
        let limit = limit as u64;
        let threshold = limit.wrapping_neg() % limit;
        loop { let value = self.next(); if value >= threshold { return (value % limit) as usize; } }
    }
    fn fraction(&mut self) -> f64 { (self.next() >> 11) as f64 / (1u64 << 53) as f64 }

    fn choose_type(&mut self, remaining: &mut Vec<usize>, available: &[usize], weights: &[f64; 6]) -> usize {
        if remaining.is_empty() { remaining.extend_from_slice(available); }
        let total: f64 = remaining.iter().map(|i| weights[*i]).sum();
        let target = self.fraction() * total;
        let mut accumulated = 0.0;
        let index = remaining.iter().position(|i| {
            accumulated += weights[*i];
            target < accumulated
        }).unwrap_or(remaining.len() - 1);
        remaining.remove(index)
    }
}

/// 为同片段的各事件分配独立支持区间，模拟机动重选位置时也使用此边界。
fn segment_slots(region: &Region, config: &PlanConfig) -> impl Iterator<Item = [usize; 2]> {
    let start = region.start_index;
    let points = region.end_index_exclusive - start;
    let minimum_support = config.event_length[0] + 2 * config.context_points;
    let count = config.segment_events.min(points / minimum_support);
    let width = points / count;
    let extra = points % count;
    (0..count).map(move |i| {
        let first = start + i * width + i.min(extra);
        [first, first + width + usize::from(i < extra)]
    })
}

fn position_event(region: &Region, support: [usize; 2], kind: usize, config: &PlanConfig,
                  random: &mut FlightRandom) -> EventPlan {
    let minimum = config.event_length[0];
    let available = support[1] - support[0] - 2 * config.context_points;
    let maximum = config.event_length[1].min(available);
    let length = minimum + random.integer(maximum - minimum + 1);
    let start = support[0] + config.context_points + random.integer(available - length + 1);
    EventPlan {segment_id:region.segment_id.clone(),event_type:EVENT_TYPES[kind],start_index:start,
               end_index_exclusive:start+length,support}
}

/// 测试每航班计划一个事件，训练／验证按片段空间和协议配置计划事件。
pub fn plan_flight(seed: u64, flight_id: &str, split: &str, flight_points: usize,
                   segments: &[Region], config: &PlanConfig, donor_available: bool) -> Result<(Vec<EventPlan>, usize), String> {
    if !matches!(split, "train" | "val" | "test") || flight_id.is_empty() { return Err("航班或数据集分区无效".into()); }
    let [minimum, maximum] = config.event_length;
    if minimum < 2 || minimum > maximum || config.segment_events == 0 || config.weights.iter().any(|v| !v.is_finite() || *v < 0.0)
        || (config.weights.iter().sum::<f64>() - 1.0).abs() > 1e-6 { return Err("注入协议的事件长度或概率无效".into()); }
    let required = config.required_points()?;
    let regions = if split == "test" {
        vec![Region { segment_id: None, start_index: 0, end_index_exclusive: flight_points, precheck_abnormal: false }]
    } else {
        let mut previous = 0;
        for region in segments {
            if region.segment_id.as_deref().is_none_or(str::is_empty) || region.start_index != previous
                || region.end_index_exclusive <= region.start_index || region.end_index_exclusive > flight_points {
                return Err(format!("航班片段必须按顺序连续覆盖且区间有效：航班={flight_id}；片段={:?}；区间=[{}, {})；期望起点={previous}；航班点数={flight_points}",region.segment_id,region.start_index,region.end_index_exclusive));
            }
            previous = region.end_index_exclusive;
        }
        if previous != flight_points { return Err(format!("航班片段没有完整覆盖航班：航班={flight_id}；覆盖终点={previous}；航班点数={flight_points}")); }
        segments.to_vec()
    };
    let available: Vec<usize> = (0..6).filter(|i| config.weights[*i] > 0.0 && (*i != 5 || donor_available)).collect();
    if !donor_available && config.weights[5]>0.0 {
        tracing::debug!("注入计划排除运动迁移：航班={flight_id}；分区={split}；原因=没有同分区异源且长度足够的供体");
    }
    let mut remaining = available.clone(); let mut random = FlightRandom::new(seed, flight_id);
    let mut result = Vec::new(); let mut skipped = 0;
    for region in regions {
        let points = region.end_index_exclusive - region.start_index;
        if points < required || region.precheck_abnormal {
            tracing::debug!("跳过注入片段：航班={flight_id}；分区={split}；片段={:?}；区间=[{}, {})；点数={points}；最低点数={required}；初筛异常={}；原因={}",region.segment_id,region.start_index,region.end_index_exclusive,region.precheck_abnormal,if region.precheck_abnormal {"初筛异常片段"} else {"点数不足"});
            skipped += 1; continue;
        }
        if available.is_empty() { return Err("没有可用的异常类型或真实运动供体".into()); }
        let first = result.len();
        let requested = if split == "test" {1} else {config.segment_events};
        if requested == 1 {
            let kind = random.choose_type(&mut remaining, &available, &config.weights);
            result.push(position_event(&region, [region.start_index, region.end_index_exclusive], kind, config, &mut random));
        } else {
            let fixed = (config.segment_type_mode == SegmentTypeMode::Same)
                .then(|| random.choose_type(&mut remaining, &available, &config.weights));
            let mut segment_types = available.clone();
            for support in segment_slots(&region, config) {
                let kind = fixed.unwrap_or_else(|| random.choose_type(&mut segment_types, &available, &config.weights));
                result.push(position_event(&region, support, kind, config, &mut random));
            }
        }
        tracing::debug!("生成注入计划：航班={flight_id}；分区={split}；片段={:?}；片段区间=[{}, {})；片段点数={points}；类型模式={:?}；目标事件={requested}；实际规划={}；点数容量缺额={}；供体可用={donor_available}",
            region.segment_id,region.start_index,region.end_index_exclusive,config.segment_type_mode,result.len()-first,requested-(result.len()-first));
    }
    Ok((result, skipped))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config() -> PlanConfig { PlanConfig { minimum_points:40, event_length:[15,30], context_points:5, weights:[1.0,0.0,0.0,0.0,0.0,0.0], segment_events:1, segment_type_mode:SegmentTypeMode::Same } }
    #[test] fn test_split_uses_whole_trajectory() {
        let (plans, skipped) = plan_flight(42,"A","test",100,&[],&config(),false).unwrap();
        assert_eq!(plans.len(),1); assert_eq!(skipped,0); assert!(plans[0].segment_id.is_none());
        assert!(plans[0].start_index >= 5 && plans[0].end_index_exclusive <= 95);
    }
    #[test] fn train_obeys_segment_boundaries_and_skips_short() {
        let segments = vec![Region{segment_id:Some("a".into()),start_index:0,end_index_exclusive:60,precheck_abnormal:false},
            Region{segment_id:Some("b".into()),start_index:60,end_index_exclusive:90,precheck_abnormal:false}];
        let (plans, skipped) = plan_flight(42,"A","train",90,&segments,&config(),false).unwrap();
        assert_eq!(plans.len(),1); assert_eq!(skipped,1); assert!(plans[0].end_index_exclusive <= 55);
        assert_eq!(plans,plan_flight(42,"A","train",90,&segments,&config(),false).unwrap().0);
    }
    #[test] fn precheck_abnormal_region_is_not_injected() {
        let segments=vec![Region{segment_id:Some("bad".into()),start_index:0,end_index_exclusive:50,precheck_abnormal:true},
            Region{segment_id:Some("clean".into()),start_index:50,end_index_exclusive:100,precheck_abnormal:false}];
        let (events,skipped)=plan_flight(42,"f","train",100,&segments,&config(),false).unwrap();
        assert_eq!(skipped,1); assert_eq!(events.len(),1); assert_eq!(events[0].segment_id.as_deref(),Some("clean"));
    }
}
