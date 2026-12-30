//! worker.rs | 2026-11-17 | 单航班注入与实际变更账本 | Codex
use crate::{anomaly::{self, Point}, plan::{self, PlanConfig}, reader::Flight};
use serde_json::{json, Value};
use sha2::{Digest,Sha256};

// 供体的相邻位置必须能代表连续运动；1000 m/s 是宽松的物理保护上限。
const MAX_TRANSFER_SPEED_MPS: f64 = 1000.0;

fn continuous_motion(points: &[Point]) -> Result<(), String> {
    for (index, pair) in points.windows(2).enumerate() {
        let a=&pair[0]; let b=&pair[1];
        let dt=(b.time_ns as i128-a.time_ns as i128) as f64/1e9;
        if dt<=0.0 { return Err(format!("供体时间非递增：窗口相邻点={index}/{}；时间差={dt:.6}s",index+1)); }
        let lat1=a.latitude_deg.to_radians(); let lat2=b.latitude_deg.to_radians();
        let dlon=(b.longitude_deg-a.longitude_deg).to_radians();
        let h=((lat2-lat1)/2.0).sin().powi(2)+lat1.cos()*lat2.cos()*(dlon/2.0).sin().powi(2);
        let speed=2.0*6_371_000.0*h.clamp(0.0,1.0).sqrt().asin()/dt;
        if !speed.is_finite() || speed>MAX_TRANSFER_SPEED_MPS {
            return Err(format!("供体运动不连续：窗口相邻点={index}/{}；记录={}/{}；时间差={dt:.6}s；推算速度={speed:.3}m/s；上限={MAX_TRANSFER_SPEED_MPS}m/s",index+1,a.record_id,b.record_id));
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct Donor {
    pub flight_id: String,
    pub split: String,
    pub start_index: usize,
    pub points: Vec<Point>,
    pub following_record_id: Option<String>,
}

#[derive(Debug)]
pub struct FlightResult {
    pub flight_id: String,
    pub split: String,
    pub outcome: &'static str,
    pub patches: Vec<Point>,
    pub events: Vec<Value>,
    pub skipped_regions: usize,
    pub physical_skipped_segments: Vec<String>,
}

/// 供体由读取阶段选定，不能来自相同航班或不同分区；事件账本索引均相对于整条航班。
pub fn inject(mut flight: Flight, seed: u64, config: &PlanConfig, protocol: &Value,
              donors: &[Donor]) -> Result<FlightResult, String> {
    let candidates:Vec<_>=donors.iter().filter(|d|d.split==flight.split && d.flight_id!=flight.flight_id
        && d.points.len()>=config.event_length[1]).collect();
    let (plans,skipped)=plan::plan_flight(seed,&flight.flight_id,&flight.split,flight.points.len(),&flight.segments,config,!candidates.is_empty())
        .map_err(|e|format!("注入计划失败：航班={}；分区={}；航班点数={}；片段数={}；同分区供体数={}；原因={e}",flight.flight_id,flight.split,flight.points.len(),flight.segments.len(),candidates.len()))?;
    let maneuver=&protocol["true_local_maneuver"];
    let limit_key=if maneuver.get("physical_limits").is_some() {"physical_limits"} else {"test_physical_limits"};
    let limits=maneuver.get(limit_key).filter(|_|limit_key=="physical_limits" || flight.split=="test");
    let training_impulses=protocol.get("training_point_impulses").filter(|_|flight.split=="train");
    let mut patches=Vec::new(); let mut events=Vec::new();
    let mut skipped_physical=0;
    let mut physical_skipped_segments=Vec::new();
    for (ordinal,plan) in plans.into_iter().enumerate() {
        let [region_start,region_end]=plan.support;
        let mut donor=if plan.event_type=="motion_transfer" {
            if candidates.is_empty() {return Err("没有合法运动供体".into());}
            let hash=Sha256::digest(format!("{seed}|donor-choice|{}|{ordinal}",flight.flight_id).as_bytes());
            let choice=u64::from_be_bytes(hash[..8].try_into().unwrap()) as usize % candidates.len();
            Some(candidates[choice])
        } else {None};
        let local_start=plan.start_index-region_start; let local_end=plan.end_index_exclusive-region_start;
        let random_index=if flight.split=="test" || config.segment_events==1 {local_start} else {plan.start_index};
        let limits_for_event = limits.filter(|_|plan.event_type=="true_local_maneuver");
        let bounded = if let Some(value) = limits_for_event {
            anomaly::maneuver_has_limits(maneuver, value, seed, &flight.flight_id, random_index)
                .map_err(|error|format!("机动约束选择失败：航班={}；分区={}；事件={ordinal}；局部起点={local_start}；原因={error}",
                                        flight.flight_id, flight.split))?
        } else { false };
        let mut result=if let Some(limits)=limits_for_event.filter(|_|bounded) {
            match anomaly::constrained_maneuver(&mut flight.points[region_start..region_end], local_start, local_end,
                                                config.context_points, protocol, limits, seed, &flight.flight_id, random_index)
                .map_err(|error|format!("物理机动注入失败：航班={}；分区={}；片段={:?}；事件={ordinal}；原始区间=[{}, {})；原因={error}",
                    flight.flight_id,flight.split,plan.segment_id,plan.start_index,plan.end_index_exclusive))? {
                Some(mut applied) => {
                    applied.parameters[limit_key]=limits.clone();
                    if limit_key=="physical_limits" {
                        applied.parameters["unconstrained_start_index"]=json!(plan.start_index);
                    }
                    applied
                }
                None => {
                    tracing::debug!("跳过物理机动注入：航班={}；分区={}；片段={:?}；事件={ordinal}；原始区间=[{}, {})；约束={limits}",
                        flight.flight_id,flight.split,plan.segment_id,plan.start_index,plan.end_index_exclusive);
                    skipped_physical+=1;
                    if let Some(segment_id)=plan.segment_id {physical_skipped_segments.push(segment_id);}
                    continue;
                }
            }
        } else if let Some(first)=donor {
            let first_index=candidates.iter().position(|d|std::ptr::eq(*d,first)).ok_or("供体索引无效")?;
            let mut accepted=None;
            for attempt in 0..candidates.len().min(64) {
                let candidate=candidates[(first_index+attempt)%candidates.len()];
                let source=&candidate.points[..local_end-local_start];
                let context=||format!("目标航班={}；分区={}；片段={:?}；事件={}；事件区间=[{}, {})；尝试={}/{}；供体={}；供体起始索引={}",flight.flight_id,flight.split,plan.segment_id,ordinal,plan.start_index,plan.end_index_exclusive,attempt+1,candidates.len().min(64),candidate.flight_id,candidate.start_index);
                if let Err(reason)=continuous_motion(source) {
                    tracing::debug!("运动迁移候选被拒绝：{}；原因={reason}",context());
                    continue;
                }
                let mut trial=flight.points[region_start..region_end].to_vec();
                match anomaly::apply_at(&mut trial,plan.event_type,local_start,local_end,protocol,Some(source),
                    seed,&flight.flight_id,random_index,None) {
                    Ok(mut applied) if trial[local_start..(local_end+1).min(trial.len())].iter().all(|p|p.speed_mps<=MAX_TRANSFER_SPEED_MPS) => {
                        if attempt>0 {tracing::warn!("供体替换：航班={}；事件={}；候选次数={}；供体={}",flight.flight_id,ordinal,attempt+1,candidate.flight_id);}
                        applied.parameters["donor_candidates_checked"]=json!(attempt+1);
                        flight.points[region_start..region_end].clone_from_slice(&trial);
                        donor=Some(candidate); accepted=Some(applied); break;
                    }
                    Ok(_) => {
                        if let Some((offset, point))=trial[local_start..(local_end+1).min(trial.len())].iter().enumerate().find(|(_,p)|p.speed_mps>MAX_TRANSFER_SPEED_MPS) {
                            let index=local_start+offset;
                            let dt=if index>0 {(point.time_ns as i128-trial[index-1].time_ns as i128) as f64/1e9} else {0.0};
                            tracing::debug!("运动迁移候选被拒绝：{}；原因=目标速度超限；航班点索引={}；记录={}；时间差={dt:.6}s；推算速度={:.3}m/s；上限={}m/s；位置={}",context(),region_start+index,point.record_id,point.speed_mps,MAX_TRANSFER_SPEED_MPS,if index==local_end {"事件结束衔接"} else {"事件内部"});
                        }
                        continue;
                    },
                    Err(e) if e.contains("物理值无效") || e.contains("运动迁移不稳定") || e.contains("没有实际改变") => {
                        tracing::debug!("运动迁移候选被拒绝：{}；原因={e}",context());
                        continue;
                    },
                    Err(e) => return Err(format!("运动迁移失败：航班={}；供体={}；原因={e}",flight.flight_id,candidate.flight_id)),
                }
            }
            accepted.ok_or_else(||format!("运动迁移未找到合适供体：航班={}；分区={}；区间=[{}, {})；候选数={}",flight.flight_id,flight.split,plan.start_index,plan.end_index_exclusive,candidates.len().min(64)))?
        } else {
            anomaly::apply_at(&mut flight.points[region_start..region_end],plan.event_type,local_start,local_end,
                              protocol,None,seed,&flight.flight_id,random_index,training_impulses)
                .map_err(|e|format!("航班={}；分区={}；片段={:?}；异常类型={}；区间=[{}, {})；原因={e}",flight.flight_id,flight.split,plan.segment_id,plan.event_type,plan.start_index,plan.end_index_exclusive))?
        };
        if limits_for_event.is_some() && !bounded {
            result.parameters["unconstrained_by_field"] = json!(true);
            tracing::debug!("按原协议生成机动：航班={}；分区={}；片段={:?}；事件={ordinal}；参数={}",
                            flight.flight_id, flight.split, plan.segment_id, result.parameters);
        }
        let planned:Vec<usize>=result.planned.iter().map(|i|i+region_start).collect();
        let changed:Vec<usize>=result.changed.iter().map(|(i,_)|i+region_start).collect();
        let planned_ids:Vec<_>=planned.iter().map(|i|flight.points[*i].record_id.clone()).collect();
        let changed_ids:Vec<_>=changed.iter().map(|i|flight.points[*i].record_id.clone()).collect();
        let mut affected:Vec<_>=result.changed.iter().flat_map(|(_,fields)|fields.iter().copied()).collect();
        affected.sort_unstable();affected.dedup();
        if result.parameters.get("variant").is_some() {
            tracing::debug!("训练单点突变：航班={}；分区={}；片段={:?}；事件={ordinal}；航班点索引={}；参数={}",
                flight.flight_id,flight.split,plan.segment_id,plan.start_index,result.parameters);
        }
        tracing::debug!("注入事件完成：航班={}；分区={}；片段={:?}；事件={}；类型={}；计划点={}；实际改变点={}；变更字段={:?}；供体={:?}",flight.flight_id,flight.split,plan.segment_id,ordinal,plan.event_type,planned.len(),changed.len(),affected,donor.map(|d|d.flight_id.as_str()));
        let changed_fields:Vec<_>=result.changed.iter().map(|(position,fields)|json!({"index":position+region_start,"fields":fields})).collect();
        for index in &changed {patches.push(flight.points[*index].clone());}
        let first=*planned.first().ok_or("计划位置为空")?;
        let end=planned.last().ok_or("计划位置为空")?+1;
        let donor_meta=donor.map(|d|json!({"flight_id":d.flight_id,"split":d.split,"start_index":d.start_index,
            "end_index_exclusive":d.start_index+(plan.end_index_exclusive-plan.start_index),
            "start_record_id":d.points[0].record_id,
            "end_record_id_exclusive":d.points.get(plan.end_index_exclusive-plan.start_index).map(|p|p.record_id.clone()).or_else(||d.following_record_id.clone())}));
        events.push(json!({"event_id":format!("{}:event_{ordinal:04}",flight.flight_id),"flight_id":flight.flight_id,
            "segment_id":plan.segment_id,"split":flight.split,"event_type":plan.event_type,"semantics":result.semantics,
            "seed":seed.to_string(),"support_scope":if flight.split=="test" {"whole_flight"} else {"segment"},
            "index_basis":"zero_based_positions_within_source_flight","interval_convention":"[start,end)",
            "start_index":first,"end_index_exclusive":end,"start_record_id":flight.points[first].record_id,
            "end_record_id_exclusive":flight.points.get(end).map(|p|p.record_id.clone()),
            "start_time_ns":flight.points[first].time_ns,"end_time_ns_exclusive":flight.points.get(end).map(|p|p.time_ns),
            "last_affected_time_ns":flight.points[*changed.last().ok_or("实际变更位置为空")?].time_ns,
            "affected_fields":affected,"planned_positions":planned,"planned_record_ids":planned_ids,
            "changed_positions":changed,"changed_record_ids":changed_ids,"changed_fields":changed_fields,
            "donor":donor_meta,"parameters":result.parameters,"flight_points":flight.points.len()}));
    }
    Ok(FlightResult {flight_id:flight.flight_id,split:flight.split,
        outcome:if !events.is_empty() {"injected"} else if skipped_physical>0 {"skipped_no_physical_window"} else {"skipped_no_eligible_segments"},
        patches,events,skipped_regions:skipped+skipped_physical,physical_skipped_segments})
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::Region;
    fn flight(split:&str) -> Flight {
        Flight {flight_id:"f".into(),split:split.into(),points:(0..100).map(|i|Point{record_id:format!("r{i}"),time_ns:i*1_000_000_000,
            longitude_deg:120.0,latitude_deg:30.0,geometric_altitude_m:1000.0,barometric_altitude_m:990.0,heading_deg:90.0,speed_mps:100.0}).collect(),
            segments:vec![Region{segment_id:Some("s0".into()),start_index:0,end_index_exclusive:50,precheck_abnormal:false},Region{segment_id:Some("s1".into()),start_index:50,end_index_exclusive:100,precheck_abnormal:false}]}
    }
    fn config()->PlanConfig {PlanConfig{minimum_points:40,event_length:[15,30],context_points:5,weights:[0.0,1.0,0.0,0.0,0.0,0.0],
                                      segment_events:1,segment_type_mode:plan::SegmentTypeMode::Same}}
    fn protocol()->Value {json!({"reported_fixed_offset":{"field_probabilities":{"altitude":1.0},"altitude_offset_m_range":[50.0,50.0]}})}
    #[test] fn test_one_event_versus_train_per_segment() {
        let test=inject(flight("test"),42,&config(),&protocol(),&[]).unwrap();
        assert_eq!(test.events.len(),1);assert!(test.events[0]["segment_id"].is_null());
        let train=inject(flight("train"),42,&config(),&protocol(),&[]).unwrap();
        assert_eq!(train.events.len(),2);
        for event in &train.events {
            let a=event["start_index"].as_u64().unwrap();let b=event["end_index_exclusive"].as_u64().unwrap();
            if event["segment_id"]=="s0" {assert!(a>=5 && b<=45)}else{assert!(a>=55 && b<=95)}
        }
        assert_eq!(train.patches.len(),train.events.iter().map(|v|v["changed_positions"].as_array().unwrap().len()).sum::<usize>());
    }
    #[test] fn transfer_rejects_jumps_and_uses_continuous_donor() {
        let mut bad=flight("train").points[..30].to_vec();
        bad[10].latitude_deg=89.0;
        assert!(continuous_motion(&bad).is_err());
        let mut good=flight("train").points[..30].to_vec();
        for (i,p) in good.iter_mut().enumerate() {p.longitude_deg+=i as f64*0.0001;}
        assert!(continuous_motion(&good).is_ok());
        let donors=vec![Donor{flight_id:"bad".into(),split:"test".into(),start_index:0,points:bad,following_record_id:None},
            Donor{flight_id:"good".into(),split:"test".into(),start_index:0,points:good,following_record_id:None}];
        let cfg=PlanConfig{weights:[0.0,0.0,0.0,0.0,0.0,1.0],..config()};
        let result=inject(flight("test"),42,&cfg,&json!({"motion_transfer":{"scale_range":[1.0,1.0]}}),&donors).unwrap();
        assert_eq!(result.events[0]["donor"]["flight_id"],"good");
    }
    #[test] fn failed_donor_attempt_is_logged_at_debug_level() {
        use std::{io::{self,Write},sync::{Arc,Mutex}};
        struct Capture(Arc<Mutex<Vec<u8>>>);
        impl Write for Capture {
            fn write(&mut self, bytes:&[u8])->io::Result<usize> {self.0.lock().unwrap().extend_from_slice(bytes);Ok(bytes.len())}
            fn flush(&mut self)->io::Result<()> {Ok(())}
        }
        let output=Arc::new(Mutex::new(Vec::new())); let sink=Arc::clone(&output);
        let subscriber=tracing_subscriber::fmt().with_ansi(false).with_max_level(tracing::Level::DEBUG)
            .with_writer(move || Capture(Arc::clone(&sink))).finish();
        let mut bad=flight("test").points[..30].to_vec();bad[10].latitude_deg=89.0;
        let donors=vec![Donor{flight_id:"bad".into(),split:"test".into(),start_index:5,points:bad,following_record_id:None}];
        let cfg=PlanConfig{weights:[0.0,0.0,0.0,0.0,0.0,1.0],..config()};
        tracing::subscriber::with_default(subscriber,|| {
            assert!(inject(flight("test"),42,&cfg,&json!({"motion_transfer":{"scale_range":[1.0,1.0]}}),&donors).is_err());
        });
        let text=String::from_utf8(output.lock().unwrap().clone()).unwrap();
        assert!(text.contains("运动迁移候选被拒绝"));assert!(text.contains("供体=bad"));assert!(text.contains("尝试=1/1"));
        assert!(text.contains("供体运动不连续"));
        output.lock().unwrap().clear(); let sink=Arc::clone(&output);
        let subscriber=tracing_subscriber::fmt().with_ansi(false).with_max_level(tracing::Level::DEBUG)
            .with_writer(move || Capture(Arc::clone(&sink))).finish();
        let mut moving=flight("test").points[..30].to_vec();
        for (i,p) in moving.iter_mut().enumerate() {p.longitude_deg+=i as f64*0.001;}
        let donors=vec![Donor{flight_id:"moving".into(),split:"test".into(),start_index:0,points:moving,following_record_id:None}];
        tracing::subscriber::with_default(subscriber,|| {
            assert!(inject(flight("test"),42,&cfg,&json!({"motion_transfer":{"scale_range":[1.0,1.0]}}),&donors).is_err());
        });
        let text=String::from_utf8(output.lock().unwrap().clone()).unwrap();
        assert!(text.contains("目标速度超限"));assert!(text.contains("事件结束衔接"));assert!(text.contains("时间差="));
    }
}
