//! anomaly.rs | 2026-11-17 | 航班异常事件物理变换 | Codex
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::f64::consts::PI;

const R: f64 = 6_371_000.0;

#[derive(Clone, Debug)]
pub struct Point {
    pub record_id: String,
    pub time_ns: i64,
    pub longitude_deg: f64,
    pub latitude_deg: f64,
    pub geometric_altitude_m: f64,
    pub barometric_altitude_m: f64,
    pub heading_deg: f64,
    pub speed_mps: f64,
}

#[derive(Debug)]
pub struct Applied {
    pub planned: Vec<usize>,
    pub changed: Vec<(usize, Vec<&'static str>)>,
    pub parameters: Value,
    pub semantics: &'static str,
}

struct Random { key: [u8; 32], counter: u64 }
impl Random {
    fn new(seed: u64, flight: &str, index: usize) -> Self {
        Self { key: Sha256::digest(format!("{seed}|apply|{flight}|{index}").as_bytes()).into(), counter: 0 }
    }
    fn fraction(&mut self) -> f64 {
        let mut hash = Sha256::new(); hash.update(self.key); hash.update(self.counter.to_be_bytes()); self.counter += 1;
        let value = u64::from_be_bytes(hash.finalize()[..8].try_into().unwrap());
        ((value >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn sign(&mut self) -> f64 { if self.fraction() < 0.5 { -1.0 } else { 1.0 } }
}

fn number(obj: &Value, key: &str) -> Result<f64, String> {
    let n = obj.get(key).and_then(Value::as_f64).ok_or_else(|| format!("缺少数值 {key}"))?;
    if !n.is_finite() { return Err(format!("数值无效 {key}")); } Ok(n)
}
fn interval(obj: &Value, key: &str, random: &mut Random) -> Result<f64, String> {
    let a = obj.get(key).and_then(Value::as_array).filter(|x| x.len() == 2).ok_or_else(|| format!("缺少范围 {key}"))?;
    let lo = a[0].as_f64().ok_or("范围下限无效")?; let hi = a[1].as_f64().ok_or("范围上限无效")?;
    if !lo.is_finite() || !hi.is_finite() || lo > hi { return Err(format!("范围无效 {key}")); }
    Ok(lo + (hi - lo) * random.fraction())
}
fn field(cfg: &Value, skip_speed: bool, random: &mut Random) -> Result<String, String> {
    let values = cfg.get("field_probabilities").and_then(Value::as_object).ok_or("缺少字段概率")?;
    let candidates: Vec<_> = values.iter().filter_map(|(k,v)| v.as_f64().filter(|w| *w > 0.0 && !(skip_speed && k == "speed")).map(|w| (k,w))).collect();
    let total: f64 = candidates.iter().map(|(_,w)| w).sum();
    if !total.is_finite() || total <= 0.0 { return Err("没有可用的扰动字段".into()); }
    let chosen = random.fraction() * total; let mut acc = 0.0;
    for (name,w) in &candidates { acc += w; if chosen < acc { return Ok((*name).clone()); } }
    Ok(candidates.last().unwrap().0.clone())
}

/// 用与实际机动同一个随机流重现应选字段，保持原始幅度和方向抽样。
pub(crate) fn maneuver_has_limits(cfg: &Value, limits: &Value, seed: u64, flight: &str,
                                 start: usize) -> Result<bool, String> {
    if let Some(fields) = limits.get("fields").and_then(Value::as_array) {
        let chosen = field(cfg, false, &mut Random::new(seed, flight, start))?;
        return Ok(fields.iter().any(|item| item.as_str() == Some(chosen.as_str())));
    }
    Ok(true)
}
fn offset(p: &mut Point, meters: f64, angle: f64) -> Result<(), String> {
    let cosine = p.latitude_deg.to_radians().cos();
    if cosine.abs() < 1e-8 { return Err("极点附近的位置扰动不稳定".into()); }
    p.latitude_deg += (angle.cos() * meters / R).to_degrees();
    p.longitude_deg = (p.longitude_deg + (angle.sin() * meters / (R * cosine)).to_degrees() + 180.0).rem_euclid(360.0) - 180.0;
    if p.latitude_deg.abs() > 90.0 { return Err("位置扰动越界".into()); } Ok(())
}
fn elapsed_seconds(a: &Point, b: &Point) -> f64 {
    (b.time_ns as i128 - a.time_ns as i128) as f64 / 1e9
}

fn distance_and_bearing(a: &Point, b: &Point) -> (f64, f64) {
    let (la,lb) = (a.latitude_deg.to_radians(), b.latitude_deg.to_radians());
    let dl = (b.longitude_deg-a.longitude_deg).to_radians();
    let h = ((lb-la)/2.0).sin().powi(2)+la.cos()*lb.cos()*(dl/2.0).sin().powi(2);
    let distance = 2.0*R*h.clamp(0.0,1.0).sqrt().asin();
    let bearing = (dl.sin()*lb.cos()).atan2(la.cos()*lb.sin()-la.sin()*lb.cos()*dl.cos());
    (distance, bearing)
}

fn motion(points: &mut [Point], start: usize, end: usize) -> Result<(), String> {
    for i in start.max(1)..(end + 1).min(points.len()) {
        let a = &points[i-1]; let b = &points[i];
        let dt = elapsed_seconds(a, b);
        if dt <= 0.0 { return Err("航班时间不是严格递增".into()); }
        let (distance, bearing) = distance_and_bearing(a, b);
        points[i].speed_mps=distance/dt; points[i].heading_deg=bearing.to_degrees().rem_euclid(360.0);
    }
    Ok(())
}

/// 用独立随机流替换部分训练高斯事件，原事件的随机幅度和其他分区不受影响。
fn training_point_impulse(points: &mut [Point], start: usize, cfg: &Value, base_rng: &Random)
    -> Result<Option<Value>, String> {
    let mut digest = Sha256::new();
    digest.update(base_rng.key);
    digest.update(b"training-point-impulse");
    let mut rng = Random { key: digest.finalize().into(), counter: 0 };
    if rng.fraction() >= number(cfg, "fraction")? { return Ok(None); }
    let fields = cfg.get("levels").and_then(Value::as_object).filter(|x| !x.is_empty())
        .ok_or("缺少训练单点字段")?;
    let field_index = ((rng.fraction() * fields.len() as f64) as usize).min(fields.len()-1);
    let (field, levels) = fields.iter().nth(field_index).ok_or("训练单点字段索引无效")?;
    let levels = levels.as_array().filter(|x| !x.is_empty()).ok_or("缺少训练单点幅度档")?;
    let level_index = ((rng.fraction() * levels.len() as f64) as usize).min(levels.len()-1);
    let amplitude = levels[level_index].as_f64().ok_or("训练单点幅度无效")?;
    let mut delta = rng.sign() * amplitude;
    let mut details = json!({"variant":"training_point_impulse","field":field,"amplitude":amplitude});
    match field.as_str() {
        "heading_deg" => {
            let original = points[start].heading_deg;
            let neighbors = [start.checked_sub(1).and_then(|i| points.get(i)), points.get(start+1)];
            let separation = |angle: f64| {
                neighbors.iter().flatten().map(|p| ((angle-p.heading_deg+180.0).rem_euclid(360.0)-180.0).abs())
                    .fold(180.0, f64::min)
            };
            if separation(original-delta) > separation(original+delta) { delta = -delta; }
            let nearest = separation(original+delta);
            points[start].heading_deg = (original+delta).rem_euclid(360.0);
            details["nearest_neighbor_heading_difference_deg"] = json!(nearest);
        }
        "lateral_position_m" => {
            let direction = points[start].heading_deg.to_radians() + delta.signum()*PI/2.0;
            offset(&mut points[start], amplitude, direction)?;
            details["direction_radians"] = json!(direction);
        }
        "geometric_altitude_m" => points[start].geometric_altitude_m += delta,
        "barometric_altitude_m" => points[start].barometric_altitude_m += delta,
        _ => return Err(format!("训练单点字段无效 {field}")),
    }
    details["sampled_delta"] = json!(delta);
    Ok(Some(details))
}

/// start/end 是航班内左闭右开事件范围；供体只允许调用方预先选定的同分区异源窗口。
#[cfg(test)]
fn apply(points: &mut [Point], kind: &str, start: usize, end: usize, cfg: &Value,
             donor: Option<&[Point]>, seed: u64, flight_id: &str) -> Result<Applied, String> {
    apply_at(points, kind, start, end, cfg, donor, seed, flight_id, start, None)
}

pub(crate) fn apply_at(points: &mut [Point], kind: &str, start: usize, end: usize, cfg: &Value,
                       donor: Option<&[Point]>, seed: u64, flight_id: &str, stream_start: usize,
                       training_impulses: Option<&Value>) -> Result<Applied, String> {
    if start >= end || end > points.len() || flight_id.is_empty() { return Err("事件范围无效".into()); }
    if points.windows(2).any(|pair|pair[0].time_ns>=pair[1].time_ns) { return Err("航班时间不是严格递增".into()); }
    let before = points.to_vec(); let mut rng = Random::new(seed, flight_id, stream_start);
    let cfg = cfg.get(kind).ok_or_else(|| format!("缺少事件配置 {kind}"))?;
    let mut planned: Vec<usize> = (start..end).collect();
    let params;
    let mut semantics = "reported_data_distortion";
    match kind {
        "gaussian_point" => {
            planned.truncate(1);
            let impulse = training_impulses.map(|cfg| training_point_impulse(points, start, cfg, &rng)).transpose()?.flatten();
            params = match impulse {
                Some(details) => details,
                None => {
                    let speed = rng.fraction() < number(cfg,"speed_probability")?;
                    let value = if speed { points[start].speed_mps } else { points[start].geometric_altitude_m };
                    let prefix = if speed {"speed"} else {"altitude"};
                    let unit = if speed {"mps"} else {"m"};
                    let scale = (value.abs()*number(cfg,&format!("{prefix}_std_fraction"))?).max(number(cfg,&format!("{prefix}_std_floor_{unit}"))?).min(number(cfg,&format!("{prefix}_std_cap_{unit}"))?);
                    let mut delta = scale * (-2.0*rng.fraction().ln()).sqrt() * (2.0*PI*rng.fraction()).cos(); if delta == 0.0 { delta=scale; }
                    if speed { let v=(value+delta).max(0.0); points[start].speed_mps=if v==value { value+delta.abs() } else { v }; }
                    else { points[start].geometric_altitude_m+=delta; points[start].barometric_altitude_m+=delta; }
                    json!({"field":prefix,"std":scale,"sampled_delta":if speed {points[start].speed_mps-value} else {delta}})
                }
            };
        }
        "reported_fixed_offset" | "reported_progressive_drift" => {
            let which=field(cfg,false,&mut rng)?; let drift=kind=="reported_progressive_drift";
            let key=match (which.as_str(),drift) { ("lateral_position",false)=>"lateral_offset_m_range",("altitude",false)=>"altitude_offset_m_range",("speed",false)=>"speed_offset_mps_range",("altitude",true)=>"altitude_step_m_range",("speed",true)=>"speed_step_mps_range",_=>return Err("异常字段无效".into()) };
            let mut amplitude=interval(cfg,key,&mut rng)?*rng.sign(); let angle=2.0*PI*rng.fraction();
            if which=="speed" && points[start..end].iter().enumerate().all(|(i,p)| (p.speed_mps+amplitude*if drift {(i+1) as f64} else {1.0}).max(0.0)==p.speed_mps) { amplitude=amplitude.abs(); }
            for (i,p) in points[start..end].iter_mut().enumerate() {
                let delta=amplitude*if drift {(i+1) as f64} else {1.0};
                match which.as_str() { "altitude"=>{p.geometric_altitude_m+=delta;p.barometric_altitude_m+=delta;},"speed"=>p.speed_mps=(p.speed_mps+delta).max(0.0),"lateral_position"=>offset(p,delta,angle)?,_=>unreachable!() }
            }
            params=json!({"field":which,"amplitude_or_step":amplitude,"direction_radians":angle});
        }
        "reported_local_perturbation" | "true_local_maneuver" => {
            let which=field(cfg,points[start..end].iter().all(|p|p.speed_mps==0.0),&mut rng)?;
            let key=match which.as_str() {"speed"=>"speed_factor_range","altitude"=>"altitude_amplitude_m_range","lateral_position"=>"lateral_offset_m_range",_=>return Err("异常字段无效".into())};
            let mut amplitude=interval(cfg,key,&mut rng)?; if which=="altitude" { amplitude*=rng.sign(); }
            let angle=2.0*PI*rng.fraction(); let n=end-start;
            let width=cfg.get("smoothing_points").and_then(Value::as_u64).ok_or("缺少平滑宽度")? as usize;
            if width==0 {return Err("平滑宽度必须为正".into());}
            let raw:Vec<f64>=(0..n).map(|i| (PI*i as f64/(n-1).max(1) as f64).sin().powi(2)).collect();
            let w=width.min(n); let shift=(w-1)/2;
            for (i,p) in points[start..end].iter_mut().enumerate() {
                let wave=(0..w).filter_map(|j| i.checked_add(shift).and_then(|x|x.checked_sub(j)).and_then(|x|raw.get(x))).sum::<f64>()/w as f64;
                match which.as_str() {"altitude"=>{p.geometric_altitude_m+=amplitude*wave;p.barometric_altitude_m+=amplitude*wave;},"speed"=>p.speed_mps=(p.speed_mps*(1.0+(amplitude-1.0)*wave)).max(0.0),"lateral_position"=>offset(p,amplitude*wave,angle)?,_=>unreachable!()}
            }
            if kind=="true_local_maneuver" { semantics="true_motion_anomaly"; if which=="lateral_position" { motion(points,start,end)?; } }
            params=json!({"field":which,"amplitude":amplitude,"direction_radians":angle,"smoothing_points":width,"motion_recomputed":kind=="true_local_maneuver" && which=="lateral_position"});
        }
        "motion_transfer" => {
            let source=donor.ok_or("运动迁移需要同分区异源供体")?;
            if source.len()!=end-start { return Err("供体长度与事件长度不一致".into()); }
            let scale=interval(cfg,"scale_range",&mut rng)?; let target=points[start].clone();
            let ref_lat=source[0].latitude_deg.to_radians(); let cos=target.latitude_deg.to_radians().cos();
            if cos.abs()<1e-8 { return Err("极点附近的运动迁移不稳定".into()); }
            let mut longitude=source[0].longitude_deg.to_radians(); let first_lon=longitude;
            for (i,(p,d)) in points[start..end].iter_mut().zip(source).enumerate() {
                if i>0 { let next=d.longitude_deg.to_radians(); longitude+=(next-longitude+PI).rem_euclid(2.0*PI)-PI; }
                p.latitude_deg=target.latitude_deg+((d.latitude_deg.to_radians()-ref_lat)*scale).to_degrees();
                p.longitude_deg=(target.longitude_deg+((longitude-first_lon)*ref_lat.cos()*scale/cos).to_degrees()+180.0).rem_euclid(360.0)-180.0;
                p.geometric_altitude_m=target.geometric_altitude_m+scale*(d.geometric_altitude_m-source[0].geometric_altitude_m);
                p.barometric_altitude_m=target.barometric_altitude_m+scale*(d.barometric_altitude_m-source[0].barometric_altitude_m);
            }
            motion(points,start,end)?; semantics="true_motion_anomaly"; params=json!({"scale":scale,"motion_recomputed":true});
        }
        _ => return Err(format!("未知异常类型 {kind}")),
    }
    let mut changed=Vec::new();
    for (i,(a,b)) in before.iter().zip(points.iter()).enumerate() {
        let values=[("longitude_deg",a.longitude_deg,b.longitude_deg),("latitude_deg",a.latitude_deg,b.latitude_deg),("geometric_altitude_m",a.geometric_altitude_m,b.geometric_altitude_m),("barometric_altitude_m",a.barometric_altitude_m,b.barometric_altitude_m),("heading_deg",a.heading_deg,b.heading_deg),("speed_mps",a.speed_mps,b.speed_mps)];
        if values.iter().any(|(_,_,v)|!v.is_finite()) || b.latitude_deg.abs()>90.0 || b.longitude_deg.abs()>180.0 || b.speed_mps<0.0 {
            return Err(format!("注入后的物理值无效：record_id={}；点索引={}；经度={}→{}；纬度={}→{}；速度={}→{}", b.record_id, i, a.longitude_deg, b.longitude_deg, a.latitude_deg, b.latitude_deg, a.speed_mps, b.speed_mps));
        }
        let fields:Vec<_>=values.iter().filter(|(_,x,y)|x!=y).map(|(name,_,_)|*name).collect();
        if !fields.is_empty() { changed.push((i,fields)); }
    }
    if changed.is_empty() { return Err("事件没有实际改变任何记录".into()); }
    Ok(Applied {planned,changed,parameters:params,semantics})
}

/// 保留原事件类型、长度和随机抽样，尝试离原位置最近的物理可行窗口。
pub fn constrained_maneuver(points: &mut [Point], planned_start: usize, end: usize, context: usize,
                            protocol: &Value, limits: &Value, seed: u64, flight_id: &str, random_index: usize)
                            -> Result<Option<Applied>, String> {
    let min_step = number(limits, "min_step_seconds")?;
    let max_speed = number(limits, "max_ground_speed_mps")?;
    if min_step <= 0.0 || max_speed <= 0.0 { return Err("机动时间或速度约束必须为正".into()); }
    let length = end-planned_start;
    // 保留进入和退出的观测，速度复算还会修改退出点。
    let context = context.max(1);
    if points.len() < length + 2*context { return Ok(None); }
    let mut invalid = Vec::with_capacity(points.len());
    invalid.push(0usize);
    for pair in points.windows(2) {
        let dt = elapsed_seconds(&pair[0], &pair[1]);
        let speed = distance_and_bearing(&pair[0], &pair[1]).0 / dt;
        let bad = dt < min_step || !speed.is_finite() || speed > max_speed;
        invalid.push(invalid.last().copied().unwrap_or_default() + usize::from(bad));
    }
    let mut candidates: Vec<_> = (context..=points.len()-length-context)
        .filter(|start| invalid[start+length] == invalid[start-1]).collect();
    candidates.sort_unstable_by_key(|start| (start.abs_diff(planned_start), *start));
    for (attempt, start) in candidates.into_iter().enumerate() {
        let base = start-1;
        let mut trial = points[base..=start+length].to_vec();
        let mut result = apply_at(&mut trial, "true_local_maneuver", 1, length+1, protocol, None,
                                  seed, flight_id, random_index, None)?;
        let peak = trial.windows(2).map(|pair| distance_and_bearing(&pair[0], &pair[1]).0 / elapsed_seconds(&pair[0], &pair[1]))
            .fold(0.0, f64::max);
        if peak > max_speed {
            tracing::debug!("机动候选拒绝：航班={flight_id}；起点={start}；候选={}；反推地速={peak:.3}；上限={max_speed}", attempt+1);
            continue;
        }
        result.parameters["unconstrained_start_index"] = json!(planned_start);
        result.parameters["max_implied_ground_speed_mps"] = json!(peak);
        result.parameters["physical_candidates_checked"] = json!(attempt+1);
        for index in &mut result.planned { *index += base; }
        for (index, _) in &mut result.changed { *index += base; }
        points[base..=start+length].clone_from_slice(&trial);
        return Ok(Some(result));
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn points() -> Vec<Point> {
        (0..50).map(|i| Point {record_id:format!("r{i}"),time_ns:i*1_000_000_000,
            longitude_deg:120.0+i as f64*0.001,latitude_deg:30.0+i as f64*0.001,
            geometric_altitude_m:1000.0+i as f64,barometric_altitude_m:990.0+i as f64,
            heading_deg:40.0,speed_mps:150.0}).collect()
    }
    fn config() -> Value { json!({
        "gaussian_point":{"speed_probability":1.0,"speed_std_fraction":0.005,"speed_std_floor_mps":0.5,"speed_std_cap_mps":50.0},
        "reported_fixed_offset":{"field_probabilities":{"altitude":1.0},"altitude_offset_m_range":[60.0,60.0]},
        "reported_progressive_drift":{"field_probabilities":{"speed":1.0},"speed_step_mps_range":[1.0,1.0]},
        "reported_local_perturbation":{"field_probabilities":{"speed":1.0},"speed_factor_range":[1.2,1.2],"smoothing_points":4},
        "true_local_maneuver":{"field_probabilities":{"lateral_position":1.0},"lateral_offset_m_range":[300.0,300.0],"smoothing_points":4},
        "motion_transfer":{"scale_range":[1.0,1.0]}
    }) }
    #[test]
    fn all_event_types_change_values_and_preserve_identity() {
        for kind in ["gaussian_point","reported_fixed_offset","reported_progressive_drift","reported_local_perturbation","true_local_maneuver","motion_transfer"] {
            let mut target=points(); let mut donor=points();
            for (i,p) in donor.iter_mut().enumerate() {p.longitude_deg += (i*i) as f64*0.00001;}
            let donor_window=&donor[10..25];
            let result=apply(&mut target,kind,10,25,&config(),Some(donor_window),42,"flight").unwrap();
            assert!(!result.changed.is_empty(),"{kind}");
            assert!(result.changed.iter().all(|(i,_)|*i>=10 && *i<=25));
            assert!(target.iter().enumerate().all(|(i,p)|p.record_id==format!("r{i}")));
            assert!(result.planned.iter().all(|i|*i>=10 && *i<25));
            assert!(result.parameters.is_object());
            assert_eq!(result.semantics,if kind=="true_local_maneuver" || kind=="motion_transfer" {"true_motion_anomaly"} else {"reported_data_distortion"});
        }
    }
    #[test]
    fn transfer_rejects_missing_donor_and_invalid_range() {
        assert!(apply(&mut points(),"motion_transfer",10,25,&config(),None,1,"f").is_err());
        assert!(apply(&mut points(),"gaussian_point",25,25,&config(),None,1,"f").is_err());
    }
}
