//! pipeline.rs | 2026-11-17 | 异常注入分批调度与补丁落盘 | Codex
use crate::{donor,expert,ledger::Ledger,merge,plan::{PlanConfig,SegmentTypeMode,EVENT_TYPES},pool,reader,worker};
use duckdb::Connection;
use serde_json::{json,Value};
use std::{fs::{self,File},io::{BufWriter,Write},path::Path,sync::{Arc,atomic::{AtomicUsize,Ordering}}};
type Error=Box<dyn std::error::Error+Send+Sync>;
fn path(p:&Path)->Result<String,Error>{Ok(format!("'{}'",p.to_str().ok_or("路径不是 UTF-8")?.replace('\'',"''")))}
fn locate<'a>(value:&'a Value,key:&str)->Result<&'a Path,Error>{Ok(Path::new(value[key].as_str().ok_or_else(||format!("缺少 {key}"))?))}
fn uint(v:&Value,key:&str)->Result<usize,Error>{Ok(v[key].as_u64().ok_or_else(||format!("缺少整数参数 {key}"))? as usize)}

/// 初筛只占用航班标签。注入阶段单独为这些航班的干净片段恢复注入资格。
fn resolve_injection_plan(db: &Connection, splits: &Path, segments: &Path, effective_splits: &Path, required: usize) -> Result<(), Error> {
    let splits = path(splits)?;
    let segments = path(segments)?;
    let effective_splits = path(effective_splits)?;
    db.execute_batch(&format!("
        CREATE TEMP TABLE additional_segments AS
            SELECT s.flight_id,s.segment_id,s.split,s.points
            FROM read_parquet({segments}) s JOIN read_parquet({splits}) f USING(flight_id,split)
            WHERE f.split IN ('train','val') AND f.precheck_abnormal AND f.injection_eligible
                AND s.precheck_segment=0;
        COPY (
            SELECT f.* REPLACE (
                CASE WHEN a.flight_id IS NOT NULL THEN 'abnormal' ELSE f.injection_plan END AS injection_plan
            )
            FROM read_parquet({splits}) f LEFT JOIN (
                SELECT DISTINCT flight_id FROM additional_segments WHERE points>={required}
            ) a USING(flight_id)
        ) TO {effective_splits} (FORMAT PARQUET, COMPRESSION ZSTD);
        CREATE TEMP VIEW planned_segments AS
            SELECT s.* REPLACE (
                CASE WHEN a.segment_id IS NOT NULL THEN 'abnormal' ELSE s.injection_plan END AS injection_plan
            )
            FROM read_parquet({segments}) s LEFT JOIN additional_segments a USING(flight_id,segment_id,split);
    "))?;
    let mut counts = db.prepare(&format!("SELECT split,
        count(DISTINCT flight_id) FILTER (WHERE points>={required}),
        count(*) FILTER (WHERE points>={required}),count(*) FILTER (WHERE points<{required})
        FROM additional_segments GROUP BY split"))?;
    let mut rows = counts.query([])?;
    let mut train = (0_i64, 0_i64, 0_i64);
    let mut val = (0_i64, 0_i64, 0_i64);
    while let Some(row) = rows.next()? {
        let count = (row.get(1)?, row.get(2)?, row.get(3)?);
        match row.get::<_, String>(0)?.as_str() {
            "train" => train = count,
            "val" => val = count,
            _ => return Err("初筛补充注入只允许训练和验证分区".into()),
        }
    }
    tracing::info!("初筛航班干净片段补充注入：最低点数={required}；训练合格航班={}、合格片段={}、点数不足片段={}；验证合格航班={}、合格片段={}、点数不足片段={}", train.0, train.1, train.2, val.0, val.1, val.2);
    Ok(())
}

/// 原型流程：只写实际变更补丁、事件 JSONL、航班结果及完整覆盖后的观测。
pub fn run(raw:&Value)->Result<(),Error>{
    let source=locate(raw,"source")?.to_owned(); let flights=locate(raw,"flights")?.to_owned();
    let splits=locate(raw,"splits")?.to_owned(); let segments=locate(raw,"segments")?.to_owned();
    let output=locate(raw,"destination")?.to_owned(); fs::create_dir_all(&output)?;
    let memory=uint(raw,"memory_gb")?;let workers=uint(raw,"workers")?;let seed=raw["seed"].as_u64().ok_or("缺少随机种子")?;
    if workers<3 || memory==0{return Err("注入流式任务至少需要 3 个 CPU 配额及正数内存上限".into());}
    // 保留一个读取线程和一个写出线程，确保执行中的 CPU 任务不超过统一配额。
    let injection_workers=workers-2;
    let protocol=&raw["protocol"];let lengths=protocol["event_length_points"].as_array().filter(|v|v.len()==2).ok_or("事件长度无效")?;
    let mut weights=[0.0;6];for (i,name) in EVENT_TYPES.iter().enumerate(){weights[i]=protocol["event_type_probabilities"][name].as_f64().ok_or("异常概率缺失")?;}
    let segment_config=&protocol["segment_events"];
    let segment_events=if segment_config.is_null() {1} else {uint(segment_config,"count")?};
    let segment_type_mode=match segment_config["type_mode"].as_str() {
        None if segment_config.is_null()=>SegmentTypeMode::Same,
        Some("same")=>SegmentTypeMode::Same,
        Some("mixed")=>SegmentTypeMode::Mixed,
        _=>return Err("片段事件类型模式必须是 same 或 mixed".into()),
    };
    if segment_events==0 || segment_events>i64::MAX as usize {return Err("片段目标事件数量无效".into());}
    let config=PlanConfig{minimum_points:uint(raw,"minimum_points")?,event_length:[lengths[0].as_u64().ok_or("事件长度无效")? as usize,lengths[1].as_u64().ok_or("事件长度无效")? as usize],context_points:uint(protocol,"context_points_each_side")?,weights,segment_events,segment_type_mode};
    tracing::info!("分段注入配置：每片段目标事件={segment_events}；类型模式={segment_type_mode:?}；测试航班目标事件=1；上下文={}",config.context_points);
    tracing::debug!("注入配置：source={}；flights={}；splits={}；segments={}；output={}；seed={seed}；workers={workers}；memory_gb={memory}；minimum_points={}；event_length={:?}；context_points={}；weights={:?}",source.display(),flights.display(),splits.display(),segments.display(),output.display(),config.minimum_points,config.event_length,config.context_points,config.weights);
    let spill=output.join(".spill");
    let db=Connection::open_in_memory()?;
    db.execute_batch(&format!("SET threads={workers}; SET memory_limit='{memory}GiB'; SET temp_directory={}",path(&spill)?))?;
    let required=config.required_points()?;
    let effective_splits=output.join(".effective-splits.parquet");
    resolve_injection_plan(&db,&splits,&segments,&effective_splits,required)?;
    let eligible:i64=db.query_row(&format!("SELECT count(*) FROM read_parquet({}) WHERE injection_plan='abnormal' AND injection_eligible",path(&effective_splits)?),[],|row|row.get(0))?;
    let donors=if weights[5]>0.0 && eligible>0 {
        tracing::info!(pid=std::process::id(),"开始准备同分区供体窗口：符合注入条件的航班={eligible}");
        donor::load(&source,&flights,&splits,&spill,config.event_length[1],seed,memory as u64)?
    }else{Vec::new()};
    let donors=Arc::new(donors);let protocol=Arc::new(protocol.clone());let config=Arc::new(config);
    let patches_csv=output.join(".patches.csv");let events_json=output.join(".events.jsonl");let results_csv=output.join(".results.csv");
    let mut patches=csv::Writer::from_path(&patches_csv)?;
    patches.write_record(["record_id","longitude_deg","latitude_deg","geometric_altitude_m","barometric_altitude_m","heading_deg","speed_mps"])?;
    let mut events=BufWriter::new(File::create(&events_json)?);
    let mut ledger=Ledger::open(&output).map_err(|e|format!("创建事件账本失败：{e}"))?;
    let mut outcomes=csv::Writer::from_path(&results_csv)?;outcomes.write_record(["flight_id","split","injection_outcome","skipped_regions"])?;
    let physical_skips_csv=output.join(".physical-skips.csv");
    let mut physical_skips=csv::Writer::from_path(&physical_skips_csv)?;
    physical_skips.write_record(["flight_id","split","segment_id"])?;
    let mut completed=0usize;let mut changed=0usize;let mut event_count=0usize;
    let computed=AtomicUsize::new(0);
    let read_source=source.clone();let read_splits=effective_splits.clone();let read_segments=segments.clone();let read_spill=spill.clone();
    tracing::info!(pid=std::process::id(),"开始分批注入：CPU配额={workers}；注入线程={injection_workers}；每批航班=10");
    pool::run_stream("inject-worker", injection_workers,
        move |send| reader::stream(&read_source,&read_splits,&read_segments,&read_spill,memory as u64,send).map_err(|e|e.to_string()),
        |batch| {
            let flights=batch.len();
            tracing::debug!("开始处理注入批次：航班数={flights}");
            let results=batch.into_iter().map(|flight|worker::inject(flight,seed,&config,&protocol,&donors)).collect::<Result<Vec<_>,_>>()?;
            let events:usize=results.iter().map(|result|result.events.len()).sum();
            let patches:usize=results.iter().map(|result|result.patches.len()).sum();
            let before=computed.fetch_add(flights,Ordering::Relaxed);
            let finished=before+flights;
            tracing::debug!("注入批次完成：本批航班={flights}；事件={events}；实际变更点={patches}；已处理={finished}/{eligible}");
            if finished/100>before/100 || finished as i64==eligible {
                tracing::info!("注入计算进度：已处理航班={finished}/{eligible}；本批事件={events}；实际变更点={patches}");
            }
            Ok(results)
        },
        |results| {
            for result in results {
                outcomes.write_record([result.flight_id.as_str(),result.split.as_str(),result.outcome,&result.skipped_regions.to_string()]).map_err(|e|e.to_string())?;
                for segment in &result.physical_skipped_segments {
                    physical_skips.write_record([result.flight_id.as_str(),result.split.as_str(),segment.as_str()])
                        .map_err(|e|e.to_string())?;
                }
                for point in result.patches {
                    patches.write_record([point.record_id,point.longitude_deg.to_string(),point.latitude_deg.to_string(),point.geometric_altitude_m.to_string(),point.barometric_altitude_m.to_string(),point.heading_deg.to_string(),point.speed_mps.to_string()]).map_err(|e|e.to_string())?;
                    changed+=1;
                }
                for event in result.events {ledger.append(&event)?;serde_json::to_writer(&mut events,&event).map_err(|e|e.to_string())?;events.write_all(b"\n").map_err(|e|e.to_string())?;event_count+=1;}
                completed+=1;
            }
            Ok(())
        })?;
    patches.flush()?;outcomes.flush()?;events.flush()?;ledger.flush()?;drop(patches);drop(outcomes);drop(events);drop(ledger);
    physical_skips.flush()?;drop(physical_skips);
    tracing::info!("注入账本写入完成：航班={completed}；事件={event_count}；实际变更点={changed}");
    let patch_parquet=output.join("patches.parquet");let outcome_parquet=output.join("injection_outcomes.parquet");
    let patch_types="{'record_id':'VARCHAR','longitude_deg':'DOUBLE','latitude_deg':'DOUBLE','geometric_altitude_m':'DOUBLE','barometric_altitude_m':'DOUBLE','heading_deg':'DOUBLE','speed_mps':'DOUBLE'}";
    let result_types="{'flight_id':'VARCHAR','split':'VARCHAR','injection_outcome':'VARCHAR','skipped_regions':'BIGINT'}";
    db.execute_batch(&format!("COPY (SELECT * FROM read_csv({},header=true,columns={patch_types})) TO {} (FORMAT PARQUET, COMPRESSION ZSTD); CREATE TEMP VIEW injected AS SELECT * FROM read_csv({},header=true,columns={result_types}); COPY (SELECT s.flight_id,s.split,s.injection_plan,coalesce(i.injection_outcome, CASE WHEN s.injection_plan='abnormal' THEN 'skipped_points_below_minimum' ELSE 'normal_planned' END) AS injection_outcome,CASE WHEN i.injection_outcome='skipped_no_eligible_segments' THEN '所有片段点数不足' WHEN i.injection_outcome='skipped_no_physical_window' THEN '局部机动找不到满足时间和速度约束的窗口' WHEN i.injection_outcome='injected' THEN '' ELSE coalesce(s.injection_skip_reason,'') END AS injection_skip_reason FROM read_parquet({}) s LEFT JOIN injected i USING(flight_id)) TO {} (FORMAT PARQUET, COMPRESSION ZSTD)",path(&patches_csv)?,path(&patch_parquet)?,path(&results_csv)?,path(&effective_splits)?,path(&outcome_parquet)?))?;
    let merged=merge::merge(&db,&source,&patch_parquet,&effective_splits,&outcome_parquet,&output.join("observations.parquet"),Some(locate(raw,"precheck_points")?))?;
    let event_csv=output.join(".events.csv");let impact_csv=output.join(".impacts.csv");let change_csv=output.join(".changes.csv");
    let event_types="{'event_id':'VARCHAR','flight_id':'VARCHAR','segment_id':'VARCHAR','split':'VARCHAR','event_type':'VARCHAR','semantics':'VARCHAR','seed':'VARCHAR','support_scope':'VARCHAR','index_basis':'VARCHAR','interval_convention':'VARCHAR','start_index':'BIGINT','end_index_exclusive':'BIGINT','start_record_id':'VARCHAR','end_record_id_exclusive':'VARCHAR','start_time_ns':'BIGINT','end_time_ns_exclusive':'BIGINT','last_affected_time_ns':'BIGINT','affected_fields_json':'VARCHAR','planned_positions_json':'VARCHAR','planned_record_ids_json':'VARCHAR','n_target_points':'BIGINT','changed_positions_json':'VARCHAR','changed_record_ids_json':'VARCHAR','n_changed_points':'BIGINT','donor_flight_id':'VARCHAR','donor_start_index':'BIGINT','donor_end_index_exclusive':'BIGINT','donor_start_record_id':'VARCHAR','donor_end_record_id_exclusive':'VARCHAR','parameters_json':'VARCHAR'}";
    let impact_types="{'event_id':'VARCHAR','flight_id':'VARCHAR','raw_start_index':'BIGINT','raw_end_index_exclusive':'BIGINT','derived_feature_rule':'VARCHAR','derived_feature_start_index':'BIGINT','derived_feature_end_index_exclusive':'BIGINT','detection_window_rule':'VARCHAR','detection_window_start_index':'BIGINT','detection_window_end_index_exclusive':'BIGINT'}";
    let change_types="{'record_id':'VARCHAR','event_ids_json':'VARCHAR','anomaly_types_json':'VARCHAR','changed_fields_json':'VARCHAR'}";
    let event_parquet=output.join("injection_events.parquet");let impact_parquet=output.join("injection_impacts.parquet");let label_parquet=output.join("record_labels.parquet");
    db.execute_batch(&format!("COPY (SELECT * FROM read_csv({},header=true,columns={event_types})) TO {} (FORMAT PARQUET, COMPRESSION ZSTD); COPY (SELECT * FROM read_csv({},header=true,columns={impact_types})) TO {} (FORMAT PARQUET, COMPRESSION ZSTD); CREATE TEMP VIEW changed_labels AS SELECT * FROM read_csv({},header=true,columns={change_types}); COPY (SELECT o.record_id,o.flight_id,o.split,o.injected_label,o.precheck_label,o.injected_label AS is_value_changed,coalesce(c.event_ids_json,'[]') AS event_ids_json,coalesce(c.anomaly_types_json,'[]') AS anomaly_types_json,coalesce(c.changed_fields_json,'[]') AS changed_fields_json FROM read_parquet({}) o LEFT JOIN changed_labels c USING(record_id)) TO {} (FORMAT PARQUET, COMPRESSION ZSTD); COPY (SELECT s.* EXCLUDE(segment_label), CAST(CASE WHEN s.precheck_segment=1 OR e.segment_id IS NOT NULL THEN 1 ELSE 0 END AS INTEGER) AS segment_label FROM planned_segments s LEFT JOIN (SELECT DISTINCT segment_id FROM read_parquet({}) WHERE split IN ('train','val')) e USING(segment_id)) TO {} (FORMAT PARQUET, COMPRESSION ZSTD)",path(&event_csv)?,path(&event_parquet)?,path(&impact_csv)?,path(&impact_parquet)?,path(&change_csv)?,path(&output.join("observations.parquet"))?,path(&label_parquet)?,path(&event_parquet)?,path(&output.join("segments.parquet"))?))?;
    let labels:i64=db.query_row(&format!("SELECT count(*) FROM read_parquet({}) WHERE injected_label=1",path(&label_parquet)?),[],|row|row.get(0))?;
    let invalid_changes:i64=db.query_row(&format!("SELECT count(*) FROM (SELECT coalesce(p.record_id,c.record_id) id FROM read_parquet({}) p FULL OUTER JOIN changed_labels c USING(record_id) WHERE p.record_id IS NULL OR c.record_id IS NULL)",path(&patch_parquet)?),[],|row|row.get(0))?;
    let duplicate_changes:i64=db.query_row("SELECT count(*) FROM (SELECT record_id FROM changed_labels GROUP BY record_id HAVING count(*)<>1)",[],|row|row.get(0))?;
    let bad_events:i64=db.query_row(&format!("SELECT count(*) FROM read_parquet({}) e LEFT JOIN planned_segments s ON e.segment_id=s.segment_id LEFT JOIN read_parquet({}) d ON e.donor_flight_id=d.flight_id WHERE e.start_index<0 OR e.end_index_exclusive<=e.start_index OR e.n_changed_points<=0 OR (e.split='test' AND e.segment_id IS NOT NULL) OR (e.split IN ('train','val') AND (s.precheck_segment<>0 OR s.segment_id IS NULL OR s.injection_plan<>'abnormal' OR s.split<>e.split OR s.points<{required} OR s.flight_id<>e.flight_id OR e.start_index<s.start_index OR e.end_index_exclusive>s.end_index_exclusive)) OR (e.donor_flight_id IS NOT NULL AND (d.flight_id IS NULL OR d.split<>e.split OR d.flight_id=e.flight_id))",path(&event_parquet)?,path(&splits)?),[],|row|row.get(0))?;
    let duplicate_test_events:i64=db.query_row(&format!("SELECT count(*) FROM (SELECT flight_id FROM read_parquet({}) WHERE split='test' GROUP BY flight_id HAVING count(*)>1)",path(&event_parquet)?),[],|row|row.get(0))?;
    if labels!=changed as i64 || invalid_changes!=0 || duplicate_changes!=0 || bad_events!=0 || duplicate_test_events!=0{return Err("事件、片段、供体或实际变更账本验收失败".into());}
    db.execute_batch(&format!("CREATE TEMP TABLE physical_skips AS
        SELECT flight_id,split,segment_id,count(*) n
        FROM read_csv({},header=true,columns={{'flight_id':'VARCHAR','split':'VARCHAR','segment_id':'VARCHAR'}})
        GROUP BY flight_id,split,segment_id;
        CREATE TEMP TABLE segment_event_stats AS
        SELECT segment_id,count(*) n,count(DISTINCT event_type) type_count,
               CASE WHEN count(DISTINCT event_type)=1 THEN min(event_type) END event_type,
               to_json(list(DISTINCT event_type ORDER BY event_type))::VARCHAR event_types_json
        FROM read_parquet({}) WHERE split IN ('train','val') GROUP BY segment_id",
        path(&physical_skips_csv)?,path(&event_parquet)?))?;
    let invalid_skips:i64=db.query_row(&format!("SELECT count(*) FROM physical_skips p
        LEFT JOIN planned_segments s USING(segment_id)
        WHERE s.segment_id IS NULL OR s.flight_id<>p.flight_id OR p.split<>s.split OR p.split NOT IN ('train','val')
            OR s.injection_plan<>'abnormal' OR s.precheck_segment<>0 OR s.points<{required}"),[],|r|r.get(0))?;
    let same=segment_type_mode==SegmentTypeMode::Same;
    let (eligible_missing,over_budget,mixed_in_same):(i64,i64,i64)=db.query_row(&format!("SELECT
        count(*) FILTER (WHERE s.injection_plan='abnormal' AND s.precheck_segment=0 AND s.points >= {required} AND e.n IS NULL AND p.segment_id IS NULL),
        count(*) FILTER (WHERE coalesce(e.n,0)+coalesce(p.n,0)>{segment_events}),
        count(*) FILTER (WHERE {same} AND e.type_count>1)
        FROM planned_segments s LEFT JOIN segment_event_stats e USING(segment_id)
        LEFT JOIN physical_skips p USING(segment_id)"),[],|r|Ok((r.get(0)?,r.get(1)?,r.get(2)?)))?;
    let overlapping:i64=db.query_row(&format!("SELECT count(*) FROM (
        SELECT start_index,lag(end_index_exclusive) OVER (PARTITION BY flight_id ORDER BY start_index) previous_end
        FROM read_parquet({})) WHERE previous_end>start_index",path(&event_parquet)?),[],|r|r.get(0))?;
    let (physical_train,physical_val):(i64,i64)=db.query_row("SELECT count(*) FILTER (WHERE split='train'),count(*) FILTER (WHERE split='val') FROM physical_skips",[],|r|Ok((r.get(0)?,r.get(1)?)))?;
    let physical_test:i64=db.query_row("SELECT count(*) FROM injected WHERE split='test' AND injection_outcome='skipped_no_physical_window'",[],|r|r.get(0))?;
    tracing::info!("片段注入验收：最低点数={required}；合格未注入={eligible_missing}；超出目标={over_budget}；同类模式出现多类={mixed_in_same}；事件区间重叠={overlapping}；物理跳过：训练片段={physical_train}；验证片段={physical_val}；测试航班={physical_test}");
    if eligible_missing!=0 || over_budget!=0 || mixed_in_same!=0 || overlapping!=0 || invalid_skips!=0 {
        return Err(format!("片段注入验收失败：最低点数={required}；合格未注入={eligible_missing}；超出目标={over_budget}；同类模式出现多类={mixed_in_same}；事件区间重叠={overlapping}；非法物理跳过={invalid_skips}").into());
    }
    let totals:(i64,i64)=db.query_row(&format!("SELECT count(*),count(*) FILTER (WHERE s.flight_label=1) FROM read_parquet({}) o JOIN read_parquet({}) s USING(flight_id)",path(&outcome_parquet)?,path(&splits)?),[],|row|Ok((row.get(0)?,row.get(1)?)))?;
    let segment_totals:(i64,i64)=db.query_row(&format!("SELECT count(*),coalesce(sum(segment_label),0) FROM read_parquet({})",path(&output.join("segments.parquet"))?),[],|row|Ok((row.get(0)?,row.get(1)?)))?;
    let (expert_files,expert_points)=expert::write_experts(&db,&output.join("observations.parquet"),&output.join("segments.parquet"),locate(raw,"train_assignments")?,locate(raw,"validation_assignments")?,&output.join("experts"),workers)?;
    let segment_outcomes=output.join("segment_injection_outcomes.parquet");
    db.execute_batch(&format!("COPY (
        SELECT s.flight_id,s.segment_id,s.points,s.split,s.injection_plan,s.segment_label,s.precheck_segment,e.event_type,
               CASE WHEN s.precheck_segment=1 THEN 'precheck_abnormal' WHEN e.n>0 THEN 'injected'
                    WHEN p.segment_id IS NOT NULL THEN 'skipped_no_physical_window'
                    WHEN s.injection_plan='normal' THEN 'normal_planned' ELSE 'skipped_points_below_minimum' END AS outcome,
               coalesce(e.event_types_json,'[]') event_types_json,
               CASE WHEN s.injection_plan='abnormal' AND s.precheck_segment=0 AND s.points>={required}
                    THEN {segment_events} ELSE 0 END requested_events,
               coalesce(e.n,0) injected_events,coalesce(p.n,0) physical_skipped_events,
               requested_events-injected_events-physical_skipped_events capacity_shortfall
        FROM read_parquet({}) s LEFT JOIN segment_event_stats e USING(segment_id) LEFT JOIN physical_skips p USING(segment_id)
    ) TO {} (FORMAT PARQUET, COMPRESSION ZSTD)",path(&output.join("segments.parquet"))?,path(&segment_outcomes)?))?;
    let mut segment_stats=serde_json::Map::new();
    let sql=format!("SELECT split,count(*) FILTER (WHERE requested_events>0),
        coalesce(sum(requested_events),0),coalesce(sum(injected_events),0),coalesce(sum(physical_skipped_events),0),
        coalesce(sum(capacity_shortfall),0),count(*) FILTER (WHERE requested_events>0 AND injected_events=requested_events)
        FROM read_parquet({}) GROUP BY split ORDER BY split",path(&segment_outcomes)?);
    for row in db.prepare(&sql)?.query_map([],|r|Ok((r.get::<_,String>(0)?,r.get::<_,i64>(1)?,r.get::<_,i64>(2)?,
            r.get::<_,i64>(3)?,r.get::<_,i64>(4)?,r.get::<_,i64>(5)?,r.get::<_,i64>(6)?)))? {
        let (split,eligible,requested,injected,physical,shortfall,complete)=row?;
        tracing::info!("片段事件汇总：分区={split}；合格片段={eligible}；请求事件={requested}；实注事件={injected}；物理跳过事件={physical}；容量缺额={shortfall}；达到目标片段={complete}");
        segment_stats.insert(split,json!({"eligible_segments":eligible,"requested_events":requested,"injected_events":injected,
            "physical_skipped_events":physical,"capacity_shortfall":shortfall,"complete_segments":complete}));
    }
    let (injected_train,injected_val,injected_test):(i64,i64,i64)=db.query_row(&format!("SELECT
        count(DISTINCT flight_id) FILTER (WHERE split='train'),count(DISTINCT flight_id) FILTER (WHERE split='val'),
        count(DISTINCT flight_id) FILTER (WHERE split='test') FROM read_parquet({})",path(&event_parquet)?),
        [],|r|Ok((r.get(0)?,r.get(1)?,r.get(2)?)))?;
    tracing::info!("实际注入航班：训练={injected_train}；验证={injected_val}；测试={injected_test}");
    let (additional_train,additional_val):(i64,i64)=db.query_row(&format!("SELECT
        count(DISTINCT e.segment_id) FILTER (WHERE e.split='train'),count(DISTINCT e.segment_id) FILTER (WHERE e.split='val')
        FROM read_parquet({}) e JOIN additional_segments a USING(flight_id,segment_id,split)",path(&event_parquet)?),
        [],|r|Ok((r.get(0)?,r.get(1)?)))?;
    tracing::info!("初筛航班干净片段实际注入：训练片段={additional_train}；验证片段={additional_val}");
    serde_json::to_writer(File::create(output.join("rust_summary.json"))?,&json!({"observations":merged["observations"],"anomalous_records":merged["anomalous_records"],"normal_records":merged["observations"].as_i64().ok_or("观测数量无效")?-labels,"flights":totals.0,"abnormal_flights":totals.1,"normal_flights":totals.0-totals.1,"processed_flights":completed,"events":event_count,"labeled_segments":segment_totals.0,"anomalous_segments":segment_totals.1,"expert_files":expert_files,"expert_points":expert_points,"engine":"rust_streaming","random_stream":"sha256_counter_v1","donor_sampling":"one_seeded_window_per_flight_v1","injection_workers":injection_workers,"batch_flights":10,"injected_flights_by_split":{"train":injected_train,"val":injected_val,"test":injected_test},"physical_skips":{"train_segments":physical_train,"validation_segments":physical_val,"test_flights":physical_test},"segment_event_counts":segment_stats,"checks_passed":true}))?;
    fs::remove_file(patches_csv)?;fs::remove_file(results_csv)?;fs::remove_file(event_csv)?;fs::remove_file(impact_csv)?;fs::remove_file(change_csv)?;
    fs::remove_file(events_json)?;
    fs::remove_file(physical_skips_csv)?;
    fs::remove_file(effective_splits)?;
    Ok(())
}
