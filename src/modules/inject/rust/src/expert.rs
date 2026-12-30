//! expert.rs | 2026-11-18 | 将已分配片段的最终观测按专家写入 Parquet | Codex
use crate::pool;
use duckdb::Connection;
use std::{fs, path::Path, time::Instant};
type Error=Box<dyn std::error::Error+Send+Sync>;

fn path(p:&Path)->Result<String,Error>{Ok(format!("'{}'",p.to_str().ok_or("路径不是 UTF-8")?.replace('\'',"''")))}

fn copy_group(db: &Connection, source: &Path, destination: &Path) -> Result<(), Error> {
    fs::create_dir(destination)?;
    let group = destination.file_name().ok_or("专家分区缺少名称")?.to_string_lossy();
    let output = destination.join("data_0.parquet");
    let started = Instant::now();
    tracing::info!("开始写专家文件：分区={group}");
    let points: i64 = db.query_row(
        &format!("COPY (SELECT * FROM read_parquet({},hive_partitioning=false)
                  ORDER BY segment_id,time_ns,record_id) TO {} (FORMAT PARQUET,COMPRESSION ZSTD)",
                 path(&source.join("*.parquet"))?, path(&output)?),
        [], |row| row.get(0),
    )?;
    tracing::info!("专家文件写入完成：分区={group}；点数={points}；耗时={:.2}s", started.elapsed().as_secs_f64());
    Ok(())
}

fn consolidate_groups(db: &Connection, parts: &Path, output: &Path, threads: usize) -> Result<(), Error> {
    let groups = fs::read_dir(parts)?.collect::<Result<Vec<_>, _>>()?;
    if groups.is_empty() {
        return Err("专家分区归集未生成数据".into());
    }
    // 共享 DuckDB 内存与临时目录，给各发起查询的 Rust 工作线程及队列留出 CPU 配额。
    let writers = groups.len().min((threads / 2).max(1)).min(threads - 2);
    let db_threads = threads - writers - 1;
    db.execute_batch(&format!("SET threads={db_threads}"))?;
    fs::create_dir(output)?;
    let mut jobs = Vec::with_capacity(groups.len());
    for group in groups {
        let name = group.file_name();
        if !group.file_type()?.is_dir() || !name.to_string_lossy().starts_with("group_id=") {
            return Err(format!("无效专家暂存分区：{}", group.path().display()).into());
        }
        jobs.push((db.try_clone()?, group.path(), output.join(name)));
    }
    tracing::info!("并行写专家文件：分区={}；写入线程={writers}；共享 DuckDB 线程配置={db_threads}；总配额={threads}", jobs.len());
    pool::run_stream("expert-writer", writers,
        move |send| {
            for job in jobs {
                send(vec![job])?;
            }
            Ok(())
        },
        |batch| {
            for (connection, source, destination) in batch {
                copy_group(&connection, &source, &destination)
                    .map_err(|e| format!("专家文件写入失败：分区={}；原因={e}", destination.display()))?;
            }
            Ok(())
        },
        |_| Ok(()),
    )?;
    db.execute_batch(&format!("SET threads={threads}"))?;
    Ok(())
}

/// 并行扫描归集后按专家写成单文件，按片段点数验收，只输出已分配的训练和验证片段。
pub fn write_experts(db:&Connection,observations:&Path,segments:&Path,train:&Path,validation:&Path,output:&Path,threads:usize)->Result<(i64,i64),Error>{
    if threads < 3 { return Err("专家归集需至少 3 个 CPU 配额".into()); }
    let parts=output.with_file_name(".expert_parts");
    let parts_sql=path(&parts)?;
    if parts.exists() || output.exists() { return Err("专家暂存分区或目标目录已存在".into()); }
    db.execute_batch(&format!("CREATE TEMP TABLE expert_assignments AS SELECT group_id,segment_id FROM read_parquet({}) UNION ALL SELECT group_id,segment_id FROM read_parquet({}); CREATE TEMP TABLE expert_segments AS SELECT s.segment_id,s.flight_id,s.start_index,s.end_index_exclusive,s.points,s.split,s.segment_label,s.precheck_segment,a.group_id FROM read_parquet({}) s JOIN expert_assignments a USING(segment_id)",path(train)?,path(validation)?,path(segments)?))?;
    let (assigned,joined,duplicates):(i64,i64,i64)=db.query_row("SELECT (SELECT count(*) FROM expert_assignments),(SELECT count(*) FROM expert_segments),(SELECT count(*) FROM (SELECT segment_id FROM expert_assignments GROUP BY segment_id HAVING count(*)<>1))",[],|r|Ok((r.get(0)?,r.get(1)?,r.get(2)?)))?;
    if assigned==0 || assigned!=joined || duplicates!=0 {return Err(format!("专家分配与片段不一致：分配={assigned}；匹配={joined}；重复={duplicates}").into());}
    tracing::info!(pid=std::process::id(),"开始并行归集专家数据：已分配片段={assigned}；DuckDB线程={threads}；范围=训练和验证");
    db.execute_batch(&format!("SET threads={threads}"))?;
    let started=Instant::now();
    let sql=format!("COPY (WITH f AS (SELECT DISTINCT flight_id FROM expert_segments), ordered AS (SELECT o.*,row_number() OVER (PARTITION BY o.flight_id ORDER BY o.time_ns,o.record_id)-1 AS point_index FROM read_parquet({}) o SEMI JOIN f USING(flight_id)) SELECT s.group_id,s.segment_id,s.segment_label,s.precheck_segment,o.record_id,o.flight_id,o.time_ns,o.longitude_deg,o.latitude_deg,o.geometric_altitude_m,o.barometric_altitude_m,o.heading_deg,o.speed_mps,o.split,o.flight_label,o.injected_label,o.precheck_label FROM ordered o JOIN expert_segments s ON o.flight_id=s.flight_id AND o.point_index>=s.start_index AND o.point_index<s.end_index_exclusive) TO {parts_sql} (FORMAT PARQUET,COMPRESSION ZSTD,PARTITION_BY(group_id))",path(observations)?);
    db.execute_batch(&sql)?;
    tracing::info!("专家暂存分区归集完成：耗时={:.2}s", started.elapsed().as_secs_f64());
    consolidate_groups(db, &parts, output, threads)?;
    let glob=path(&output.join("**/*.parquet"))?;
    let validation=format!("WITH actual AS (
        SELECT segment_id,count(*) n,min(group_id) min_group,max(group_id) max_group,
               min(segment_label) min_label,max(segment_label) max_label,
               min(flight_label) min_flight_label,max(flight_label) max_flight_label
        FROM read_parquet({glob},hive_partitioning=true) GROUP BY segment_id
    ), mismatches AS (
        SELECT coalesce(s.segment_id,a.segment_id) segment_id,s.group_id,a.min_group,a.max_group,
               s.points,a.n,s.segment_label,a.min_label,a.max_label,a.min_flight_label,a.max_flight_label
        FROM expert_segments s FULL OUTER JOIN actual a USING(segment_id)
        WHERE s.segment_id IS NULL OR a.segment_id IS NULL OR s.points<>a.n
           OR s.group_id IS DISTINCT FROM a.min_group OR s.group_id IS DISTINCT FROM a.max_group
           OR s.segment_label<>a.min_label OR s.segment_label<>a.max_label OR a.min_flight_label<>a.max_flight_label
    )");
    let (points,bad):(i64,i64)=db.query_row(&format!("{validation}
        SELECT (SELECT coalesce(sum(n),0) FROM actual),(SELECT count(*) FROM mismatches)"),
        [], |row| Ok((row.get(0)?,row.get(1)?)))?;
    if bad!=0 {
        let example:String=db.query_row(&format!("{validation}
            SELECT to_json(mismatches) FROM mismatches ORDER BY segment_id LIMIT 1"),[],|row|row.get(0))?;
        return Err(format!("专家独立数据验收失败：点数={points}；异常片段={bad}；首个异常片段={example}").into());
    }
    let groups=fs::read_dir(output)?.collect::<Result<Vec<_>,_>>()?;
    for group in &groups {
        if !group.file_type()?.is_dir() {return Err("专家输出包含非分区文件".into());}
        let files=fs::read_dir(group.path())?.collect::<Result<Vec<_>,_>>()?;
        if files.len()!=1 || files[0].path().extension().and_then(|x|x.to_str())!=Some("parquet") {
            return Err(format!("专家分区必须恰有一个 Parquet：{}；文件数={}",group.path().display(),files.len()).into());
        }
    }
    fs::remove_dir_all(&parts)?;
    tracing::info!(pid=std::process::id(),"专家独立数据验收完成：专家={}；片段={assigned}；点数={points}",groups.len());
    Ok((groups.len() as i64,points))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_export_preserves_expert_membership_and_one_file_per_group() {
        let root = std::env::temp_dir().join(format!("cafad-inject-experts-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let observations = root.join("observations.parquet");
        let segments = root.join("segments.parquet");
        let train = root.join("train.parquet");
        let validation = root.join("validation.parquet");
        let output = root.join("experts");
        let db = Connection::open_in_memory().unwrap();
        db.execute_batch(&format!("SET threads=6;
            COPY (
                SELECT 'r'||flight||'_'||tick AS record_id,'f'||flight AS flight_id,tick AS time_ns,
                       110.0::DOUBLE longitude_deg,32.0::DOUBLE latitude_deg,1000.0::DOUBLE geometric_altitude_m,
                       1010.0::DOUBLE barometric_altitude_m,45.0::DOUBLE heading_deg,50.0::DOUBLE speed_mps,
                       CASE flight WHEN 2 THEN 'val' WHEN 3 THEN 'test' ELSE 'train' END AS split,
                       (flight IN (0,2))::INTEGER flight_label,(flight=0 AND tick=7)::INTEGER injected_label,
                       (flight=2 AND tick=11)::INTEGER precheck_label
                FROM range(4) f(flight) CROSS JOIN range(6144) t(tick)
            ) TO {} (FORMAT PARQUET,ROW_GROUP_SIZE 2048);
            COPY (SELECT * FROM (VALUES
                ('s0','f0',0,3072,3072,'train',1,0),('s1','f0',3072,6144,3072,'train',0,0),
                ('s2','f1',0,6144,6144,'train',0,0),('s3','f2',0,6144,6144,'val',1,1)
            ) v(segment_id,flight_id,start_index,end_index_exclusive,points,split,segment_label,precheck_segment))
            TO {} (FORMAT PARQUET);
            COPY (SELECT * FROM (VALUES ('a','s0'),('b','s1'),('b','s2')) v(group_id,segment_id))
            TO {} (FORMAT PARQUET);
            COPY (SELECT 'a' AS group_id,'s3' AS segment_id) TO {} (FORMAT PARQUET);",
            path(&observations).unwrap(), path(&segments).unwrap(), path(&train).unwrap(), path(&validation).unwrap(),
        )).unwrap();
        assert_eq!(write_experts(&db, &observations, &segments, &train, &validation, &output, 6).unwrap(), (2, 18432));
        for group in ["a","b"] {
            assert!(output.join(format!("group_id={group}/data_0.parquet")).is_file());
        }
        let actual: (i64,i64,i64,i64) = db.query_row(&format!("SELECT count(DISTINCT record_id),
            count(*) FILTER (WHERE group_id='a'),sum(injected_label),sum(precheck_label)
            FROM read_parquet({},hive_partitioning=true)", path(&output.join("**/*.parquet")).unwrap()),
            [], |row| Ok((row.get(0)?,row.get(1)?,row.get(2)?,row.get(3)?)),
        ).unwrap();
        assert_eq!(actual, (18432,9216,1,1));
        assert!(!root.join(".expert_parts").exists());
        fs::remove_dir_all(root).unwrap();
    }
}
