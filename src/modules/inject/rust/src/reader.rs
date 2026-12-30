//! reader.rs | 2026-11-17 | 按航班流式读取待注入观测和片段边界 | Codex
use crate::anomaly::Point;
use crate::plan::Region;
use duckdb::Connection;
use std::{collections::HashMap, path::Path};

type Error = Box<dyn std::error::Error + Send + Sync>;

#[derive(Debug)]
pub struct Flight {
    pub flight_id: String,
    pub split: String,
    pub points: Vec<Point>,
    pub segments: Vec<Region>,
}

fn path(value: &Path) -> Result<String, Error> {
    Ok(format!("'{}'", value.to_str().ok_or("路径不是 UTF-8")?.replace('\'', "''")))
}

/// DuckDB 连接在读线程创建；每批最多 10 条航班，训练/验证使用冻结边界，测试不读片段。
pub fn stream(source: &Path, splits: &Path, segments: &Path, spill: &Path,
              memory_gb: u64, send: &mut dyn FnMut(Vec<Flight>) -> Result<(), String>) -> Result<(), Error> {
    if memory_gb==0 {return Err("内存上限必须大于零".into());}
    let db=Connection::open_in_memory()?;
    db.execute_batch(&format!("SET threads=1; SET memory_limit='{memory_gb}GiB'; SET temp_directory={}",path(spill)?))?;
    let mut regions:HashMap<String,Vec<Region>>=HashMap::new();
    {
        let mut statement=db.prepare(&format!("SELECT flight_id,segment_id,start_index,end_index_exclusive,precheck_segment FROM read_parquet({}) ORDER BY flight_id,start_index",path(segments)?))?;
        let mut rows=statement.query([])?;
        while let Some(row)=rows.next()? {
            let id:String=row.get(0)?; let start:i64=row.get(2)?; let end:i64=row.get(3)?;
            if start<0 || end<=start {return Err("片段索引无效".into());}
            regions.entry(id).or_default().push(Region {segment_id:Some(row.get(1)?),start_index:start as usize,end_index_exclusive:end as usize,precheck_abnormal:row.get::<_,i64>(4)? != 0});
        }
    }
    let sql=format!("SELECT o.flight_id,s.split,o.record_id,o.time_ns,o.longitude_deg,o.latitude_deg,o.geometric_altitude_m,o.barometric_altitude_m,o.heading_deg,o.speed_mps FROM read_parquet({}) o JOIN read_parquet({}) s USING(flight_id) WHERE s.injection_plan='abnormal' AND s.injection_eligible ORDER BY o.flight_id,o.time_ns,o.record_id",path(source)?,path(splits)?);
    let mut statement=db.prepare(&sql)?; let mut rows=statement.query([])?;
    let mut batch:Vec<Flight>=Vec::new(); let mut current:Option<Flight>=None;
    while let Some(row)=rows.next()? {
        let id:String=row.get(0)?;
        if current.as_ref().is_none_or(|f|f.flight_id!=id) {
            if let Some(flight)=current.take() {batch.push(flight);}
            if batch.len()==10 {send(std::mem::take(&mut batch))?;}
            let split:String=row.get(1)?;
            let segments=if split=="test" {Vec::new()} else {regions.remove(&id).ok_or_else(||format!("训练或验证航班缺少冻结片段：{id}"))?};
            current=Some(Flight {flight_id:id,split,points:Vec::new(),segments});
        }
        let flight=current.as_mut().ok_or("航班状态无效")?;
        flight.points.push(Point {record_id:row.get(2)?,time_ns:row.get(3)?,longitude_deg:row.get(4)?,latitude_deg:row.get(5)?,
            geometric_altitude_m:row.get(6)?,barometric_altitude_m:row.get(7)?,heading_deg:row.get(8)?,speed_mps:row.get(9)?});
    }
    if let Some(flight)=current {batch.push(flight);}
    if !batch.is_empty() {send(batch)?;}
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    #[test]
    fn stream_filters_and_groups_flights_without_test_segments() {
        let root=std::env::temp_dir().join(format!("cafad-inject-reader-{}",std::process::id()));
        fs::create_dir_all(&root).unwrap();
        let db=Connection::open_in_memory().unwrap();
        let o=path(&root.join("observations.parquet")).unwrap();
        let s=path(&root.join("splits.parquet")).unwrap();
        let g=path(&root.join("segments.parquet")).unwrap();
        db.execute_batch(&format!("COPY (SELECT 'train' AS flight_id, 'a' AS record_id, 1::BIGINT AS time_ns,120.0::DOUBLE AS longitude_deg,30.0::DOUBLE AS latitude_deg,100.0::DOUBLE AS geometric_altitude_m,99.0::DOUBLE AS barometric_altitude_m,90.0::DOUBLE AS heading_deg,10.0::DOUBLE AS speed_mps UNION ALL SELECT 'test','b',2,120.0,30.0,100.0,99.0,90.0,10.0 UNION ALL SELECT 'normal','c',3,120.0,30.0,100.0,99.0,90.0,10.0) TO {o} (FORMAT PARQUET); \
            COPY (SELECT 'train' flight_id,'train' split,'abnormal' injection_plan,true injection_eligible UNION ALL SELECT 'test','test','abnormal',true UNION ALL SELECT 'normal','train','normal',true) TO {s} (FORMAT PARQUET); \
            COPY (SELECT 'train' flight_id,'seg' segment_id,0::BIGINT start_index,1::BIGINT end_index_exclusive,0::BIGINT precheck_segment) TO {g} (FORMAT PARQUET);" )).unwrap();
        let mut result=Vec::new();
        stream(&root.join("observations.parquet"),&root.join("splits.parquet"),&root.join("segments.parquet"),&root.join("spill"),1,&mut |batch| {result.extend(batch);Ok(())}).unwrap();
        assert_eq!(result.len(),2);
        assert!(result.iter().find(|f|f.split=="test").unwrap().segments.is_empty());
        assert_eq!(result.iter().find(|f|f.split=="train").unwrap().segments.len(),1);
        drop(db);fs::remove_dir_all(root).unwrap();
    }
}
