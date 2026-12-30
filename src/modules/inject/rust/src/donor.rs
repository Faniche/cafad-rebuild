//! donor.rs | 2026-11-17 | 同分区真实运动供体窗口 | Codex
use crate::{anomaly::Point,worker::Donor};
use duckdb::Connection;
use sha2::{Digest,Sha256};
use std::{collections::HashMap,path::Path};
type Error=Box<dyn std::error::Error+Send+Sync>;

fn path(value:&Path)->Result<String,Error>{Ok(format!("'{}'",value.to_str().ok_or("路径不是 UTF-8")?.replace('\'',"''")))}

/// 为每个合格来源航班稳定采样一个供体窗口；观测集中查询一次，避免逐目标反复扫描。
pub fn load(source:&Path,flights:&Path,splits:&Path,spill:&Path,window:usize,seed:u64,memory_gb:u64)->Result<Vec<Donor>,Error>{
    if window==0 || memory_gb==0{return Err("供体窗口或内存上限无效".into());}
    let db=Connection::open_in_memory()?;
    db.execute_batch(&format!("SET threads=1; SET memory_limit='{memory_gb}GiB'; SET temp_directory={}; CREATE TEMP TABLE requests(flight_id VARCHAR, split VARCHAR, start_index BIGINT)",path(spill)?))?;
    let mut selected=Vec::new();
    {
        let mut statement=db.prepare(&format!("SELECT f.flight_id,s.split,f.records FROM read_parquet({}) f JOIN read_parquet({}) s USING(flight_id) WHERE f.records >= ? AND NOT s.precheck_abnormal ORDER BY f.flight_id",path(flights)?,path(splits)?))?;
        let mut rows=statement.query([window as i64])?;
        while let Some(row)=rows.next()? {
            let flight:String=row.get(0)?;let split:String=row.get(1)?;let count:i64=row.get(2)?;
            let hash=Sha256::digest(format!("{seed}|donor|{flight}").as_bytes());
            let random=u64::from_be_bytes(hash[..8].try_into().unwrap());
            selected.push((flight,split,(random%((count as u64)-(window as u64)+1)) as i64));
        }
    }
    {
        let tx=db.unchecked_transaction()?;
        {let mut insert=tx.prepare("INSERT INTO requests VALUES (?,?,?)")?;
         for (id,split,start) in &selected {insert.execute(duckdb::params![id,split,start])?;}}
        tx.commit()?;
    }
    let sql=format!("WITH ordered AS (SELECT o.flight_id,o.record_id,o.time_ns,o.longitude_deg,o.latitude_deg,o.geometric_altitude_m,o.barometric_altitude_m,o.heading_deg,o.speed_mps, row_number() OVER(PARTITION BY o.flight_id ORDER BY o.time_ns,o.record_id)-1 AS point_index FROM read_parquet({}) o JOIN requests r USING(flight_id)) SELECT o.flight_id,r.split,r.start_index,o.record_id,o.time_ns,o.longitude_deg,o.latitude_deg,o.geometric_altitude_m,o.barometric_altitude_m,o.heading_deg,o.speed_mps FROM ordered o JOIN requests r USING(flight_id) WHERE o.point_index>=r.start_index AND o.point_index<=r.start_index+{} ORDER BY o.flight_id,o.point_index",path(source)?,window);
    let mut statement=db.prepare(&sql)?;let mut rows=statement.query([])?;
    let mut donors:Vec<Donor>=Vec::new();
    while let Some(row)=rows.next()?{
        let id:String=row.get(0)?;
        if donors.last().is_none_or(|d|d.flight_id!=id){
            let index:i64=row.get(2)?;
            donors.push(Donor{flight_id:id,split:row.get(1)?,start_index:index as usize,points:Vec::with_capacity(window),following_record_id:None});
        }
        let donor=donors.last_mut().ok_or("供体状态无效")?;
        if donor.points.len()==window { donor.following_record_id=Some(row.get(3)?); }
        else { donor.points.push(Point {record_id:row.get(3)?,time_ns:row.get(4)?,longitude_deg:row.get(5)?,latitude_deg:row.get(6)?,geometric_altitude_m:row.get(7)?,barometric_altitude_m:row.get(8)?,heading_deg:row.get(9)?,speed_mps:row.get(10)?}); }
    }
    if donors.len()!=selected.len() || donors.iter().any(|d|d.points.len()!=window){return Err("供体窗口与航班元数据不一致".into());}
    let mut by_split:HashMap<&str,usize>=HashMap::new();for donor in &donors{*by_split.entry(&donor.split).or_default()+=1;}
    tracing::info!(pid=std::process::id(),"供体窗口准备完成：数量={}；分区={:?}",donors.len(),by_split);
    Ok(donors)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    #[test]
    fn donor_windows_follow_split_and_are_reproducible(){
        let root=std::env::temp_dir().join(format!("cafad-donor-{}",std::process::id()));fs::create_dir_all(&root).unwrap();
        let db=Connection::open_in_memory().unwrap();
        let source=path(&root.join("source.parquet")).unwrap();let flights=path(&root.join("flights.parquet")).unwrap();let splits=path(&root.join("splits.parquet")).unwrap();
        db.execute_batch(&format!("COPY (SELECT f.flight_id, f.flight_id || CAST(i AS VARCHAR) record_id, i::BIGINT time_ns,120.0::DOUBLE longitude_deg,30.0::DOUBLE latitude_deg,100.0::DOUBLE geometric_altitude_m,99.0::DOUBLE barometric_altitude_m,90.0::DOUBLE heading_deg,10.0::DOUBLE speed_mps FROM (VALUES ('a'),('b')) f(flight_id),range(12) t(i)) TO {source} (FORMAT PARQUET); COPY (SELECT flight_id,12::BIGINT records FROM (VALUES ('a'),('b')) f(flight_id)) TO {flights} (FORMAT PARQUET); COPY (SELECT 'a' flight_id,'train' split,false precheck_abnormal UNION ALL SELECT 'b','test',false) TO {splits} (FORMAT PARQUET)")).unwrap();
        let get=||load(&root.join("source.parquet"),&root.join("flights.parquet"),&root.join("splits.parquet"),&root.join("spill"),5,42,1).unwrap();
        let a=get();let b=get();assert_eq!(a.len(),2);assert_eq!(a[0].split,"train");assert_eq!(a[1].split,"test");
        assert_eq!(a.iter().map(|x|x.start_index).collect::<Vec<_>>(),b.iter().map(|x|x.start_index).collect::<Vec<_>>());
        assert!(a.iter().all(|x|x.points.len()==5));drop(db);fs::remove_dir_all(root).unwrap();
    }
}
