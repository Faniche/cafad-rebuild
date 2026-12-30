//! ledger.rs | 2026-11-17 | 异常事件与实际变更记录账本 | Codex
use serde_json::{json,Value};
use std::{fs::File,path::Path};

pub struct Ledger { events:csv::Writer<File>, changes:csv::Writer<File>, impacts:csv::Writer<File> }
impl Ledger {
    pub fn open(directory:&Path)->Result<Self,String>{
        let mut events=csv::Writer::from_path(directory.join(".events.csv")).map_err(|e|e.to_string())?;
        events.write_record(["event_id","flight_id","segment_id","split","event_type","semantics","seed","support_scope","index_basis","interval_convention","start_index","end_index_exclusive","start_record_id","end_record_id_exclusive","start_time_ns","end_time_ns_exclusive","last_affected_time_ns","affected_fields_json","planned_positions_json","planned_record_ids_json","n_target_points","changed_positions_json","changed_record_ids_json","n_changed_points","donor_flight_id","donor_start_index","donor_end_index_exclusive","donor_start_record_id","donor_end_record_id_exclusive","parameters_json"]).map_err(|e|e.to_string())?;
        let mut changes=csv::Writer::from_path(directory.join(".changes.csv")).map_err(|e|e.to_string())?;
        changes.write_record(["record_id","event_ids_json","anomaly_types_json","changed_fields_json"]).map_err(|e|e.to_string())?;
        let mut impacts=csv::Writer::from_path(directory.join(".impacts.csv")).map_err(|e|e.to_string())?;
        impacts.write_record(["event_id","flight_id","raw_start_index","raw_end_index_exclusive","derived_feature_rule","derived_feature_start_index","derived_feature_end_index_exclusive","detection_window_rule","detection_window_start_index","detection_window_end_index_exclusive"]).map_err(|e|e.to_string())?;
        Ok(Self{events,changes,impacts})
    }
    pub fn append(&mut self,event:&Value)->Result<(),String>{
        let text=|key:&str|->String{match &event[key] {Value::String(s)=>s.clone(),Value::Null=>String::new(),v=>v.to_string()}};
        let array=|key:&str|->Result<&Vec<Value>,String>{event[key].as_array().ok_or_else(||format!("事件缺少数组 {key}"))};
        let planned=array("planned_positions")?;let changed=array("changed_positions")?;let ids=array("changed_record_ids")?;let fields=array("changed_fields")?;
        if planned.is_empty()||changed.is_empty()||ids.len()!=changed.len()||fields.len()!=changed.len(){return Err("事件位置账本不一致".into());}
        let donor=&event["donor"];
        let d=|key:&str|->String{match &donor[key] {Value::String(s)=>s.clone(),Value::Null=>String::new(),v=>v.to_string()}};
        self.events.write_record([text("event_id"),text("flight_id"),text("segment_id"),text("split"),text("event_type"),text("semantics"),text("seed"),text("support_scope"),text("index_basis"),text("interval_convention"),text("start_index"),text("end_index_exclusive"),text("start_record_id"),text("end_record_id_exclusive"),text("start_time_ns"),text("end_time_ns_exclusive"),text("last_affected_time_ns"),event["affected_fields"].to_string(),event["planned_positions"].to_string(),event["planned_record_ids"].to_string(),planned.len().to_string(),event["changed_positions"].to_string(),event["changed_record_ids"].to_string(),changed.len().to_string(),d("flight_id"),d("start_index"),d("end_index_exclusive"),d("start_record_id"),d("end_record_id_exclusive"),event["parameters"].to_string()]).map_err(|e|e.to_string())?;
        for ((id,index),field) in ids.iter().zip(changed).zip(fields) {
            if field["index"]!=*index{return Err("变更字段索引不匹配".into());}
            self.changes.write_record([id.as_str().ok_or("记录 ID 无效")?.to_owned(),json!([event["event_id"]]).to_string(),json!([event["event_type"]]).to_string(),field["fields"].to_string()]).map_err(|e|e.to_string())?;
        }
        let begin=changed.first().and_then(Value::as_u64).ok_or("变更开始无效")?;
        let last=changed.last().and_then(Value::as_u64).ok_or("变更结束无效")?;
        let size=event["flight_points"].as_u64().ok_or("缺少航班点数")?;
        self.impacts.write_record([text("event_id"),text("flight_id"),text("start_index"),text("end_index_exclusive"),"first_order_feature_may_use_current_and_previous_record".into(),begin.to_string(),(last+2).min(size).to_string(),"not_materialized_until_detect_module".into(),String::new(),String::new()]).map_err(|e|e.to_string())?;
        Ok(())
    }
    pub fn flush(&mut self)->Result<(),String>{self.events.flush().map_err(|e|e.to_string())?;self.changes.flush().map_err(|e|e.to_string())?;self.impacts.flush().map_err(|e|e.to_string())?;Ok(())}
}
