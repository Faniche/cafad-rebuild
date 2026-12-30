//! pool.rs | 2026-11-17 | 有界的动态航班批次工作池 | Codex
use std::sync::{atomic::{AtomicBool, Ordering}, mpsc, Arc, Mutex};
use std::thread;

/// 从输入迭代器读取航班，每批最多 batch_size 条；工作线程完成后立刻领取下一批。
/// 队列有界，写出由调用方的单个消费者完成；出现错误后停止提交并排空队列。
#[cfg(test)]
pub fn run_batches<T, R, I, F, C>(flights: I, workers: usize, batch_size: usize, run: F, mut consume: C) -> Result<(), String>
where T: Send, R: Send, I: IntoIterator<Item = T> + Send, I::IntoIter: Send,
      F: Fn(Vec<T>) -> Result<R, String> + Sync, C: FnMut(R) -> Result<(), String> {
    if workers == 0 || batch_size == 0 { return Err("工作线程数和批次大小必须大于零".into()); }
    thread::scope(|scope| {
        let stopped = Arc::new(AtomicBool::new(false));
        let (jobs_tx, jobs_rx) = mpsc::sync_channel::<Vec<T>>(workers);
        let jobs_rx = Arc::new(Mutex::new(jobs_rx));
        let (results_tx, results_rx) = mpsc::sync_channel::<Result<R, String>>(workers);
        let producer_stop = Arc::clone(&stopped);
        scope.spawn(move || {
            let mut iter = flights.into_iter();
            loop {
                if producer_stop.load(Ordering::Relaxed) { break; }
                let batch: Vec<T> = iter.by_ref().take(batch_size).collect();
                if batch.is_empty() || jobs_tx.send(batch).is_err() { break; }
            }
        });
        for _ in 0..workers {
            let jobs = Arc::clone(&jobs_rx); let tx = results_tx.clone(); let stop = Arc::clone(&stopped); let f = &run;
            scope.spawn(move || loop {
                let job = match jobs.lock() { Ok(rx) => rx.recv(), Err(_) => { stop.store(true, Ordering::Relaxed); let _ = tx.send(Err("任务队列锁异常".into())); break; } };
                let Ok(batch) = job else { break; };
                if stop.load(Ordering::Relaxed) { continue; }
                let result = f(batch);
                if result.is_err() { stop.store(true, Ordering::Relaxed); }
                if tx.send(result).is_err() { break; }
            });
        }
        drop(results_tx);
        let mut error = None;
        for result in results_rx {
            match result {
                Ok(value) if error.is_none() => if let Err(e) = consume(value) { stopped.store(true, Ordering::Relaxed); error = Some(e); },
                Err(e) if error.is_none() => error = Some(e),
                _ => (),
            }
        }
        match error { Some(e) => Err(e), None => Ok(()) }
    })
}

/// 读取器在独立线程创建其数据库连接；每次提交一批，允许 DuckDB 流式查询。
pub fn run_stream<T, R, P, F, C>(name: &str, workers: usize, produce: P, run: F, mut consume: C) -> Result<(), String>
where T: Send, R: Send, P: FnOnce(&mut dyn FnMut(Vec<T>) -> Result<(), String>) -> Result<(), String> + Send,
      F: Fn(Vec<T>) -> Result<R, String> + Sync, C: FnMut(R) -> Result<(), String> {
    if workers == 0 { return Err("工作线程数必须大于零".into()); }
    thread::scope(|scope| {
        let stopped=Arc::new(AtomicBool::new(false));
        let (jobs_tx,jobs_rx)=mpsc::sync_channel::<Vec<T>>(workers);
        let jobs_rx=Arc::new(Mutex::new(jobs_rx));
        let (results_tx,results_rx)=mpsc::sync_channel::<Result<R,String>>(workers);
        let source_tx=results_tx.clone(); let source_stop=Arc::clone(&stopped);
        thread::Builder::new().name(format!("{name}-reader")).spawn_scoped(scope, move || {
            let mut send=|batch| {
                if source_stop.load(Ordering::Relaxed) { return Err("任务已取消".into()); }
                jobs_tx.send(batch).map_err(|_| "任务队列已关闭".to_owned())
            };
            if let Err(error)=produce(&mut send) {
                if !source_stop.swap(true,Ordering::Relaxed) { let _=source_tx.send(Err(error)); }
            }
        }).map_err(|e| format!("启动 {name} 读取线程失败：{e}"))?;
        for index in 1..=workers {
            let jobs=Arc::clone(&jobs_rx); let tx=results_tx.clone(); let stop=Arc::clone(&stopped); let f=&run;
            thread::Builder::new().name(format!("{name}-{index}")).spawn_scoped(scope, move || loop {
                let job=match jobs.lock(){Ok(rx)=>rx.recv(),Err(_)=>{stop.store(true,Ordering::Relaxed);let _=tx.send(Err("任务队列锁异常".into()));break;}};
                let Ok(batch)=job else {break};
                if stop.load(Ordering::Relaxed) {continue;}
                let result=f(batch); if result.is_err(){stop.store(true,Ordering::Relaxed);}
                if tx.send(result).is_err(){break;}
            }).map_err(|e| format!("启动 {name}-{index} 工作线程失败：{e}"))?;
        }
        drop(results_tx);
        let mut error=None;
        for result in results_rx {match result {
            Ok(value) if error.is_none()=>if let Err(e)=consume(value){stopped.store(true,Ordering::Relaxed);error=Some(e)},
            Err(e) if error.is_none()=>error=Some(e), _=>()
        }}
        match error {Some(e)=>Err(e),None=>Ok(())}
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn all_flights_processed_once_in_batches() {
        let mut values = Vec::new();
        run_batches(0..103, 4, 10, |batch| { assert!(batch.len() <= 10); Ok(batch) }, |v| { values.extend(v); Ok(()) }).unwrap();
        values.sort(); assert_eq!(values, (0..103).collect::<Vec<_>>());
    }
    #[test] fn propagates_worker_and_consumer_errors() {
        assert!(run_batches(0..100, 3, 10, |_| -> Result<(), String> { Err("worker".into()) }, |_| Ok(())).is_err());
        assert!(run_batches(0..100, 3, 10, |_| Ok(()), |_| Err("writer".into())).is_err());
    }
    #[test] fn streaming_reader_errors_propagate() {
        let mut values=Vec::new();
        run_stream("test-worker", 2, |send| {send(vec![1,2])?;send(vec![3])?;Ok(())}, |x| {
            assert!(thread::current().name().unwrap().starts_with("test-worker-"));
            Ok(x)
        }, |x| {values.extend(x);Ok(())}).unwrap();
        values.sort();assert_eq!(values,vec![1,2,3]);
        assert!(run_stream::<i32,(),_,_,_>("test-reader", 2, |_|Err("reader".into()), |_|Ok(()), |_|Ok(())).is_err());
    }
}
