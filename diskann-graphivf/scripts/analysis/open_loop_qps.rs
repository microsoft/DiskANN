/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Open-loop target-QPS stress runner for `diskann-graphivf` (`minmax8` or `fp16`).
//!
//! Dispatches queries at a fixed target arrival rate (`2, 4, 6, ...` QPS),
//! measures true client-visible E2E latency (`finish - scheduled_arrival`,
//! including queueing wait), pure service latency, and disk read latency, and
//! stops automatically once E2E latency exceeds the configured threshold (e.g.
//! 200 ms).

use std::{
    fs::File,
    path::Path,
    sync::{mpsc, Arc, Mutex},
    time::{Duration, Instant},
};

use diskann_graphivf::{CentroidSearch, GraphIvfIndex, Half, SearchParams, VectorRepr};
use diskann_providers::common::MinMaxElement;
use diskann_utils::{io::read_bin, views::Matrix};

const USAGE: &str = "usage: open_loop_qps <index_prefix> <queries.bin> <cluster_fraction> <coalesce_gap_bytes> <start_qps> <step_qps> <max_qps> <duration_secs> <stop_ms> [minmax8|fp16]";

struct Sample {
    e2e_us: u64,
    queue_us: u64,
    service_us: u64,
    disk_us: u64,
    centroid_us: u64,
    score_us: u64,
}

fn percentile(sorted: &[u64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64 * p).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    sorted[idx] as f64 / 1000.0
}

#[allow(clippy::too_many_arguments)]
fn run_open_loop<T>(
    prefix: &str,
    queries_path: &str,
    cluster_fraction: f64,
    coalesce_gap_bytes: u64,
    start_qps: usize,
    step_qps: usize,
    max_qps: usize,
    duration_secs: f64,
    stop_ms: f64,
) -> Result<(), Box<dyn std::error::Error>>
where
    T: VectorRepr + bytemuck::Pod + Send + Sync + 'static,
{
    let index = Arc::new(GraphIvfIndex::<T>::load(
        Path::new(prefix),
        8,
        CentroidSearch::Graph,
    )?);
    let queries: Matrix<T> = read_bin(&mut File::open(queries_path)?)?;
    let num_queries = queries.nrows();
    let dim = queries.ncols();
    let queries = Arc::new(queries);

    let num_clusters = index.num_clusters();
    let nlist = ((cluster_fraction * num_clusters as f64).ceil() as usize).clamp(1, num_clusters);
    let params = SearchParams {
        nlist,
        centroid_search_alpha: 4.0,
        coalesce_gap_bytes,
    };
    let k = 1000usize;

    // Fixed worker pool so workers never starve open-loop arrivals while still
    // measuring true disk/CPU queueing under load.
    let num_workers = 32usize;
    let (tx, rx) = mpsc::channel::<(usize, Instant)>();
    let rx = Arc::new(Mutex::new(rx));
    let samples = Arc::new(Mutex::new(Vec::<Sample>::new()));
    let ready_barrier = Arc::new(std::sync::Barrier::new(num_workers + 1));

    let is_azure = std::env::var("GRAPHIVF_AZURE_BLOB_URL")
        .ok()
        .is_some_and(|s| !s.trim().is_empty());

    let mut handles = Vec::with_capacity(num_workers);
    for worker_id in 0..num_workers {
        let index = Arc::clone(&index);
        let queries = Arc::clone(&queries);
        let rx = Arc::clone(&rx);
        let samples = Arc::clone(&samples);
        let barrier = Arc::clone(&ready_barrier);
        handles.push(std::thread::spawn(move || -> Result<(), String> {
            let mut searcher = index.searcher().map_err(|e| format!("{e:#}"))?;
            let mut out = Vec::with_capacity(k);
            // Warm up buffer allocation/registration once before timed sweep.
            // For Azure Blob, only worker 0 warms the shared HTTP connection
            // pool so 32 workers do not create a startup thundering herd.
            if !is_azure || worker_id == 0 {
                let _ = searcher.search_profiled_into(queries.row(0), k, &params, &mut out);
            }
            barrier.wait();

            loop {
                let job = {
                    let guard = rx.lock().unwrap_or_else(|p| p.into_inner());
                    guard.recv()
                };
                let Ok((qidx, scheduled)) = job else {
                    break;
                };
                let started = Instant::now();
                let queue_us = started.saturating_duration_since(scheduled).as_micros() as u64;
                let profile = searcher
                    .search_profiled_into(queries.row(qidx), k, &params, &mut out)
                    .map_err(|e| format!("{e:#}"))?;
                let finished = Instant::now();
                let e2e_us = finished.saturating_duration_since(scheduled).as_micros() as u64;
                let mut guard = samples.lock().unwrap_or_else(|p| p.into_inner());
                guard.push(Sample {
                    e2e_us,
                    queue_us,
                    service_us: profile.total.as_micros() as u64,
                    disk_us: profile.disk_read.as_micros() as u64,
                    centroid_us: profile.centroid_search.as_micros() as u64,
                    score_us: profile.score.as_micros() as u64,
                });
            }
            Ok(())
        }));
    }

    ready_barrier.wait();

    println!(
        "Index: {} ({} clusters, nlist={}, dim={}, gap={}B)",
        prefix, num_clusters, nlist, dim, coalesce_gap_bytes
    );
    println!(
        "{:>9} | {:>9} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8} | {:>7} | {:>7}",
        "TargetQPS",
        "ActualQPS",
        "E2E_Mean",
        "E2E_P50",
        "E2E_P95",
        "E2E_P99",
        "QueueMs",
        "SvcMean",
        "DiskMean",
        "CentMs",
        "ScoreMs"
    );
    println!("{}", "-".repeat(116));

    let mut q_cursor = 0usize;
    let mut target_qps = start_qps;
    let mut consecutive_p95_exceeded = 0usize;
    while target_qps <= max_qps {
        {
            samples.lock().unwrap_or_else(|p| p.into_inner()).clear();
        }
        let n_send = ((target_qps as f64) * duration_secs).round().max(16.0) as usize;
        let interval = Duration::from_secs_f64(1.0 / target_qps as f64);

        let sweep_start = Instant::now();
        for i in 0..n_send {
            let scheduled = sweep_start + interval.mul_f64(i as f64);
            let now = Instant::now();
            if scheduled > now {
                let wait = scheduled - now;
                if wait > Duration::from_micros(200) {
                    std::thread::sleep(wait - Duration::from_micros(100));
                }
                while Instant::now() < scheduled {
                    std::hint::spin_loop();
                }
            }
            let qidx = q_cursor % num_queries;
            q_cursor += 1;
            tx.send((qidx, scheduled))?;
        }

        // Wait until all `n_send` queries finish.
        loop {
            let done = samples.lock().unwrap_or_else(|p| p.into_inner()).len();
            if done >= n_send {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        let elapsed = sweep_start.elapsed().as_secs_f64();
        let actual_qps = n_send as f64 / elapsed;

        let collected = {
            let guard = samples.lock().unwrap_or_else(|p| p.into_inner());
            let mut e2e: Vec<u64> = guard.iter().map(|s| s.e2e_us).collect();
            e2e.sort_unstable();
            let n = guard.len().max(1) as f64;
            let e2e_mean = guard.iter().map(|s| s.e2e_us).sum::<u64>() as f64 / n / 1000.0;
            let q_mean = guard.iter().map(|s| s.queue_us).sum::<u64>() as f64 / n / 1000.0;
            let svc_mean = guard.iter().map(|s| s.service_us).sum::<u64>() as f64 / n / 1000.0;
            let disk_mean = guard.iter().map(|s| s.disk_us).sum::<u64>() as f64 / n / 1000.0;
            let cent_mean = guard.iter().map(|s| s.centroid_us).sum::<u64>() as f64 / n / 1000.0;
            let score_mean = guard.iter().map(|s| s.score_us).sum::<u64>() as f64 / n / 1000.0;
            (
                e2e_mean,
                percentile(&e2e, 0.50),
                percentile(&e2e, 0.95),
                percentile(&e2e, 0.99),
                q_mean,
                svc_mean,
                disk_mean,
                cent_mean,
                score_mean,
            )
        };

        println!(
            "{:>9} | {:>9.2} | {:>8.2} | {:>8.2} | {:>8.2} | {:>8.2} | {:>8.2} | {:>8.2} | {:>8.2} | {:>7.2} | {:>7.2}",
            target_qps,
            actual_qps,
            collected.0,
            collected.1,
            collected.2,
            collected.3,
            collected.4,
            collected.5,
            collected.6,
            collected.7,
            collected.8,
        );

        if collected.2 > stop_ms * 2.0 {
            consecutive_p95_exceeded += 1;
        } else {
            consecutive_p95_exceeded = 0;
        }

        if collected.0 > stop_ms || consecutive_p95_exceeded >= 2 {
            println!(
                "  -> STOP at TargetQPS={target_qps}: E2E_Mean={:.1}ms, E2E_P95={:.1}ms (threshold {stop_ms:.0}ms)",
                collected.0, collected.2
            );
            break;
        }

        // Brief cooldown between target-QPS levels so queues are completely empty.
        std::thread::sleep(Duration::from_millis(200));
        target_qps += step_qps;
    }

    drop(tx);
    for h in handles {
        h.join().expect("worker join")?;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let prefix = args.next().ok_or(USAGE)?;
    let queries_path = args.next().ok_or(USAGE)?;
    let cluster_fraction: f64 = args.next().ok_or(USAGE)?.parse()?;
    let coalesce_gap_bytes: u64 = args.next().ok_or(USAGE)?.parse()?;
    let start_qps: usize = args.next().ok_or(USAGE)?.parse()?;
    let step_qps: usize = args.next().ok_or(USAGE)?.parse()?;
    let max_qps: usize = args.next().ok_or(USAGE)?.parse()?;
    let duration_secs: f64 = args.next().ok_or(USAGE)?.parse()?;
    let stop_ms: f64 = args.next().ok_or(USAGE)?.parse()?;
    let dtype = args.next().unwrap_or_else(|| "minmax8".to_string());

    match dtype.as_str() {
        "minmax8" => run_open_loop::<MinMaxElement<8>>(
            &prefix,
            &queries_path,
            cluster_fraction,
            coalesce_gap_bytes,
            start_qps,
            step_qps,
            max_qps,
            duration_secs,
            stop_ms,
        ),
        "fp16" | "f16" | "float16" => run_open_loop::<Half>(
            &prefix,
            &queries_path,
            cluster_fraction,
            coalesce_gap_bytes,
            start_qps,
            step_qps,
            max_qps,
            duration_secs,
            stop_ms,
        ),
        other => Err(format!("unsupported dtype {other:?} (expected minmax8 or fp16)").into()),
    }
}
