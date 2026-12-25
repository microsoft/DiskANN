/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Azure Blob Storage direct-read backend for inverted-list blobs using the
//! official Microsoft Azure SDK for Rust (`azure_storage_blob` + `azure_identity`).
//!
//! * Authenticates via VM Managed Identity (`ManagedIdentityCredential`).
//! * Shares one `BlobContainerClient` (and its underlying `reqwest` HTTP
//!   keep-alive connection pool + Entra ID bearer token cache) and one
//!   multi-threaded Tokio runtime across all `Searcher`s of an index.
//! * Uses exact 4-byte-aligned HTTP Range GETs (`BlobClient::download_into`)
//!   with zero OS page cache and zero local disk caching.
//! * Executes reads through a sliding-window async pipeline (default 128
//!   in-flight Range GETs per query, tunable via `GRAPHIVF_AZURE_CONCURRENCY`)
//!   spawned across Tokio worker threads (parallel TLS decryption + socket I/O)
//!   while overlapping CPU SIMD scoring on the calling query thread as each
//!   response arrives.

use std::{
    num::NonZeroUsize,
    sync::Arc,
    time::{Duration, Instant},
};

use azure_core::http::Url;
use azure_identity::ManagedIdentityCredential;
use azure_storage_blob::{models::BlobClientDownloadOptions, BlobContainerClient};
use tokio::{
    runtime::{Builder as RtBuilder, Runtime},
    sync::mpsc,
};

use crate::{blob_io::StreamingIoStats, storage::PlannedRead, GraphIvfError, Result};

/// Default per-query sliding-window HTTP Range GET request cap.
const DEFAULT_AZURE_CONCURRENCY: usize = 96;

/// Default per-query in-flight byte budget (12 MiB). Prevents TCP incast
/// packet drops (and 300 ms Linux RTO spikes) when many 200+ KiB coalesced
/// reads are submitted simultaneously, while allowing full request concurrency
/// for smaller reads.
const DEFAULT_AZURE_INFLIGHT_BYTES: usize = 12 * 1024 * 1024;

/// Default Tokio I/O worker threads for parallel TLS decryption & socket I/O.
const DEFAULT_AZURE_RT_THREADS: usize = 16;

/// Minimum alignment for HTTP Range GET slices (matches `RECORD_ALIGN = 4` so
/// `bytemuck::cast_slice::<u8, u32>` is always aligned with zero 4K padding waste).
pub(crate) const AZURE_READ_ALIGN: u64 = 4;

/// Upper bound on one coalesced read span for Azure Blob HTTP Range GETs
/// (256 KiB). Single HTTP streams on Azure Blob transfer at ~12 MB/s, so
/// capping coalesced spans at 256 KiB cuts HTTP request count while avoiding
/// multi-MiB single-stream stragglers that stall query tail latency.
pub(crate) const AZURE_MAX_COALESCED_BYTES: u64 = 256 * 1024;

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(default)
}

/// Compute a deterministic 4-hex-digit partition hash prefix (`0000..ffff`)
/// from `(prefix, blob_name)` so Azure Blob Storage distributes blobs uniformly
/// across key-range partitions instead of hotspotting a single prefix partition.
pub fn azure_hashed_blob_name(prefix: &str, blob_name: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in prefix
        .as_bytes()
        .iter()
        .chain(std::iter::once(&b'/'))
        .chain(blob_name.as_bytes().iter())
    {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    let bucket = ((h ^ (h >> 32)) as u16) ^ ((h >> 16) as u16);
    format!("{bucket:04x}_{prefix}_{blob_name}")
}

/// Split an Azure Blob specification into `(container_url, optional_hash_prefix)`.
pub(crate) fn parse_azure_spec(spec: &str) -> (String, Option<String>) {
    if let Some((base, hash_prefix)) = spec.split_once('#') {
        let p = hash_prefix.trim_matches('/');
        if !p.is_empty() {
            return (base.trim_end_matches('/').to_string(), Some(p.to_string()));
        }
    }
    (spec.trim_end_matches('/').to_string(), None)
}

/// Shared Azure Blob container handle and multi-threaded Tokio runtime.
pub(crate) struct AzureBlobStore {
    container: BlobContainerClient,
    blob_names: Vec<String>,
    runtime: Runtime,
    concurrency: usize,
    max_in_flight_bytes: usize,
}

impl AzureBlobStore {
    /// Connect to `base_url` (`https://<acct>.blob.core.windows.net/<container>#<prefix>`
    /// for hash-partitioned keys, or `.../<container>/<subdir>`) using VM
    /// Managed Identity and verify connectivity / warm the bearer token cache
    /// without opening any remote file descriptors.
    pub(crate) fn open(base_url: &str, raw_blob_names: Vec<String>) -> Result<Arc<Self>> {
        let (container_str, hash_prefix) = parse_azure_spec(base_url);
        let blob_names: Vec<String> = match &hash_prefix {
            Some(prefix) => raw_blob_names
                .iter()
                .map(|name| azure_hashed_blob_name(prefix, name))
                .collect(),
            None => raw_blob_names,
        };

        let url = Url::parse(&container_str).map_err(|e| {
            GraphIvfError::invalid(format!("invalid Azure Blob URL {base_url:?}: {e}"))
        })?;

        let credential = ManagedIdentityCredential::new(None).map_err(|e| {
            GraphIvfError::invalid(format!("failed to create ManagedIdentityCredential: {e}"))
        })?;

        let container = BlobContainerClient::new(url, Some(credential), None).map_err(|e| {
            GraphIvfError::invalid(format!("failed to create BlobContainerClient: {e}"))
        })?;

        let rt_threads = env_usize("GRAPHIVF_AZURE_RT_THREADS", DEFAULT_AZURE_RT_THREADS);
        let concurrency = env_usize("GRAPHIVF_AZURE_CONCURRENCY", DEFAULT_AZURE_CONCURRENCY);
        let max_in_flight_bytes = env_usize(
            "GRAPHIVF_AZURE_INFLIGHT_BYTES",
            DEFAULT_AZURE_INFLIGHT_BYTES,
        );

        let runtime = RtBuilder::new_multi_thread()
            .worker_threads(rt_threads)
            .enable_all()
            .build()
            .map_err(|e| {
                GraphIvfError::invalid(format!("failed to build Azure tokio runtime: {e}"))
            })?;

        // Warm the Managed Identity OAuth token and verify the first blob exists
        // so query latency never includes cold auth setup.
        if let Some(first_name) = blob_names.first() {
            let probe = container.blob_client(first_name);
            let exists = runtime.block_on(probe.exists()).map_err(|e| {
                GraphIvfError::invalid(format!(
                    "Azure Blob probe failed for {container_str}/{first_name}: {e}"
                ))
            })?;
            if !exists {
                return Err(GraphIvfError::invalid(format!(
                    "Azure Blob does not exist: {container_str}/{first_name}"
                )));
            }
        }

        Ok(Arc::new(Self {
            container,
            blob_names,
            runtime,
            concurrency,
            max_in_flight_bytes,
        }))
    }

    pub(crate) fn reader(self: &Arc<Self>) -> AzureBlobReader {
        AzureBlobReader {
            store: Arc::clone(self),
            buf_pool: Vec::with_capacity(self.concurrency),
        }
    }
}

/// Per-searcher Azure Blob reader with a reusable pool of 4-byte-aligned
/// buffers (`Vec<u32>`) so steady-state queries avoid repeated heap allocations.
pub(crate) struct AzureBlobReader {
    store: Arc<AzureBlobStore>,
    buf_pool: Vec<Vec<u32>>,
}

struct CompletedFetch {
    idx: usize,
    buf: Vec<u32>,
    elapsed_us: u64,
    result: std::result::Result<usize, String>,
}

impl AzureBlobReader {
    fn take_buf(&mut self, byte_len: usize) -> Vec<u32> {
        let words = byte_len.div_ceil(4);
        let mut buf = self.buf_pool.pop().unwrap_or_default();
        if buf.len() < words {
            buf.resize(words, 0);
        }
        buf
    }

    fn return_buf(&mut self, buf: Vec<u32>) {
        if self.buf_pool.len() < self.store.concurrency * 2 {
            self.buf_pool.push(buf);
        }
    }

    /// Execute all `planned_reads` via a sliding-window concurrent Azure Blob
    /// Range GET pipeline and invoke `on_complete(read_idx, bytes)` on the
    /// calling thread as each HTTP response completes.
    pub(crate) fn read_streaming<F>(
        &mut self,
        planned_reads: &[PlannedRead],
        mut on_complete: F,
    ) -> Result<StreamingIoStats>
    where
        F: FnMut(usize, &[u8]),
    {
        if planned_reads.is_empty() {
            return Ok(StreamingIoStats::default());
        }

        for req in planned_reads {
            if (req.blob_id as usize) >= self.store.blob_names.len() {
                return Err(GraphIvfError::invalid(format!(
                    "blob id {} out of range ({} Azure blobs)",
                    req.blob_id,
                    self.store.blob_names.len()
                )));
            }
        }

        let total = planned_reads.len();
        let max_in_flight = self.store.concurrency.min(total);
        let max_in_flight_bytes = self.store.max_in_flight_bytes;
        let handle = self.store.runtime.handle().clone();
        let (tx, mut rx) = mpsc::unbounded_channel::<CompletedFetch>();

        let trace = std::env::var_os("GRAPHIVF_AZURE_TRACE").is_some();
        let mut trace_items: Vec<(u64, u32, u64, usize)> = Vec::new();
        let mut stats = StreamingIoStats::default();
        let mut next_submit = 0usize;
        let mut in_flight = 0usize;
        let mut in_flight_bytes = 0usize;
        let mut first_err: Option<GraphIvfError> = None;

        let spawn_one = |reader: &mut Self, idx: usize| {
            let req = planned_reads[idx];
            let byte_len = req.aligned_len;
            let alloc_t0 = Instant::now();
            let mut buf = reader.take_buf(byte_len);
            let alloc_dt = alloc_t0.elapsed();

            let blob_name = &reader.store.blob_names[req.blob_id as usize];
            let client = reader.store.container.blob_client(blob_name);
            let tx_clone = tx.clone();

            handle.spawn(async move {
                let t_req = Instant::now();
                let bytes_mut: &mut [u8] =
                    &mut bytemuck::cast_slice_mut::<u32, u8>(&mut buf)[..byte_len];
                let range_end = req.aligned_start + byte_len as u64;
                let opts = BlobClientDownloadOptions {
                    range: Some((req.aligned_start..range_end).into()),
                    parallel: NonZeroUsize::new(1),
                    partition_size: NonZeroUsize::new(byte_len.max(1)),
                    ..Default::default()
                };
                let res = client
                    .download_into(bytes_mut, Some(opts))
                    .await
                    .map(|r| r.len)
                    .map_err(|e| format!("{e}"));
                let _ = tx_clone.send(CompletedFetch {
                    idx,
                    buf,
                    elapsed_us: t_req.elapsed().as_micros() as u64,
                    result: res,
                });
            });
            alloc_dt
        };

        // Longest-Processing-Time-first (LPT) dispatch order: start the largest
        // Range GETs first so they never launch near the end and create a tail
        // straggler.
        let mut dispatch_order: Vec<usize> = (0..total).collect();
        dispatch_order.sort_unstable_by(|&a, &b| {
            planned_reads[b]
                .aligned_len
                .cmp(&planned_reads[a].aligned_len)
        });

        let io_wall_start = Instant::now();
        let mut t = io_wall_start;
        let mut last_recv_time = io_wall_start;

        // Prime sliding window up to `max_in_flight` and `max_in_flight_bytes`.
        while next_submit < total && in_flight < max_in_flight {
            let next_idx = dispatch_order[next_submit];
            let next_len = planned_reads[next_idx].aligned_len;
            if in_flight > 0 && in_flight_bytes + next_len > max_in_flight_bytes {
                break;
            }
            let alloc_dt = spawn_one(self, next_idx);
            stats.alloc_buf += alloc_dt;
            next_submit += 1;
            in_flight += 1;
            in_flight_bytes += next_len;
        }
        let now = Instant::now();
        stats.io_submit += now
            .saturating_duration_since(t)
            .saturating_sub(stats.alloc_buf);
        t = now;

        while in_flight > 0 {
            // Block until at least one HTTP Range GET completes, then drain any
            // other already-completed responses without blocking.
            let first_msg = rx.blocking_recv();
            let after_wait = Instant::now();
            stats.io_wait += after_wait.saturating_duration_since(t);
            stats.io_batches += 1;

            let mut batch = Vec::with_capacity(8);
            match first_msg {
                Some(msg) => batch.push(msg),
                None => {
                    first_err.get_or_insert_with(|| {
                        GraphIvfError::invalid("Azure Blob download channel closed unexpectedly")
                    });
                    break;
                }
            }
            while let Ok(msg) = rx.try_recv() {
                batch.push(msg);
            }
            in_flight = in_flight.saturating_sub(batch.len());
            for item in &batch {
                in_flight_bytes =
                    in_flight_bytes.saturating_sub(planned_reads[item.idx].aligned_len);
            }
            let after_complete = Instant::now();
            last_recv_time = after_complete;
            stats.io_complete += after_complete.saturating_duration_since(after_wait);
            t = after_complete;

            // Refill HTTP sliding window BEFORE CPU scoring so Azure Storage
            // stays saturated while this thread scores the completed reads.
            if first_err.is_none() && next_submit < total {
                let mut refill_alloc = Duration::ZERO;
                while next_submit < total && in_flight < max_in_flight {
                    let next_idx = dispatch_order[next_submit];
                    let next_len = planned_reads[next_idx].aligned_len;
                    if in_flight > 0 && in_flight_bytes + next_len > max_in_flight_bytes {
                        break;
                    }
                    refill_alloc += spawn_one(self, next_idx);
                    next_submit += 1;
                    in_flight += 1;
                    in_flight_bytes += next_len;
                }
                let after_refill = Instant::now();
                stats.alloc_buf += refill_alloc;
                stats.io_submit += after_refill
                    .saturating_duration_since(t)
                    .saturating_sub(refill_alloc);
                t = after_refill;
            }

            // Validate and score completed reads on CPU, then recycle buffers.
            for item in batch {
                let req = planned_reads[item.idx];
                if trace {
                    trace_items.push((
                        item.elapsed_us,
                        req.blob_id,
                        req.aligned_start,
                        req.aligned_len,
                    ));
                }
                match item.result {
                    Ok(got) => {
                        if got < req.min_bytes {
                            first_err.get_or_insert_with(|| {
                                GraphIvfError::invalid(format!(
                                    "short Azure Blob read on blob {}: need >= {} bytes, got {got}",
                                    req.blob_id, req.min_bytes
                                ))
                            });
                        } else {
                            stats.bytes_read += got as u64;
                            if first_err.is_none() {
                                let bytes: &[u8] = &bytemuck::cast_slice::<u32, u8>(&item.buf)
                                    [..got.min(req.aligned_len)];
                                on_complete(item.idx, bytes);
                            }
                        }
                    }
                    Err(e) => {
                        first_err.get_or_insert_with(|| {
                            GraphIvfError::invalid(format!(
                                "Azure Blob download failed on blob {} (offset={}, len={}): {e}",
                                req.blob_id, req.aligned_start, req.aligned_len
                            ))
                        });
                    }
                }
                self.return_buf(item.buf);
            }
            let after_score = Instant::now();
            stats.score += after_score.saturating_duration_since(t);
            t = after_score;
        }

        stats.io_wall = last_recv_time.saturating_duration_since(io_wall_start);
        if trace && !trace_items.is_empty() {
            trace_items.sort_unstable_by_key(|b| std::cmp::Reverse(b.0));
            let max_len = trace_items.iter().map(|x| x.3).max().unwrap_or(0);
            let mut per_blob = std::collections::HashMap::<u32, (usize, usize)>::new();
            for &(_, bid, _, len) in &trace_items {
                let e = per_blob.entry(bid).or_default();
                e.0 += 1;
                e.1 += len;
            }
            let hottest = per_blob.into_iter().max_by_key(|(_, (_, bytes))| *bytes);
            eprintln!(
                "[AZ_TRACE] reads={} wall={:.1}ms max_len={}KiB hottest_blob={:?} top5_ms={:?}",
                trace_items.len(),
                stats.io_wall.as_secs_f64() * 1e3,
                max_len / 1024,
                hottest,
                trace_items
                    .iter()
                    .take(5)
                    .map(|&(us, b, off, l)| (us / 1000, b, off / 1024, l / 1024))
                    .collect::<Vec<_>>()
            );
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(stats)
    }
}
