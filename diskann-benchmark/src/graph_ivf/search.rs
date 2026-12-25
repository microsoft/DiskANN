/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{fmt, sync::Mutex, time::Instant};

use serde::{Deserialize, Serialize};

use diskann::utils::VectorRepr;
use diskann_benchmark_runner::utils::{fmt::Table, MicroSeconds};
use diskann_graphivf::{GraphIvfIndex, SearchParams};
use diskann_providers::storage::FileStorageProvider;
use diskann_tools::utils::{search_index_utils, KRecallAtN, TruthSet};
use diskann_utils::views::Matrix;

use crate::{
    graph_ivf::{
        build::{to_centroid_search, to_graphivf_metric},
        element::GraphIvfElement,
    },
    inputs::graph_ivf::{CentroidSearchConfig, GraphIvfLoad, GraphIvfSearchPhase, RecallAt},
    utils::{datafiles, SimilarityMeasure},
};

/// Recall at one `k`, as a percentage.
#[derive(Serialize, Deserialize, Debug)]
pub(super) struct RecallPoint {
    pub(super) at: u32,
    pub(super) recall: f32,
}

/// Score one result buffer at every configured `k`.
///
/// `result_ids` is `k_max` deep and distance-ordered, so its first `k` entries
/// are exactly what a search of depth `k` would have returned. That is what
/// lets a single sweep answer for every `k` instead of one sweep per `k`.
pub(super) fn recall_points(
    recall_at: &RecallAt,
    num_queries: usize,
    gt: &TruthSet,
    result_ids: &[u32],
    k_max: usize,
) -> anyhow::Result<Vec<RecallPoint>> {
    anyhow::ensure!(
        gt.index_num_points >= num_queries,
        "groundtruth has {} queries but search produced results for {num_queries}",
        gt.index_num_points,
    );
    // `calculate_recall` reads `k` ids per groundtruth row; a row shorter than
    // that would silently spill into the next query's row rather than fail.
    anyhow::ensure!(
        gt.index_dimension >= k_max,
        "groundtruth has {} neighbors per query but recall_at asks for {k_max}",
        gt.index_dimension,
    );
    anyhow::ensure!(
        result_ids.len() == num_queries.saturating_mul(k_max),
        "result buffer has {} ids but expected {} queries * {k_max} results",
        result_ids.len(),
        num_queries,
    );
    recall_at
        .iter()
        .map(|k| {
            let recall = search_index_utils::calculate_recall(
                num_queries,
                &gt.index_nodes,
                gt.distances.as_ref(),
                gt.index_dimension,
                result_ids,
                k_max as u32,
                KRecallAtN::new(k, k)?,
            )? as f32;
            Ok(RecallPoint { at: k, recall })
        })
        .collect()
}

#[derive(Serialize, Deserialize, Debug)]
pub(super) struct GraphIvfSearchStats {
    pub(super) num_threads: usize,
    pub(super) recall_at: Vec<u32>,
    pub(super) distance: SimilarityMeasure,
    /// How clusters were selected. `centroid_search_alpha` has no effect under
    /// [`CentroidSearchConfig::Exact`].
    pub(super) centroid_search: CentroidSearchConfig,
    pub(super) centroid_search_alpha: f32,
    pub(super) search_results_per_nlist: Vec<GraphIvfSearchResult>,
}

#[derive(Serialize, Deserialize, Debug)]
pub(super) struct GraphIvfSearchResult {
    /// Requested share of the index's clusters.
    pub(super) cluster_fraction: f64,
    /// Concrete number of clusters probed after rounding the fraction up.
    pub(super) nlist: usize,
    pub(super) qps: f32,
    pub(super) mean_latency: MicroSeconds,
    pub(super) p50_latency: MicroSeconds,
    pub(super) p95_latency: MicroSeconds,
    pub(super) p99_latency: MicroSeconds,
    pub(super) p999_latency: MicroSeconds,
    pub(super) disk_p50_latency: MicroSeconds,
    pub(super) disk_p95_latency: MicroSeconds,
    pub(super) disk_p99_latency: MicroSeconds,
    pub(super) io_wall_p95_latency: MicroSeconds,
    pub(super) io_wall_p99_latency: MicroSeconds,
    /// One entry per configured `recall_at`, all from the same sweep.
    pub(super) recalls: Vec<RecallPoint>,
    /// Mean per-query, per-stage latency breakdown (a "layer cake").
    pub(super) breakdown: GraphIvfLatencyBreakdown,
}

/// Mean per-query latency of each search stage, in nanoseconds.
#[derive(Serialize, Deserialize, Debug, Default)]
pub(super) struct GraphIvfLatencyBreakdown {
    pub(super) preprocess_ns: u64,
    pub(super) centroid_search_ns: u64,
    pub(super) plan_coalesce_ns: u64,
    pub(super) alloc_buf_ns: u64,
    pub(super) plan_io_ns: u64,
    pub(super) io_submit_ns: u64,
    pub(super) io_wait_ns: u64,
    pub(super) io_complete_ns: u64,
    pub(super) disk_read_ns: u64,
    pub(super) io_wall_ns: u64,
    pub(super) score_ns: u64,
    pub(super) topk_ns: u64,
    pub(super) other_ns: u64,
    pub(super) total_ns: u64,
    /// Mean non-empty lists probed per query (before coalescing).
    pub(super) lists_read: f64,
    /// Mean disk read requests actually issued per query (after coalescing).
    pub(super) io_count: f64,
    /// Mean `io_uring` wait syscalls per query.
    pub(super) io_batches: f64,
    /// Mean total 4096-aligned bytes fetched from disk per query.
    pub(super) bytes_read: f64,
    /// Mean useful payload bytes belonging to probed clusters per query.
    pub(super) useful_bytes: f64,
    /// Mean skipped gap bytes read due to coalescing per query.
    pub(super) gap_bytes: f64,
    /// Mean corpus vectors scored per query.
    pub(super) candidates_scored: f64,
}

/// Non-atomic per-worker accumulator (merged once after all queries finish,
/// avoiding cross-core atomic contention inside timed queries).
#[derive(Default)]
struct LocalAccum {
    preprocess: u64,
    centroid_search: u64,
    plan_coalesce: u64,
    alloc_buf: u64,
    plan_io: u64,
    io_submit: u64,
    io_wait: u64,
    io_complete: u64,
    disk_read: u64,
    io_wall: u64,
    score: u64,
    topk: u64,
    total: u64,
    lists_read: u64,
    io_count: u64,
    io_batches: u64,
    bytes_read: u64,
    useful_bytes: u64,
    gap_bytes: u64,
    candidates_scored: u64,
}

impl LocalAccum {
    fn record(&mut self, profile: &diskann_graphivf::SearchProfile) {
        self.preprocess += profile.preprocess.as_nanos() as u64;
        self.centroid_search += profile.centroid_search.as_nanos() as u64;
        self.plan_coalesce += profile.plan_coalesce.as_nanos() as u64;
        self.alloc_buf += profile.alloc_buf.as_nanos() as u64;
        self.plan_io += profile.plan_io.as_nanos() as u64;
        self.io_submit += profile.io_submit.as_nanos() as u64;
        self.io_wait += profile.io_wait.as_nanos() as u64;
        self.io_complete += profile.io_complete.as_nanos() as u64;
        self.disk_read += profile.disk_read.as_nanos() as u64;
        self.io_wall += profile.io_wall.as_nanos() as u64;
        self.score += profile.score.as_nanos() as u64;
        self.topk += profile.topk.as_nanos() as u64;
        self.total += profile.total.as_nanos() as u64;
        self.lists_read += profile.lists_read;
        self.io_count += profile.io_count;
        self.io_batches += profile.io_batches;
        self.bytes_read += profile.bytes_read;
        self.useful_bytes += profile.useful_bytes;
        self.gap_bytes += profile.gap_bytes;
        self.candidates_scored += profile.candidates_scored;
    }

    fn merge(&mut self, other: &Self) {
        self.preprocess += other.preprocess;
        self.centroid_search += other.centroid_search;
        self.plan_coalesce += other.plan_coalesce;
        self.alloc_buf += other.alloc_buf;
        self.plan_io += other.plan_io;
        self.io_submit += other.io_submit;
        self.io_wait += other.io_wait;
        self.io_complete += other.io_complete;
        self.disk_read += other.disk_read;
        self.io_wall += other.io_wall;
        self.score += other.score;
        self.topk += other.topk;
        self.total += other.total;
        self.lists_read += other.lists_read;
        self.io_count += other.io_count;
        self.io_batches += other.io_batches;
        self.bytes_read += other.bytes_read;
        self.useful_bytes += other.useful_bytes;
        self.gap_bytes += other.gap_bytes;
        self.candidates_scored += other.candidates_scored;
    }
}

pub(super) fn record_first_error(first_error: &Mutex<Option<String>>, message: String) {
    let mut error = first_error
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if error.is_none() {
        *error = Some(message);
    }
}

pub(super) fn search_graph_ivf<T>(
    index_load: &GraphIvfLoad,
    search_params: &GraphIvfSearchPhase,
) -> anyhow::Result<GraphIvfSearchStats>
where
    T: GraphIvfElement,
{
    // Map the distance measure and decide whether queries must be normalized.
    // Cosine normalizes the corpus at build time, so queries must be normalized
    // to match; L2 / already-normalized cosine leave queries untouched.
    let metric = to_graphivf_metric(search_params.distance)?;
    let normalize_queries = matches!(metric, diskann_graphivf::Metric::Cosine);
    // Normalizing a query means decoding it, scaling, then re-encoding to `T`. That is
    // element-wise only for native types; a quantized row's per-vector metadata would
    // have to be re-derived. Such corpora are expected to be normalized before they are
    // quantized, which is what `cosine_normalized` denotes.
    anyhow::ensure!(
        !(normalize_queries && T::STORED_VERBATIM),
        "{:?} queries cannot be normalized in place; pre-normalize the corpus and queries \
         before quantizing and use `cosine_normalized`",
        T::DATA_TYPE,
    );

    // Load the index from disk.
    let index = GraphIvfIndex::<T>::load(
        std::path::Path::new(&index_load.load_path),
        search_params.num_threads,
        to_centroid_search(index_load.centroid_search),
    )?;
    let dim = index.dim();
    let num_clusters = index.num_clusters();

    // Load the queries (stored as `T`) and optionally normalize them.
    let queries: Matrix<T> = datafiles::load_dataset(datafiles::BinFile(&search_params.queries))?;
    let num_queries = queries.nrows();
    if queries.ncols() != dim {
        anyhow::bail!(
            "query dimension {} does not match index dimension {}",
            queries.ncols(),
            dim
        );
    }
    let prepared: Vec<T> = if normalize_queries {
        prepare_normalized_queries::<T>(&queries)?
    } else {
        queries.as_slice().to_vec()
    };

    // Load the groundtruth.
    let gt = search_index_utils::load_truthset(
        &FileStorageProvider,
        &search_params.groundtruth.to_string_lossy(),
    )?;

    let recall_at = &search_params.recall_at;
    let k_max = recall_at.max() as usize;
    anyhow::ensure!(
        num_clusters > 0,
        "cannot search a graph-IVF index with no clusters"
    );

    // For single-threaded sweeps, create one Searcher up front outside every
    // timed sweep so io_uring setup, register_files, and scratch buffer
    // registration never pollute query latencies or QPS.
    let mut single_searcher = if search_params.num_threads == 1 {
        Some(index.searcher()?)
    } else {
        let _ = index.searcher()?;
        None
    };

    let mut search_results_per_nlist = Vec::with_capacity(search_params.cluster_fractions.len());

    for &cluster_fraction in &search_params.cluster_fractions {
        let nlist = cluster_fraction.nlist(num_clusters);
        let params = SearchParams {
            nlist,
            centroid_search_alpha: search_params.centroid_search_alpha,
            coalesce_gap_bytes: search_params.coalesce_gap_bytes,
        };

        let mut result_ids: Vec<u32> = vec![0; k_max * num_queries];
        let mut latencies_us: Vec<u64> = vec![0; num_queries];
        let mut disk_latencies_us: Vec<u64> = vec![0; num_queries];
        let mut io_wall_latencies_us: Vec<u64> = vec![0; num_queries];
        let mut accum = LocalAccum::default();

        let total_time = if let Some(searcher) = single_searcher.as_mut() {
            let mut results = Vec::with_capacity(k_max);
            let start = Instant::now();
            for q in 0..num_queries {
                let query = &prepared[q * dim..(q + 1) * dim];
                let id_chunk = &mut result_ids[q * k_max..(q + 1) * k_max];
                let profile = searcher.search_profiled_into(query, k_max, &params, &mut results)?;
                for (slot, (id, _dist)) in id_chunk.iter_mut().zip(results.iter()) {
                    *slot = *id;
                }
                latencies_us[q] = profile.total.as_micros() as u64;
                disk_latencies_us[q] = profile.disk_read.as_micros() as u64;
                io_wall_latencies_us[q] = profile.io_wall.as_micros() as u64;
                accum.record(&profile);
            }
            start.elapsed()
        } else {
            let workers = search_params.num_threads.min(num_queries.max(1));
            let chunk_q = num_queries.div_ceil(workers);
            let first_error = Mutex::new(None::<String>);
            let worker_accums = Mutex::new(Vec::<LocalAccum>::with_capacity(workers));
            let barrier = std::sync::Barrier::new(workers);
            let start_time = Mutex::new(None::<Instant>);

            std::thread::scope(|scope| {
                let mut rem_ids = result_ids.as_mut_slice();
                let mut rem_lat = latencies_us.as_mut_slice();
                let mut rem_disk = disk_latencies_us.as_mut_slice();
                let mut rem_wall = io_wall_latencies_us.as_mut_slice();
                let mut q_offset = 0usize;

                for w in 0..workers {
                    let take = chunk_q.min(num_queries.saturating_sub(q_offset));
                    let q_slice = &prepared[q_offset * dim..(q_offset + take) * dim];
                    let (id_part, rest_ids) = rem_ids.split_at_mut(take * k_max);
                    rem_ids = rest_ids;
                    let (lat_part, rest_lat) = rem_lat.split_at_mut(take);
                    rem_lat = rest_lat;
                    let (disk_part, rest_disk) = rem_disk.split_at_mut(take);
                    rem_disk = rest_disk;
                    let (wall_part, rest_wall) = rem_wall.split_at_mut(take);
                    rem_wall = rest_wall;
                    q_offset += take;

                    let index_ref = &index;
                    let first_error_ref = &first_error;
                    let worker_accums_ref = &worker_accums;
                    let barrier_ref = &barrier;
                    let start_time_ref = &start_time;

                    scope.spawn(move || {
                        let searcher = index_ref.searcher();
                        barrier_ref.wait();
                        if w == 0 {
                            *start_time_ref.lock().unwrap_or_else(|p| p.into_inner()) =
                                Some(Instant::now());
                        }
                        barrier_ref.wait();

                        let mut searcher = match searcher {
                            Ok(s) => s,
                            Err(e) => {
                                record_first_error(
                                    first_error_ref,
                                    format!("failed to create a worker searcher: {e:#}"),
                                );
                                return;
                            }
                        };

                        let mut local = LocalAccum::default();
                        let mut results = Vec::with_capacity(k_max);
                        for i in 0..take {
                            let query = &q_slice[i * dim..(i + 1) * dim];
                            let id_chunk = &mut id_part[i * k_max..(i + 1) * k_max];
                            match searcher.search_profiled_into(query, k_max, &params, &mut results)
                            {
                                Ok(profile) => {
                                    for (slot, (id, _dist)) in
                                        id_chunk.iter_mut().zip(results.iter())
                                    {
                                        *slot = *id;
                                    }
                                    lat_part[i] = profile.total.as_micros() as u64;
                                    disk_part[i] = profile.disk_read.as_micros() as u64;
                                    wall_part[i] = profile.io_wall.as_micros() as u64;
                                    local.record(&profile);
                                }
                                Err(e) => {
                                    id_chunk.fill(0);
                                    record_first_error(first_error_ref, format!("{e:#}"));
                                }
                            }
                        }
                        worker_accums_ref
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .push(local);
                    });
                }
            });

            if let Some(error) = first_error
                .into_inner()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
            {
                anyhow::bail!("one or more graph-ivf searches failed: {error}");
            }
            for local in worker_accums
                .into_inner()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
            {
                accum.merge(&local);
            }
            start_time
                .into_inner()
                .unwrap_or_else(|p| p.into_inner())
                .map_or_else(std::time::Duration::default, |s| s.elapsed())
        };

        let recalls = recall_points(recall_at, num_queries, &gt, &result_ids, k_max)?;

        let percentile_of = |samples: &mut [u64], p: f64| -> u64 {
            if samples.is_empty() {
                0
            } else {
                let idx = ((samples.len() as f64 * p).ceil() as usize)
                    .saturating_sub(1)
                    .min(samples.len() - 1);
                samples[idx]
            }
        };
        latencies_us.sort_unstable();
        disk_latencies_us.sort_unstable();
        io_wall_latencies_us.sort_unstable();

        let mean_us = if num_queries > 0 {
            (accum.total / num_queries as u64) / 1_000
        } else {
            0
        };
        let total_secs = total_time.as_secs_f32();

        let qf = num_queries.max(1) as f64;
        let mean_u64 = |v: u64| {
            if num_queries > 0 {
                v / num_queries as u64
            } else {
                0
            }
        };
        let mean_f64 = |v: u64| if num_queries > 0 { v as f64 / qf } else { 0.0 };

        let preprocess_ns = mean_u64(accum.preprocess);
        let centroid_search_ns = mean_u64(accum.centroid_search);
        let plan_coalesce_ns = mean_u64(accum.plan_coalesce);
        let alloc_buf_ns = mean_u64(accum.alloc_buf);
        let plan_io_ns = mean_u64(accum.plan_io);
        let io_submit_ns = mean_u64(accum.io_submit);
        let io_wait_ns = mean_u64(accum.io_wait);
        let io_complete_ns = mean_u64(accum.io_complete);
        let disk_read_ns = mean_u64(accum.disk_read);
        let io_wall_ns = mean_u64(accum.io_wall);
        let score_ns = mean_u64(accum.score);
        let topk_ns = mean_u64(accum.topk);
        let total_ns = mean_u64(accum.total);
        let attributed_ns = preprocess_ns
            + centroid_search_ns
            + plan_coalesce_ns
            + alloc_buf_ns
            + io_submit_ns
            + io_wait_ns
            + io_complete_ns
            + score_ns
            + topk_ns;
        let other_ns = total_ns.saturating_sub(attributed_ns);

        let breakdown = GraphIvfLatencyBreakdown {
            preprocess_ns,
            centroid_search_ns,
            plan_coalesce_ns,
            alloc_buf_ns,
            plan_io_ns,
            io_submit_ns,
            io_wait_ns,
            io_complete_ns,
            disk_read_ns,
            io_wall_ns,
            score_ns,
            topk_ns,
            other_ns,
            total_ns,
            lists_read: mean_f64(accum.lists_read),
            io_count: mean_f64(accum.io_count),
            io_batches: mean_f64(accum.io_batches),
            bytes_read: mean_f64(accum.bytes_read),
            useful_bytes: mean_f64(accum.useful_bytes),
            gap_bytes: mean_f64(accum.gap_bytes),
            candidates_scored: mean_f64(accum.candidates_scored),
        };

        search_results_per_nlist.push(GraphIvfSearchResult {
            cluster_fraction: cluster_fraction.get(),
            nlist,
            qps: if total_secs > 0.0 {
                num_queries as f32 / total_secs
            } else {
                0.0
            },
            mean_latency: MicroSeconds::new(mean_us),
            p50_latency: MicroSeconds::new(percentile_of(&mut latencies_us, 0.50)),
            p95_latency: MicroSeconds::new(percentile_of(&mut latencies_us, 0.95)),
            p99_latency: MicroSeconds::new(percentile_of(&mut latencies_us, 0.99)),
            p999_latency: MicroSeconds::new(percentile_of(&mut latencies_us, 0.999)),
            disk_p50_latency: MicroSeconds::new(percentile_of(&mut disk_latencies_us, 0.50)),
            disk_p95_latency: MicroSeconds::new(percentile_of(&mut disk_latencies_us, 0.95)),
            disk_p99_latency: MicroSeconds::new(percentile_of(&mut disk_latencies_us, 0.99)),
            io_wall_p95_latency: MicroSeconds::new(percentile_of(&mut io_wall_latencies_us, 0.95)),
            io_wall_p99_latency: MicroSeconds::new(percentile_of(&mut io_wall_latencies_us, 0.99)),
            recalls,
            breakdown,
        });
    }

    Ok(GraphIvfSearchStats {
        num_threads: search_params.num_threads,
        recall_at: recall_at.iter().collect(),
        distance: search_params.distance,
        centroid_search: index_load.centroid_search,
        centroid_search_alpha: search_params.centroid_search_alpha,
        search_results_per_nlist,
    })
}

/// L2-normalize every query row, returning a flat row-major buffer of `T`.
fn prepare_normalized_queries<T: VectorRepr>(queries: &Matrix<T>) -> anyhow::Result<Vec<T>> {
    let dim = queries.ncols();
    let mut out: Vec<T> = Vec::with_capacity(queries.nrows() * dim);
    let mut scratch = vec![0.0f32; dim];
    for row in queries.as_slice().chunks_exact(dim) {
        T::as_f32_into(row, &mut scratch)
            .map_err(|e| anyhow::anyhow!("failed to widen query to f32: {e}"))?;
        let norm = scratch.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            for v in scratch.iter_mut() {
                *v /= norm;
            }
        }
        for &v in scratch.iter() {
            out.push(T::from_f32(v).ok_or_else(|| {
                anyhow::anyhow!("normalized query value not representable in target type")
            })?);
        }
    }
    Ok(out)
}

impl fmt::Display for GraphIvfSearchStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // One recall column per configured `k`, between QPS and the latencies.
        let mut header: Vec<String> = vec!["NList".into(), "QPS".into()];
        header.extend(self.recall_at.iter().map(|k| format!("R@{k}")));
        header.extend([
            "MeanUs".into(),
            "P50Us".into(),
            "P95Us".into(),
            "P99Us".into(),
            "P999Us".into(),
            "Clusters%".into(),
        ]);
        let latency_col = 2 + self.recall_at.len();

        let mut table = Table::new(header, self.search_results_per_nlist.len());
        for (i, r) in self.search_results_per_nlist.iter().enumerate() {
            let mut row = table.row(i);
            row.insert(r.nlist.to_string(), 0);
            row.insert(format!("{:.1}", r.qps), 1);
            for (j, p) in r.recalls.iter().enumerate() {
                row.insert(format!("{:.2}", p.recall), 2 + j);
            }
            row.insert(format!("{}", r.mean_latency.as_micros()), latency_col);
            row.insert(format!("{}", r.p50_latency.as_micros()), latency_col + 1);
            row.insert(format!("{}", r.p95_latency.as_micros()), latency_col + 2);
            row.insert(format!("{}", r.p99_latency.as_micros()), latency_col + 3);
            row.insert(format!("{}", r.p999_latency.as_micros()), latency_col + 4);
            row.insert(
                format!("{:.4}", 100.0 * r.cluster_fraction),
                latency_col + 5,
            );
        }
        table.fmt(f)?;

        // Detailed additive E2E latency layer cake (mean microseconds per stage).
        writeln!(f, "\nDetailed E2E latency breakdown (mean us/query):")?;
        let bd_header = [
            "NList", "Preproc", "Centroid", "Coalesce", "AllocBuf", "IoSub", "IoWait", "IoCmp",
            "Score", "TopK", "Other", "Total", "IoWall",
        ];
        let mut bd = Table::new(bd_header, self.search_results_per_nlist.len());
        let us = |ns: u64| format!("{:.2}", ns as f64 / 1e3);
        for (i, r) in self.search_results_per_nlist.iter().enumerate() {
            let b = &r.breakdown;
            let mut row = bd.row(i);
            row.insert(r.nlist.to_string(), 0);
            row.insert(us(b.preprocess_ns), 1);
            row.insert(us(b.centroid_search_ns), 2);
            row.insert(us(b.plan_coalesce_ns), 3);
            row.insert(us(b.alloc_buf_ns), 4);
            row.insert(us(b.io_submit_ns), 5);
            row.insert(us(b.io_wait_ns), 6);
            row.insert(us(b.io_complete_ns), 7);
            row.insert(us(b.score_ns), 8);
            row.insert(us(b.topk_ns), 9);
            row.insert(us(b.other_ns), 10);
            row.insert(us(b.total_ns), 11);
            row.insert(us(b.io_wall_ns), 12);
        }
        bd.fmt(f)?;

        // Disk-read & IoWall latency distribution (us/query).
        writeln!(f, "\nPosting-list I/O latency percentiles (us/query):")?;
        let dp_header = [
            "NList",
            "DiskMean",
            "DiskP50",
            "DiskP95",
            "DiskP99",
            "IoWallMean",
            "IoWallP95",
            "IoWallP99",
        ];
        let mut dp = Table::new(dp_header, self.search_results_per_nlist.len());
        for (i, r) in self.search_results_per_nlist.iter().enumerate() {
            let b = &r.breakdown;
            let mut row = dp.row(i);
            row.insert(r.nlist.to_string(), 0);
            row.insert(us(b.disk_read_ns), 1);
            row.insert(format!("{}", r.disk_p50_latency.as_micros()), 2);
            row.insert(format!("{}", r.disk_p95_latency.as_micros()), 3);
            row.insert(format!("{}", r.disk_p99_latency.as_micros()), 4);
            row.insert(us(b.io_wall_ns), 5);
            row.insert(format!("{}", r.io_wall_p95_latency.as_micros()), 6);
            row.insert(format!("{}", r.io_wall_p99_latency.as_micros()), 7);
        }
        dp.fmt(f)?;

        // Per-query I/O & coalescing volume.
        writeln!(f, "\nSearch I/O & coalescing volume (mean per query):")?;
        let io_header = [
            "NList",
            "Lists",
            "Reads",
            "Batches",
            "Save%",
            "DiskKiB",
            "UsefulKiB",
            "GapKiB",
            "ReadAmp",
            "PtsScored",
        ];
        let mut io = Table::new(io_header, self.search_results_per_nlist.len());
        for (i, r) in self.search_results_per_nlist.iter().enumerate() {
            let b = &r.breakdown;
            let save_pct = if b.lists_read > 0.0 {
                100.0 * (b.lists_read - b.io_count).max(0.0) / b.lists_read
            } else {
                0.0
            };
            let read_amp = if b.useful_bytes > 0.0 {
                b.bytes_read / b.useful_bytes
            } else {
                1.0
            };
            let mut row = io.row(i);
            row.insert(r.nlist.to_string(), 0);
            row.insert(format!("{:.1}", b.lists_read), 1);
            row.insert(format!("{:.1}", b.io_count), 2);
            row.insert(format!("{:.1}", b.io_batches), 3);
            row.insert(format!("{save_pct:.1}%"), 4);
            row.insert(format!("{:.1}", b.bytes_read / 1024.0), 5);
            row.insert(format!("{:.1}", b.useful_bytes / 1024.0), 6);
            row.insert(format!("{:.1}", b.gap_bytes / 1024.0), 7);
            row.insert(format!("{read_amp:.3}x"), 8);
            row.insert(format!("{:.0}", b.candidates_scored), 9);
        }
        io.fmt(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn truthset(num_queries: usize, depth: usize) -> TruthSet {
        TruthSet {
            index_nodes: (0..num_queries * depth).map(|id| id as u32).collect(),
            distances: None,
            index_num_points: num_queries,
            index_dimension: depth,
        }
    }

    #[test]
    fn recall_rejects_too_few_groundtruth_queries() {
        let error = recall_points(
            &RecallAt::new(vec![2]),
            2,
            &truthset(1, 2),
            &[0, 1, 0, 1],
            2,
        )
        .unwrap_err();
        assert!(error.to_string().contains("groundtruth has 1 queries"));
    }

    #[test]
    fn recall_rejects_shallow_groundtruth() {
        let error =
            recall_points(&RecallAt::new(vec![2]), 1, &truthset(1, 1), &[0, 1], 2).unwrap_err();
        assert!(error.to_string().contains("groundtruth has 1 neighbors"));
    }

    #[test]
    fn recall_rejects_wrong_result_buffer_size() {
        let error =
            recall_points(&RecallAt::new(vec![2]), 1, &truthset(1, 2), &[0], 2).unwrap_err();
        assert!(error.to_string().contains("result buffer has 1 ids"));
    }
}
