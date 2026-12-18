/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Compare vector-only, post-reranked, metadata-aware, and retention search.
//!
//! # Reading This Experiment
//!
//! Each item and query is represented by a list of numbers called a vector. A smaller
//! vector distance means a closer numerical match. We add made-up timestamps to ask:
//! can search find newer items without giving up too much vector similarity?
//!
//! All methods use the same graph. Retention scores discoveries independently while
//! leaving vector-only exploration unchanged; metadata-aware search also changes traversal.
//! The comparison measures both answer quality and the extra time required.
//!
//! Here, `k` is the number of answers requested, `L` is the candidate-list budget used
//! during exploration, and `weight` controls how strongly age affects the score.
//! "Ground truth" means exact answers obtained by checking every stored vector;
//! "recall" is the fraction of those answers the faster graph search actually finds.
//! Our separate relevance check is a numerical proxy, not a human judgment of usefulness.
//!
//! # Reproduce
//!
//! ```text
//! cargo run --release -p diskann-tools --bin timestamp_scoring_bench -- \
//!   --data test_data/sift1m/sift_base.fbin --points 100000 --queries 100 \
//!   --l 20,50,100,200 --weights 0,0.25,1 --repeats 3 \
//!   --methods vanilla,post-rerank,metadata-aware,retention --query-timestamp 365 \
//!   --output target/timestamp-scoring-100k.json
//! ```
//!
//! Input is fbin (u32 rows, u32 dimensions, row-major f32 data, all little-endian).
//! The tool L2-normalizes vectors and uses the following rows as held-out queries.
//! Synthetic timestamps are independent of vectors and uniform over the previous year.
//! Exact GT minimizes squared L2 - weight * 0.5^(age_days / half_life_days), where
//! age_days = max(query_timestamp - timestamp, 0): a recency bonus that halves every
//! half-life. A document without a timestamp receives no bonus.
//! Query timestamps use the same day units as document timestamps; future items have
//! zero age. Retention capacity defaults to L and can be set with --retention-capacity.
//! Relevance is measured separately
//! against each query's vector-only top `relevance_pool`, including ties at the boundary.
//!
//! # Interpreting Results
//!
//! These are synthetic recency preferences and local timings, not production relevance
//! judgments or a claim of universal improvement. Compare against ordinary search with a
//! larger L plus post-reranking; overfetching is a strong alternative. The JSON report
//! retains every run along with the scoring settings used.

use std::{
    fs::File,
    io::{BufReader, BufWriter, Write},
    num::NonZeroUsize,
    path::PathBuf,
    sync::Arc,
    time::Instant,
};

use anyhow::{ensure, Context, Result};
use byteorder::{LittleEndian, ReadBytesExt};
use clap::{Parser, ValueEnum};
use diskann::{
    graph::{
        self,
        ext::{scored_retention::Retained, scored_traversal::Scored},
        search::Knn,
    },
    neighbor::{self, BackInserter, Neighbor},
    provider::DefaultContext,
};
use diskann_providers::{
    index::diskann_async::{new_index, MemoryIndex},
    model::graph::provider::async_::{
        common::{FullPrecision, NoDeletes},
        inmem::{DefaultProviderParameters, SetStartPoints},
    },
};
use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};
use diskann_vector::{
    distance::{Metric, SquaredL2},
    PureDistanceFunction,
};
use rand::{rngs::StdRng, Rng, SeedableRng};
use serde::Serialize;

// Settings supplied on the command line. Defaults reproduce the experiment below;
// changing them lets readers compare accuracy, freshness, and speed at different budgets.
#[derive(Debug, Parser)]
struct Args {
    #[arg(long)]
    data: PathBuf,
    #[arg(long, default_value_t = 100_000)]
    points: usize,
    #[arg(long, default_value_t = 100)]
    queries: usize,
    #[arg(long, default_value_t = 10)]
    k: usize,
    #[arg(long, value_delimiter = ',', default_value = "20,50,100,200")]
    l: Vec<usize>,
    #[arg(long, value_delimiter = ',', default_value = "0,0.25,1")]
    weights: Vec<f32>,
    #[arg(long, default_value_t = 365.0)]
    query_timestamp: f32,
    /// Age, in days, over which the recency bonus halves.
    #[arg(long, default_value_t = 30.0)]
    half_life_days: f32,
    #[arg(
        long,
        value_enum,
        value_delimiter = ',',
        default_value = "vanilla,post-rerank,metadata-aware,retention"
    )]
    methods: Vec<Method>,
    #[arg(long)]
    retention_capacity: Option<NonZeroUsize>,
    #[arg(long, default_value = "8")]
    threads: NonZeroUsize,
    #[arg(long, default_value = "3")]
    repeats: NonZeroUsize,
    #[arg(long, default_value_t = 1000)]
    relevance_pool: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long)]
    output: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Method {
    Vanilla,
    PostRerank,
    MetadataAware,
    Retention,
}

impl Method {
    fn name(self) -> &'static str {
        match self {
            Self::Vanilla => "vanilla",
            Self::PostRerank => "post_rerank",
            Self::MetadataAware => "metadata_aware",
            Self::Retention => "retention",
        }
    }
}

/// Runtime arguments for one query, independent of graph construction.
#[derive(Clone, Copy)]
struct QueryOptions {
    method: Method,
    weight: f32,
    timestamp: Option<f32>,
    half_life_days: f32,
    l: usize,
    k: usize,
    retention_capacity: NonZeroUsize,
}

fn age_days(query_timestamp: f32, timestamp: f32) -> f32 {
    (query_timestamp - timestamp).max(0.0)
}

/// The one scoring rule shared by every method and the exact reference answers:
/// `distance - weight * 0.5^(age / half_life)`. A smaller score is better, a document
/// without a timestamp gets no recency bonus, and future documents count as age zero.
fn score_document(
    distance: f32,
    weight: f32,
    query_timestamp: f32,
    timestamp: Option<f32>,
    half_life_days: f32,
) -> f32 {
    let bonus = timestamp.map_or(0.0, |timestamp| {
        weight * 0.5_f32.powf(age_days(query_timestamp, timestamp) / half_life_days)
    });
    distance - bonus
}

async fn search_query(
    index: &MemoryIndex<f32>,
    vector: &[f32],
    timestamps: &[f32],
    options: QueryOptions,
    output: &mut Vec<Neighbor<u32>>,
) -> Result<graph::index::SearchStats> {
    let params = Knn::new_default(options.l)?;
    let context = DefaultContext;
    let Some(timestamp) = options.timestamp else {
        let mut fixed = vec![Neighbor::default(); options.k];
        let stats = index
            .search(
                params,
                &FullPrecision,
                &context,
                vector,
                &mut BackInserter::new(&mut fixed),
            )
            .await?;
        fixed.truncate(stats.result_count as usize);
        *output = fixed;
        return Ok(stats);
    };
    let score = |id: u32, distance: f32| {
        score_document(
            distance,
            options.weight,
            timestamp,
            timestamps.get(id as usize).copied(),
            options.half_life_days,
        )
    };
    if options.method == Method::PostRerank {
        let stats = index
            .search(params, &FullPrecision, &context, vector, output)
            .await?;
        for neighbor in output.iter_mut() {
            let (id, distance) = neighbor.as_tuple();
            *neighbor = Neighbor::new(id, score(id, distance));
        }
        output.sort_unstable_by(neighbor::ord::fast_distance);
        output.truncate(options.k);
        return Ok(stats);
    }

    let mut fixed = vec![Neighbor::default(); options.k];
    let mut buffer = BackInserter::new(&mut fixed);
    let stats = match options.method {
        Method::Vanilla => {
            index
                .search(params, &FullPrecision, &context, vector, &mut buffer)
                .await?
        }
        Method::MetadataAware => {
            let strategy = Scored::new(FullPrecision, score, |id: &u32, d| score(*id, d));
            index
                .search(params, &strategy, &context, vector, &mut buffer)
                .await?
        }
        Method::Retention => {
            let strategy = Retained::new(
                FullPrecision,
                options.retention_capacity,
                |id: u32, d| timestamps.get(id as usize).map(|_| score(id, d)),
                |id: &u32, d| score(*id, d),
            );
            index
                .search(params, &strategy, &context, vector, &mut buffer)
                .await?
        }
        Method::PostRerank => unreachable!(),
    };
    fixed.truncate(stats.result_count as usize);
    *output = fixed;
    Ok(stats)
}

// Save both the experiment setup and its measurements, so the numbers can be interpreted
// later without relying on whatever settings happen to be the defaults at that time.
#[derive(Serialize)]
struct Report {
    dataset: PathBuf,
    points: usize,
    dimensions: usize,
    queries: usize,
    k: usize,
    seed: u64,
    repeats: usize,
    relevance_pool: usize,
    normalized_vectors: bool,
    timestamp_model: &'static str,
    query_timestamp: f32,
    half_life_days: f32,
    build_seconds: f64,
    ground_truth_seconds: f64,
    measurements: Vec<Measurement>,
}

// One row of results for one method, timestamp weight, and search budget.
// Age and distance measure answer quality; latency and comparisons measure search cost.
#[derive(Serialize)]
struct Measurement {
    method: &'static str,
    weight: f32,
    l: usize,
    retention_capacity: Option<usize>,
    combined_recall: f64,
    relevant_fraction: f64,
    mean_vector_distance: f64,
    mean_age_days: f64,
    p50_query_us: f64,
    p95_query_us: f64,
    mean_comparisons: f64,
}

// Keep two independent reference views for each query: plain vector similarity and
// the exact best answers after adding the timestamp penalty. Fresh does not itself
// mean relevant, so the benchmark reports both rather than combining all judgments.
struct GroundTruth {
    vector_distances: Vec<f32>,
    relevance_cutoff: f32,
    combined: Vec<Vec<u32>>,
}

// Accumulate repeated query measurements before computing a summary row. Individual
// query times are retained so the median and slower-query percentile can be reported.
#[derive(Default)]
struct Totals {
    hits: usize,
    relevant: usize,
    count: usize,
    vector_distance: f64,
    age_days: f64,
    comparisons: u64,
    durations_us: Vec<f64>,
}

// Read a rectangular block of vectors from the binary input. Give each vector length
// one so distance and age can be combined on a more predictable numerical scale.
fn read_matrix(
    reader: &mut impl ReadBytesExt,
    rows: usize,
    dimensions: usize,
) -> Result<rowmajor::Owned<f32>> {
    let mut data = rowmajor::Owned::try_from_element(rows, dimensions, 0.0_f32)?;
    reader.read_f32_into::<LittleEndian>(data.as_mut_slice())?;
    // Reject unusable vectors rather than allowing invalid scores into the comparison.
    for row_index in 0..rows {
        let row = data.row_mut(row_index);
        let norm = row.iter().map(|value| value * value).sum::<f32>().sqrt();
        ensure!(
            norm.is_finite() && norm > 0.0,
            "invalid vector in row {row_index}"
        );
        for value in row {
            *value /= norm;
        }
    }
    Ok(data)
}

// Select the best k items from an already scored collection, then put those answers
// in best-first order. There is no graph approximation in this reference selection.
fn nearest(mut candidates: Vec<Neighbor<u32>>, k: usize) -> Vec<Neighbor<u32>> {
    candidates.select_nth_unstable_by(k - 1, neighbor::ord::fast_distance);
    candidates.truncate(k);
    candidates.sort_unstable_by(neighbor::ord::fast_distance);
    candidates
}

// Establish exact reference answers by comparing each query with every stored vector.
// This expensive work happens outside the timed search, and is shared by all methods.
fn ground_truth(
    base: rowmajor::Ref<'_, f32>,
    queries: rowmajor::Ref<'_, f32>,
    timestamps: &[f32],
    args: &Args,
) -> Vec<GroundTruth> {
    (0..queries.nrows())
        .map(|query_index| {
            // Compute vector similarity once. Reuse these distances for every timestamp
            // weight, so differences in reference answers come only from the policy.
            let distances: Vec<_> = (0..base.nrows())
                .map(|id| SquaredL2::evaluate(queries.row(query_index), base.row(id)))
                .collect();
            // Define the independent relevance guardrail using the vector-only top N.
            // The boundary is a distance, so equally similar items at the cutoff all qualify.
            let relevance_cutoff = *nearest(
                distances
                    .iter()
                    .enumerate()
                    .map(|(id, &distance)| Neighbor::new(id as u32, distance))
                    .collect(),
                args.relevance_pool.min(base.nrows()),
            )
            .last()
            .unwrap()
            .distance();
            // For each age weight, exhaustively score the entire collection and retain
            // its exact top k. Newer items have less age penalty; weight zero ignores age.
            let combined = args
                .weights
                .iter()
                .map(|&weight| {
                    nearest(
                        distances
                            .iter()
                            .enumerate()
                            .map(|(id, &distance)| {
                                Neighbor::new(
                                    id as u32,
                                    score_document(
                                        distance,
                                        weight,
                                        args.query_timestamp,
                                        Some(timestamps[id]),
                                        args.half_life_days,
                                    ),
                                )
                            })
                            .collect(),
                        args.k,
                    )
                    .into_iter()
                    .map(|neighbor| *neighbor.id())
                    .collect()
                })
                .collect();
            GroundTruth {
                vector_distances: distances,
                relevance_cutoff,
                combined,
            }
        })
        .collect()
}

// Run the complete experiment once: load data, build one index, establish reference
// answers, measure the search methods, and optionally save a machine-readable report.
fn main() -> Result<()> {
    run(Args::parse())
}

fn run(args: Args) -> Result<()> {
    // Validate the requested experiment before allocating data or starting a long build.
    ensure!(
        args.points > 0 && args.points < u32::MAX as usize,
        "invalid point count"
    );
    ensure!(args.queries > 0, "queries must be positive");
    ensure!(args.k > 0 && args.k <= args.points, "invalid k");
    ensure!(args.relevance_pool > 0, "relevance pool must be positive");
    ensure!(args.query_timestamp.is_finite(), "invalid query timestamp");
    ensure!(
        args.half_life_days.is_finite() && args.half_life_days > 0.0,
        "half-life must be positive"
    );
    ensure!(!args.methods.is_empty(), "at least one method is required");
    ensure!(
        args.retention_capacity
            .is_none_or(|value| value.get() >= args.k),
        "retention capacity must be at least k"
    );
    ensure!(
        !args.l.is_empty() && args.l.iter().all(|&value| value >= args.k),
        "L must be at least k"
    );
    ensure!(
        !args.weights.is_empty()
            && args
                .weights
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0),
        "invalid weight"
    );

    // The first two numbers in an fbin file describe its rows and vector dimensions.
    // Use an initial block for stored items and the following, separate block for queries.
    let mut reader = BufReader::new(File::open(&args.data).context("open fbin data")?);
    let rows = reader.read_u32::<LittleEndian>()? as usize;
    let dimensions = reader.read_u32::<LittleEndian>()? as usize;
    ensure!(dimensions > 0, "zero dimensions");
    let requested = args
        .points
        .checked_add(args.queries)
        .context("row count overflow")?;
    ensure!(requested <= rows, "need {requested} rows, file has {rows}");
    let base = read_matrix(&mut reader, args.points, dimensions)?;
    let queries = read_matrix(&mut reader, args.queries, dimensions)?;
    // Assign synthetic timestamps independently of vector similarity. The fixed seed
    // makes those timestamps repeatable; query time is supplied separately.
    let mut rng = StdRng::seed_from_u64(args.seed);
    let timestamps: Vec<f32> = (0..args.points)
        .map(|_| rng.random_range(0.0..365.0))
        .collect();
    // Build a normal full-precision vector index, with no timestamps involved in graph
    // construction. All search methods below will use this exact same set of connections.
    let runtime = diskann_benchmark_core::tokio::runtime(args.threads.get())?;
    let config = graph::config::Builder::new(
        32,
        graph::config::MaxDegree::default_slack(),
        100,
        Metric::L2.into(),
    )
    .build()?;
    let parameters = DefaultProviderParameters {
        max_points: args.points,
        frozen_points: diskann::utils::ONE,
        metric: Metric::L2,
        dim: dimensions,
        prefetch_lookahead: None,
        prefetch_cache_line_level: None,
        max_degree: config.max_degree_u32().get(),
    };
    let index: MemoryIndex<f32> = new_index(config, parameters, NoDeletes)?;
    // Start graph exploration near the average stored vector. This is a synthetic entry
    // point, not an extra user item, and it should not be returned as an answer.
    let mut centroid = vec![0.0; dimensions];
    for row in 0..base.nrows() {
        for (sum, value) in centroid.iter_mut().zip(base.row(row)) {
            *sum += value / args.points as f32;
        }
    }
    index
        .provider()
        .set_start_points(std::iter::once(centroid.as_slice()))?;
    let context = DefaultContext;
    // Insert items in batches of 1,000 and report build progress. Build time is recorded
    // separately from query latency, so ingestion does not distort the search comparison.
    let build_start = Instant::now();
    for start in (0..args.points).step_by(1000) {
        let end = start.saturating_add(1000).min(args.points);
        let mut batch = rowmajor::Owned::try_from_element(end - start, dimensions, 0.0_f32)?;
        batch
            .as_mut_slice()
            .copy_from_slice(&base.as_slice()[start * dimensions..end * dimensions]);
        let ids: Arc<[u32]> = (start..end).map(|id| id as u32).collect::<Vec<_>>().into();
        runtime.block_on(index.multi_insert::<_, rowmajor::Owned<f32>>(
            FullPrecision,
            &context,
            Arc::new(batch),
            ids,
        ))?;
        if end % 10_000 == 0 || end == args.points {
            eprintln!(
                "Built {end}/{} vectors in {:.1}s",
                args.points,
                build_start.elapsed().as_secs_f64()
            );
        }
    }
    let build_seconds = build_start.elapsed().as_secs_f64();
    // Compute exact ground truth before timing any query. This scans all vectors, unlike
    // graph search, so it provides a reference rather than a competing fast search method.
    let gt_start = Instant::now();
    let truth = ground_truth(base.as_view(), queries.as_view(), &timestamps, &args);
    let ground_truth_seconds = gt_start.elapsed().as_secs_f64();
    eprintln!("Exact ground truth: {ground_truth_seconds:.2}s");
    let mut measurements = Vec::new();
    println!("weight L method recall relevant mean_L2 age_days p50_us p95_us cmps");

    // Sweep the importance of freshness. Weight zero is a control: all methods should
    // target the same vector-only answers, revealing the scoring wrapper's extra cost.
    for (weight_index, &weight) in args.weights.iter().enumerate() {
        // Give each method the same candidate budget. Larger L usually increases both
        // exploration cost and the chance of finding the desired answers.
        for &search_l in &args.l {
            let mut totals: Vec<Totals> = args.methods.iter().map(|_| Totals::default()).collect();
            let retention_capacity = args
                .retention_capacity
                .unwrap_or(NonZeroUsize::new(search_l).context("L must be positive")?);
            let query_count = args
                .queries
                .checked_mul(args.repeats.get())
                .context("query count overflow")?;
            let run_count = query_count
                .checked_add(args.queries.min(10))
                .context("warmup count overflow")?;
            // Warm up a few queries, then repeat the measured workload. Rotate method
            // order to avoid always giving the same method the first or last cache state.
            for run in 0..run_count {
                let warmup = run < args.queries.min(10);
                let query_index = run % args.queries;
                let query = queries.row(query_index);
                for offset in 0..args.methods.len() {
                    let method = (run + offset) % args.methods.len();
                    let mut output = Vec::new();
                    let options = QueryOptions {
                        method: args.methods[method],
                        weight,
                        timestamp: Some(args.query_timestamp),
                        half_life_days: args.half_life_days,
                        l: search_l,
                        k: args.k,
                        retention_capacity,
                    };
                    // Time the query, including its query-local retention allocation.
                    let started = Instant::now();
                    let stats = runtime.block_on(search_query(
                        &index,
                        query,
                        &timestamps,
                        options,
                        &mut output,
                    ))?;
                    let micros = started.elapsed().as_secs_f64() * 1_000_000.0;
                    ensure!(
                        output.len() == args.k,
                        "search returned fewer than k results"
                    );
                    if warmup {
                        continue;
                    }
                    // Compare returned IDs with exact combined-score answers. Separately
                    // record whether they remain vector-relevant, how far away they are,
                    // how old they are, and how much search work was needed.
                    let total = &mut totals[method];
                    total.durations_us.push(micros);
                    total.comparisons += u64::from(stats.cmps);
                    for neighbor in output {
                        let id = *neighbor.id() as usize;
                        total.count += 1;
                        total.hits += usize::from(
                            truth[query_index].combined[weight_index].contains(&(id as u32)),
                        );
                        total.relevant += usize::from(
                            truth[query_index].vector_distances[id]
                                <= truth[query_index].relevance_cutoff,
                        );
                        total.vector_distance += f64::from(truth[query_index].vector_distances[id]);
                        total.age_days += f64::from(age_days(args.query_timestamp, timestamps[id]));
                    }
                }
            }
            // Summarize quality and cost for this configuration. Recall and relevance
            // are fractions; p50 is median latency and p95 describes the slower-query tail.
            for (&method, mut total) in args.methods.iter().zip(totals) {
                let retention_capacity =
                    (method == Method::Retention).then_some(retention_capacity.get());
                let method = method.name();
                total.durations_us.sort_unstable_by(f64::total_cmp);
                let count = total.count as f64;
                let measurement = Measurement {
                    method,
                    weight,
                    l: search_l,
                    retention_capacity,
                    combined_recall: total.hits as f64 / count,
                    relevant_fraction: total.relevant as f64 / count,
                    mean_vector_distance: total.vector_distance / count,
                    mean_age_days: total.age_days / count,
                    p50_query_us: total.durations_us[total.durations_us.len() / 2],
                    p95_query_us: total.durations_us[(total.durations_us.len() - 1) * 95 / 100],
                    mean_comparisons: total.comparisons as f64 / total.durations_us.len() as f64,
                };
                println!(
                    "{weight:.2} {search_l} {method} {:.3} {:.3} {:.4} {:.1} {:.1} {:.1} {:.0}",
                    measurement.combined_recall,
                    measurement.relevant_fraction,
                    measurement.mean_vector_distance,
                    measurement.mean_age_days,
                    measurement.p50_query_us,
                    measurement.p95_query_us,
                    measurement.mean_comparisons
                );
                measurements.push(measurement);
            }
        }
    }
    // Optionally save every summary row alongside the dataset and policy settings.
    // The output is an experiment report, not a saved index or an extra input dataset.
    if let Some(path) = &args.output {
        let report = Report {
            dataset: args.data.clone(),
            points: args.points,
            dimensions,
            queries: args.queries,
            k: args.k,
            seed: args.seed,
            repeats: args.repeats.get(),
            relevance_pool: args.relevance_pool.min(args.points),
            normalized_vectors: true,
            timestamp_model: "independent uniform document timestamps over days [0, 365)",
            query_timestamp: args.query_timestamp,
            half_life_days: args.half_life_days,
            build_seconds,
            ground_truth_seconds,
            measurements,
        };
        let mut writer = BufWriter::new(File::create(path)?);
        serde_json::to_writer_pretty(&mut writer, &report)?;
        writer.flush()?;
        eprintln!("Report: {}", path.display());
    }
    Ok(())
}

// These fast tests check the measuring tool itself. They use tiny inputs and do not
// rerun the 100k-vector experiment as part of an ordinary test run.
#[cfg(test)]
mod tests {
    use super::*;

    // Make sure reference selection returns exactly the best items in the right order,
    // even when the input arrives unsorted.
    #[test]
    fn nearest_selects_and_sorts_exact_top_k() {
        let candidates = vec![
            Neighbor::new(0, 4.0),
            Neighbor::new(1, 1.0),
            Neighbor::new(2, 3.0),
            Neighbor::new(3, 2.0),
        ];
        let selected = nearest(candidates, 2);
        assert_eq!(selected[0].as_tuple(), (1, 1.0));
        assert_eq!(selected[1].as_tuple(), (3, 2.0));
    }

    // A known 3-4 vector should become a unit-length 0.6-0.8 vector. Also verify that
    // truncated data and zero-length vectors fail instead of contaminating the experiment.
    #[test]
    fn matrix_loading_normalizes_and_rejects_invalid_data() {
        let bytes: Vec<_> = [3.0_f32, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let data = read_matrix(&mut bytes.as_slice(), 1, 2).unwrap();
        assert_eq!(data.as_slice(), &[0.6, 0.8]);
        assert!(read_matrix(&mut [0u8; 4].as_slice(), 1, 2).is_err());
        assert!(read_matrix(&mut [0u8; 8].as_slice(), 1, 2).is_err());
    }

    // Build an example where the closest vector is old and a less similar vector is new.
    // Timestamp preference must change exact GT without redefining vector relevance.
    #[test]
    fn ground_truth_separates_vector_relevance_and_recency() {
        let base = rowmajor::Owned::from_fn(3, 2, |position| {
            [1.0_f32, 0.0, 0.96, 0.28, 0.8, 0.6][position.row * 2 + position.col]
        });
        let queries = rowmajor::Owned::row_vector(vec![1.0, 0.0].into_boxed_slice());
        let args = Args::try_parse_from([
            "bench",
            "--data",
            "unused.fbin",
            "--points",
            "3",
            "--queries",
            "1",
            "--k",
            "1",
            "--weights",
            "0,1",
            "--relevance-pool",
            "1",
        ])
        .unwrap();
        let truth = ground_truth(
            base.as_view(),
            queries.as_view(),
            &[0.0, 180.0, 365.0],
            &args,
        );
        assert_eq!(truth[0].combined, [vec![0], vec![2]]);
        assert_eq!(truth[0].relevance_cutoff, 0.0);
        assert!(truth[0].vector_distances[2] > truth[0].relevance_cutoff);
    }

    #[test]
    fn score_halves_the_recency_bonus_every_half_life() {
        // Age 0 earns the full bonus; one half-life earns half; no timestamp earns none.
        assert_eq!(score_document(1.0, 0.5, 100.0, Some(100.0), 30.0), 0.5);
        assert_eq!(score_document(1.0, 0.5, 100.0, Some(70.0), 30.0), 0.75);
        assert_eq!(score_document(1.0, 0.5, 100.0, Some(40.0), 30.0), 0.875);
        assert_eq!(score_document(1.0, 0.5, 100.0, Some(150.0), 30.0), 0.5);
        assert_eq!(score_document(1.0, 0.5, 100.0, None, 30.0), 1.0);
    }

    #[test]
    fn query_arguments_select_method_timestamp_weight_and_capacity() {
        let args = Args::try_parse_from([
            "bench",
            "--data",
            "unused.fbin",
            "--methods",
            "retention,metadata-aware",
            "--weights",
            "0,2",
            "--query-timestamp",
            "180",
            "--retention-capacity",
            "40",
        ])
        .unwrap();
        assert_eq!(args.methods, [Method::Retention, Method::MetadataAware]);
        assert_eq!(args.weights, [0.0, 2.0]);
        assert_eq!(args.query_timestamp, 180.0);
        assert_eq!(args.half_life_days, 30.0);
        assert_eq!(args.retention_capacity.unwrap().get(), 40);
        assert!(
            Args::try_parse_from(["bench", "--data", "unused.fbin", "--methods", "unknown",])
                .is_err()
        );
        assert!(Args::try_parse_from([
            "bench",
            "--data",
            "unused.fbin",
            "--retention-capacity",
            "0",
        ])
        .is_err());
    }

    #[test]
    fn run_reports_every_method_and_rejects_invalid_settings() {
        let dir = std::env::temp_dir().join(format!("timestamp_bench_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let data = dir.join("data.fbin");
        let output = dir.join("report.json");
        let (rows, dimensions) = (210_u32, 8_u32);
        let mut rng = StdRng::seed_from_u64(7);
        let mut bytes = [rows, dimensions]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        for _ in 0..rows * dimensions {
            bytes.extend(rng.random_range(0.1_f32..1.0).to_le_bytes());
        }
        std::fs::write(&data, bytes).unwrap();

        let data_arg = data.to_str().unwrap();
        let output_arg = output.to_str().unwrap();
        let with = |overrides: &[(&str, &str)]| {
            let mut settings = vec![
                ("--data", data_arg),
                ("--points", "200"),
                ("--queries", "5"),
                ("--k", "5"),
                ("--l", "20"),
                ("--weights", "0,1"),
                ("--repeats", "1"),
                ("--threads", "1"),
            ];
            for &(flag, value) in overrides {
                match settings.iter_mut().find(|setting| setting.0 == flag) {
                    Some(setting) => setting.1 = value,
                    None => settings.push((flag, value)),
                }
            }
            let arguments = std::iter::once("bench")
                .chain(settings.into_iter().flat_map(|(flag, value)| [flag, value]));
            Args::try_parse_from(arguments).unwrap()
        };

        run(with(&[
            ("--output", output_arg),
            ("--retention-capacity", "30"),
        ]))
        .unwrap();
        let report: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&output).unwrap()).unwrap();
        let measurements = report["measurements"].as_array().unwrap();
        assert_eq!(measurements.len(), 2 * 4);
        assert!(measurements.iter().any(|row| row["method"] == "retention"
            && row["retention_capacity"] == 30
            && row["combined_recall"].as_f64().unwrap() > 0.0));
        assert_eq!(report["query_timestamp"], 365.0);

        assert!(run(with(&[("--k", "300")])).is_err());
        assert!(run(with(&[("--l", "3")])).is_err());
        assert!(run(with(&[("--retention-capacity", "2")])).is_err());
        assert!(run(with(&[("--weights", "inf")])).is_err());
        assert!(run(with(&[("--query-timestamp", "NaN")])).is_err());
        assert!(run(with(&[("--queries", "50")])).is_err());
        assert!(run(with(&[("--half-life-days", "0")])).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn query_policy_changes_on_the_same_index() {
        let runtime = diskann_benchmark_core::tokio::runtime(1).unwrap();
        runtime.block_on(async {
            let config = graph::config::Builder::new(
                8,
                graph::config::MaxDegree::default_slack(),
                32,
                Metric::L2.into(),
            )
            .build()
            .unwrap();
            let parameters = DefaultProviderParameters {
                max_points: 16,
                frozen_points: diskann::utils::ONE,
                metric: Metric::L2,
                dim: 2,
                prefetch_lookahead: None,
                prefetch_cache_line_level: None,
                max_degree: config.max_degree_u32().get(),
            };
            let index: MemoryIndex<f32> = new_index(config, parameters, NoDeletes).unwrap();
            let context = DefaultContext;
            index
                .provider()
                .set_start_points(std::iter::once([0.0, 1.0].as_slice()))
                .unwrap();
            let data = rowmajor::Owned::from_fn(16, 2, |position| {
                let angle = position.row as f32 * 0.1;
                if position.col == 0 {
                    angle.cos()
                } else {
                    angle.sin()
                }
            });
            let ids: Arc<[u32]> = (0..16).collect::<Vec<_>>().into();
            index
                .multi_insert::<_, rowmajor::Owned<f32>>(
                    FullPrecision,
                    &context,
                    Arc::new(data),
                    ids,
                )
                .await
                .unwrap();
            let mut timestamps = vec![0.0; 16];
            timestamps[1] = 365.0;
            for method in [
                Method::Vanilla,
                Method::PostRerank,
                Method::MetadataAware,
                Method::Retention,
            ] {
                for (weight, timestamp, half_life, expected) in [
                    (0.0, 365.0, 365.0, 0),
                    (100.0, 365.0, 365.0, 1),
                    (100.0, 0.0, 365.0, 0),
                    (100.0, 365.0, 1e9, 0),
                ] {
                    let options = QueryOptions {
                        method,
                        weight,
                        timestamp: Some(timestamp),
                        half_life_days: half_life,
                        l: 32,
                        k: 1,
                        retention_capacity: NonZeroUsize::new(16).unwrap(),
                    };
                    let mut output = Vec::new();
                    search_query(&index, &[1.0, 0.0], &timestamps, options, &mut output)
                        .await
                        .unwrap();
                    let expected = if method == Method::Vanilla {
                        0
                    } else {
                        expected
                    };
                    assert_eq!(
                        *output[0].id(),
                        expected,
                        "{method:?}, {weight}, {timestamp}, {half_life}"
                    );
                }
                let mut baseline = Vec::new();
                let baseline_stats = search_query(
                    &index,
                    &[1.0, 0.0],
                    &timestamps,
                    QueryOptions {
                        method: Method::Vanilla,
                        weight: 0.0,
                        timestamp: None,
                        half_life_days: 90.0,
                        l: 32,
                        k: 1,
                        retention_capacity: NonZeroUsize::new(1).unwrap(),
                    },
                    &mut baseline,
                )
                .await
                .unwrap();
                let mut output = Vec::new();
                let stats = search_query(
                    &index,
                    &[1.0, 0.0],
                    &timestamps,
                    QueryOptions {
                        method,
                        weight: 100.0,
                        timestamp: None,
                        half_life_days: 90.0,
                        l: 32,
                        k: 1,
                        retention_capacity: NonZeroUsize::new(1).unwrap(),
                    },
                    &mut output,
                )
                .await
                .unwrap();
                assert_eq!(
                    output
                        .into_iter()
                        .map(Neighbor::as_tuple)
                        .collect::<Vec<_>>(),
                    baseline
                        .into_iter()
                        .map(Neighbor::as_tuple)
                        .collect::<Vec<_>>(),
                );
                assert_eq!(stats.cmps, baseline_stats.cmps);
                assert_eq!(stats.hops, baseline_stats.hops);
            }
        });
    }
}
