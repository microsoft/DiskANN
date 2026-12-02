/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Baseline regression tests for single and batch grid insertion followed by search.
//!
//! Every run records list sizes and provider call counts. Full layouts are opt-in via
//! [`super::DUMP_IVF_STATE`]. Sequential and Rayon builds must match in memory, even
//! when their layouts are omitted from the baseline.

use std::{collections::BTreeSet, sync::Arc};

use diskann_quantization::Parallelism;
use diskann_utils::views::rowmajor::Matrix;

use super::{
    DUMP_IVF_STATE,
    helpers::{config, run_search},
    insert::run_insert,
};
use crate::{
    graph::test::synthetic::Grid,
    ivf::{
        Config, ReassignCount,
        test::provider::{Metrics, Provider, Snapshot},
    },
    test::{
        TestFormat, TestRoot,
        cmp::{assert_eq_verbose, verbose_eq},
        get_or_save_test_results_with_format,
        tokio::current_thread_runtime,
    },
};

const SIZE: usize = 100;

/////////////
// Results //
/////////////

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Parameters {
    grid_dims: usize,
    grid_size: usize,
    batch_size: usize,
    split_threshold: usize,
    split_k: usize,
    reassign_count: Option<usize>,
    split_iterations: usize,
}

verbose_eq!(Parameters {
    grid_dims,
    grid_size,
    batch_size,
    split_threshold,
    split_k,
    reassign_count,
    split_iterations,
});

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct GridSearch {
    query: Vec<f32>,
    k: usize,
    /// Full-probe searches store the live-list count, not a sentinel.
    nprobe: usize,
    num_results: usize,
    results: Vec<(u32, f32)>,
    /// Work for this query only, excluding insertion and earlier searches.
    metrics: Metrics,
}

verbose_eq!(GridSearch {
    query,
    k,
    nprobe,
    num_results,
    results,
    metrics,
});

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct ListState {
    id: u32,
    centroid: Vec<f32>,
    members: Vec<u32>,
}

verbose_eq!(ListState {
    id,
    centroid,
    members
});

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct GridInsertBaseline {
    description: String,
    parameters: Parameters,
    num_inserted: usize,
    splits_per_batch: Vec<usize>,
    insert_metrics: Metrics,
    list_sizes: Vec<(u32, usize)>,
    searches: Vec<GridSearch>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    lists: Option<Vec<ListState>>,
}

verbose_eq!(GridInsertBaseline {
    description,
    parameters,
    num_inserted,
    splits_per_batch,
    insert_metrics,
    list_sizes,
    searches,
    lists,
});

/////////////
// Helpers //
/////////////

async fn run_searches(provider: &Provider) -> Vec<GridSearch> {
    let k = 10;
    let (all, dim) = provider.with_snapshot(|s| (s.lists().len(), s.dim()));
    let probes: BTreeSet<_> = [1, 2, all].map(|n| n.min(all)).into_iter().collect();
    let mut searches = Vec::new();
    for coordinate in [-1.0, SIZE as f32] {
        let query = vec![coordinate; dim];
        for &nprobe in &probes {
            let (found, metrics) = run_search(provider, &query, k, nprobe).await;
            searches.push(GridSearch {
                query: query.clone(),
                k,
                nprobe,
                num_results: found.len(),
                results: found
                    .into_iter()
                    .map(|neighbor| neighbor.as_tuple())
                    .collect(),
                metrics,
            });
        }
    }
    searches
}

async fn run_grid(
    batch_size: usize,
    config: Config,
    parallelism: Parallelism,
) -> (GridInsertBaseline, Arc<Snapshot>) {
    let data = Grid::One.data(SIZE);
    let points: Vec<_> = data
        .rows()
        .enumerate()
        .map(|(id, vector)| (u32::try_from(id).unwrap(), vector))
        .collect();
    let provider = Provider::line(&[(0.0, &[])]);
    let mut splits_per_batch = Vec::new();

    for batch in points.chunks(batch_size) {
        let result = run_insert(&config, &provider, batch, parallelism).await;
        splits_per_batch.push(result.stats.splits);
    }

    let snapshot = provider.snapshot();
    // Capture insertion work before search increments the same provider counters.
    let insert_metrics = provider.metrics();
    let searches = run_searches(&provider).await;
    let list_sizes = snapshot
        .lists()
        .iter()
        .map(|(&id, list)| (id, list.members().len()))
        .collect();
    let lists = DUMP_IVF_STATE.then(|| {
        snapshot
            .lists()
            .iter()
            .map(|(&id, list)| ListState {
                id,
                centroid: list.centroid().to_vec(),
                members: list.members().to_vec(),
            })
            .collect()
    });

    let baseline = GridInsertBaseline {
        description: format!(
            "Insert {} grid points in batches of {batch_size}.",
            points.len()
        ),
        parameters: Parameters {
            grid_dims: data.ncols(),
            grid_size: SIZE,
            batch_size,
            split_threshold: config.split_threshold().get(),
            split_k: config.split_k().get(),
            reassign_count: match config.reassign_count() {
                ReassignCount::None => None,
                ReassignCount::Count(n) => Some(n.get()),
            },
            split_iterations: config.split_iterations().get(),
        },
        num_inserted: points.len(),
        splits_per_batch,
        insert_metrics,
        list_sizes,
        searches,
        lists,
    };
    (baseline, snapshot)
}

////////////////
// Test logic //
////////////////

fn check_grid(batch_size: usize, config: Config) {
    let rt = current_thread_runtime();
    let (baseline, sequential_state) =
        rt.block_on(run_grid(batch_size, config, Parallelism::Sequential));

    let reassign = match config.reassign_count() {
        ReassignCount::None => "none".to_owned(),
        ReassignCount::Count(n) => n.to_string(),
    };
    let name = format!(
        "insert_{}_{SIZE}_batch_{batch_size}/k_{}_reassign_{reassign}",
        Grid::One.dim(),
        config.split_k(),
    );
    let mut root = TestRoot::new("ivf/test/cases/grid_insert");
    let expected = get_or_save_test_results_with_format(
        &root.path().push(&name),
        &baseline,
        TestFormat::InlineNumericPairs,
    );
    assert_eq_verbose!(expected, baseline, "{name}");

    let (rayon, rayon_state) = rt.block_on(run_grid(batch_size, config, Parallelism::Rayon));
    assert_eq_verbose!(baseline, rayon, "{name}");
    assert_eq!(sequential_state, rayon_state, "{name}: published state");
}

#[test]
fn single_1d_100_k4_reassign_none() {
    check_grid(1, config(8, 4, 0));
}

#[test]
fn single_1d_100_k4_reassign_2() {
    check_grid(1, config(8, 4, 2));
}

#[test]
fn batch_10_1d_100_k2_reassign_none() {
    check_grid(10, config(8, 2, 0));
}

#[test]
fn batch_10_1d_100_k2_reassign_2() {
    check_grid(10, config(8, 2, 2));
}

#[test]
fn batch_10_1d_100_k4_reassign_2() {
    check_grid(10, config(8, 4, 2));
}

#[test]
fn batch_all_1d_100_k4_reassign_none() {
    check_grid(SIZE, config(8, 4, 0));
}

/////////////////////
// Probe selection //
/////////////////////

#[test]
fn grid_searches_use_distinct_available_probe_counts() {
    let rt = current_thread_runtime();
    let lists: &[(f32, &[f32])] = &[(0.0, &[0.0]), (10.0, &[10.0]), (20.0, &[20.0])];
    let cases: [(usize, &[usize]); 3] = [(1, &[1]), (2, &[1, 2]), (3, &[1, 2, 3])];
    for (count, probes) in cases {
        let provider = Provider::line(&lists[..count]);
        let searches = rt.block_on(run_searches(&provider));
        let actual: Vec<_> = searches.into_iter().map(|s| (s.query, s.nprobe)).collect();
        let expected: Vec<_> = [-1.0, SIZE as f32]
            .into_iter()
            .flat_map(|x| probes.iter().map(move |&n| (vec![x], n)))
            .collect();
        assert_eq!(actual, expected, "{count} lists");
    }
}
