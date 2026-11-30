/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Shared test helpers for IVF index test cases.

use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroUsize,
    sync::Arc,
};

use diskann_quantization::Parallelism;
use diskann_vector::{PureDistanceFunction, distance::SquaredL2};

use crate::{
    ANNResult,
    ivf::{
        self, Config, ReassignCount, SearchStats,
        region::Region as _,
        test::provider::{Build, Metrics, Provider, Region, Search, Snapshot},
        traits::BuildAccessor as _,
    },
    neighbor::{Neighbor, ord::fast_distance_total},
    utils::ONE,
};

pub(super) const PARALLELISMS: [Parallelism; 2] = [Parallelism::Sequential, Parallelism::Rayon];

/// One-dimensional configuration with ten Lloyd iterations; zero `neighbors` skips reassignment.
pub(super) fn config(split_threshold: usize, split_k: usize, neighbors: usize) -> Config {
    Config::new(
        ONE,
        NonZeroUsize::new(split_threshold).unwrap(),
        NonZeroUsize::new(split_k).unwrap(),
        NonZeroUsize::new(neighbors).map_or(ReassignCount::None, ReassignCount::Count),
        NonZeroUsize::new(10).unwrap(),
    )
    .unwrap()
}

/// Commit a region operation as one build; any error abandons it.
pub(super) async fn stage<T>(
    provider: &Provider,
    lists: &[u32],
    operation: impl FnOnce(&mut Region<'_>) -> ANNResult<T>,
) -> ANNResult<T> {
    let mut build = Build::new(provider)?;
    let mut region = build.fill(lists.iter().copied()).await?;
    let result = operation(&mut region)?;
    region.finish().await?;
    build.finish().await?;
    Ok(result)
}

/// Verify one search against brute force and the work observed by the provider.
pub(super) async fn run_search(
    provider: &Provider,
    query: &[f32],
    k: usize,
    nprobe: usize,
) -> (Vec<Neighbor<u32>>, Metrics) {
    let snapshot = provider.snapshot();
    let before = provider.metrics();
    let mut found = Vec::new();
    let stats = ivf::search(
        Search::new(provider, query),
        NonZeroUsize::new(k).unwrap(),
        NonZeroUsize::new(nprobe).unwrap(),
        &mut found,
    )
    .await
    .unwrap();

    assert!(
        Arc::ptr_eq(&provider.snapshot(), &snapshot),
        "search must not publish a new snapshot"
    );
    let candidates = scanned_brute_force(&snapshot, query, nprobe);
    assert_neighbors(&found, &candidates, k);

    let metrics = provider.metrics().since(before);
    let lists = snapshot.lists().len();
    metrics.assert_scans(nprobe.min(lists), candidates.len());
    // The provider scores every centroid, then every member of the scanned lists.
    assert_eq!(
        stats,
        SearchStats {
            cmps: lists + metrics.distances,
            lists_scanned: metrics.scan,
            result_count: found.len(),
        },
        "query {query:?}, k {k}, nprobe {nprobe}"
    );
    (found, metrics)
}

/// Exhaustively rank accepted centroids by distance and then list ID.
pub(super) fn nearest_lists(
    snapshot: &Snapshot,
    query: &[f32],
    nprobe: usize,
    accept: impl Fn(u32) -> bool,
) -> Vec<u32> {
    let mut lists: Vec<Neighbor<u32>> = snapshot
        .lists()
        .iter()
        .filter(|&(&id, _)| accept(id))
        .map(|(&id, list)| Neighbor::new(id, SquaredL2::evaluate(query, list.centroid())))
        .collect();
    lists.sort_by(fast_distance_total);
    lists.into_iter().take(nprobe).map(|n| *n.id()).collect()
}

/// Rank every member of the `nprobe` nearest lists by distance and then point ID.
fn scanned_brute_force(snapshot: &Snapshot, query: &[f32], nprobe: usize) -> Vec<Neighbor<u32>> {
    let mut neighbors: Vec<_> = nearest_lists(snapshot, query, nprobe, |_| true)
        .into_iter()
        .flat_map(|id| snapshot.lists()[&id].members().iter().copied())
        .map(|id| Neighbor::new(id, SquaredL2::evaluate(query, snapshot.vector(id).unwrap())))
        .collect();
    neighbors.sort_by(fast_distance_total);
    neighbors
}

/// Check top-k distances and distinct, correctly scored IDs; tied IDs may differ.
///
/// `candidates` must contain all allowed points in distance order, including cutoff ties.
#[track_caller]
fn assert_neighbors(actual: &[Neighbor<u32>], candidates: &[Neighbor<u32>], k: usize) {
    let distances =
        |neighbors: &[Neighbor<u32>]| neighbors.iter().map(|n| *n.distance()).collect::<Vec<_>>();
    assert_eq!(
        distances(actual),
        distances(&candidates[..k.min(candidates.len())])
    );

    let scores: BTreeMap<_, _> = candidates
        .iter()
        .map(|n| (*n.id(), *n.distance()))
        .collect();
    let mut seen = BTreeSet::new();
    for neighbor in actual {
        let id = *neighbor.id();
        assert!(seen.insert(id), "point {id} was returned twice");
        assert_eq!(
            scores.get(&id),
            Some(neighbor.distance()),
            "point {id} must be a correctly scored candidate"
        );
    }
}
