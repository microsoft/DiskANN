/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Shared fixtures and checks for IVF algorithm cases.

use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroUsize,
    sync::Arc,
};

use diskann_quantization::Parallelism;

use crate::{
    ANNResult,
    ivf::{
        self, Config, ReassignCount, SearchStats,
        provider::MinMax8Codec,
        region::Region as _,
        test::{
            assert_fails,
            provider::{Build, Metrics, Provider, Region, Search, Snapshot},
        },
        traits::BuildAccessor as _,
    },
    neighbor::{Neighbor, ord::fast_distance_total},
    test::cmp::assert_eq_verbose,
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

/// A split or reassignment sees only `filled`, not every list in `initial`.
pub(super) struct RegionCase<'a> {
    pub(super) initial: Snapshot,
    pub(super) filled: &'a [u32],
}

impl RegionCase<'_> {
    async fn stage(
        &self,
        provider: &Provider,
        mode: Parallelism,
        operation: impl FnOnce(&mut Region<'_>, Parallelism) -> ANNResult<()>,
    ) -> ANNResult<()> {
        let mut build = Build::new(provider)?;
        let mut region = build.fill(self.filled.iter().copied()).await?;
        operation(&mut region, mode)?;
        region.finish().await?;
        build.finish().await
    }

    /// Check the policy's writes in each mode and return their common published state.
    pub(super) async fn run(
        &self,
        writes: Metrics,
        operation: impl Fn(&mut Region<'_>, Parallelism) -> ANNResult<()>,
    ) -> Arc<Snapshot> {
        let expected = Metrics {
            fill: 1,
            region_finish: 1,
            finish: 1,
            ..writes
        };
        let run = async |mode| {
            let provider = Provider::new(self.initial.clone());
            self.stage(&provider, mode, &operation).await.unwrap();
            assert_eq_verbose!(provider.metrics(), expected, "{mode:?}");
            provider.snapshot()
        };
        let sequential = run(Parallelism::Sequential).await;
        let rayon = run(Parallelism::Rayon).await;
        assert_eq!(sequential, rayon, "published state");
        sequential
    }

    /// Validation must fail before any write, without publishing or retaining the lease.
    pub(super) async fn assert_rejected(
        &self,
        error: &str,
        operation: impl Fn(&mut Region<'_>, Parallelism) -> ANNResult<()>,
    ) {
        for mode in PARALLELISMS {
            let provider = Provider::new(self.initial.clone());
            assert_fails(self.stage(&provider, mode, &operation).await, error);
            provider.assert_abandoned(&self.initial);

            assert_eq_verbose!(
                provider.metrics(),
                Metrics {
                    fill: 1,
                    ..Metrics::default()
                },
                "{mode:?}"
            );
        }
    }
}

/// Verify one search against brute force and the work observed by the provider.
pub(super) async fn run_search(
    provider: &Provider,
    query: &[f32],
    k: usize,
    nprobe: usize,
) -> (Vec<Neighbor<u32>>, Metrics) {
    let (lists, candidates) =
        provider.with_snapshot(|s| (s.lists().len(), scanned_brute_force(s, query, nprobe)));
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

    assert_neighbors(&found, &candidates, k);

    let metrics = provider.metrics().since(before);
    metrics.assert_scans(nprobe.min(lists), candidates.len());
    // The provider scores every centroid, then every member of the scanned lists.
    assert_eq!(
        stats,
        SearchStats {
            cmps: lists + metrics.distances,
            centroid_cmps: lists,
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
    let codec = MinMax8Codec::new(NonZeroUsize::new(snapshot.dim()).unwrap());
    let query = codec.encode(query).unwrap();
    let mut lists: Vec<Neighbor<u32>> = snapshot
        .lists()
        .iter()
        .filter(|&(&id, _)| accept(id))
        .map(|(&id, list)| Neighbor::new(id, codec.distance(&query, list.centroid_code()).unwrap()))
        .collect();
    lists.sort_by(fast_distance_total);
    lists.into_iter().take(nprobe).map(|n| *n.id()).collect()
}

/// Rank every member of the `nprobe` nearest lists by distance and then point ID.
fn scanned_brute_force(snapshot: &Snapshot, query: &[f32], nprobe: usize) -> Vec<Neighbor<u32>> {
    let codec = MinMax8Codec::new(NonZeroUsize::new(snapshot.dim()).unwrap());
    let code = codec.encode(query).unwrap();
    let mut neighbors: Vec<_> = nearest_lists(snapshot, query, nprobe, |_| true)
        .into_iter()
        .flat_map(|id| snapshot.lists()[&id].members().iter().copied())
        .map(|id| {
            Neighbor::new(
                id,
                codec
                    .distance(&code, snapshot.vector_code(id).unwrap())
                    .unwrap(),
            )
        })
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
