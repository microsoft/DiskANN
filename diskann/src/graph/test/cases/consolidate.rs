/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Tests for `consolidate` covering all four code paths:
//!
//! 1. Consolidating a deleted vertex → `ConsolidateKind::Deleted`
//! 2. Consolidating a vertex with nothing to repair → `ConsolidateKind::Complete` (no-op)
//! 3. Consolidating a vertex with deleted neighbors → prune and repair edges
//! 4. Transient failure during vector retrieval → `ConsolidateKind::FailedVectorRetrieval`

use std::{borrow::BorrowMut, iter, sync::Arc};

use diskann_utils::future::SendFuture;
use diskann_vector::distance::Metric;

use crate::{
    ANNResult,
    graph::{
        self, AdjacencyList,
        adjacencylist::Empty,
        algorithms::consolidate::ConsolidateKind,
        glue::NeighborAccessor,
        test::{
            self,
            index::{Index, Options, accessors},
        },
    },
    id::has_id,
    test::tokio::current_thread_runtime,
    utils::Bool,
};

use super::helpers::{assert_neighbors, generate_2d_square_adjacency_list, setup_2d_square};

/// Build a small index with explicit vectors and adjacency lists for consolidation testing.
///
/// The provider's `max_degree` is set higher than the index's `pruned_degree` so that
/// adjacency lists can exceed the index limit, forcing `consolidate` to prune.
fn setup_consolidation_index(
    vectors: Vec<Vec<f32>>,
    adjacency_lists: Vec<AdjacencyList<u32>>,
) -> Arc<Index> {
    let num_points = vectors.len();
    let dim = vectors[0].len();
    let start_id = num_points as u32;

    // The provider accepts up to 5 neighbors per node, but the index only targets 4.
    // This mismatch lets us populate adjacency lists that consolidate must prune.
    let provider_max_degree = 5;
    let pruned_degree = 4;

    let index_config = graph::config::Builder::new(
        pruned_degree,
        graph::config::MaxDegree::new(provider_max_degree),
        10,
        Metric::L2.into(),
    )
    .build()
    .unwrap();

    let provider_config = test::index::Config::new(
        index_config,
        Metric::L2,
        test::index::StartPoint::new(start_id, vec![0.5; dim]),
    )
    .unwrap();

    let start_neighbors =
        AdjacencyList::from_iter_untrusted((0..num_points as u32).take(provider_max_degree));

    let points = vectors
        .into_iter()
        .zip(adjacency_lists)
        .enumerate()
        .map(|(id, (vec, adj))| (id as u32, vec, adj));

    let provider = Index::new_from(
        provider_config,
        iter::once((start_id, start_neighbors)),
        points,
    )
    .unwrap();

    Arc::new(provider)
}

/// A buggy implementation of `Consolidate` that lies about neighbor accesses being valid.
///
/// This is used to mimic the situation where an `id` successfully returns neighbors but
/// gets "deleted" between neighbor retrieval and data retrieval. For historical reasons,
/// we want to gracefully handle this race.
#[derive(Debug)]
pub(super) struct BuggyConsolidate<'a>(test::index::alg::Consolidate<'a>);

has_id!(BuggyConsolidate<'_> = u32);

impl<'a> graph::algorithms::consolidate::Access for BuggyConsolidate<'a> {
    type PruneAccessor<'b>
        = accessors::Prune<'a>
    where
        Self: 'b;

    fn prune_accessor(&mut self) -> impl BorrowMut<Self::PruneAccessor<'_>> + Send {
        self.0.prune_accessor()
    }

    async fn neighbors(&mut self, id: u32, neighbors: Empty<'_, u32>) -> ANNResult<Bool> {
        let _ = self.0.neighbors(id, neighbors).await?;
        // This is the lie: we say the `id` is always valid, even when it isn't.
        Ok(true.into())
    }

    fn partition_live(
        &mut self,
        ids: &mut AdjacencyList<u32>,
        deleted: Option<Empty<'_, u32>>,
    ) -> impl SendFuture<ANNResult<()>> {
        self.0.partition_live(ids, deleted)
    }
}

/// When `consolidate` encounters a transient error during `fill` (vector retrieval),
/// it should gracefully return `ConsolidateKind::FailedVectorRetrieval` rather than
/// propagating the error.
#[test]
fn flaky_consolidate_returns_failed_retrieval() {
    let rt = current_thread_runtime();

    // Build a graph where node 0 has 5 neighbors (exceeds max_degree=4),
    // forcing consolidate to attempt pruning.
    let vectors = vec![
        vec![0.0, 0.0], // point 0
        vec![0.0, 1.0], // point 1
        vec![1.0, 0.0], // point 2
        vec![1.0, 1.0], // point 3
        vec![2.0, 2.0], // point 4
        vec![0.0, 2.0], // point 5
        vec![2.0, 0.0], // point 6
    ];
    let adjacency_lists = vec![
        AdjacencyList::from_iter_untrusted([1, 2, 3, 4, 5]), // point 0: 5 neighbors > max_degree
        AdjacencyList::from_iter_untrusted([0, 3, 4]),
        AdjacencyList::from_iter_untrusted([0, 3, 4]),
        AdjacencyList::from_iter_untrusted([1, 2, 4]),
        AdjacencyList::from_iter_untrusted([0, 1, 2, 3]),
        AdjacencyList::from_iter_untrusted([0, 1, 2]),
        AdjacencyList::from_iter_untrusted([0, 1, 2, 3, 5]),
    ];

    let index = setup_consolidation_index(vectors, adjacency_lists);

    // Make only the consolidated node (0) transient. During robust_prune_list, fill()
    // requests node 0's vector first — the transient error causes view.get(0) to return
    // None, triggering the FailedVectorRetrieval path.
    index.try_protect(0).unwrap().unwrap().delete();

    let options = Options::with_options(true);
    let mut buggy = BuggyConsolidate(index.consolidator(&options));

    let result = rt
        .block_on(graph::algorithms::consolidate::consolidate(
            &mut buggy,
            0,
            index.graph_config(),
        ))
        .unwrap();

    assert_eq!(
        result,
        ConsolidateKind::FailedVectorRetrieval,
        "consolidate should handle transient errors gracefully"
    );
    assert_neighbors(&index, 0, &[1, 2, 3, 4, 5]);
}

/// Consolidating a deleted vertex returns `ConsolidateKind::Deleted`.
#[test]
fn consolidate_deleted_vertex_returns_deleted() {
    let rt = current_thread_runtime();

    let adjacency_lists = generate_2d_square_adjacency_list();

    let index = setup_2d_square(adjacency_lists, 4);
    let strategy = Options::new();

    // Delete vertex 3, then try to consolidate it.
    index.try_protect(3).unwrap().unwrap().delete();
    let result = rt.block_on(index.consolidate(3, &strategy)).unwrap();

    assert_eq!(result, ConsolidateKind::Deleted);
}

/// Consolidating a vertex with no deleted neighbors and degree within limits is a no-op.
#[test]
fn consolidate_nothing_to_do_returns_complete() {
    let rt = current_thread_runtime();

    let adjacency_lists = generate_2d_square_adjacency_list();

    let index = setup_2d_square(adjacency_lists, 4);
    let strategy = Options::new();

    // No deletions, all degrees within limit → nothing to do.
    let result = rt.block_on(index.consolidate(0, &strategy)).unwrap();

    assert_eq!(result, ConsolidateKind::Complete);
}

/// After deleting vertex 3 and consolidating all vertices, edges to vertex 3 are removed
/// and replacement edges are added.
#[test]
fn consolidate_repairs_after_deletion() {
    let rt = current_thread_runtime();

    let adjacency_lists = vec![
        AdjacencyList::from_iter_untrusted([1, 2, 4]),
        AdjacencyList::from_iter_untrusted([0, 3, 4]),
        AdjacencyList::from_iter_untrusted([0, 3, 4]),
        AdjacencyList::from_iter_untrusted([1, 2, 4]),
        AdjacencyList::from_iter_untrusted([0, 1, 2, 3]),
    ];

    let index = setup_2d_square(adjacency_lists, 4);
    let strategy = Options::new();

    // Delete vertex 3.
    index.try_protect(3).unwrap().unwrap().delete();

    // Consolidate all vertices.
    for id in 0..5u32 {
        let result = rt.block_on(index.consolidate(id, &strategy)).unwrap();

        if id == 3 {
            assert_eq!(result, ConsolidateKind::Deleted);
        } else {
            assert_ne!(result, ConsolidateKind::FailedVectorRetrieval);
        }
    }

    // Expected outcome:
    // - vertex 0: unchanged → [1, 2, 4]
    // - vertex 1: edge to 3 replaced with edge to 2 → [0, 2, 4]
    // - vertex 2: edge to 3 replaced with edge to 1 → [0, 1, 4]
    // - vertex 4 (start): edge to 3 removed → [0, 1, 2]
    assert_neighbors(&index, 0, &[1, 2, 4]);
    assert_neighbors(&index, 1, &[0, 2, 4]);
    assert_neighbors(&index, 2, &[0, 1, 4]);
    assert_neighbors(&index, 4, &[0, 1, 2]);
}

/// Consolidating a vertex whose degree exceeds `pruned_degree` but has no deleted neighbors
/// exercises the prune-only path (no deleted-neighbor absorption, just robust_prune_list).
#[test]
fn consolidate_prune_only_no_deleted_neighbors() {
    let rt = current_thread_runtime();

    // pruned_degree=2, but start node (4) has degree 4 → must prune
    let adjacency_lists = generate_2d_square_adjacency_list();
    let index = setup_2d_square(adjacency_lists, 2);
    let strategy = Options::new();

    // Verify start node exceeds pruned_degree before consolidation.
    assert_neighbors(&index, 4, &[0, 1, 2, 3]);

    let result = rt.block_on(index.consolidate(4, &strategy)).unwrap();
    assert_eq!(result, ConsolidateKind::Complete);

    // After consolidation, start node should have degree <= 2.
    let mut list = AdjacencyList::new();
    rt.block_on(index.neighbors().get_neighbors(4, list.as_empty()))
        .unwrap();
    assert!(
        list.len() <= 2,
        "start node should have degree <= pruned_degree (2) after consolidation, got {}",
        list.len()
    );
}
