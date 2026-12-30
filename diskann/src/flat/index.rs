/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Brute-force k-nearest-neighbor search over a [`DistancesUnordered`] visitor.
use std::num::NonZeroUsize;

use diskann_utils::future::SendFuture;

use crate::{
    ANNResult,
    error::{ErrorExt, IntoANNResult},
    flat::DistancesUnordered,
    graph::{SearchOutputBuffer, glue::SearchPostProcess},
    neighbor::{Neighbor, NeighborPriorityQueue},
};

/// Statistics collected during a flat search.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SearchStats {
    /// The total number of distance computations performed during the scan.
    pub cmps: u32,

    /// The total number of results written to the output buffer.
    pub result_count: u32,
}

/// Minimum batch size for [`NeighborPriorityQueue::batch_insert`] in [`knn_search`].
///
/// A practical floor chosen to amortize per-call `batch_insert` overhead for small `k`
/// while keeping the upfront allocation modest on short scans (2 KiB for `Neighbor<u32>`).
const MIN_BATCH_SIZE: usize = 256;

/// Maximum batch size for [`NeighborPriorityQueue::batch_insert`] in [`knn_search`].
///
/// Larger batches reduce merge frequency when `k` is large, but `slice::sort_by`
/// inside `batch_insert` can allocate a scratch buffer as large as the batch,
/// doubling transient memory to `2 * batch_size * size_of::<Neighbor<I>>()`.
/// Capping at 4096 keeps that transient buffer to a fraction of a typical
/// 256–512 KiB per-core L2 cache (64 KiB for `Neighbor<u32>`, up to ~192 KiB for
/// wider ID types), leaving room for the queue and streamed vectors.
const MAX_BATCH_SIZE: usize = 4096;

/// Brute-force k-nearest-neighbor search over an initialized visitor.
///
/// Borrows `visitor` for the duration of the search, streams every distance it produces,
/// keeps the best `k` candidates in a [`NeighborPriorityQueue`], then runs `processor`
/// over the same visitor and the surviving candidates to populate `output`.
///
/// The visitor remains owned by the caller and becomes available again after the returned
/// future completes. Whether it supports another scan is determined by its implementation.
///
/// # Errors
///
/// Returns an error if distance scanning or result post-processing fails. Distance-scan
/// errors are escalated because a partial flat scan cannot produce correct k-nearest-neighbor
/// results.
pub fn knn_search<V, O, PP, OB>(
    visitor: &mut V,
    k: NonZeroUsize,
    processor: PP,
    output: &mut OB,
) -> impl SendFuture<ANNResult<SearchStats>>
where
    V: DistancesUnordered,
    O: Send,
    PP: SearchPostProcess<V, O> + Send + Sync,
    OB: SearchOutputBuffer<O> + Send + ?Sized,
{
    async move {
        let k = k.get();
        let mut queue = NeighborPriorityQueue::new(k);
        let mut batch = Vec::with_capacity(k.clamp(MIN_BATCH_SIZE, MAX_BATCH_SIZE));
        let mut cutoff = f32::INFINITY;
        let mut cmps: u32 = 0;

        visitor
            .distances_unordered(|id, dist| {
                cmps += 1;
                // Pending candidates can only tighten the bound. Keep ties because
                // the queue prefers later arrivals at the same distance.
                if dist <= cutoff {
                    batch.push(Neighbor::new(id, dist));
                    if batch.len() == batch.capacity() {
                        queue.batch_insert(&mut batch);
                        cutoff = queue.cutoff();
                    }
                }
            })
            .await
            .escalate("flat scan must complete to produce correct k-NN results")?;

        queue.batch_insert(&mut batch);

        let result_count = processor
            .post_process(visitor, queue.iter().take(k), output)
            .await
            .into_ann_result()? as u32;

        Ok(SearchStats { cmps, result_count })
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use crate::flat::test::{
        harness::{CopyIdsOracle, EvenIdsOnlyOracle, KnnOracleRun, OracleProcessor},
        provider::{self as flat_provider},
    };
    use crate::graph::test::synthetic::Grid;

    fn fixture(grid: Grid, size: usize) -> (flat_provider::Provider, usize) {
        let provider = flat_provider::Provider::grid(grid, size).unwrap();
        let len = provider.len();
        (provider, len)
    }

    /// `knn_search` returns a `Send` future, and a shared provider can serve
    /// many concurrent searches on a multi-threaded runtime, each producing the
    /// correct output independently.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn multithreaded_knn_search() {
        use std::sync::Arc;

        let (provider, len) = fixture(Grid::Two, 4);
        let provider = Arc::new(provider);

        // Mix of corner, axis-aligned, and off-grid queries; k spans 1..=len.
        let cases: &[(&[f32], usize)] = &[
            (&[-1.0, -1.0], 1),
            (&[1.0, 1.0], len),
            (&[-1.0, 1.0], len / 2),
            (&[1.0, -1.0], len - 1),
            (&[0.0, 0.0], 3),
            (&[3.0, 3.0], len),
            (&[-2.0, 0.5], 2),
            (&[0.5, -0.5], len),
        ];

        /// Spawn every `(query, k)` case under `oracle` onto `set`.
        fn spawn_cases<O>(
            set: &mut tokio::task::JoinSet<(Vec<f32>, usize, KnnOracleRun)>,
            provider: &Arc<flat_provider::Provider>,
            oracle: O,
            cases: &[(&[f32], usize)],
        ) where
            O: OracleProcessor + Copy + Send + Sync + 'static,
        {
            for (query, k) in cases {
                let provider = Arc::clone(provider);
                let query: Vec<f32> = query.to_vec();
                let k = *k;
                set.spawn(async move {
                    let outcome = KnnOracleRun::run(&provider, &oracle, &query, k)
                        .await
                        .expect("knn_search failed");
                    (query, k, outcome)
                });
            }
        }

        let mut set = tokio::task::JoinSet::new();
        spawn_cases(&mut set, &provider, CopyIdsOracle, cases);
        spawn_cases(&mut set, &provider, EvenIdsOnlyOracle, cases);

        while let Some(joined) = set.join_next().await {
            let (query, k, outcome) = joined.expect("task panicked");
            assert_eq!(
                outcome.top_k, outcome.ground_truth,
                "query = {query:?}, k = {k}: output must match its oracle",
            );
            assert_eq!(outcome.stats.cmps as usize, len);
            assert_eq!(
                outcome.stats.result_count as usize,
                outcome.ground_truth.len(),
            );
        }
    }

    ////////////
    // Errors //
    ////////////

    /// A transient error from the visitor's scan must escalate up through `knn_search`.
    #[test]
    fn transient_scan_error() {
        // The flat scan touches every id, so any transient id is guaranteed to be hit.
        for transient_ids in [&[0u32][..], &[3][..], &[1, 2, 5][..]] {
            let (provider, _) = fixture(Grid::Two, 3);
            let query = &[1.0, 0.0];
            let visitor =
                flat_provider::Visitor::flaky(&provider, query, transient_ids.iter().copied())
                    .unwrap();
            let err =
                KnnOracleRun::run_sync_with_visitor(&provider, visitor, &CopyIdsOracle, query, 4)
                    .expect_err("transient error during full scan must escalate");

            let msg = format!("{err}");
            assert!(
                transient_ids
                    .iter()
                    .any(|id| msg.contains(&format!("id {id}"))),
                "transients = {transient_ids:?}: expected error to name one of the \
                 transient ids, got: {msg}",
            );
        }
    }

    /// Run `knn_search` via the harness, assert it fails, and check the error
    /// message contains `expected_msg`.
    fn assert_visitor_error(query: &[f32], expected_msg: &str) {
        let (provider, _) = fixture(Grid::Two, 3);
        let err = flat_provider::Visitor::new(&provider, query)
            .expect_err("expected visitor construction to fail");

        let msg = format!("{err}");
        assert!(
            msg.contains(expected_msg),
            "expected error containing {expected_msg:?}, got: {msg}",
        );
    }

    #[test]
    fn visitor_constructor_errors() {
        assert_visitor_error(&[0.0, 0.0, 0.0], "dimension mismatch");
    }

    /// Exercise mid-scan and tail `batch_insert` flushes across batch boundaries.
    #[test]
    fn multi_batch_knn_search() {
        let b = super::MIN_BATCH_SIZE;
        for len in [b + 1, 2 * b + 1] {
            let (provider, _) = fixture(Grid::One, len);
            for query in [&[-1.0][..], &[(len - 1) as f32][..]] {
                let outcome = KnnOracleRun::run_sync(&provider, &CopyIdsOracle, query, 10).unwrap();
                assert_eq!(outcome.top_k, outcome.ground_truth);
                assert_eq!(outcome.stats.cmps as usize, len);
            }
        }
    }

    #[tokio::test]
    async fn cutoff_keeps_late_ties_and_counts_rejected_distances() {
        use crate::{graph::glue::CopyIds, neighbor::Neighbor};
        use diskann_utils::views::rowmajor;
        use std::num::NonZeroUsize;

        const B: usize = super::MIN_BATCH_SIZE;
        let mut values = vec![2.0; B];
        values.extend([3.0; B]);
        values.extend([2.0, 1.0, 2.0]);
        let len = values.len();
        let items = rowmajor::Owned::try_from_data(values.into_boxed_slice(), len, 1).unwrap();
        let provider = flat_provider::Provider::new(items).unwrap();
        let mut visitor = flat_provider::Visitor::new(&provider, &[0.0]).unwrap();
        let mut output = Vec::<Neighbor<u32>>::new();
        let stats = super::knn_search(
            &mut visitor,
            NonZeroUsize::new(3).unwrap(),
            CopyIds,
            &mut output,
        )
        .await
        .unwrap();

        let last = len as u32 - 1;
        let ids: Vec<_> = output.iter().map(|n| *n.id()).collect();
        assert_eq!(ids, [last - 1, last, last - 2]);
        assert_eq!(stats.cmps as usize, len);
        assert_eq!(stats.result_count, 3);
    }
}
