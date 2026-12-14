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
    neighbor::{Neighbor, NeighborPriorityQueue, topk::Collector},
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
/// keeps the best `k` candidates, then runs `processor` over the same visitor and
/// the surviving candidates in ascending distance order to populate `output`.
/// NaN distances are ignored. Equal distances retain the most recently encountered
/// candidates first, including when choosing which candidates survive the top-k boundary.
///
/// The visitor remains owned by the caller and becomes available again after the returned
/// future completes. Whether it supports another scan is determined by its implementation.
///
/// Uses batched insertion into a [`NeighborPriorityQueue`]. To select a different collector, see
/// [`knn_search_with_collector`].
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
        let mut cmps: u32 = 0;

        visitor
            .distances_unordered(|id, dist| {
                cmps += 1;
                // Flush before pushing so the push never triggers reallocation.
                if batch.len() == batch.capacity() {
                    queue.batch_insert(&mut batch);
                }
                batch.push(Neighbor::new(id, dist));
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

/// Run a flat search with a caller-selected top-k collector. Pass an empty collector
/// sized for the desired result count, such as a [`Reservoir`](crate::neighbor::topk::Reservoir).
/// Pass a mutable reference to a heap or reservoir to reuse its allocation. It is empty
/// after post-processing. Call its `clear()` method before retrying an interrupted scan.
/// Scanning and post-processing follow [`knn_search`].
///
/// # Errors
///
/// Returns an error if distance scanning or result post-processing fails.
/// A scan error is escalated before post-processing. A borrowed collector may still
/// contain the candidates visited before the error.
pub fn knn_search_with_collector<V, O, PP, OB>(
    visitor: &mut V,
    mut collector: impl Collector<V::Id> + Send,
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
        let mut cmps = 0;
        visitor
            .distances_unordered(|id, distance| {
                cmps += 1;
                collector.insert(Neighbor::new(id, distance));
            })
            .await
            .escalate("flat scan must complete to produce correct k-NN results")?;

        let result_count = processor
            .post_process(visitor, collector.finish(), output)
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
    use std::num::NonZeroUsize;

    use super::{knn_search, knn_search_with_collector};
    use crate::flat::test::{
        harness::{CopyIdsOracle, EvenIdsOnlyOracle, KnnOracleRun, OracleProcessor},
        provider::{self as flat_provider},
    };
    use crate::graph::test::synthetic::Grid;
    use crate::neighbor::{
        Neighbor,
        topk::{Collector, Heap, Reservoir, Top1},
    };

    fn fixture(grid: Grid, size: usize) -> (flat_provider::Provider, usize) {
        let provider = flat_provider::Provider::grid(grid, size).unwrap();
        let len = provider.len();
        (provider, len)
    }

    async fn assert_collector(
        provider: &flat_provider::Provider,
        query: &[f32],
        k: NonZeroUsize,
        collector: impl Collector<u32> + Send,
    ) {
        let mut visitor = flat_provider::Visitor::new(provider, query).unwrap();
        let mut expected = Vec::new();
        let stats = knn_search(
            &mut visitor,
            k,
            EvenIdsOnlyOracle.processor(),
            &mut expected,
        )
        .await
        .unwrap();
        let mut visitor = flat_provider::Visitor::new(provider, query).unwrap();
        let mut output = Vec::new();
        let actual_stats = knn_search_with_collector(
            &mut visitor,
            collector,
            EvenIdsOnlyOracle.processor(),
            &mut output,
        )
        .await
        .unwrap();
        let bits = |n: Neighbor<u32>| (*n.id(), n.distance().to_bits());
        assert_eq!(actual_stats, stats);
        assert!(
            output
                .into_iter()
                .map(bits)
                .eq(expected.into_iter().map(bits))
        );
    }

    #[tokio::test]
    async fn explicit_collectors_preserve_post_processing_and_statistics() {
        let (provider, _) = fixture(Grid::One, 256);
        let queries = [&[-1.0][..], &[128.0][..], &[300.0][..]];
        for query in queries {
            assert_collector(&provider, query, NonZeroUsize::MIN, Top1::default()).await;
        }
        for k in [17, 1000].map(|k| NonZeroUsize::new(k).unwrap()) {
            let mut heap = Heap::new(k);
            let mut reservoir = Reservoir::new(k);
            for query in queries {
                assert_collector(&provider, query, k, &mut heap).await;
                assert_collector(&provider, query, k, &mut reservoir).await;
            }
        }
    }

    #[tokio::test]
    async fn partial_scan_skips_post_processing() {
        use crate::graph::glue::CopyIds;

        let (provider, _) = fixture(Grid::One, 32);
        let mut visitor = flat_provider::Visitor::flaky(&provider, &[0.0], [3]).unwrap();
        let mut output = Vec::new();
        let k = NonZeroUsize::MIN;
        let mut reservoir = Reservoir::new(k);
        let err = knn_search_with_collector(&mut visitor, &mut reservoir, CopyIds, &mut output)
            .await
            .expect_err("partial scans must fail before post-processing");
        assert!(format!("{err}").contains("id 3"));
        assert!(output.is_empty());
        reservoir.clear();
        assert_collector(&provider, &[-100.0], k, &mut reservoir).await;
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
        for (transient_ids, k) in [(&[0u32][..], 4), (&[3][..], 100), (&[1, 2, 5][..], 101)] {
            let (provider, _) = fixture(Grid::Two, 3);
            let query = &[1.0, 0.0];
            let visitor =
                flat_provider::Visitor::flaky(&provider, query, transient_ids.iter().copied())
                    .unwrap();
            let err =
                KnnOracleRun::run_sync_with_visitor(&provider, visitor, &CopyIdsOracle, query, k)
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
}
