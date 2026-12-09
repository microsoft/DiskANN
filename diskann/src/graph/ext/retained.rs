/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Query-local output retention without changing graph navigation.
//!
//! [`Retained`] observes discovered neighbors before the semantic search queue can
//! discard them. It keeps a bounded, independently scored pool for post-processing.
//! Unlike reranking a semantic shortlist, this can return a discovered neighbor
//! that never survives in that shortlist. It does not discover additional neighbors.
//! Choose this strategy per query instead of [`Scored`](super::scored::Scored) when
//! metadata should affect retention but not traversal. Both strategies accept
//! caller-provided score callbacks; capture the query's timestamp and weight there.
//!
//! Use with [`Knn`](crate::graph::search::Knn), or with inline/multihop filtered
//! search and a filtered inner strategy. Do not combine with range or paged search:
//! the retained pool replaces the algorithm's final candidate stream and does not
//! implement radius restrictions or pagination.
//!
//! # Example
//!
//! Internal and output IDs share the timestamp lookup in this example. Providers
//! that translate IDs need an appropriate lookup in each callback.
//!
//! ```
//! # use std::num::NonZeroUsize;
//! # use diskann::{ANNResult, graph::{DiskANNIndex, ext::retained::Retained,
//! #     glue, search::Knn}, neighbor::Neighbor, provider::DataProvider};
//! # async fn search<DP, S>(index: &DiskANNIndex<DP>, base: S, context: &DP::Context,
//! #     query: &[f32], timestamps: &[f32], target: Option<f32>,
//! #     weight: f32, use_retention: bool)
//! #     -> ANNResult<Vec<Neighbor<u32>>>
//! # where
//! #     DP: DataProvider<InternalId = u32, ExternalId = u32>,
//! #     S: for<'a> glue::DefaultSearchStrategy<'a, DP, &'a [f32], u32,
//! #         SearchAccessor: glue::SearchAccessor>,
//! # {
//! let knn = Knn::new_default(64)?;
//! let mut output = Vec::new();
//! if let Some(target) = target {
//!     let score = |time: f32, distance: f32| {
//!         let gap = (time - target).abs();
//!         distance + weight * (1.0 - 2.0_f32.powf(-gap / 30.0))
//!     };
//!     if use_retention {
//!         let strategy = Retained::new(
//!             base, NonZeroUsize::new(32).unwrap(),
//!             // Missing timestamps, including synthetic entry points, are navigation-only.
//!             |id: u32, distance| timestamps.get(id as usize)
//!                 .map(|&time| score(time, distance)),
//!             |id: &u32, distance| score(timestamps[*id as usize], distance),
//!         );
//!         index.search(knn, &strategy, context, query, &mut output).await?;
//!     } else {
//!         let navigation = |id: u32, distance| timestamps.get(id as usize)
//!             .map_or(distance, |&time| score(time, distance));
//!         let strategy = diskann::graph::ext::scored::Scored::new(
//!             base, navigation, |id: &u32, distance| navigation(*id, distance),
//!         );
//!         index.search(knn, &strategy, context, query, &mut output).await?;
//!     }
//! } else {
//!     // Bypass the adapter for queries without a temporal preference.
//!     index.search(knn, &base, context, query, &mut output).await?;
//! }
//! # Ok(output)
//! # }
//! ```

use std::num::NonZeroUsize;

use hashbrown::HashMap;

use crate::{
    ANNError, ANNResult,
    graph::{SearchOutputBuffer, glue},
    neighbor::{self, Neighbor, NeighborPriorityQueue},
    provider::{DataProvider, HasId},
    utils::VectorId,
};

/// Retain discovered candidates by a query-local score, preserving navigation.
///
/// `retention` receives internal IDs and the inner accessor's distances, including
/// entry points. Return `Some(score)` to consider a candidate for retention, or
/// `None` to use it only for navigation. Exclude synthetic entry points and other
/// ineligible IDs here so they do not consume retention slots.
///
/// `results` receives output IDs and distances from the inner post-processor,
/// including full-precision reranking when supported. Both callbacks must produce
/// finite, lower-is-better scores and use stable metadata throughout a search.
///
/// `capacity` bounds the retained pool independently of the search's L value and
/// the caller's output size. Memory use is O(capacity). Rejected neighbors in
/// filtered search are used for navigation but are never passed to `retention`.
///
/// Original distances are passed to the backend, not retention scores. The backend
/// must support unbounded output; final scoring and output truncation happen after
/// its normal filtering, reranking, and ID translation.
///
/// Retention is approximate when discovery uses compressed distances. Candidates
/// removed by backend post-processing (for example, deleted items) can leave fewer
/// than `capacity` results. Increase the pool size if needed. Backend-specific
/// candidate selection still precedes final scoring.
#[derive(Debug, Clone, Copy)]
pub struct Retained<S, N, R> {
    strategy: S,
    capacity: NonZeroUsize,
    retention: N,
    results: R,
}

impl<S, N, R> Retained<S, N, R> {
    /// Construct a query-scoped retention strategy.
    pub fn new(strategy: S, capacity: NonZeroUsize, retention: N, results: R) -> Self {
        Self {
            strategy,
            capacity,
            retention,
            results,
        }
    }
}

impl<'a, DP, S, T, N, R> glue::SearchStrategy<'a, DP, T> for Retained<S, N, R>
where
    DP: DataProvider,
    S: glue::SearchStrategy<'a, DP, T>,
    N: Fn(DP::InternalId, f32) -> Option<f32> + Send + Sync + 'a,
    R: Send + Sync,
{
    type SearchAccessor = Accessor<'a, S::SearchAccessor, N>;
    type SearchAccessorError = S::SearchAccessorError;

    fn search_accessor(
        &'a self,
        provider: &'a DP,
        context: &'a DP::Context,
        query: T,
    ) -> Result<Self::SearchAccessor, Self::SearchAccessorError> {
        Ok(Accessor {
            inner: self.strategy.search_accessor(provider, context, query)?,
            retention: &self.retention,
            pool: Pool::new(self.capacity),
        })
    }
}

impl<'a, DP, S, T, O, N, R> glue::DefaultPostProcessor<'a, DP, T, O> for Retained<S, N, R>
where
    DP: DataProvider,
    S: glue::DefaultPostProcessor<'a, DP, T, O>,
    N: Fn(DP::InternalId, f32) -> Option<f32> + Send + Sync + 'a,
    R: Fn(&O, f32) -> f32 + Send + Sync + 'a,
    T: Send,
    O: Send,
{
    type Processor = glue::Pipeline<RetainedResults<'a, R>, S::Processor>;

    fn default_post_processor(&'a self) -> Self::Processor {
        glue::Pipeline::new(
            RetainedResults::new(&self.results),
            self.strategy.default_post_processor(),
        )
    }
}

#[derive(Debug)]
struct Pool<I: VectorId> {
    best: NeighborPriorityQueue<I>,
    original: HashMap<I, f32>,
}

impl<I: VectorId> Pool<I> {
    fn new(capacity: NonZeroUsize) -> Self {
        Self {
            best: NeighborPriorityQueue::new(capacity.get()),
            original: HashMap::with_capacity(capacity.get()),
        }
    }

    fn insert(&mut self, id: I, distance: f32, score: f32) -> ANNResult<()> {
        if !distance.is_finite() || !score.is_finite() {
            return Err(ANNError::message(
                "retention requires finite distances and scores",
            ));
        }
        if self.original.contains_key(&id) {
            return Ok(());
        }
        if self.best.size() == self.best.capacity() {
            let worst = self.best.get(self.best.size() - 1);
            if score >= *worst.distance() {
                return Ok(());
            }
            self.original.remove(worst.id());
        }
        self.best.insert(Neighbor::new(id, score));
        self.original.insert(id, distance);
        Ok(())
    }

    fn observe<N>(&mut self, retention: &N, id: I, distance: f32) -> ANNResult<()>
    where
        N: Fn(I, f32) -> Option<f32>,
    {
        if let Some(score) = retention(id, distance) {
            self.insert(id, distance, score)?;
        }
        Ok(())
    }

    fn candidates(&self) -> Vec<Neighbor<I>> {
        let mut candidates: Vec<_> = self
            .original
            .iter()
            .map(|(&id, &distance)| Neighbor::new(id, distance))
            .collect();
        candidates.sort_unstable_by(neighbor::ord::fast_distance);
        candidates
    }
}

/// A search accessor that observes discoveries but forwards unmodified distances.
///
/// Use [`RetainedResults`] to finish a search with a custom backend post-processor.
pub struct Accessor<'a, A: HasId, N> {
    inner: A,
    retention: &'a N,
    pool: Pool<A::Id>,
}

impl<A: HasId, N> Accessor<'_, A, N> {
    /// Access the backend for custom post-processing or instrumentation.
    pub fn inner(&mut self) -> &mut A {
        &mut self.inner
    }
}

impl<A: HasId, N> HasId for Accessor<'_, A, N> {
    type Id = A::Id;
}

impl<A, N> glue::SearchAccessor for Accessor<'_, A, N>
where
    A: glue::SearchAccessor,
    N: Fn(A::Id, f32) -> Option<f32> + Sync,
{
    async fn starting_points(&self) -> ANNResult<Vec<Self::Id>> {
        self.inner.starting_points().await
    }

    async fn start_point_distances<F>(&mut self, mut f: F) -> ANNResult<()>
    where
        F: FnMut(Self::Id, f32) + Send,
    {
        let mut error = None;
        let pool = &mut self.pool;
        let retention = self.retention;
        self.inner
            .start_point_distances(|id, distance| {
                if error.is_none() {
                    error = pool.observe(retention, id, distance).err();
                }
                f(id, distance);
            })
            .await?;
        match error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    async fn expand_beam<I, P, F>(&mut self, ids: I, pred: P, mut on_neighbors: F) -> ANNResult<()>
    where
        I: Iterator<Item = Self::Id> + Send,
        P: glue::HybridPredicate<Self::Id> + Send + Sync,
        F: FnMut(Self::Id, f32) + Send,
    {
        let mut error = None;
        let pool = &mut self.pool;
        let retention = self.retention;
        self.inner
            .expand_beam(ids, pred, |id, distance| {
                if error.is_none() {
                    error = pool.observe(retention, id, distance).err();
                }
                on_neighbors(id, distance);
            })
            .await?;
        match error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn terminate_early(&mut self) -> bool {
        self.inner.terminate_early()
    }

    async fn is_not_start_point(
        &self,
    ) -> ANNResult<impl Fn(Self::Id) -> bool + Send + Sync + 'static> {
        self.inner.is_not_start_point().await
    }

    async fn num_starting_points(&self) -> ANNResult<usize> {
        self.inner.num_starting_points().await
    }
}

impl<A, N> glue::FilteredAccessor for Accessor<'_, A, N>
where
    A: glue::FilteredAccessor,
    N: Fn(A::Id, f32) -> Option<f32> + Sync,
{
    async fn start_point_distances<F>(&mut self, mut f: F) -> ANNResult<()>
    where
        F: FnMut(glue::Decision<Self::Id>, f32) + Send,
    {
        let mut error = None;
        let pool = &mut self.pool;
        let retention = self.retention;
        self.inner
            .start_point_distances(|decision, distance| {
                if let glue::Decision::Accept(id) = decision
                    && error.is_none()
                {
                    error = pool.observe(retention, id.into_inner(), distance).err();
                }
                f(decision, distance);
            })
            .await?;
        match error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    async fn expand_beam_filtered<I, P, F>(
        &mut self,
        ids: I,
        pred: P,
        mut on_neighbors: F,
    ) -> ANNResult<()>
    where
        I: Iterator<Item = Self::Id> + Send,
        P: glue::HybridPredicate<Self::Id> + Send + Sync,
        F: FnMut(glue::Decision<Self::Id>, f32) + Send,
    {
        let mut error = None;
        let pool = &mut self.pool;
        let retention = self.retention;
        self.inner
            .expand_beam_filtered(ids, pred, |decision, distance| {
                if let glue::Decision::Accept(id) = decision
                    && error.is_none()
                {
                    let id = id.into_inner();
                    error = pool.observe(retention, id, distance).err();
                }
                on_neighbors(decision, distance);
            })
            .await?;
        match error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    async fn expand_beam_accept_only<I, P, F>(
        &mut self,
        ids: I,
        pred: P,
        mut on_neighbors: F,
    ) -> ANNResult<()>
    where
        I: Iterator<Item = Self::Id> + Send,
        P: glue::Predicate<Self::Id> + glue::PredicateMut<glue::Accept<Self::Id>> + Send + Sync,
        F: FnMut(glue::Accept<Self::Id>, f32) + Send,
    {
        let mut error = None;
        let pool = &mut self.pool;
        let retention = self.retention;
        self.inner
            .expand_beam_accept_only(ids, pred, |accepted, distance| {
                if error.is_none() {
                    let id = accepted.into_inner();
                    error = pool.observe(retention, id, distance).err();
                }
                on_neighbors(accepted, distance);
            })
            .await?;
        match error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn terminate_early(&mut self) -> bool {
        self.inner.terminate_early()
    }

    async fn num_starting_points(&self) -> ANNResult<usize> {
        self.inner.num_starting_points().await
    }
}

/// Replace the semantic shortlist with retained candidates, then score backend output.
///
/// Compose with a custom backend post-processor using [`glue::Pipeline`]. The
/// algorithm's final candidate iterator is intentionally ignored.
#[derive(Debug, Clone, Copy)]
pub struct RetainedResults<'a, R> {
    results: &'a R,
}

impl<'a, R> RetainedResults<'a, R> {
    /// Apply `results` after backend processing and before output truncation.
    pub fn new(results: &'a R) -> Self {
        Self { results }
    }
}

impl<A, N, R, T, O> glue::SearchPostProcessStep<Accessor<'_, A, N>, T, O> for RetainedResults<'_, R>
where
    A: HasId + Send,
    N: Sync,
    R: Fn(&O, f32) -> f32 + Sync,
    T: Send,
    O: Send,
{
    type Error<NextError>
        = ANNError
    where
        NextError: crate::error::StandardError;

    type NextAccessor = A;

    async fn post_process_step<I, B, Next>(
        &self,
        next: &Next,
        accessor: &mut Accessor<'_, A, N>,
        query: T,
        _candidates: I,
        output: &mut B,
    ) -> ANNResult<usize>
    where
        I: Iterator<Item = Neighbor<A::Id>> + Send,
        B: SearchOutputBuffer<O> + Send + ?Sized,
        Next: glue::SearchPostProcess<A, T, O> + Sync,
    {
        let candidates = accessor.pool.candidates();
        let mut results = Vec::with_capacity(candidates.len());
        next.post_process(
            &mut accessor.inner,
            query,
            candidates.into_iter(),
            &mut results,
        )
        .await
        .map_err(|error| {
            let error: ANNError = error.into();
            error.context("post-processing retained candidates")
        })?;

        let mut results = results
            .into_iter()
            .map(|neighbor| {
                let (id, distance) = neighbor.as_tuple();
                let score = (self.results)(&id, distance);
                if !score.is_finite() {
                    return Err(ANNError::message("final retention score must be finite"));
                }
                Ok(Neighbor::new(id, score))
            })
            .collect::<ANNResult<Vec<_>>>()?;
        results.sort_unstable_by(neighbor::ord::fast_distance);
        Ok(output.extend(results))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{
        self,
        ext::labeled::{Filtered, QueryLabelProvider},
        glue::{SearchAccessor as _, SearchPostProcess as _, SearchStrategy as _},
        search::{InlineFilterSearch, Knn, MultihopFilterSearch},
        search_output_buffer::IdDistance,
        test::{provider as test_provider, synthetic::Grid},
    };
    use diskann_vector::distance::Metric;

    fn capacity(value: usize) -> NonZeroUsize {
        NonZeroUsize::new(value).unwrap()
    }

    fn grid_index() -> graph::DiskANNIndex<test_provider::Provider> {
        let provider = test_provider::Provider::grid(Grid::Two, 4).unwrap();
        let config = graph::config::Builder::new(
            provider.max_degree(),
            graph::config::MaxDegree::same(),
            32,
            Metric::L2.into(),
        )
        .build()
        .unwrap();
        graph::DiskANNIndex::new(config, provider, None)
    }

    #[test]
    fn pool_is_bounded_and_preserves_original_distances() {
        let mut pool = Pool::<u32>::new(capacity(2));
        for (id, distance, score) in [
            (0, 0.0, 9.0),
            (1, 1.0, 4.0),
            (2, 2.0, 1.0),
            (2, 2.0, 1.0),
            (3, 3.0, 6.0),
            (4, 4.0, 4.0),
            (0, 0.0, 9.0),
        ] {
            pool.insert(id, distance, score).unwrap();
            assert!(pool.best.size() <= 2);
            assert_eq!(pool.best.size(), pool.original.len());
        }
        assert_eq!(
            pool.candidates()
                .into_iter()
                .map(Neighbor::as_tuple)
                .collect::<Vec<_>>(),
            [(1, 1.0), (2, 2.0)],
        );
        for score in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(pool.insert(4, 4.0, score).is_err());
        }
        assert!(pool.insert(4, f32::NAN, 0.0).is_err());
    }

    #[tokio::test]
    async fn forwards_original_distances_and_excludes_navigation_only_candidates() {
        let index = grid_index();
        let context = test_provider::Context::new();
        let base = test_provider::Strategy::new();
        let strategy = Retained::new(
            base.clone(),
            capacity(2),
            |id: u32, d: f32| (id < 16).then_some(d + id as f32),
            |_: &u32, d: f32| d,
        );
        let query = [0.0, 0.0];
        let mut plain = base
            .search_accessor(index.provider(), &context, &query)
            .unwrap();
        let mut wrapped = strategy
            .search_accessor(index.provider(), &context, &query)
            .unwrap();
        let mut starts = Vec::new();
        let mut wrapped_starts = Vec::new();
        plain
            .start_point_distances(|id, d| starts.push((id, d)))
            .await
            .unwrap();
        wrapped
            .start_point_distances(|id, d| wrapped_starts.push((id, d)))
            .await
            .unwrap();
        assert_eq!(starts, wrapped_starts);
        assert!(wrapped.pool.original.is_empty());

        let mut expected = Vec::new();
        let mut actual = Vec::new();
        let mut visited = hashbrown::HashSet::new();
        let mut wrapped_visited = hashbrown::HashSet::new();
        plain
            .expand_beam(
                [15].into_iter(),
                glue::NotInMut::new(&mut visited),
                |id, d| expected.push((id, d)),
            )
            .await
            .unwrap();
        wrapped
            .expand_beam(
                [15].into_iter(),
                glue::NotInMut::new(&mut wrapped_visited),
                |id, d| actual.push((id, d)),
            )
            .await
            .unwrap();
        assert!(!expected.is_empty());
        assert_eq!(expected, actual);
        assert_eq!(visited, wrapped_visited);
    }

    #[tokio::test]
    async fn retains_discoveries_outside_the_semantic_shortlist_without_changing_traversal() {
        let index = grid_index();
        let context = test_provider::Context::new();
        let base = test_provider::Strategy::new();
        let query = [0.0, 0.0];
        let knn = Knn::new_default(1).unwrap();
        let mut vanilla = Vec::new();
        let baseline = index
            .search(knn, &base, &context, query.as_slice(), &mut vanilla)
            .await
            .unwrap();
        assert!(!vanilla.iter().any(|n| *n.id() == 14));

        let score = |id: u32, d: f32| if id == 14 { d } else { d + 100.0 };
        let strategy = Retained::new(
            base,
            capacity(1),
            |id: u32, d| (id < 16).then(|| score(id, d)),
            |id: &u32, d| score(*id, d),
        );
        let mut output = Vec::new();
        let stats = index
            .search(knn, &strategy, &context, query.as_slice(), &mut output)
            .await
            .unwrap();
        assert_eq!(stats.cmps, baseline.cmps);
        assert_eq!(stats.hops, baseline.hops);
        assert_eq!(stats.result_count, 1);
        assert_eq!(output[0].as_tuple(), (14, 13.0));
    }

    #[tokio::test]
    async fn identity_scoring_matches_semantic_search() {
        let index = grid_index();
        let context = test_provider::Context::new();
        let base = test_provider::Strategy::new();
        let knn = Knn::new_default(32).unwrap();
        let query = [0.1, 0.3];
        let mut vanilla = Vec::new();
        let baseline = index
            .search(knn, &base, &context, query.as_slice(), &mut vanilla)
            .await
            .unwrap();
        let strategy = Retained::new(
            base,
            capacity(32),
            |id: u32, d| (id < 16).then_some(d),
            |_: &u32, d: f32| d,
        );
        let mut output = Vec::new();
        let stats = index
            .search(knn, &strategy, &context, query.as_slice(), &mut output)
            .await
            .unwrap();
        assert_eq!(stats.cmps, baseline.cmps);
        assert_eq!(stats.hops, baseline.hops);
        assert_eq!(
            output
                .into_iter()
                .map(Neighbor::as_tuple)
                .collect::<Vec<_>>(),
            vanilla
                .into_iter()
                .map(Neighbor::as_tuple)
                .collect::<Vec<_>>(),
        );
    }

    #[derive(Debug)]
    struct Even;

    impl QueryLabelProvider<u32> for Even {
        fn is_match(&self, id: u32) -> bool {
            id.is_multiple_of(2)
        }
    }

    #[rstest::rstest]
    #[case::inline(false)]
    #[case::multihop(true)]
    #[tokio::test]
    async fn filtered_retention_preserves_navigation_and_excludes_rejected_items(
        #[case] multihop: bool,
    ) {
        let index = grid_index();
        let context = test_provider::Context::new();
        let filter = Even;
        let base = Filtered::new(test_provider::Strategy::new(), &filter);
        let knn = Knn::new_default(32).unwrap();
        let query = [0.0, 0.0];
        let mut vanilla = Vec::new();
        let baseline = if multihop {
            index
                .search(
                    MultihopFilterSearch::new(knn),
                    &base,
                    &context,
                    query.as_slice(),
                    &mut vanilla,
                )
                .await
        } else {
            index
                .search(
                    InlineFilterSearch::new(knn, None),
                    &base,
                    &context,
                    query.as_slice(),
                    &mut vanilla,
                )
                .await
        }
        .unwrap();
        let score = |id: u32, d: f32| {
            assert!(id.is_multiple_of(2));
            if id == 14 { d } else { d + 100.0 }
        };
        let strategy = Retained::new(
            base,
            capacity(1),
            |id: u32, d| (id < 16).then(|| score(id, d)),
            |id: &u32, d| score(*id, d),
        );
        let mut output = Vec::new();
        let stats = if multihop {
            index
                .search(
                    MultihopFilterSearch::new(knn),
                    &strategy,
                    &context,
                    query.as_slice(),
                    &mut output,
                )
                .await
        } else {
            index
                .search(
                    InlineFilterSearch::new(knn, None),
                    &strategy,
                    &context,
                    query.as_slice(),
                    &mut output,
                )
                .await
        }
        .unwrap();
        assert_eq!(stats.cmps, baseline.cmps);
        assert_eq!(stats.hops, baseline.hops);
        assert_eq!(output.len(), 1);
        assert_eq!(output[0].as_tuple(), (14, 13.0));
    }

    struct Backend;

    impl HasId for Backend {
        type Id = u32;
    }

    impl glue::SearchAccessor for Backend {
        async fn starting_points(&self) -> ANNResult<Vec<u32>> {
            Ok(vec![1])
        }

        async fn start_point_distances<F>(&mut self, mut f: F) -> ANNResult<()>
        where
            F: FnMut(u32, f32) + Send,
        {
            f(1, 1.0);
            Ok(())
        }

        async fn expand_beam<I, P, F>(&mut self, _: I, _: P, _: F) -> ANNResult<()>
        where
            I: Iterator<Item = u32> + Send,
            P: glue::HybridPredicate<u32> + Send + Sync,
            F: FnMut(u32, f32) + Send,
        {
            Ok(())
        }
    }

    #[tokio::test]
    async fn eligible_entry_points_are_retained_and_score_errors_propagate() {
        for invalid in [false, true] {
            let retention = |_: u32, _: f32| Some(if invalid { f32::NAN } else { -1.0 });
            let mut accessor = Accessor {
                inner: Backend,
                retention: &retention,
                pool: Pool::new(capacity(1)),
            };
            let mut observed = Vec::new();
            let result = accessor
                .start_point_distances(|id, d| observed.push((id, d)))
                .await;
            assert_eq!(observed, [(1, 1.0)]);
            if invalid {
                assert!(result.unwrap_err().to_string().contains("finite"));
                assert!(accessor.pool.original.is_empty());
            } else {
                result.unwrap();
                let results = |_: &u32, _: f32| -1.0;
                let processor = glue::Pipeline::new(RetainedResults::new(&results), glue::CopyIds);
                let mut output = Vec::new();
                processor
                    .post_process(&mut accessor, (), std::iter::empty(), &mut output)
                    .await
                    .unwrap();
                assert_eq!(output[0].as_tuple(), (1, -1.0));
            }
        }
    }

    struct Rerank {
        fail: bool,
    }

    impl glue::SearchPostProcess<Backend, (), String> for Rerank {
        type Error = ANNError;

        async fn post_process<I, B>(
            &self,
            _: &mut Backend,
            _: (),
            candidates: I,
            output: &mut B,
        ) -> ANNResult<usize>
        where
            I: Iterator<Item = Neighbor<u32>> + Send,
            B: SearchOutputBuffer<String> + Send + ?Sized,
        {
            let candidates: Vec<_> = candidates.map(Neighbor::as_tuple).collect();
            assert_eq!(candidates, [(3, 0.5), (1, 1.0), (2, 4.0)]);
            assert_eq!(output.size_hint(), None);
            if self.fail {
                return Err(ANNError::message("backend unavailable"));
            }
            Ok(output.extend(
                candidates
                    .into_iter()
                    .filter(|(id, _)| *id != 3)
                    .map(|(id, d)| Neighbor::new(format!("vector-{id}"), 2.0 * d)),
            ))
        }
    }

    #[rstest::rstest]
    #[case::success(false)]
    #[case::backend_failure(true)]
    #[tokio::test]
    async fn backend_filtering_reranking_id_translation_and_errors_are_preserved(
        #[case] fail: bool,
    ) {
        let retention = |_: u32, d: f32| Some(d + 1000.0);
        let mut accessor = Accessor {
            inner: Backend,
            retention: &retention,
            pool: Pool::new(capacity(3)),
        };
        accessor.pool.insert(1, 1.0, 1001.0).unwrap();
        accessor.pool.insert(2, 4.0, 1004.0).unwrap();
        accessor.pool.insert(3, 0.5, 1000.5).unwrap();
        let results = |id: &String, d| if id == "vector-2" { d } else { d + 100.0 };
        let processor = glue::Pipeline::new(RetainedResults::new(&results), Rerank { fail });
        let mut ids = [String::new()];
        let mut distances = [0.0];
        let mut output = IdDistance::new(&mut ids, &mut distances);
        let result = processor
            .post_process(&mut accessor, (), std::iter::empty(), &mut output)
            .await;
        if fail {
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("backend unavailable")
            );
            assert_eq!(ids, [""]);
            assert_eq!(distances, [0.0]);
        } else {
            assert_eq!(result.unwrap(), 1);
            assert_eq!(ids, ["vector-2"]);
            assert_eq!(distances, [8.0]);
        }
    }

    #[tokio::test]
    async fn invalid_scores_fail_without_writing_output() {
        let index = grid_index();
        let context = test_provider::Context::new();
        for final_score in [false, true] {
            let strategy = Retained::new(
                test_provider::Strategy::new(),
                capacity(2),
                |id: u32, d: f32| (id < 16).then_some(if final_score { d } else { f32::NAN }),
                |_: &u32, _: f32| f32::NAN,
            );
            let mut output = Vec::new();
            let error = index
                .search(
                    Knn::new_default(4).unwrap(),
                    &strategy,
                    &context,
                    [0.0, 0.0].as_slice(),
                    &mut output,
                )
                .await
                .unwrap_err();
            assert!(error.to_string().contains("finite"));
            assert!(output.is_empty());
        }
    }
}
