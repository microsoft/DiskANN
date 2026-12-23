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
//! Choose this accessor per query instead of [`Scored`](super::scored_traversal::Scored) when
//! metadata should affect retention but not traversal. Both accessors accept
//! caller-provided score callbacks; capture the query's timestamp and weight there.
//! Metadata storage, timestamp decay, enablement, and weight/half-life tuning belong
//! to the caller, not this extension.
//!
//! Use with [`Knn`](crate::graph::search::Knn), or with inline/multihop filtered
//! search and a filtered inner accessor. Do not combine with range or paged search:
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
//! # use diskann::{ANNResult, graph::{ext::scored_retention::{Retained, RetainedResults},
//! #     glue, search::{Knn, Search}}, neighbor::Neighbor};
//! # async fn search<A, PP>(mut base: A, backend: PP,
//! #     timestamps: &[Option<i64>], query_time_epoch_ms: Option<i64>,
//! #     weight: f32, freshness_enabled: bool)
//! #     -> ANNResult<Vec<Neighbor<u32>>>
//! # where
//! #     A: glue::SearchAccessor<Id = u32>,
//! #     PP: glue::SearchPostProcess<A, u32> + Send + Sync,
//! # {
//! let knn = Knn::new_default(64)?;
//! let mut output = Vec::new();
//! if let Some(query_time) = query_time_epoch_ms.filter(|_| freshness_enabled) {
//!     // Borrow one immutable metadata snapshot and one configuration for this query.
//!     // This linear recency penalty is illustrative, not a production scoring policy.
//!     let score = |received: Option<i64>, distance: f32| {
//!         let age_days = received.map_or(0.0, |time| {
//!             let elapsed_ms = (i128::from(query_time) - i128::from(time)).max(0);
//!             (elapsed_ms as f64 / 86_400_000.0) as f32
//!         });
//!         distance + weight * age_days / 365.0
//!     };
//!     let mut accessor = Retained::new(
//!         base, NonZeroUsize::new(32).unwrap(),
//!         // An absent ID is ineligible; an eligible ID with no timestamp is neutral.
//!         |id: u32, distance| timestamps.get(id as usize)
//!             .map(|&received| score(received, distance)),
//!     );
//!     let results = |id: &u32, distance| -> ANNResult<f32> {
//!         let received = timestamps.get(*id as usize).ok_or_else(||
//!             diskann::ANNError::message("output ID missing from metadata snapshot"))?;
//!         Ok(score(*received, distance))
//!     };
//!     let processor = glue::Pipeline::new(RetainedResults::new(results), backend);
//!     knn.search(&mut accessor, processor, &mut output).await?;
//! } else {
//!     // Disabled freshness or absent query time keeps the original path, with no clock fallback.
//!     knn.search(&mut base, backend, &mut output).await?;
//! }
//! # Ok(output)
//! # }
//! ```
//!
//! Use a provider's visibility-filtered document associations when building these
//! lookups: an ineligible document must not boost a shared vector. Internal and
//! output lookups must resolve against the same pinned snapshot. For a fallible
//! provider, return `ANNResult<Option<f32>>` from retention and `ANNResult<f32>`
//! from final scoring; `Err` aborts search, `Ok(None)` means navigation-only, and
//! `Ok(Some(distance))` can express neutral scoring for an eligible missing timestamp.

use std::num::NonZeroUsize;

use hashbrown::HashMap;

use super::scoring::IntoScore;

use crate::{
    ANNError, ANNResult, HasId, Id,
    graph::{SearchOutputBuffer, glue},
    neighbor::{self, Neighbor, NeighborPriorityQueue},
};

/// Retain discovered candidates by a query-local score, preserving navigation.
///
/// `retention` receives internal IDs and the inner accessor's distances, including
/// entry points. Return `Some(score)` to consider a candidate for retention, or
/// `None` to use it only for navigation. Exclude synthetic entry points and other
/// ineligible IDs here so they do not consume retention slots.
///
/// Compose [`RetainedResults`] with the backend post-processor to score output IDs,
/// including full-precision reranking when supported. Both callbacks must produce
/// finite, lower-is-better scores and use stable metadata throughout a search.
/// Either callback may return an [`ANNResult`] of its usual output to propagate
/// metadata lookup errors. Errors abort the search rather than excluding a candidate.
/// Missing timestamps on eligible documents should use an explicit neutral score,
/// not `None`, which excludes a candidate from retention.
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
pub struct Retained<A: HasId, N> {
    inner: A,
    retention: N,
    pool: Pool<A::Id>,
}

impl<A: HasId, N> Retained<A, N> {
    /// Wrap a query-prepared accessor with a bounded discovery-retention pool for one search.
    pub fn new(inner: A, capacity: NonZeroUsize, retention: N) -> Self {
        Self {
            inner,
            retention,
            pool: Pool::new(capacity),
        }
    }

    /// Access the backend for custom post-processing or instrumentation.
    pub fn inner(&mut self) -> &mut A {
        &mut self.inner
    }
}

impl<A: HasId, N> HasId for Retained<A, N> {
    type Id = A::Id;
}

#[derive(Debug)]
struct Pool<I: Id> {
    best: NeighborPriorityQueue<I>,
    original: HashMap<I, f32>,
}

impl<I: Id> Pool<I> {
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

    fn observe<N, NS>(&mut self, retention: &N, id: I, distance: f32) -> ANNResult<()>
    where
        N: Fn(I, f32) -> NS,
        NS: IntoScore<Option<f32>>,
    {
        if let Some(score) = retention(id, distance)
            .into_score()
            .map_err(|error| error.context("scoring retained candidate"))?
        {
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

impl<A, N, NS> glue::SearchAccessor for Retained<A, N>
where
    A: glue::SearchAccessor,
    N: Fn(A::Id, f32) -> NS + Send + Sync,
    NS: IntoScore<Option<f32>>,
{
    async fn starting_points(&mut self) -> ANNResult<Vec<Self::Id>> {
        self.inner.starting_points().await
    }

    async fn start_point_distances<F>(&mut self, mut f: F) -> ANNResult<()>
    where
        F: FnMut(Self::Id, f32) + Send,
    {
        let mut error = None;
        let pool = &mut self.pool;
        let retention = &self.retention;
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
        let retention = &self.retention;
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

    fn max_degree_hint(&self) -> Option<NonZeroUsize> {
        self.inner.max_degree_hint()
    }

    async fn is_not_start_point(
        &mut self,
    ) -> ANNResult<impl Fn(Self::Id) -> bool + Send + Sync + 'static> {
        self.inner.is_not_start_point().await
    }

    async fn num_starting_points(&mut self) -> ANNResult<usize> {
        self.inner.num_starting_points().await
    }
}

impl<A, N, NS> glue::FilteredAccessor for Retained<A, N>
where
    A: glue::FilteredAccessor,
    N: Fn(A::Id, f32) -> NS + Send + Sync,
    NS: IntoScore<Option<f32>>,
{
    async fn start_point_distances<F>(&mut self, mut f: F) -> ANNResult<()>
    where
        F: FnMut(glue::Decision<Self::Id>, f32) + Send,
    {
        let mut error = None;
        let pool = &mut self.pool;
        let retention = &self.retention;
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
        let retention = &self.retention;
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
        let retention = &self.retention;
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

    fn max_degree_hint(&self) -> Option<NonZeroUsize> {
        self.inner.max_degree_hint()
    }

    async fn num_starting_points(&mut self) -> ANNResult<usize> {
        self.inner.num_starting_points().await
    }
}

/// Replace the semantic shortlist with retained candidates, then score backend output.
///
/// Compose with a custom backend post-processor using [`glue::Pipeline`]. The
/// algorithm's final candidate iterator is intentionally ignored.
#[derive(Debug, Clone, Copy)]
pub struct RetainedResults<R> {
    results: R,
}

impl<R> RetainedResults<R> {
    /// Apply `results` after backend processing and before output truncation.
    pub fn new(results: R) -> Self {
        Self { results }
    }
}

impl<A, N, R, O, RS> glue::SearchPostProcessStep<Retained<A, N>, O> for RetainedResults<R>
where
    A: HasId + Send,
    N: Send + Sync,
    R: Fn(&O, f32) -> RS + Sync,
    RS: IntoScore<f32>,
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
        accessor: &mut Retained<A, N>,
        _candidates: I,
        output: &mut B,
    ) -> ANNResult<usize>
    where
        I: Iterator<Item = Neighbor<A::Id>> + Send,
        B: SearchOutputBuffer<O> + Send + ?Sized,
        Next: glue::SearchPostProcess<A, O> + Sync,
    {
        let candidates = accessor.pool.candidates();
        let mut results = Vec::with_capacity(candidates.len());
        next.post_process(&mut accessor.inner, candidates.into_iter(), &mut results)
            .await
            .map_err(|error| {
                let error: ANNError = error.into();
                error.context("post-processing retained candidates")
            })?;

        let mut results = results
            .into_iter()
            .map(|neighbor| {
                let (id, distance) = neighbor.as_tuple();
                let score = (self.results)(&id, distance)
                    .into_score()
                    .map_err(|error| error.context("scoring retained result"))?;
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
        ext::labeled::{FilteredAccessor, QueryLabelProvider},
        glue::{DefaultPostProcessor as _, SearchAccessor as _, SearchPostProcess as _},
        search::{
            FilteredSearch as _, Knn, Search as _,
            filtered::{InlineFilterSearch, MultihopFilterSearch},
        },
        search_output_buffer::IdDistance,
        test::{
            index::{Index, accessors::Search as TestAccessor},
            synthetic::Grid,
        },
    };

    fn capacity(value: usize) -> NonZeroUsize {
        NonZeroUsize::new(value).unwrap()
    }

    fn grid_index() -> Index {
        Index::grid(Grid::Two, 4).unwrap()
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
        let query = [0.0, 0.0];
        let mut plain = TestAccessor::new(&index, &query).unwrap();
        let mut wrapped = Retained::new(
            TestAccessor::new(&index, &query).unwrap(),
            capacity(2),
            |id: u32, d: f32| (id < 16).then_some(d + id as f32),
        );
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

        let query = [0.0, 0.0];
        let mut base = TestAccessor::new(&index, &query).unwrap();
        let knn = Knn::new_default(1).unwrap();
        let mut vanilla = Vec::new();
        let baseline = {
            let backend = base.default_post_processor();
            knn.search(&mut base, backend, &mut vanilla)
        }
        .await
        .unwrap();
        assert!(!vanilla.iter().any(|n| *n.id() == 14));

        let score = |id: u32, d: f32| if id == 14 { d } else { d + 100.0 };
        let (mut accessor, processor) = {
            let inner = base;
            let backend = inner.default_post_processor();
            (
                Retained::new(inner, capacity(1), |id: u32, d| {
                    (id < 16).then(|| score(id, d))
                }),
                glue::Pipeline::new(RetainedResults::new(|id: &u32, d| score(*id, d)), backend),
            )
        };
        let mut output = Vec::new();
        let stats = knn
            .search(&mut accessor, processor, &mut output)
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

        let knn = Knn::new_default(32).unwrap();
        let query = [0.1, 0.3];
        let mut base = TestAccessor::new(&index, &query).unwrap();
        let mut vanilla = Vec::new();
        let baseline = {
            let backend = base.default_post_processor();
            knn.search(&mut base, backend, &mut vanilla)
        }
        .await
        .unwrap();
        let (mut accessor, processor) = {
            let inner = base;
            let backend = inner.default_post_processor();
            (
                Retained::new(inner, capacity(32), |id: u32, d| (id < 16).then_some(d)),
                glue::Pipeline::new(RetainedResults::new(|_: &u32, d: f32| d), backend),
            )
        };
        let mut output = Vec::new();
        let stats = knn
            .search(&mut accessor, processor, &mut output)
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

        let filter = Even;

        let knn = Knn::new_default(32).unwrap();
        let query = [0.0, 0.0];
        let mut base = FilteredAccessor::new(TestAccessor::new(&index, &query).unwrap(), &filter);
        let mut vanilla = Vec::new();
        let baseline = if multihop {
            {
                let backend = base.default_post_processor();
                MultihopFilterSearch::new(knn, None).filtered_search(
                    &mut base,
                    backend,
                    &mut vanilla,
                )
            }
            .await
        } else {
            {
                let backend = base.default_post_processor();
                InlineFilterSearch::new(knn, None).filtered_search(&mut base, backend, &mut vanilla)
            }
            .await
        }
        .unwrap();
        let score = |id: u32, d: f32| {
            assert!(id.is_multiple_of(2));
            if id == 14 { d } else { d + 100.0 }
        };
        let (mut accessor, processor) = {
            let inner = base;
            let backend = inner.default_post_processor();
            (
                Retained::new(inner, capacity(1), |id: u32, d| {
                    (id < 16).then(|| score(id, d))
                }),
                glue::Pipeline::new(RetainedResults::new(|id: &u32, d| score(*id, d)), backend),
            )
        };
        let mut output = Vec::new();
        let stats = if multihop {
            MultihopFilterSearch::new(knn, None)
                .filtered_search(&mut accessor, processor, &mut output)
                .await
        } else {
            InlineFilterSearch::new(knn, None)
                .filtered_search(&mut accessor, processor, &mut output)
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
        async fn starting_points(&mut self) -> ANNResult<Vec<u32>> {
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
            let mut accessor = Retained {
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
                    .post_process(&mut accessor, std::iter::empty(), &mut output)
                    .await
                    .unwrap();
                assert_eq!(output[0].as_tuple(), (1, -1.0));
            }
        }
    }

    struct Rerank {
        fail: bool,
    }

    impl glue::SearchPostProcess<Backend, String> for Rerank {
        type Error = ANNError;

        async fn post_process<I, B>(
            &self,
            _: &mut Backend,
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
        let mut accessor = Retained {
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
            .post_process(&mut accessor, std::iter::empty(), &mut output)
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
        let query = [0.0, 0.0];

        for final_score in [false, true] {
            let (mut accessor, processor) = {
                let inner = TestAccessor::new(&index, &query).unwrap();
                let backend = inner.default_post_processor();
                (
                    Retained::new(inner, capacity(2), |id: u32, d: f32| {
                        (id < 16).then_some(if final_score { d } else { f32::NAN })
                    }),
                    glue::Pipeline::new(RetainedResults::new(|_: &u32, _: f32| f32::NAN), backend),
                )
            };
            let mut output = Vec::new();
            let error = Knn::new_default(4)
                .unwrap()
                .search(&mut accessor, processor, &mut output)
                .await
                .unwrap_err();
            assert!(error.to_string().contains("finite"));
            assert!(output.is_empty());
        }
    }

    #[rstest::rstest]
    #[case::entry_points(true)]
    #[case::neighbors(false)]
    #[tokio::test]
    async fn lookup_errors_propagate_from_unfiltered_discovery(#[case] entry_points: bool) {
        let index = grid_index();
        let query = [0.0, 0.0];

        let retention = |_: u32, _: f32| -> ANNResult<Option<f32>> {
            Err(ANNError::message("timestamp lookup failed"))
        };
        let mut accessor = Retained::new(
            TestAccessor::new(&index, &query).unwrap(),
            capacity(2),
            retention,
        );

        let result = if entry_points {
            accessor.start_point_distances(|_, _| {}).await
        } else {
            let mut visited = hashbrown::HashSet::new();
            accessor
                .expand_beam(
                    [15].into_iter(),
                    glue::NotInMut::new(&mut visited),
                    |_, _| {},
                )
                .await
        };
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("timestamp lookup failed")
        );
        assert!(accessor.pool.original.is_empty());
    }

    #[rstest::rstest]
    #[case::entry_points(0)]
    #[case::neighbors(1)]
    #[case::accept_only(2)]
    #[tokio::test]
    async fn lookup_errors_propagate_from_filtered_discovery(#[case] path: usize) {
        #[derive(Debug)]
        struct Eligible;
        impl QueryLabelProvider<u32> for Eligible {
            fn is_match(&self, id: u32) -> bool {
                id >= 16 || id.is_multiple_of(2)
            }
        }
        let index = grid_index();
        let query = [0.0, 0.0];

        let filter = Eligible;
        let mut accessor = Retained::new(
            FilteredAccessor::new(TestAccessor::new(&index, &query).unwrap(), &filter),
            capacity(2),
            |id: u32, _: f32| -> ANNResult<Option<f32>> {
                assert!(id >= 16 || id.is_multiple_of(2));
                Err(ANNError::message("filtered timestamp lookup failed"))
            },
        );

        let mut visited = hashbrown::HashSet::new();
        let result = match path {
            0 => glue::FilteredAccessor::start_point_distances(&mut accessor, |_, _| {}).await,
            1 => {
                glue::FilteredAccessor::expand_beam_filtered(
                    &mut accessor,
                    [15].into_iter(),
                    glue::NotInMut::new(&mut visited),
                    |_, _| {},
                )
                .await
            }
            _ => {
                glue::FilteredAccessor::expand_beam_accept_only(
                    &mut accessor,
                    [15].into_iter(),
                    glue::NotInMut::new(&mut visited),
                    |_, _| {},
                )
                .await
            }
        };
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("filtered timestamp lookup failed")
        );
        assert!(accessor.pool.original.is_empty());
    }

    #[tokio::test]
    async fn final_lookup_error_does_not_publish_partial_results() {
        let retention = |_: u32, distance: f32| Some(distance);
        let mut accessor = Retained {
            inner: Backend,
            retention: &retention,
            pool: Pool::new(capacity(3)),
        };
        for (id, distance) in [(1, 1.0), (2, 4.0), (3, 0.5)] {
            accessor.pool.insert(id, distance, distance).unwrap();
        }
        let results = |id: &String, distance| -> ANNResult<f32> {
            if id == "vector-2" {
                Err(ANNError::message("final timestamp lookup failed"))
            } else {
                Ok(distance)
            }
        };
        let processor = glue::Pipeline::new(RetainedResults::new(&results), Rerank { fail: false });
        let mut output = Vec::new();
        let error = processor
            .post_process(&mut accessor, std::iter::empty(), &mut output)
            .await
            .unwrap_err();
        assert!(error.to_string().contains("final timestamp lookup failed"));
        assert!(output.is_empty());
    }

    #[tokio::test]
    async fn fallible_callbacks_work_through_search() {
        let index = grid_index();
        let query = [0.0, 0.0];

        for fail_final in [false, true] {
            let (mut accessor, processor) = {
                let inner = TestAccessor::new(&index, &query).unwrap();
                let backend = inner.default_post_processor();
                (
                    Retained::new(
                        inner,
                        capacity(16),
                        |id: u32, distance| -> ANNResult<Option<f32>> {
                            Ok((id < 16).then_some(distance))
                        },
                    ),
                    glue::Pipeline::new(
                        RetainedResults::new(|_: &u32, distance| -> ANNResult<f32> {
                            if fail_final {
                                Err(ANNError::message("query metadata unavailable"))
                            } else {
                                Ok(distance)
                            }
                        }),
                        backend,
                    ),
                )
            };
            let mut output = Vec::new();
            let result = Knn::new_default(32)
                .unwrap()
                .search(&mut accessor, processor, &mut output)
                .await;
            if fail_final {
                assert!(
                    result
                        .unwrap_err()
                        .to_string()
                        .contains("query metadata unavailable")
                );
                assert!(output.is_empty());
            } else {
                result.unwrap();
                assert_eq!(output[0].as_tuple(), (0, 0.0));
            }
        }
    }

    #[tokio::test]
    async fn query_snapshot_preserves_millisecond_precision_and_neutral_missing_times() {
        let index = grid_index();
        let query = [0.0, 0.0];

        let now = 1_800_000_000_000_i64;
        let mut timestamps = [Some(now - 1000); 16];
        timestamps[0] = Some(now - 1);
        timestamps[1] = Some(now);
        let mut missing = timestamps;
        missing[0] = None;
        for (snapshot, query_time, expected) in [
            (&timestamps, Some(now), 1),
            (&timestamps, Some(now - 1), 0),
            (&missing, Some(now), 0),
            (&timestamps, None, 0),
        ] {
            let mut base = TestAccessor::new(&index, &query).unwrap();
            let mut output = Vec::new();
            let knn = Knn::new_default(32).unwrap();
            if let Some(query_time) = query_time {
                let score = |received: Option<i64>, distance: f32| {
                    let age_ms = received.map_or(0, |received| {
                        (i128::from(query_time) - i128::from(received)).max(0)
                    });
                    distance + 2.0 * age_ms as f32
                };
                let (mut accessor, processor) = {
                    let inner = base;
                    let backend = inner.default_post_processor();
                    (
                        Retained::new(
                            inner,
                            capacity(16),
                            |id: u32, distance| -> ANNResult<Option<f32>> {
                                Ok(snapshot.get(id as usize).map(|&time| score(time, distance)))
                            },
                        ),
                        glue::Pipeline::new(
                            RetainedResults::new(|id: &u32, distance| -> ANNResult<f32> {
                                let time = snapshot.get(*id as usize).ok_or_else(|| {
                                    ANNError::message("output ID missing from snapshot")
                                })?;
                                Ok(score(*time, distance))
                            }),
                            backend,
                        ),
                    )
                };
                knn.search(&mut accessor, processor, &mut output)
                    .await
                    .unwrap();
            } else {
                {
                    let backend = base.default_post_processor();
                    knn.search(&mut base, backend, &mut output)
                }
                .await
                .unwrap();
            }
            assert_eq!(*output[0].id(), expected);
            assert_eq!(output.len(), 16);
        }
    }
}
