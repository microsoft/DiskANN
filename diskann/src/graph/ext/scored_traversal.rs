/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Query-local scoring layered over an existing search accessor.
//!
//! [`Scored`] changes navigation and final ranking without owning metadata or changing
//! graph construction. Its callbacks can borrow query metadata and a metadata store.
//! Metadata access and timestamp policy remain caller-owned; the library supplies
//! no property store, clock, decay formula, or default weight/half-life.
//! Wrap a backend-prepared accessor, then compose [`Rescore`] with that backend's
//! post-processor using [`glue::Pipeline`].
//! Use the original accessor when scoring is disabled or query metadata is absent
//! to retain the original search path without scoring overhead.
//!
//! Filtering is independent: wrap a filtered accessor to preserve its classification
//! and accept-only expansion, including skipping distances for rejected second-hop
//! neighbors. Scoring alone does not reject candidates.
//!
//! # Example
//!
//! This example assumes internal and output IDs use the same timestamp lookup. For
//! providers that translate IDs, use the appropriate lookup in each callback.
//! Timestamps are UTC Unix epoch milliseconds; their presence does not enable freshness.
//! The illustrative recency policy matches the retention example.
//!
//! ```
//! # use diskann::{ANNResult, graph::{ext::scored_traversal::{Scored, Rescore},
//! #     glue, search::{Knn, Search}}, neighbor::Neighbor};
//! # async fn search<A, PP>(mut base: A, backend: PP,
//! #     timestamps: &[Option<i64>], query_time_epoch_ms: Option<i64>,
//! #     weight: f32, freshness_enabled: bool)
//! #     -> ANNResult<Vec<Neighbor<u32>>>
//! # where
//! #     A: glue::SearchAccessor<Id = u32>,
//! #     PP: glue::SearchPostProcess<A, u32> + Send + Sync,
//! # {
//! // Keep up to 64 candidates during graph exploration; this is the search budget.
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
//!     let navigation = |id: u32, distance| timestamps.get(id as usize)
//!         .map_or(distance, |&received| score(received, distance));
//!     // Apply the policy while exploring the graph and when ranking final answers.
//!     let mut accessor = Scored::new(base, navigation);
//!     let results = |id: &u32, distance| -> ANNResult<f32> {
//!         let received = timestamps.get(*id as usize).ok_or_else(||
//!             diskann::ANNError::message("output ID missing from metadata snapshot"))?;
//!         Ok(score(*received, distance))
//!     };
//!     let processor = glue::Pipeline::new(Rescore::new(results), backend);
//!     knn.search(&mut accessor, processor, &mut output).await?;
//! } else {
//!     // Disabled freshness or absent query time keeps the original path, with no clock fallback.
//!     knn.search(&mut base, backend, &mut output).await?;
//! }
//! # Ok(output)
//! # }
//! ```

use std::{fmt::Debug, hash::Hash};

use hashbrown::HashMap;

use super::scoring::IntoScore;

use crate::{
    ANNError, ANNResult, HasId,
    graph::{SearchOutputBuffer, glue},
    neighbor::{self, Neighbor},
};

/// Adjust navigation distances and final result distances for a single query.
///
/// `navigation` receives internal IDs and the inner accessor's distances.
/// Compose [`Rescore`] with the backend post-processor to score output IDs, including
/// full-precision reranking when supported. Keeping these callbacks separate permits
/// internal/external ID translation and different navigation and reranking precision.
/// Both callbacks must return finite, lower-is-better scores and use consistent metadata
/// throughout the search. Missing metadata and synthetic start points are policy choices
/// for the callbacks.
/// Callbacks may also return [`ANNResult<f32>`] to propagate metadata lookup
/// errors. Errors and non-finite scores abort the search before final output is written.
///
/// Original navigation distances are retained per visited ID so that the inner
/// post-processor never sees an already adjusted distance. Final scoring happens before
/// output truncation. This requires query-local storage proportional to visited IDs and
/// buffering the post-processed candidate set.
///
/// The inner post-processor must support unbounded output. Any candidate selection it
/// performs, such as diversity selection, still precedes final scoring; this adapter
/// does not redefine that selection policy.
///
/// A vector-similarity graph remains approximate under a different scoring policy;
/// increasing the influence of metadata may require more exploration for good recall.
pub struct Scored<A, N>
where
    A: HasId,
{
    inner: A,
    navigation: N,
    original: HashMap<A::Id, f32>,
}

impl<A, N> Scored<A, N>
where
    A: HasId,
{
    /// Wrap a query-prepared accessor with a navigation scoring callback for one search.
    pub fn new(inner: A, navigation: N) -> Self {
        Self {
            inner,
            navigation,
            original: HashMap::new(),
        }
    }

    /// Access the backend for custom post-processing or instrumentation.
    ///
    /// This allows a caller to use storage-specific features without removing the wrapper.
    pub fn inner(&mut self) -> &mut A {
        &mut self.inner
    }
}

// Keep the same item identifiers as the underlying storage. Scoring changes priority,
// not identity, so graph connections and existing filters keep referring to the same items.
impl<A: HasId, N> HasId for Scored<A, N> {
    type Id = A::Id;
}

// Preserve the original number, then calculate the number used for navigation.
// The graph's existing candidate queue will receive the adjusted value.
fn score<I, N, NS>(
    original: &mut HashMap<I, f32>,
    navigation: &N,
    id: I,
    distance: f32,
) -> ANNResult<f32>
where
    I: Copy + Eq + Hash,
    N: Fn(I, f32) -> NS,
    NS: IntoScore<f32>,
{
    let score = navigation(id, distance)
        .into_score()
        .map_err(|error| error.context("scoring navigation candidate"))?;
    if !distance.is_finite() || !score.is_finite() {
        return Err(ANNError::message(
            "metadata scoring requires finite distances and scores",
        ));
    }
    original.insert(id, distance);
    Ok(score)
}

// Ordinary graph search uses this interface to obtain starting points and nearby items.
// Only distances are changed; the backend still chooses how to retrieve the data.
impl<A, N, NS> glue::SearchAccessor for Scored<A, N>
where
    A: glue::SearchAccessor<Id: Copy + Eq + Hash + Send + Sync>,
    N: Fn(A::Id, f32) -> NS + Send + Sync,
    NS: IntoScore<f32>,
{
    // Preserve the graph's entry points: the places where exploration begins.
    async fn starting_points(&mut self) -> ANNResult<Vec<Self::Id>> {
        self.inner.starting_points().await
    }

    // Starting points need adjusted scores too, or exploration would begin using a
    // different ranking rule from the one used for the rest of the graph.
    async fn start_point_distances<F>(&mut self, mut f: F) -> ANNResult<()>
    where
        F: FnMut(Self::Id, f32) + Send,
    {
        let original = &mut self.original;
        let navigation = &self.navigation;
        let mut error = None;
        self.inner
            .start_point_distances(|id, distance| {
                if error.is_none() {
                    match score(original, navigation, id, distance) {
                        Ok(distance) => f(id, distance),
                        Err(err) => error = Some(err),
                    }
                }
            })
            .await?;
        match error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    // A "beam" is a group of promising items being explored together. Ask the backend
    // for their neighbors, then adjust each distance before search can queue that item.
    async fn expand_beam<Itr, P, F>(
        &mut self,
        ids: Itr,
        pred: P,
        mut on_neighbors: F,
    ) -> ANNResult<()>
    where
        Itr: Iterator<Item = Self::Id> + Send,
        P: glue::HybridPredicate<Self::Id> + Send + Sync,
        F: FnMut(Self::Id, f32) + Send,
    {
        let original = &mut self.original;
        let navigation = &self.navigation;
        let mut error = None;
        self.inner
            .expand_beam(ids, pred, |id, distance| {
                if error.is_none() {
                    match score(original, navigation, id, distance) {
                        Ok(distance) => on_neighbors(id, distance),
                        Err(err) => error = Some(err),
                    }
                }
            })
            .await?;
        match error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    // Preserve the backend's request to stop, such as cancellation or another limit.
    fn terminate_early(&mut self) -> bool {
        self.inner.terminate_early()
    }

    fn max_degree_hint(&self) -> Option<std::num::NonZeroUsize> {
        self.inner.max_degree_hint()
    }

    // Special entry points can help navigation without being real answers.
    // Keep the backend's existing rule for excluding them from the returned results.
    async fn is_not_start_point(
        &mut self,
    ) -> ANNResult<impl Fn(Self::Id) -> bool + Send + Sync + 'static> {
        self.inner.is_not_start_point().await
    }

    // Let search size its working buffers using the backend's entry-point count.
    async fn num_starting_points(&mut self) -> ANNResult<usize> {
        self.inner.num_starting_points().await
    }
}

// Filter-aware search also needs to know whether each item is allowed as an answer.
// Keep that decision separate from its score: an ineligible item can still provide
// useful graph connections on the way to eligible items.
impl<A, N, NS> glue::FilteredAccessor for Scored<A, N>
where
    A: glue::FilteredAccessor<Id: Copy + Eq + Hash + Send + Sync>,
    N: Fn(A::Id, f32) -> NS + Send + Sync,
    NS: IntoScore<f32>,
{
    // Keep each entry point's accept/reject decision, but adjust its navigation score.
    async fn start_point_distances<F>(&mut self, mut f: F) -> ANNResult<()>
    where
        F: FnMut(glue::Decision<Self::Id>, f32) + Send,
    {
        let original = &mut self.original;
        let navigation = &self.navigation;
        let mut error = None;
        self.inner
            .start_point_distances(|decision, distance| {
                if error.is_none() {
                    match score(original, navigation, decision.into_inner(), distance) {
                        Ok(distance) => f(decision, distance),
                        Err(err) => error = Some(err),
                    }
                }
            })
            .await?;
        match error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    // This path reports both accepted and rejected neighbors. Preserve both kinds,
    // because the search algorithm may use rejected items as bridges through the graph.
    async fn expand_beam_filtered<Itr, P, F>(
        &mut self,
        ids: Itr,
        pred: P,
        mut on_neighbors: F,
    ) -> ANNResult<()>
    where
        Itr: Iterator<Item = Self::Id> + Send,
        P: glue::HybridPredicate<Self::Id> + Send + Sync,
        F: FnMut(glue::Decision<Self::Id>, f32) + Send,
    {
        let original = &mut self.original;
        let navigation = &self.navigation;
        let mut error = None;
        self.inner
            .expand_beam_filtered(ids, pred, |decision, distance| {
                if error.is_none() {
                    match score(original, navigation, decision.into_inner(), distance) {
                        Ok(distance) => on_neighbors(decision, distance),
                        Err(err) => error = Some(err),
                    }
                }
            })
            .await?;
        match error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    // Multihop search uses this path when it wants only matching neighbors of a bridge.
    // Let the backend filter first, avoiding vector-distance work for rejected items
    // and preserving the rule that only accepted items may be marked visited here.
    async fn expand_beam_accept_only<Itr, P, F>(
        &mut self,
        ids: Itr,
        pred: P,
        mut on_neighbors: F,
    ) -> ANNResult<()>
    where
        Itr: Iterator<Item = Self::Id> + Send,
        P: glue::Predicate<Self::Id> + glue::PredicateMut<glue::Accept<Self::Id>> + Send + Sync,
        F: FnMut(glue::Accept<Self::Id>, f32) + Send,
    {
        let original = &mut self.original;
        let navigation = &self.navigation;
        let mut error = None;
        self.inner
            .expand_beam_accept_only(ids, pred, |accepted, distance| {
                if error.is_none() {
                    match score(original, navigation, accepted.into_inner(), distance) {
                        Ok(distance) => on_neighbors(accepted, distance),
                        Err(err) => error = Some(err),
                    }
                }
            })
            .await?;
        match error {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    // Metadata scoring must not prevent the backend from stopping filtered search.
    fn terminate_early(&mut self) -> bool {
        self.inner.terminate_early()
    }

    fn max_degree_hint(&self) -> Option<std::num::NonZeroUsize> {
        self.inner.max_degree_hint()
    }

    // Filtered search sizes its working buffers using the same backend entry points.
    async fn num_starting_points(&mut self) -> ANNResult<usize> {
        self.inner.num_starting_points().await
    }
}

/// Restore base distances for the backend, then score and sort its output before truncation.
///
/// Compose this step with a custom backend post-processor using [`glue::Pipeline`].
/// Storage may recompute more accurate distances or translate internal numbers into
/// user-facing IDs. This step surrounds that work so metadata is applied once to the
/// finished distances, before selecting the final number of answers.
pub struct Rescore<R> {
    results: R,
}

impl<R> Rescore<R> {
    /// Apply `results` to backend output distances before sorting and truncation.
    pub fn new(results: R) -> Self {
        Self { results }
    }
}

// This final-ranking step connects the wrapped accessor back to the backend's original
// result preparation. An unbounded temporary answer list prevents an early top-k cutoff
// from discarding an item that metadata would have promoted into the final answers.
impl<A, N, R, O, RS> glue::SearchPostProcessStep<Scored<A, N>, O> for Rescore<R>
where
    A: HasId<Id: Copy + Eq + Hash + Debug + Send> + Send,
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
        accessor: &mut Scored<A, N>,
        candidates: I,
        output: &mut B,
    ) -> ANNResult<usize>
    where
        I: Iterator<Item = Neighbor<A::Id>> + Send,
        B: SearchOutputBuffer<O> + Send + ?Sized,
        Next: glue::SearchPostProcess<A, O> + Sync,
    {
        // Restore each candidate's original vector distance. Navigation scores are
        // not necessarily meaningful input for the backend's existing result handling.
        let mut candidates = candidates
            .map(|candidate| {
                let id = *candidate.id();
                let distance = accessor.original.get(&id).copied().ok_or_else(|| {
                    ANNError::message(format!(
                        "missing original distance for scored candidate {id:?}"
                    ))
                })?;
                Ok(Neighbor::new(id, distance))
            })
            .collect::<ANNResult<Vec<_>>>()?;
        candidates.sort_unstable_by(neighbor::ord::fast_distance);

        // Let the backend remove invalid answers, translate IDs, or recompute exact
        // distances. Collect all answers it produces rather than stopping at k yet.
        let mut results = Vec::with_capacity(candidates.len());
        next.post_process(&mut accessor.inner, candidates.into_iter(), &mut results)
            .await
            .map_err(|error| {
                let error: ANNError = error.into();
                error.context("post-processing before metadata scoring")
            })?;

        // Apply the final metadata rule to the backend's finished distances. Ranking
        // uses these new scores, not the potentially approximate navigation scores.
        let mut results: Vec<_> = results
            .into_iter()
            .map(|neighbor| {
                let (id, distance) = neighbor.as_tuple();
                let score = (self.results)(&id, distance)
                    .into_score()
                    .map_err(|error| error.context("scoring metadata result"))?;
                if !score.is_finite() {
                    return Err(ANNError::message("final metadata score must be finite"));
                }
                Ok(Neighbor::new(id, score))
            })
            .collect::<ANNResult<_>>()?;
        // Only now sort and fill the caller's output, which may have room for just k items.
        results.sort_unstable_by(neighbor::ord::fast_distance);
        Ok(output.extend(results))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{
        ext::labeled::{self, QueryLabelProvider},
        glue::{
            DefaultPostProcessor as _, FilteredAccessor as _, SearchAccessor as _,
            SearchPostProcess as _,
        },
        search::{
            FilteredSearch as _, Knn, Search as _,
            filtered::{InlineFilterSearch, MultihopFilterSearch, inline::AdaptiveL},
        },
        search_output_buffer,
        test::{
            index::{Index, accessors::Search as TestAccessor},
            synthetic::Grid,
        },
    };

    // A simple eligibility rule makes filtering easy to inspect: only even IDs qualify.
    #[derive(Debug)]
    struct Even;

    impl QueryLabelProvider<u32> for Even {
        fn is_match(&self, id: u32) -> bool {
            id.is_multiple_of(2)
        }
    }

    // Verify that the metadata adjustment reaches search for both entry points and
    // ordinary neighbors, rather than being applied only after search has finished.
    #[tokio::test]
    async fn scores_start_points_and_neighbors() {
        let index = Index::grid(Grid::Two, 4).unwrap();
        let query = [0.0, 0.0];

        let timestamp = 7.0;
        let mut accessor = Scored::new(
            TestAccessor::new(&index, &query).unwrap(),
            |_: u32, distance| distance + timestamp,
        );

        let mut starts = Vec::new();
        accessor
            .start_point_distances(|id, distance| starts.push((id, distance)))
            .await
            .unwrap();
        assert_eq!(starts.len(), 1);
        for (id, distance) in starts {
            assert_eq!(distance, accessor.original[&id] + timestamp);
        }

        let mut visited = hashbrown::HashSet::new();
        let mut neighbors = Vec::new();
        accessor
            .expand_beam(
                [0, 5].into_iter(),
                glue::NotInMut::new(&mut visited),
                |id, distance| neighbors.push((id, distance)),
            )
            .await
            .unwrap();
        assert!(!neighbors.is_empty());
        for (id, distance) in neighbors {
            assert_eq!(distance, accessor.original[&id] + timestamp);
        }
    }

    // Rejected items must not incur vector-distance work or enter the visited set
    // on the accept-only path used by multihop search.
    #[tokio::test]
    async fn accept_only_preserves_filter_before_distance() {
        let index = Index::grid(Grid::Two, 4).unwrap();
        let query = [0.0, 0.0];

        let filter = Even;
        let mut accessor = Scored::new(
            labeled::FilteredAccessor::new(TestAccessor::new(&index, &query).unwrap(), &filter),
            |_: u32, distance| distance + 3.0,
        );

        let mut visited = hashbrown::HashSet::new();
        let mut results = Vec::new();
        accessor
            .expand_beam_accept_only(
                [0, 5, 10, 15].into_iter(),
                glue::NotInMut::new(&mut visited),
                |accepted, distance| results.push((accepted.into_inner(), distance)),
            )
            .await
            .unwrap();

        assert!(!results.is_empty());
        assert!(results.iter().all(|(id, _)| id.is_multiple_of(2)));
        assert_eq!(results.len(), accessor.original.len());
        let computed = results.len();
        for (id, distance) in results {
            assert!(visited.contains(&id));
            assert_eq!(distance, accessor.original[&id] + 3.0);
        }
        assert!(visited.iter().all(|id| id.is_multiple_of(2)));
        drop(accessor);
        assert_eq!(index.get_vector.value(), computed);
    }

    // A tiny stand-in for a storage backend isolates final-ranking behavior from
    // graph traversal, making wrong ordering or repeated score adjustments obvious.
    struct Backend;

    impl HasId for Backend {
        type Id = u32;
    }

    // Pretend the backend produces more accurate distances and user-facing string IDs.
    // The assertions below check that it receives raw distances, not adjusted scores.
    struct Rerank;

    impl glue::SearchPostProcess<Backend, String> for Rerank {
        type Error = ANNError;

        async fn post_process<I, B>(
            &self,
            _accessor: &mut Backend,
            candidates: I,
            output: &mut B,
        ) -> ANNResult<usize>
        where
            I: Iterator<Item = Neighbor<u32>> + Send,
            B: SearchOutputBuffer<String> + Send + ?Sized,
        {
            let candidates: Vec<_> = candidates.collect();
            assert_eq!(candidates.len(), 2);
            assert_eq!(candidates[0].as_tuple(), (1, 1.0));
            assert_eq!(candidates[1].as_tuple(), (2, 4.0));
            assert_eq!(output.size_hint(), None);
            Ok(output.extend(candidates.into_iter().map(|candidate| {
                Neighbor::new(
                    format!("vector-{}", candidate.id()),
                    2.0 * candidate.distance(),
                )
            })))
        }
    }

    // Give the output room for only one answer, then make metadata favor the initially
    // worse candidate. It must survive backend preparation and win the final ranking.
    #[tokio::test]
    async fn restores_base_distances_and_scores_before_truncation() {
        let navigation = |_: u32, distance: f32| distance + 1000.0;
        let mut accessor = Scored {
            inner: Backend,
            navigation: &navigation,
            original: HashMap::from_iter([(1, 1.0), (2, 4.0)]),
        };
        let results = |id: &String, distance| {
            if id == "vector-2" {
                distance
            } else {
                distance + 100.0
            }
        };
        let processor = glue::Pipeline::new(Rescore::new(&results), Rerank);
        let mut ids = [String::new()];
        let mut distances = [0.0];
        let mut output = search_output_buffer::IdDistance::new(&mut ids, &mut distances);
        let count = processor
            .post_process(
                &mut accessor,
                [Neighbor::new(2, 1004.0), Neighbor::new(1, 1001.0)].into_iter(),
                &mut output,
            )
            .await
            .unwrap();

        assert_eq!(count, 1);
        assert_eq!(ids, ["vector-2"]);
        assert_eq!(distances, [8.0]);
    }

    // A candidate without a saved original distance indicates an invalid pipeline.
    // Report that problem instead of silently returning an answer with a wrong score.
    #[tokio::test]
    async fn missing_original_distance_is_an_error() {
        let navigation = |_: u32, distance: f32| distance;
        let mut accessor = Scored {
            inner: Backend,
            navigation: &navigation,
            original: HashMap::new(),
        };
        let results = |_: &u32, distance: f32| distance;
        let processor = glue::Pipeline::new(Rescore::new(&results), glue::CopyIds);
        let mut output = Vec::new();
        let error = processor
            .post_process(
                &mut accessor,
                [Neighbor::new(42, 1.0)].into_iter(),
                &mut output,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("42"));
        assert!(output.is_empty());
    }

    // Deliberately fail result preparation to check that the wrapper does not hide errors.
    struct FailedPostProcess;

    impl glue::SearchPostProcess<Backend, u32> for FailedPostProcess {
        type Error = ANNError;

        async fn post_process<I, B>(
            &self,
            _accessor: &mut Backend,
            _candidates: I,
            _output: &mut B,
        ) -> ANNResult<usize>
        where
            I: Iterator<Item = Neighbor<u32>> + Send,
            B: SearchOutputBuffer<u32> + Send + ?Sized,
        {
            Err(ANNError::message("metadata backend unavailable"))
        }
    }

    // Storage failures must reach the caller, and must not leave partial final answers.
    #[tokio::test]
    async fn preserves_backend_post_process_errors() {
        let navigation = |_: u32, distance: f32| distance;
        let mut accessor = Scored {
            inner: Backend,
            navigation: &navigation,
            original: HashMap::from_iter([(1, 1.0)]),
        };
        let results = |_: &u32, distance: f32| distance;
        let processor = glue::Pipeline::new(Rescore::new(&results), FailedPostProcess);
        let mut output = Vec::new();
        let error = processor
            .post_process(
                &mut accessor,
                [Neighbor::new(1, 1.0)].into_iter(),
                &mut output,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains("metadata backend unavailable"));
        assert!(output.is_empty());
    }

    // A small connected grid supplies known neighbors without downloading a dataset.
    fn grid_index() -> Index {
        Index::grid(Grid::Two, 4).unwrap()
    }

    // Compare two queries: without metadata, results and search effort must match the
    // original path; with timestamps, the preferred item must change as requested.
    #[tokio::test]
    async fn optional_query_metadata_keeps_the_vanilla_path() {
        let index = grid_index();

        let query = [0.0, 0.0];
        let mut base = TestAccessor::new(&index, &query).unwrap();
        let mut timestamps = [100.0_f32; 16];
        timestamps[15] = 0.0;

        let mut vanilla = Vec::new();
        let baseline = {
            let backend = base.default_post_processor();
            Knn::new_default(32)
                .unwrap()
                .search(&mut base, backend, &mut vanilla)
        }
        .await
        .unwrap();

        for query_timestamp in [None, Some(0.0)] {
            let mut ids = [u32::MAX];
            let mut distances = [f32::NAN];
            let mut output = search_output_buffer::IdDistance::new(&mut ids, &mut distances);
            let knn = Knn::new_default(32).unwrap();
            let stats = if let Some(timestamp) = query_timestamp {
                let metadata_score = |id: u32, distance| {
                    distance
                        + timestamps
                            .get(id as usize)
                            .map_or(0.0, |stored| (stored - timestamp).abs())
                };
                let (mut accessor, processor) = {
                    let inner = TestAccessor::new(&index, &query).unwrap();
                    let backend = inner.default_post_processor();
                    (
                        Scored::new(inner, metadata_score),
                        glue::Pipeline::new(
                            Rescore::new(|id: &u32, distance| metadata_score(*id, distance)),
                            backend,
                        ),
                    )
                };
                knn.search(&mut accessor, processor, &mut output)
                    .await
                    .unwrap()
            } else {
                {
                    let backend = base.default_post_processor();
                    knn.search(&mut base, backend, &mut output)
                }
                .await
                .unwrap()
            };

            assert_eq!(stats.result_count, 1);
            if query_timestamp.is_some() {
                assert_eq!(ids, [15]);
                assert_eq!(distances, [18.0]);
            } else {
                assert_eq!(ids, [*vanilla[0].id()]);
                assert_eq!(distances, [*vanilla[0].distance()]);
                assert_eq!(stats.cmps, baseline.cmps);
                assert_eq!(stats.hops, baseline.hops);
            }
        }
    }

    // Run the same metadata preference through three existing filtered algorithms.
    // All must return the favored eligible item without changing their implementations.
    #[rstest::rstest]
    #[case::inline(false, false)]
    #[case::adaptive_inline(false, true)]
    #[case::multihop(true, false)]
    #[tokio::test]
    async fn filtered_search_uses_metadata_scores(#[case] multihop: bool, #[case] adaptive: bool) {
        let index = grid_index();
        let query = [0.0, 0.0];

        let filter = Even;
        let metadata_score = |id: u32, distance| {
            if id == 14 { distance } else { distance + 100.0 }
        };
        let (mut accessor, processor) = {
            let inner =
                labeled::FilteredAccessor::new(TestAccessor::new(&index, &query).unwrap(), &filter);
            let backend = inner.default_post_processor();
            (
                Scored::new(inner, metadata_score),
                glue::Pipeline::new(
                    Rescore::new(|id: &u32, distance| metadata_score(*id, distance)),
                    backend,
                ),
            )
        };
        let mut ids = [u32::MAX];
        let mut distances = [f32::NAN];
        let mut output = search_output_buffer::IdDistance::new(&mut ids, &mut distances);
        let knn = Knn::new_default(32).unwrap();
        let stats = if multihop {
            MultihopFilterSearch::new(knn, None)
                .filtered_search(&mut accessor, processor, &mut output)
                .await
                .unwrap()
        } else {
            let adaptive = adaptive.then(|| AdaptiveL::new(10, 4.0).unwrap());
            InlineFilterSearch::new(knn, adaptive)
                .filtered_search(&mut accessor, processor, &mut output)
                .await
                .unwrap()
        };
        assert_eq!(stats.result_count, 1);
        assert_eq!(ids, [14]);
        assert_eq!(distances, [13.0]);
    }

    #[rstest::rstest]
    #[case::entry_points(true)]
    #[case::neighbors(false)]
    #[tokio::test]
    async fn lookup_errors_propagate_from_unfiltered_discovery(#[case] entry_points: bool) {
        let index = grid_index();
        let query = [0.0, 0.0];

        let mut accessor = Scored::new(
            TestAccessor::new(&index, &query).unwrap(),
            |_: u32, _: f32| -> ANNResult<f32> {
                Err(ANNError::message("timestamp lookup failed"))
            },
        );

        let result = if entry_points {
            accessor
                .start_point_distances(|_, _| panic!("invalid score forwarded"))
                .await
        } else {
            let mut visited = hashbrown::HashSet::new();
            accessor
                .expand_beam(
                    [15].into_iter(),
                    glue::NotInMut::new(&mut visited),
                    |_, _| panic!("invalid score forwarded"),
                )
                .await
        };
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("timestamp lookup failed")
        );
        assert!(accessor.original.is_empty());
    }

    #[rstest::rstest]
    #[case::entry_points(0)]
    #[case::neighbors(1)]
    #[case::accept_only(2)]
    #[tokio::test]
    async fn lookup_errors_propagate_from_filtered_discovery(#[case] path: usize) {
        let index = grid_index();
        let query = [0.0, 0.0];

        let filter = Even;
        let mut accessor = Scored::new(
            labeled::FilteredAccessor::new(TestAccessor::new(&index, &query).unwrap(), &filter),
            |_: u32, _: f32| -> ANNResult<f32> {
                Err(ANNError::message("filtered timestamp lookup failed"))
            },
        );

        let mut visited = hashbrown::HashSet::new();
        let result = match path {
            0 => {
                glue::FilteredAccessor::start_point_distances(&mut accessor, |_, _| {
                    panic!("invalid score forwarded")
                })
                .await
            }
            1 => {
                glue::FilteredAccessor::expand_beam_filtered(
                    &mut accessor,
                    [15].into_iter(),
                    glue::NotInMut::new(&mut visited),
                    |_, _| panic!("invalid score forwarded"),
                )
                .await
            }
            _ => {
                glue::FilteredAccessor::expand_beam_accept_only(
                    &mut accessor,
                    [15].into_iter(),
                    glue::NotInMut::new(&mut visited),
                    |_, _| panic!("invalid score forwarded"),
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
        assert!(accessor.original.is_empty());
    }

    #[rstest::rstest]
    #[case::callback_error(false)]
    #[case::non_finite(true)]
    #[tokio::test]
    async fn invalid_final_scores_do_not_publish_partial_results(#[case] non_finite: bool) {
        let navigation = |_: u32, distance: f32| distance;
        let mut accessor = Scored {
            inner: Backend,
            navigation: &navigation,
            original: HashMap::from_iter([(1, 1.0), (2, 4.0)]),
        };
        let results = |id: &String, distance| -> ANNResult<f32> {
            if id != "vector-2" {
                Ok(distance)
            } else if non_finite {
                Ok(f32::NAN)
            } else {
                Err(ANNError::message("final timestamp lookup failed"))
            }
        };
        let processor = glue::Pipeline::new(Rescore::new(&results), Rerank);
        let mut output = Vec::new();
        let error = processor
            .post_process(
                &mut accessor,
                [Neighbor::new(1, 1.0), Neighbor::new(2, 4.0)].into_iter(),
                &mut output,
            )
            .await
            .unwrap_err();
        assert!(error.to_string().contains(if non_finite {
            "finite"
        } else {
            "final timestamp lookup failed"
        }));
        assert!(output.is_empty());
    }

    #[tokio::test]
    async fn non_finite_navigation_scores_fail_before_forwarding() {
        let mut original = HashMap::new();
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(score(&mut original, &|_: u32, _: f32| value, 0, 1.0).is_err());
            assert!(score(&mut original, &|_: u32, _: f32| 1.0, 0, value).is_err());
        }
        assert!(original.is_empty());
    }

    #[tokio::test]
    async fn fallible_callbacks_work_through_search() {
        let index = grid_index();
        let query = [0.0, 0.0];

        let (mut accessor, processor) = {
            let inner = TestAccessor::new(&index, &query).unwrap();
            let backend = inner.default_post_processor();
            (
                Scored::new(inner, |id: u32, distance| -> ANNResult<f32> {
                    Ok(if id == 15 { distance } else { distance + 100.0 })
                }),
                glue::Pipeline::new(
                    Rescore::new(|id: &u32, distance| -> ANNResult<f32> {
                        Ok(if *id == 15 {
                            distance
                        } else {
                            distance + 100.0
                        })
                    }),
                    backend,
                ),
            )
        };
        let mut output = Vec::new();
        Knn::new_default(32)
            .unwrap()
            .search(&mut accessor, processor, &mut output)
            .await
            .unwrap();
        assert_eq!(output[0].as_tuple(), (15, 18.0));
    }
}
