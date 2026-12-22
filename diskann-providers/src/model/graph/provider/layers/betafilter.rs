/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Beta filtering is a variation of filtered search where distances between a query and
//! vectors satisfying a predicate (as determined by a [`QueryLabelProvider`])
//! are multiplied by a factor `beta` that improves similarity.
//!
//! The idea is that this encourages exploring neighbors satisfying the predicate.
//!
//! Beta filtering is implemented by using the type [`BetaFilter`] as a [`SearchStrategy`]
//! for some data provider. The [`BetaFilter`] composes with an "inner" search strategy
//! to supply the predicate checking logic.

use std::{future::Future, sync::Arc};

use diskann::{
    ANNResult, HasId, Id,
    error::StandardError,
    graph::{
        SearchOutputBuffer,
        ext::labeled::QueryLabelProvider,
        glue::{self, SearchPostProcessStep},
    },
    neighbor::Neighbor,
};

/// A post processor step the delegates [`BetaAccessor`] to the inner accessor.
#[derive(Debug, Default, Clone, Copy)]
pub struct Unwrap;

/// Delegate post-processing to the inner strategy's post-processing routine.
impl<A, O> SearchPostProcessStep<BetaAccessor<A>, O> for Unwrap
where
    A: HasId,
{
    type Error<NextError>
        = NextError
    where
        NextError: StandardError;

    type NextAccessor = A;

    fn post_process_step<I, B, Next>(
        &self,
        next: &Next,
        accessor: &mut BetaAccessor<A>,
        candidates: I,
        output: &mut B,
    ) -> impl Future<Output = Result<usize, Next::Error>> + Send
    where
        I: Iterator<Item = Neighbor<A::Id>> + Send,
        B: SearchOutputBuffer<O> + Send + ?Sized,
        Next: glue::SearchPostProcess<Self::NextAccessor, O>,
    {
        next.post_process(&mut accessor.inner, candidates, output)
    }
}

/// [`glue::DefaultPostProcessor`] delegation for [`BetaFilter`]. The processor is composed by
/// wrapping the inner strategy's processor with [`Unwrap`] via [`glue::Pipeline`].
impl<A, O> glue::DefaultPostProcessor<O> for BetaAccessor<A>
where
    A: glue::DefaultPostProcessor<O>,
    O: Send,
{
    type Processor = glue::Pipeline<Unwrap, A::Processor>;

    fn default_post_processor(&self) -> Self::Processor {
        glue::Pipeline::new(Unwrap, self.inner.default_post_processor())
    }
}

/////////////
// Helpers //
/////////////

/// A [`glue::SearchAccessor`] that composes with an `Inner` accessor to provide beta-filtering.
pub struct BetaAccessor<Inner>
where
    Inner: HasId,
{
    inner: Inner,
    filter: Filter<Inner::Id>,
}

impl<Inner> BetaAccessor<Inner>
where
    Inner: HasId,
{
    /// Construct a new [`BetaAccessor`].
    pub fn new(inner: Inner, labels: Arc<dyn QueryLabelProvider<Inner::Id>>, beta: f32) -> Self {
        Self {
            inner,
            filter: Filter { labels, beta },
        }
    }

    /// Return a mutable reference to the inner accessor.
    pub fn inner(&mut self) -> &mut Inner {
        &mut self.inner
    }
}

struct Filter<I> {
    labels: Arc<dyn QueryLabelProvider<I>>,
    beta: f32,
}

impl<I> Filter<I>
where
    I: Id,
{
    fn apply(&self, id: I, distance: f32) -> f32 {
        if self.labels.is_match(id) {
            distance * self.beta
        } else {
            distance
        }
    }
}

impl<Inner> HasId for BetaAccessor<Inner>
where
    Inner: HasId,
{
    type Id = Inner::Id;
}

impl<Inner> glue::SearchAccessor for BetaAccessor<Inner>
where
    Inner: glue::SearchAccessor,
{
    fn starting_points(&mut self) -> impl Future<Output = ANNResult<Vec<Inner::Id>>> + Send {
        self.inner.starting_points()
    }

    fn start_point_distances<F>(
        &mut self,
        mut f: F,
    ) -> impl std::future::Future<Output = ANNResult<()>> + Send
    where
        F: FnMut(Self::Id, f32) + Send,
    {
        let filter = &self.filter;
        self.inner.start_point_distances(move |id, distance| {
            f(id, filter.apply(id, distance));
        })
    }

    fn expand_beam<Itr, P, F>(
        &mut self,
        ids: Itr,
        pred: P,
        mut on_neighbors: F,
    ) -> impl std::future::Future<Output = ANNResult<()>> + Send
    where
        Itr: Iterator<Item = Self::Id> + Send,
        P: glue::HybridPredicate<Self::Id> + Send + Sync,
        F: FnMut(Self::Id, f32) + Send,
    {
        let filter = &self.filter;
        self.inner.expand_beam(ids, pred, move |id, distance| {
            on_neighbors(id, filter.apply(id, distance))
        })
    }
}
///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    use diskann::graph::{
        glue::{HybridPredicate, Predicate, PredicateMut, SearchAccessor},
        test::{index as test_index, synthetic::Grid},
    };
    use std::collections::HashSet;

    /// A simple `QueryLabelProvider` that matches multiples of 3.
    #[derive(Debug)]
    struct ThreeFilter;

    impl QueryLabelProvider<u32> for ThreeFilter {
        fn is_match(&self, id: u32) -> bool {
            id.is_multiple_of(3)
        }
    }

    struct NotIn<'a>(&'a mut HashSet<u32>);

    impl Predicate<u32> for NotIn<'_> {
        fn eval(&self, item: &u32) -> bool {
            !self.0.contains(item)
        }
    }

    impl PredicateMut<u32> for NotIn<'_> {
        fn eval_mut(&mut self, item: &u32) -> bool {
            self.0.insert(*item)
        }
    }

    impl HybridPredicate<u32> for NotIn<'_> {}

    #[tokio::test]
    async fn test_beta_filter() {
        // The grid of 4x4 will look like this:
        //
        // |             16
        // | 3  7 11 15
        // | 2  6 10 14
        // | 1  5  9 13
        // | 0  4  8 12
        // +---------------
        //
        let provider = test_index::Index::grid(Grid::Two, 4).unwrap();

        let beta: f32 = 0.25;

        let start_point_ids: Vec<_> = provider.start_point_ids().collect();
        assert_eq!(
            start_point_ids.len(),
            1,
            "grid should only have a single start point"
        );
        let start_point = start_point_ids[0];
        assert_eq!(
            start_point,
            u32::MAX,
            "`Provider::grid` is documented to use `u32::MAX` as its start point",
        );

        let mut visited = HashSet::new();
        let mut buf = Vec::new();

        let mut accessor = BetaAccessor::new(
            provider.search_accessor(&[0.0, 0.0]).unwrap(),
            Arc::new(ThreeFilter),
            beta,
        );

        assert_eq!(
            &*accessor.starting_points().await.unwrap(),
            &*start_point_ids,
            "the underlying start points should match",
        );

        accessor
            .expand_beam(
                [0, 5, 10, 15].into_iter(),
                NotIn(&mut visited),
                |id, distance| buf.push((id, distance)),
            )
            .await
            .unwrap();

        // The expansion order is unknown, but we know from the structure of the grid what
        // the result should be.
        //
        // Since each entry in the beam is connected
        buf.sort_by_key(|(id, _)| *id);
        assert_eq!(
            &*buf,
            [
                (1, 1.0),
                (4, 1.0),
                (6, 5.0 * beta),
                (9, 5.0 * beta),
                (11, 13.0),
                (14, 13.0),
            ]
        );

        buf.clear();
        accessor
            .start_point_distances(|id, distance| buf.push((id, distance)))
            .await
            .unwrap();

        assert_eq!(
            &*buf,
            [(start_point, 32.0 * beta)],
            "u32::MAX is a multiple of 3"
        );
    }
}
