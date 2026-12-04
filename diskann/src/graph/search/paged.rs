/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::num::NonZeroUsize;

use diskann_utils::future::SendFuture;

use crate::{
    ANNError, ANNResult,
    graph::{
        algorithms,
        glue::{self, SearchAccessor},
        search::{
            record::NoopSearchRecord,
            scratch::{PriorityQueueConfiguration, SearchScratch},
        },
    },
    neighbor::{Neighbor, NeighborPriorityQueue},
    utils::VectorId,
};

/// Intermediate state for paged search.
///
/// Each call to [`next_page`](Self::next_page) resumes the graph search and returns the
/// next page of nearest-neighbor results. Returns an empty `Vec` when the search is exhausted.
#[derive(Debug)]
pub struct PagedSearch<A>
where
    A: SearchAccessor,
{
    pub(in crate::graph) scratch: SearchScratch<A::Id>,
    pub(in crate::graph) computed_result: Vec<Neighbor<A::Id>>,
    pub(in crate::graph) next_result_index: usize,
    pub(in crate::graph) search_param_l: usize,
    pub(in crate::graph) accessor: A,
}

impl<A> PagedSearch<A>
where
    A: SearchAccessor,
{
    /// Return the contained [`SearchAccessor`].
    ///
    /// This method is intended to enable per-page metric reporting from the accessor.
    pub fn accessor(&mut self) -> &mut A {
        &mut self.accessor
    }
}

impl<A> PagedSearch<A>
where
    A: SearchAccessor,
{
    /// Construct a new [`PagedSearch`] with `accessor`.
    ///
    /// Argument `l_value` controls the stopping condition for each search: each page will
    /// be yielded when `l_value` new candidates have been explored.
    pub async fn new(mut accessor: A, l_value: NonZeroUsize) -> ANNResult<Self> {
        let start_ids = accessor.starting_points().await?;
        let num_start_points = start_ids.len();

        let mut scratch = SearchScratch::new(
            PriorityQueueConfiguration::Resizable(l_value.get() + num_start_points),
            None,
        );

        let mut neighbors =
            Vec::with_capacity(algorithms::max_degree_from_hint(accessor.max_degree_hint()).get());
        scratch.visited.extend(start_ids.iter().copied());
        accessor
            .expand_beam(
                start_ids.into_iter(),
                glue::NotInMut::new(&mut scratch.visited),
                |id, distance| neighbors.push(Neighbor::new(id, distance)),
            )
            .await?;

        // The predicate `NotInMut` ensures that the contents of `neighbors` are unique.
        neighbors
            .iter()
            .for_each(|neighbor| scratch.best.insert(*neighbor));

        Ok(Self {
            scratch,
            computed_result: vec![Neighbor::default(); l_value.get()],
            next_result_index: l_value.get(),
            search_param_l: l_value.get(),
            accessor,
        })
    }

    /// Returns the next page of at most `k` nearest-neighbor results.
    ///
    /// Results across pages are non-overlapping but not guaranteed to be monotonic with
    /// respect to distance.
    ///
    /// Within a page, results ordered by non-decreasing distance.
    ///
    /// When the search is exhausted, returns an empty `Vec`.
    pub fn next_page(&mut self, k: usize) -> impl SendFuture<ANNResult<Vec<Neighbor<A::Id>>>> {
        async move {
            if k > self.search_param_l {
                return ANNResult::Err(ANNError::message(
                    "k should be less than or equal to search_param_l",
                ));
            }
            if k == 0 {
                return ANNResult::Err(ANNError::message("k should be greater than 0"));
            }

            let mut result = Vec::with_capacity(k);

            // Drain any already-computed results first.
            let available = self
                .computed_result
                .len()
                .saturating_sub(self.next_result_index);
            let from_cache = std::cmp::min(k, available);
            if from_cache > 0 {
                result.extend_from_slice(
                    &self.computed_result
                        [self.next_result_index..self.next_result_index + from_cache],
                );
                self.next_result_index += from_cache;

                if result.len() == k {
                    return ANNResult::Ok(result);
                }
            }

            // Resume graph search to fill the next batch.
            algorithms::search(
                &mut self.accessor,
                NonZeroUsize::MIN,
                &mut self.scratch,
                &mut NoopSearchRecord::new(),
            )
            .await?;

            let start_points = self.accessor.starting_points().await?;
            let (mut candidates, total_considered) =
                filter_search_candidates(&start_points, k, &mut self.scratch.best);
            self.scratch.best.drain_best(total_considered);

            let computed_result_count = candidates.len();
            self.computed_result.clear();
            self.computed_result.append(&mut candidates);
            self.next_result_index = 0;

            let remaining_need = k - result.len();
            let leftover = std::cmp::min(remaining_need, computed_result_count);
            if leftover > 0 {
                result.extend_from_slice(
                    &self.computed_result
                        [self.next_result_index..self.next_result_index + leftover],
                );
                self.next_result_index += leftover;
            }

            ANNResult::Ok(result)
        }
    }
}

// FIXME: Wire proper post-processing support into paged search.
fn filter_search_candidates<I>(
    start_points: &[I],
    page_size: usize,
    best: &mut NeighborPriorityQueue<I>,
) -> (Vec<Neighbor<I>>, usize)
where
    I: VectorId,
{
    let mut total = 0usize;
    let mut candidates = Vec::with_capacity(page_size);
    for n in best.iter() {
        total += 1;
        if !start_points.contains(n.id()) {
            candidates.push(n);
            if candidates.len() >= page_size {
                break;
            }
        }
    }

    debug_assert!(
        page_size.min(best.size().saturating_sub(start_points.len())) <= candidates.len(),
        "Not enough candidates after filtering starting points",
    );

    (candidates, total)
}
