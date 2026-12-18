/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{fmt::Debug, num::NonZeroUsize};

use super::{
    Config,
    glue::{self, SearchAccessor},
    search::{
        record::SearchRecord,
        scratch::{self, PriorityQueueConfiguration, SearchScratch},
    },
};

use crate::{
    ANNResult,
    neighbor::{Neighbor, NeighborQueue},
};

//-------------//
// Sub-modules //
//-------------//

pub mod insert;
pub mod measure;

pub mod consolidate;
pub mod inplace_delete;

pub mod batch;

#[cfg(test)]
mod tests;

/// Statistics collected during a search operation.
///
/// This struct provides detailed metrics about the search process, including
/// the number of nodes visited, the number of distance computations performed,
/// the number of hops taken during the search, and the total number of results returned.
#[derive(Debug, Clone, Copy)]
pub struct SearchStats {
    /// The total number of distance computations performed during the search.
    pub cmps: u32,

    /// The number of hops (iterations) taken during the search traversal.
    pub hops: u32,

    /// The total number of results returned by the search.
    pub result_count: u32,

    /// Whether the range search continued to the second round
    pub range_search_second_round: bool,
}

/// Return the maximum degree from [`SearchAccessor::max_degree_hint`] or an approximate
/// default. This should be used as a sizing hint only.
pub(crate) fn max_degree_from_hint(hint: Option<NonZeroUsize>) -> NonZeroUsize {
    const FALLBACK: NonZeroUsize = NonZeroUsize::new(32).unwrap();
    hint.unwrap_or(FALLBACK)
}

pub(crate) fn search_scratch<I>(
    degree: NonZeroUsize,
    l: usize,
    additional: usize,
) -> SearchScratch<I> {
    SearchScratch::new(
        PriorityQueueConfiguration::Fixed(l + additional),
        Some(scratch::estimate_node_visited_set_size(degree.get(), l)),
    )
}

pub(crate) fn estimate_visited_set_capacity(config: &Config, search_l: Option<usize>) -> usize {
    let effective_l = search_l.unwrap_or(config.l_build().get());
    scratch::estimate_node_visited_set_size(config.pruned_degree().get(), effective_l)
}

//--------//
// Search //
//--------//

/// Internal struct for recording search statistics.
pub(crate) struct InternalSearchStats {
    pub(crate) cmps: u32,
    pub(crate) hops: u32,
    pub(crate) range_search_second_round: bool,
}

impl InternalSearchStats {
    pub(crate) fn finish(self, result_count: u32) -> SearchStats {
        SearchStats {
            cmps: self.cmps,
            hops: self.hops,
            result_count,
            range_search_second_round: self.range_search_second_round,
        }
    }
}

pub(crate) async fn search<A, SR, Q>(
    accessor: &mut A,
    beam_width: NonZeroUsize,
    scratch: &mut SearchScratch<A::Id, Q>,
    search_record: &mut SR,
) -> ANNResult<InternalSearchStats>
where
    A: SearchAccessor,
    SR: SearchRecord<A::Id> + ?Sized,
    Q: NeighborQueue<A::Id>,
{
    // paged search can call search_internal multiple times, we only need to initialize
    // state if not already initialized.
    if scratch.visited.is_empty() {
        accessor
            .start_point_distances(|id, distance| {
                scratch.visited.insert(id);
                scratch.best.insert(Neighbor::new(id, distance));
                scratch.cmps += 1;
            })
            .await?;
    }

    let mut neighbors =
        Vec::with_capacity(accessor.max_degree_hint().map(|v| v.get()).unwrap_or(32));

    let mut width = beam_width.get();
    loop {
        let pending = accessor.has_pending();
        let candidates = scratch.best.has_notvisited_node();
        if width != 0 && candidates && accessor.terminate_early() {
            width = 0;
        }
        if !pending && (width == 0 || !candidates) {
            break;
        }

        // closest_notvisited marks its result visited. Leave unused slots in the queue
        // so that neighbors from this expansion can outrank them on the next iteration.
        let mut consumed = 0;
        let ids = std::iter::from_fn(|| {
            let next = scratch.best.closest_notvisited()?;
            search_record.record(next, scratch.hops, scratch.cmps);
            consumed += 1;
            Some(*next.id())
        })
        .take(width);

        accessor
            .expand_beam(
                ids,
                glue::NotInMut::new(&mut scratch.visited),
                |id, distance| neighbors.push(Neighbor::new(id, distance)),
            )
            .await?;

        if !pending && consumed == 0 {
            return Err(crate::ANNError::message(
                "expand_beam consumed no candidates and had no pending work",
            ));
        }
        scratch.cmps += neighbors.len() as u32;
        scratch.hops += consumed;

        // The predicate ensures that the contents of `neighbors` are unique.
        //
        // We insert into the priority queue outside of the expansion for
        // code-locality purposes.
        scratch.best.batch_insert(&mut neighbors);
    }

    Ok(InternalSearchStats {
        cmps: scratch.cmps,
        hops: scratch.hops,
        range_search_second_round: false,
    })
}
