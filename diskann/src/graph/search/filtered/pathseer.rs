/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Two-phase filtered graph search with a nearest-neighbor two-hop probe in phase one.

use std::{
    cmp::{Ordering, Reverse},
    collections::BinaryHeap,
};

use diskann_utils::future::SendFuture;
use hashbrown::HashSet;

use crate::{
    ANNResult, Id,
    error::IntoANNResult,
    graph::{
        algorithms::SearchStats,
        glue::{self, FilteredAccessor, SearchPostProcess},
        search::{FilteredSearch, Knn},
        search_output_buffer::SearchOutputBuffer,
    },
    neighbor::Neighbor,
};

/// PathSeer filtered search parameters.
#[derive(Debug, Clone, Copy)]
pub struct PathSeer {
    inner: Knn,
}

impl PathSeer {
    /// Construct PathSeer search parameters.
    pub fn new(inner: Knn) -> Self {
        Self { inner }
    }

    /// Return the underlying k-NN parameters.
    pub fn knn(&self) -> &Knn {
        &self.inner
    }
}

#[derive(Debug, Clone, Copy)]
struct Scored<I> {
    id: I,
    distance: f32,
    accepted: bool,
}

impl<I: Ord> Ord for Scored<I> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance
            .total_cmp(&other.distance)
            .then_with(|| self.id.cmp(&other.id))
            .then_with(|| self.accepted.cmp(&other.accepted))
    }
}

impl<I: Ord> PartialOrd for Scored<I> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<I: Ord> PartialEq for Scored<I> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl<I: Ord> Eq for Scored<I> {}

fn admit<I: Id>(
    point: Scored<I>,
    l: usize,
    candidates: &mut BinaryHeap<Reverse<Scored<I>>>,
    results: &mut BinaryHeap<Scored<I>>,
) {
    if results.len() == l
        && results
            .peek()
            .is_some_and(|worst| point.distance >= worst.distance)
    {
        return;
    }

    candidates.push(Reverse(point));
    if point.accepted {
        if results.len() == l {
            let _ = results.pop();
        }
        results.push(point);
    }
}

impl<I> FilteredSearch<I> for PathSeer
where
    I: Id,
{
    type Output = SearchStats;

    fn filtered_search<A, O, PP, OB>(
        self,
        accessor: &mut A,
        processor: PP,
        output: &mut OB,
    ) -> impl SendFuture<ANNResult<Self::Output>>
    where
        A: FilteredAccessor<Id = I>,
        O: Send,
        PP: SearchPostProcess<A, O> + Send,
        OB: SearchOutputBuffer<O> + Send + ?Sized,
    {
        async move {
            let l = self.inner.l_value().get();
            let phase_threshold = accessor.match_count().map_or(l, |count| l.min(count));

            let mut candidates = BinaryHeap::with_capacity(l);
            let mut results = BinaryHeap::with_capacity(l);
            let mut starts = Vec::new();
            accessor
                .start_point_distances(|decision, distance| {
                    starts.push(Scored {
                        id: decision.into_inner(),
                        distance,
                        accepted: decision.is_accept(),
                    });
                })
                .await?;

            let mut visited = HashSet::with_capacity(starts.len());
            for point in starts {
                if visited.insert(point.id) {
                    admit(point, l, &mut candidates, &mut results);
                }
            }

            let mut scored = Vec::new();
            let mut cmps = 0u32;
            let mut hops = 0u32;

            while let Some(Reverse(candidate)) = candidates.pop() {
                if accessor.terminate_early() {
                    break;
                }
                if results.len() == l
                    && results
                        .peek()
                        .is_some_and(|worst| candidate.distance > worst.distance)
                {
                    break;
                }

                let phase_two = results.len() >= phase_threshold;
                let mut closest_direct: Option<Scored<I>> = None;
                scored.clear();
                if phase_two && !candidate.accepted {
                    accessor
                        .expand_beam_accept_only(
                            std::iter::once(candidate.id),
                            glue::NotInMut::new(&mut visited),
                            |id, distance| {
                                scored.push(Scored {
                                    id: id.into_inner(),
                                    distance,
                                    accepted: true,
                                });
                            },
                        )
                        .await?;
                } else {
                    accessor
                        .expand_beam_filtered(
                            std::iter::once(candidate.id),
                            glue::NotInMut::new(&mut visited),
                            |decision, distance| {
                                let point = Scored {
                                    id: decision.into_inner(),
                                    distance,
                                    accepted: decision.is_accept(),
                                };
                                if !phase_two
                                    && closest_direct.as_ref().is_none_or(|closest| {
                                        point
                                            .distance
                                            .total_cmp(&closest.distance)
                                            .then_with(|| point.id.cmp(&closest.id))
                                            .is_lt()
                                    })
                                {
                                    closest_direct = Some(point);
                                }
                                scored.push(point);
                            },
                        )
                        .await?;
                }

                cmps += scored.len() as u32;
                hops += 1;
                for point in scored.drain(..) {
                    admit(point, l, &mut candidates, &mut results);
                }

                if let Some(parent) = closest_direct {
                    scored.clear();
                    accessor
                        .expand_beam_accept_only(
                            std::iter::once(parent.id),
                            glue::NotInMut::new(&mut visited),
                            |id, distance| {
                                scored.push(Scored {
                                    id: id.into_inner(),
                                    distance,
                                    accepted: true,
                                });
                            },
                        )
                        .await?;
                    hops += 1;
                    cmps += scored.len() as u32;
                    for point in scored.drain(..) {
                        admit(point, l, &mut candidates, &mut results);
                    }
                }
            }

            let matched = results
                .into_sorted_vec()
                .into_iter()
                .map(|point| Neighbor::new(point.id, point.distance));
            let result_count = processor
                .post_process(accessor, matched, output)
                .await
                .into_ann_result()?;

            Ok(SearchStats {
                cmps,
                hops,
                result_count: result_count as u32,
                range_search_second_round: false,
            })
        }
    }
}
