/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::borrow::BorrowMut;

use diskann_vector::PreprocessedDistanceFunction;

use crate::{
    ANNResult, default_post_processor,
    error::message,
    graph::{AdjacencyList, adjacencylist::Empty, glue, workingset},
    id::has_id,
    internal::counter::LocalCounter,
    utils::VectorRepr,
};

#[cfg(any(test, feature = "testing"))]
use crate::ANNError;

use super::{AccessedInvalidId, DimMismatch, Index};

////////////
// Search //
////////////

/// The [`glue::SearchAccessor`] for [`Index`].
#[derive(Debug)]
pub struct Search<'a> {
    provider: &'a Index,
    get_vector: LocalCounter<'a>,
    distance: <f32 as VectorRepr>::QueryDistance,
    neighbors: AdjacencyList<u32>,
}

impl<'a> Search<'a> {
    /// Return the underlying [`Index`] reference.
    pub fn index(&self) -> &'a Index {
        self.provider
    }

    /// Return the number of `get_vector` calls made by this accessor (local, not yet
    /// flushed to the provider).
    pub fn get_vector_count(&self) -> usize {
        self.get_vector.value()
    }

    /// Creates an accessor with no flaky behavior (backward-compatible).
    pub fn new(provider: &'a Index, query: &[f32]) -> Result<Self, DimMismatch> {
        if query.len() != provider.dim() {
            Err(DimMismatch {
                got: query.len(),
                expected: provider.dim(),
            })
        } else {
            Ok(Self {
                provider,
                get_vector: provider.get_vector.local(),
                distance: f32::query_distance(query, provider.distance_metric()),
                neighbors: AdjacencyList::new(),
            })
        }
    }

    fn get_distance(&mut self, id: u32) -> Result<Option<f32>, AccessedInvalidId> {
        let f = |data: &[f32]| -> f32 {
            self.get_vector.increment();
            self.distance.evaluate_similarity(data)
        };

        self.provider.get(id, f)
    }
}

has_id!(Search<'_> = u32);

impl glue::SearchAccessor for Search<'_> {
    fn starting_points(&mut self) -> impl Future<Output = ANNResult<Vec<u32>>> + Send {
        futures_util::future::ok(self.provider.start_point_ids().collect())
    }

    async fn start_point_distances<F>(&mut self, mut f: F) -> ANNResult<()>
    where
        F: FnMut(Self::Id, f32) + Send,
    {
        for i in self.index().start_point_ids() {
            match self.get_distance(i)? {
                Some(distance) => f(i, distance),
                None => return Err(ANNError::message("start points must exist")),
            }
        }
        Ok(())
    }

    async fn expand_beam<Itr, P, F>(
        &mut self,
        ids: Itr,
        mut pred: P,
        mut on_neighbors: F,
    ) -> ANNResult<()>
    where
        Itr: Iterator<Item = Self::Id> + Send,
        P: glue::HybridPredicate<Self::Id> + Send + Sync,
        F: FnMut(Self::Id, f32) + Send,
    {
        // Temporarily pilfer `neighbors` so we can call `self.get_distance` while
        // iterating over `neighbors` and not run into a borrowing conflict.
        //
        // We put it back when we're done.
        let mut neighbors = std::mem::take(&mut self.neighbors);
        for id in ids {
            self.index().get_neighbors(id, neighbors.as_empty())?;
            for &n in neighbors.iter().filter(|i| pred.eval_mut(i)) {
                if let Some(distance) = self.get_distance(n)? {
                    on_neighbors(n, distance)
                }
            }
        }
        self.neighbors = neighbors;
        Ok(())
    }
}

impl glue::DefaultPostProcessor<u32> for Search<'_> {
    default_post_processor!(glue::Pipeline<glue::FilterStartPoints, glue::CopyIds>);
}

///////////
// Prune //
///////////

#[derive(Debug)]
pub struct Prune<'a> {
    provider: &'a Index,
    get_vector: LocalCounter<'a>,
    distance: <f32 as VectorRepr>::Distance,
    set: WorkingSet,
}

type WorkingSet = workingset::Map<u32, Box<[f32]>, workingset::map::Ref<[f32]>>;
type View<'a> = workingset::map::View<'a, u32, Box<[f32]>, workingset::map::Ref<[f32]>>;

impl<'a> Prune<'a> {
    pub(super) fn new(provider: &'a Index, set: WorkingSet) -> Self {
        Self {
            provider,
            get_vector: provider.get_vector.local(),
            distance: f32::distance(provider.distance_metric(), Some(provider.dim())),
            set,
        }
    }

    pub(super) fn provider(&self) -> &Index {
        self.provider
    }
}

has_id!(Prune<'_> = u32);

impl glue::PruneAccessor for Prune<'_> {
    type ElementRef<'a> = &'a [f32];

    type View<'a>
        = View<'a>
    where
        Self: 'a;

    type Distance<'a>
        = <f32 as VectorRepr>::Distance
    where
        Self: 'a;

    type Neighbors<'a>
        = Neighbors<'a>
    where
        Self: 'a;

    async fn fill<Itr>(&mut self, itr: Itr) -> ANNResult<(Self::View<'_>, Self::Distance<'_>)>
    where
        Itr: ExactSizeIterator<Item = Self::Id> + Clone + Send + Sync,
    {
        let view = self.set.fill(itr, |i| -> Result<_, AccessedInvalidId> {
            let f = |data: &[f32]| -> Box<[f32]> {
                self.get_vector.increment();
                data.into()
            };

            self.provider.get(i, f)
        })?;

        Ok((view, self.distance))
    }

    fn neighbors(&mut self) -> impl BorrowMut<Self::Neighbors<'_>> + Send {
        Neighbors::new(self.provider)
    }
}

///////////////
// Neighbors //
///////////////

/// View into the neighbors for [`Index`].
#[derive(Debug, Clone, Copy)]
pub struct Neighbors<'a> {
    provider: &'a Index,
}

impl<'a> Neighbors<'a> {
    pub fn new(provider: &'a Index) -> Self {
        Self { provider }
    }
}

has_id!(Neighbors<'_> = u32);

impl glue::NeighborAccessor for Neighbors<'_> {
    async fn get_neighbors(
        &mut self,
        id: Self::Id,
        neighbors: Empty<'_, Self::Id>,
    ) -> ANNResult<()> {
        self.provider.get_neighbors(id, neighbors)?;
        Ok(())
    }
}

impl glue::NeighborAccessorMut for Neighbors<'_> {
    async fn set_neighbors(&mut self, id: Self::Id, neighbors: &[Self::Id]) -> ANNResult<()> {
        if neighbors.len() > self.provider.max_degree() {
            return Err(message!(
                "trying to assign neighbors with length {} when max degree is {}",
                neighbors.len(),
                self.provider.max_degree()
            ));
        }

        match self.provider.terms.get_mut(&id) {
            Some(mut term) => {
                term.neighbors.clear();
                term.neighbors.extend_from_slice(neighbors);

                // Even if we return an error due to duplicate neighbors, the assignment
                // still sticks. Since it doesn't exceed the graph degree, it's still a valid
                // assignment.
                self.provider.set_neighbors.increment();

                // Check whether or not the input slice was unique. We can do this with
                // a length check because `extend_from_slice` deduplicates.
                //
                // If `neighbors` did have duplicates, then the final length of `v` will
                // be smaller.
                if term.neighbors.len() != neighbors.len() {
                    Err(message!("duplicate neighbors detected"))
                } else {
                    Ok(())
                }
            }
            None => Err(ANNError::new(AccessedInvalidId(id))),
        }
    }

    async fn append_vector(&mut self, id: Self::Id, neighbors: &[Self::Id]) -> ANNResult<()> {
        match self.provider.terms.get_mut(&id) {
            Some(mut term) => {
                // Do not allow `append_vector` to exceed the max degree.
                if let Some(estimate) = term.neighbors.len().checked_add(neighbors.len()) {
                    if estimate > self.provider.max_degree() {
                        return Err(message!(
                            "append neighbors to {} will exceed the max degree",
                            id
                        ));
                    }
                } else {
                    return Err(message!("the number of neighbors is way too high"));
                }

                let added = term.neighbors.extend_from_slice(neighbors);
                self.provider.append_neighbors.increment();
                if added != neighbors.len() {
                    Err(message!("duplicate ids in append-vector"))
                } else {
                    Ok(())
                }
            }
            None => Err(ANNError::new(AccessedInvalidId(id))),
        }
    }
}
