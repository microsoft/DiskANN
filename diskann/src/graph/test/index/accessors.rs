/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::borrow::BorrowMut;

use diskann_vector::PreprocessedDistanceFunction;

use crate::{
    ANNResult, default_post_processor,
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
    index: &'a Index,
    get_vector: LocalCounter<'a>,
    distance: <f32 as VectorRepr>::QueryDistance,
    neighbors: AdjacencyList<u32>,
}

impl<'a> Search<'a> {
    /// Return the underlying [`Index`] reference.
    pub fn index(&self) -> &'a Index {
        self.index
    }

    /// Return the number of `get_vector` calls made by this accessor (local, not yet
    /// flushed to the index).
    pub fn get_vector_count(&self) -> usize {
        self.get_vector.value()
    }

    /// Creates an accessor with no flaky behavior (backward-compatible).
    pub fn new(index: &'a Index, query: &[f32]) -> Result<Self, DimMismatch> {
        if query.len() != index.dim() {
            Err(DimMismatch {
                got: query.len(),
                expected: index.dim(),
            })
        } else {
            Ok(Self {
                index,
                get_vector: index.get_vector.local(),
                distance: f32::query_distance(query, index.distance_metric()),
                neighbors: AdjacencyList::new(),
            })
        }
    }

    pub(super) fn get_distance(&mut self, id: u32) -> Result<Option<f32>, AccessedInvalidId> {
        let f = |data: &[f32]| -> f32 {
            self.get_vector.increment();
            self.distance.evaluate_similarity(data)
        };

        self.index.get(id, f)
    }
}

has_id!(Search<'_> = u32);

impl glue::SearchAccessor for Search<'_> {
    fn starting_points(&mut self) -> impl Future<Output = ANNResult<Vec<u32>>> + Send {
        futures_util::future::ok(self.index.start_point_ids().collect())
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
    index: &'a Index,
    get_vector: LocalCounter<'a>,
    distance: <f32 as VectorRepr>::Distance,
    set: WorkingSet,
}

type WorkingSet = workingset::Map<u32, Box<[f32]>, workingset::map::Ref<[f32]>>;
type View<'a> = workingset::map::View<'a, u32, Box<[f32]>, workingset::map::Ref<[f32]>>;

impl<'a> Prune<'a> {
    pub(super) fn new(index: &'a Index, set: WorkingSet) -> Self {
        Self {
            index,
            get_vector: index.get_vector.local(),
            distance: f32::distance(index.distance_metric(), Some(index.dim())),
            set,
        }
    }

    pub(super) fn index(&self) -> &Index {
        self.index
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

            self.index.get(i, f)
        })?;

        Ok((view, self.distance))
    }

    fn neighbors(&mut self) -> impl BorrowMut<Self::Neighbors<'_>> + Send {
        Neighbors::new(self.index)
    }
}

///////////////
// Neighbors //
///////////////

/// View into the neighbors for [`Index`].
#[derive(Debug, Clone, Copy)]
pub struct Neighbors<'a> {
    index: &'a Index,
}

impl<'a> Neighbors<'a> {
    pub fn new(index: &'a Index) -> Self {
        Self { index }
    }
}

has_id!(Neighbors<'_> = u32);

impl glue::NeighborAccessor for Neighbors<'_> {
    async fn get_neighbors(
        &mut self,
        id: Self::Id,
        neighbors: Empty<'_, Self::Id>,
    ) -> ANNResult<()> {
        self.index.get_neighbors(id, neighbors)?;
        Ok(())
    }
}

impl glue::NeighborAccessorMut for Neighbors<'_> {
    async fn set_neighbors(&mut self, id: Self::Id, neighbors: &[Self::Id]) -> ANNResult<()> {
        self.index.set_neighbors(id, neighbors)
    }

    async fn append_vector(&mut self, id: Self::Id, neighbors: &[Self::Id]) -> ANNResult<()> {
        self.index.append_vector(id, neighbors)
    }
}
