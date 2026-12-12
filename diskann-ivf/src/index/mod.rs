/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! The IVF index: it routes points into lists, and keeps the lists near its split and merge
//! thresholds.
//!
//! Every maintenance round has the same shape. Plan each change from read-only views of the
//! router and the lists, in parallel if the caller asks, then commit the plans one at a time.
//! The router searches centroids, the lists compute over their rows, and the index decides what
//! changes and in which order.

mod config;
mod delete;
mod insert;

use diskann::{error::IntoANNResult, ANNError, ANNResult};
use diskann_utils::views::rowmajor::{self, Matrix};
use thiserror::Error;

pub use config::{ConfigError, IvfConfig, MergeConfig, SplitConfig};

use crate::{
    centroids::{CentroidChange, CentroidRouter, FlatCentroids},
    lists::{AssignList, ListError, MovesTo, PostingLists},
    ListId,
};

/// Errors from [`IvfIndex::with_seeds`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum SeedError {
    #[error("the centroid router already holds lists")]
    RouterNotEmpty,
    #[error("the posting lists already hold lists")]
    ListsNotEmpty,
    #[error("an index needs at least one seed")]
    NoSeeds,
    #[error("seeds have {actual} coordinates but stored rows have {expected}")]
    Dimension { expected: usize, actual: usize },
}

diskann::convert_error!(SeedError);

/// Errors from [`IvfIndex::insert_batch`] and [`IvfIndex::delete_batch`], by what the failed
/// batch changed. Failed maintenance is not retried; a later batch that reaches the same lists
/// repeats it.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum BatchError {
    /// Nothing changed. Correct the batch and retry it.
    #[error("the batch was rejected")]
    Rejected(#[source] ANNError),
    /// The batch's points changed, but list maintenance stopped at this failure. The steps
    /// before it stay applied, and the index is valid.
    #[error("list maintenance did not finish")]
    Unfinished(#[source] ANNError),
    /// The posting lists reported broken bookkeeping. This is a bug; discard the index.
    #[error("the index's bookkeeping is broken")]
    Broken(#[source] ANNError),
}

impl BatchError {
    /// [`Self::Rejected`], unless the posting lists report broken bookkeeping.
    fn rejected(error: impl Into<ANNError>) -> Self {
        Self::unless_broken(error.into(), Self::Rejected)
    }

    /// [`Self::Unfinished`], unless the posting lists report broken bookkeeping.
    fn unfinished(error: ANNError) -> Self {
        Self::unless_broken(error, Self::Unfinished)
    }

    fn unless_broken(error: ANNError, kind: fn(ANNError) -> Self) -> Self {
        if let Some(ListError::Inconsistent(_)) = error.downcast_ref::<ListError>() {
            Self::Broken(error)
        } else {
            kind(error)
        }
    }
}

impl From<BatchError> for ANNError {
    #[track_caller]
    fn from(error: BatchError) -> Self {
        let context = error.to_string();
        match error {
            BatchError::Rejected(cause)
            | BatchError::Unfinished(cause)
            | BatchError::Broken(cause) => cause.context(context),
        }
    }
}

/// An online IVF index: each point lives in the posting list of one centroid.
///
/// A centroid and its posting list are published together. Whenever a method returns,
/// including on error, a list is routable if and only if its posting list exists.
#[derive(Debug)]
pub struct IvfIndex<L, C = FlatCentroids> {
    lists: L,
    centroids: C,
    config: IvfConfig,
}

/// A list whose members may move, and the lists they may move to. Each member moves to its
/// nearest destination; of equally near destinations, the earlier wins.
#[derive(Debug)]
struct Candidates {
    list: ListId,
    destinations: Vec<ListId>,
}

impl<L: PostingLists, C: CentroidRouter> IvfIndex<L, C> {
    /// An index with one empty list per row of `seeds`.
    ///
    /// # Errors
    /// `lists` or `centroids` already hold lists, `seeds` is empty or not as wide as the rows of
    /// `lists`, or a list cannot be opened.
    pub fn with_seeds(
        config: IvfConfig,
        lists: L,
        centroids: C,
        seeds: rowmajor::Ref<'_, f32>,
    ) -> ANNResult<Self> {
        if centroids.iter_live().next().is_some() {
            return Err(SeedError::RouterNotEmpty.into());
        }
        if !lists.is_empty() {
            return Err(SeedError::ListsNotEmpty.into());
        }
        if seeds.nrows() == 0 {
            return Err(SeedError::NoSeeds.into());
        }
        let expected = lists.dim().get();
        if seeds.ncols() != expected {
            return Err(SeedError::Dimension {
                expected,
                actual: seeds.ncols(),
            }
            .into());
        }

        let mut index = Self {
            lists,
            centroids,
            config,
        };
        for seed in seeds.rows() {
            index.open_pair(seed)?;
        }
        Ok(index)
    }

    pub fn lists(&self) -> &L {
        &self.lists
    }

    pub fn centroids(&self) -> &C {
        &self.centroids
    }

    pub fn config(&self) -> &IvfConfig {
        &self.config
    }

    /// Open a list with centroid `center` in the router and the posting lists together.
    fn open_pair(&mut self, center: &[f32]) -> ANNResult<ListId> {
        let change = self.centroids.prepare_add(center).into_ann_result()?;
        let id = change.id();
        self.lists.create_list(id)?;
        change.publish();
        Ok(id)
    }

    /// Retire an empty list from the router and the posting lists together.
    fn retire_pair(&mut self, list: ListId) -> ANNResult<()> {
        let change = self.centroids.prepare_retire(list).into_ann_result()?;
        self.lists.retire_empty_list(list)?;
        change.publish();
        Ok(())
    }

    /// The lists among `lists` whose size passes `select`, in the given order.
    fn select_lists(
        &self,
        lists: impl IntoIterator<Item = ListId>,
        select: impl Fn(usize) -> bool,
    ) -> Vec<ListId> {
        lists
            .into_iter()
            .filter(|&list| {
                self.lists
                    .members(list)
                    .is_some_and(|members| select(members.len()))
            })
            .collect()
    }

    /// Group the members of `candidates.list` by their nearest destination without moving them.
    /// Members nearest the list itself stay, so they get no group; every planned point moves,
    /// and the lists reserve room only for points that arrive.
    fn plan_moves(&self, candidates: &Candidates) -> ANNResult<Vec<MovesTo>>
    where
        L: AssignList,
    {
        let centers = self
            .centroids
            .gather(&candidates.destinations)
            .into_ann_result()?;
        let groups = self.lists.assign_list(candidates.list, &centers)?;

        Ok(candidates
            .destinations
            .iter()
            .zip(groups)
            .filter(|&(&to, _)| to != candidates.list)
            .map(|(&to, points)| MovesTo { to, points })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::*;
    use crate::{
        clustering::KMeans,
        lists::{PackedLists, Plain},
        Parallelism, PointId,
    };

    /// Points nearest their own list stay without a move, so no planned group targets it.
    #[test]
    fn planned_moves_leave_out_the_list_itself() -> ANNResult<()> {
        let one = NonZeroUsize::MIN;
        let split = SplitConfig {
            threshold: NonZeroUsize::new(8).unwrap(),
            kmeans: KMeans::new(NonZeroUsize::new(2).unwrap(), 1),
            reassign_neighbors: None,
        };
        let merge = MergeConfig {
            threshold: one,
            neighbors: one,
        };
        let mut index = IvfIndex::with_seeds(
            IvfConfig::new(split, merge)?,
            PackedLists::new(Plain::<f32>::new(one)),
            FlatCentroids::new(one),
            rowmajor::Ref::column_vector(&[0.0, 10.0]),
        )?;
        let ids = [1, 2].map(PointId::new);
        let rows = rowmajor::Ref::column_vector(&[1.0, 2.0]);
        index.insert_batch(&ids, rows, Parallelism::Sequential)?;

        let [own, other] = [0, 1].map(ListId::new);
        let candidates = Candidates {
            list: own,
            destinations: vec![own, other],
        };
        let groups = index.plan_moves(&candidates)?;
        let planned: Vec<_> = groups.iter().map(|g| (g.to, g.points.len())).collect();
        assert_eq!(planned, [(other, 0)]);
        Ok(())
    }
}
