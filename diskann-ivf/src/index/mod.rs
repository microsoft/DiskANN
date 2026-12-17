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

pub mod config;
mod delete;
mod insert;

use diskann::{error::IntoANNResult, utils::VectorId, ANNError, ANNResult};
use diskann_utils::views::rowmajor::{self, Matrix};
use thiserror::Error;

pub use config::Config;

use crate::{
    centroids::{Change, Flat, Router},
    clustering::DimensionMismatch,
    lists::{AssignList, ListError, MovesTo, Postings},
    ListId,
};

/// Errors from [`IVFIndex::with_seeds`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum SeedError {
    #[error("the centroid router already holds lists")]
    RouterNotEmpty,
    #[error("the posting lists already hold lists")]
    ListsNotEmpty,
    #[error("an index needs at least one seed")]
    NoSeeds,
    #[error(transparent)]
    DimensionMismatch(#[from] DimensionMismatch),
}

diskann::convert_error!(SeedError);

/// Errors from [`IVFIndex::insert_batch`] and [`IVFIndex::delete_batch`], by what the failed
/// batch changed.
///
/// Converting a [`BatchError`] to [`ANNError`] keeps the cause, with the variant's message as
/// context.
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
    /// Classify `error` as [`Self::Rejected`], unless it reports broken bookkeeping for points
    /// identified by `I`.
    fn rejected<I: VectorId>(error: impl Into<ANNError>) -> Self {
        Self::unless_broken::<I>(error.into(), Self::Rejected)
    }

    /// Classify `error` as [`Self::Unfinished`], unless it reports broken bookkeeping for points
    /// identified by `I`.
    fn unfinished<I: VectorId>(error: ANNError) -> Self {
        Self::unless_broken::<I>(error, Self::Unfinished)
    }

    /// Wrap `error` in `kind`, or in [`Self::Broken`] if it is [`ListError::Inconsistent`].
    fn unless_broken<I: VectorId>(error: ANNError, kind: fn(ANNError) -> Self) -> Self {
        if let Some(ListError::Inconsistent(_)) = error.downcast_ref::<ListError<I>>() {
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

/// An online IVF index: each point lives in the posting list of one centroid. `L` stores the
/// posting lists and `C` routes points to them.
#[derive(Debug)]
pub struct IVFIndex<L, C = Flat> {
    lists: L,
    centroids: C,
    config: Config,
}

/// A list whose members may move, and the lists they may move to.
#[derive(Debug)]
struct Candidates {
    list: ListId,
    destinations: Vec<ListId>,
}

impl<L: Postings, C: Router> IVFIndex<L, C> {
    /// Construct an index with one empty list per row of `seeds`, which become the lists'
    /// centroids.
    ///
    /// # Errors
    ///
    /// Returns a [`SeedError`] if `lists` or `centroids` already hold lists, or if `seeds` is
    /// empty or not [`Postings::dim`] wide. Forwards errors from [`Router::add`] and
    /// [`Postings::create_list`].
    pub fn with_seeds(
        config: Config,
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
        DimensionMismatch::check(lists.dim().get(), seeds.ncols()).map_err(SeedError::from)?;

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

    /// Return the posting lists.
    pub fn lists(&self) -> &L {
        &self.lists
    }

    /// Return the router.
    pub fn centroids(&self) -> &C {
        &self.centroids
    }

    /// Return the configuration.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Open a list with centroid `center` in both the router and the posting lists, and return
    /// its ID.
    fn open_pair(&mut self, center: &[f32]) -> ANNResult<ListId> {
        let change = self.centroids.add(center).into_ann_result()?;
        let id = change.id();
        self.lists.create_list(id)?;
        change.publish();
        Ok(id)
    }

    /// Retire the empty list `list` from both the router and the posting lists.
    fn retire_pair(&mut self, list: ListId) -> ANNResult<()> {
        let change = self.centroids.retire(list).into_ann_result()?;
        self.lists.retire_list(list)?;
        change.publish();
        Ok(())
    }

    /// Return the live lists among `lists` whose size passes `select`, in the given order.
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

    /// Group the members of `candidates.list` by their nearest destination, without moving
    /// them. Members nearest the list itself get no group.
    fn plan_moves(&self, candidates: &Candidates) -> ANNResult<Vec<MovesTo<L::Id>>>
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

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use super::*;
    use crate::{
        clustering::KMeans,
        lists::{Packed, Plain},
        Parallelism,
    };

    /// Points nearest their own list stay without a move, so no planned group targets it.
    #[test]
    fn planned_moves_leave_out_the_list_itself() -> ANNResult<()> {
        let one = NonZeroUsize::MIN;
        let kmeans = KMeans::new(NonZeroUsize::new(2).unwrap(), 1);
        let mut index = IVFIndex::with_seeds(
            config::Builder::new(8, kmeans, None, 1, 1).build()?,
            Packed::new(Plain::<f32>::new(one)),
            Flat::new(one),
            rowmajor::Ref::column_vector(&[0.0, 10.0]),
        )?;
        let ids = [1u32, 2];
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
