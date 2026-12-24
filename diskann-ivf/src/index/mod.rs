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

use diskann::{ANNError, ANNResult, Id};
use diskann_utils::views::rowmajor::{self, Matrix};
use thiserror::Error;

pub use config::Config;

use crate::{
    centroids::{Change, Flat, Router},
    clustering::DimensionMismatch,
    lists::{AssignList, MovesTo, Postings},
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
    #[error("the centroid router is not as wide as the posting lists")]
    RouterDimensionMismatch(#[source] DimensionMismatch),
}

diskann::convert_error!(SeedError);

/// Why [`IVFIndex::insert_batch`] or [`IVFIndex::delete_batch`] rejected a batch, for points
/// identified by `I`. [`BatchError::Rejected`] carries it as its cause.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum InvalidBatch<I> {
    #[error("expected one row per point: {ids} IDs, {rows} rows")]
    RowCountMismatch { ids: usize, rows: usize },
    #[error(transparent)]
    DimensionMismatch(#[from] DimensionMismatch),
    #[error("point {0} appears more than once in the batch")]
    RepeatedPoint(I),
    #[error("point {0} is already live")]
    AlreadyLive(I),
    #[error("unknown point {0}")]
    UnknownPoint(I),
}

/// Errors from [`IVFIndex::insert_batch`] and [`IVFIndex::delete_batch`], by what the failed
/// batch changed.
///
/// Converting a [`BatchError`] to [`ANNError`] keeps the cause, with the variant's message as
/// context.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum BatchError {
    /// Nothing changed. The cause is an [`InvalidBatch`], or a failure to route or store the
    /// batch.
    #[error("the batch was rejected")]
    Rejected(#[source] ANNError),
    /// The batch's points changed, but list maintenance stopped at this failure. The steps
    /// before it stay applied, and the index is valid.
    #[error("list maintenance did not finish")]
    Unfinished(#[source] ANNError),
}

impl<I: Id> From<InvalidBatch<I>> for BatchError {
    #[track_caller]
    fn from(error: InvalidBatch<I>) -> Self {
        Self::Rejected(ANNError::new(error))
    }
}

impl From<BatchError> for ANNError {
    #[track_caller]
    fn from(error: BatchError) -> Self {
        let context = error.to_string();
        match error {
            BatchError::Rejected(cause) | BatchError::Unfinished(cause) => cause.context(context),
        }
    }
}

/// An online IVF index: each point lives in the posting list of one centroid. `L` stores the
/// posting lists and `C` routes points to them.
///
/// Invalid input is reported as an error, never a panic. A panic is a bug in the index; discard the
/// index after one.
///
/// # Example
///
/// ```
/// use std::num::NonZeroUsize;
///
/// use diskann_ivf::{config::Builder, Flat, IVFIndex, KMeans, Packed, Parallelism, Plain};
/// use diskann_utils::views::rowmajor::Ref;
///
/// # fn main() -> diskann::ANNResult<()> {
/// let dim = NonZeroUsize::new(2).unwrap();
/// let two = NonZeroUsize::new(2).unwrap();
///
/// // Split a list in two at 100 points, and merge one that a delete leaves with fewer than 10.
/// let config = Builder::new(100, KMeans::new(two, 5), Some(4), 10, 4).build()?;
/// let lists = Packed::new(Plain::<f32>::new(dim));
/// let seeds = Ref::try_from_data([0.0, 0.0, 1.0, 1.0].as_slice(), 2, 2)?;
/// let mut index = IVFIndex::with_seeds(config, lists, Flat::new(dim), seeds)?;
///
/// let rows = Ref::try_from_data([0.1, 0.2, 0.9, 0.8].as_slice(), 2, 2)?;
/// index.insert_batch(&[7u32, 8], rows, Parallelism::Sequential)?;
///
/// // Both points are live now, so inserting them again changes nothing.
/// assert!(index.insert_batch(&[7, 8], rows, Parallelism::Sequential).is_err());
///
/// index.delete_batch(&[7], Parallelism::Sequential)?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct IVFIndex<L, C = Flat> {
    /// The members of each list and their stored rows.
    pub(crate) lists: L,
    /// The centroid of each list, for routing.
    pub(crate) centroids: C,
    /// When lists split and merge.
    config: Config,
}

/// A list whose members may move, and the lists they may move to: at least one, all live.
#[derive(Debug)]
struct Candidates {
    /// The list whose members may move.
    list: ListId,
    /// The lists that they may move to.
    destinations: Vec<ListId>,
}

impl<L: Postings, C: Router> IVFIndex<L, C> {
    /// Construct an index with one empty list per row of `seeds`, which become the lists'
    /// centroids.
    ///
    /// # Errors
    ///
    /// Returns a [`SeedError`] if:
    ///
    /// * `lists` or `centroids` already hold lists.
    /// * `seeds` has no rows.
    /// * `seeds` or `centroids` are not as wide as the rows of `lists`.
    ///
    /// Returns another error if space for the lists cannot be reserved.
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

        let dim = lists.dim().get();

        DimensionMismatch::check(dim, seeds.ncols()).map_err(SeedError::from)?;
        DimensionMismatch::check(dim, centroids.dim())
            .map_err(SeedError::RouterDimensionMismatch)?;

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

    /// Return the configuration.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Open a list with centroid `center` in both the router and the posting lists, and return
    /// its ID.
    ///
    /// # Errors
    ///
    /// Returns the errors described by [`Router::add`] and [`Postings::create_list`]. Neither the
    /// router nor the lists change.
    ///
    /// # Panics
    ///
    /// Panics if `center` is not as wide as the centroids.
    fn open_pair(&mut self, center: &[f32]) -> ANNResult<ListId> {
        let change = self.centroids.add(center)?;
        let id = change.id();
        self.lists.create_list(id)?;
        change.publish();
        Ok(id)
    }

    /// Retire the empty list `list` from both the router and the posting lists.
    ///
    /// # Panics
    ///
    /// Panics if `list` is not live or holds points.
    fn retire_pair(&mut self, list: ListId) -> ANNResult<()> {
        let change = self.centroids.retire(list)?;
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
    ///
    /// # Panics
    ///
    /// Panics if `candidates` has no destinations or names a list that is not live.
    fn plan_moves(&self, candidates: &Candidates) -> ANNResult<Vec<MovesTo<L::Id>>>
    where
        L: AssignList,
    {
        let centers = self.centroids.gather(&candidates.destinations);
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

    #[test]
    fn seeds_must_fit_empty_lists_and_an_empty_router() {
        type Index = IVFIndex<Packed<Plain<f32>>>;

        let one = NonZeroUsize::MIN;
        let two = NonZeroUsize::new(2).unwrap();
        let packed = || Packed::new(Plain::new(one));
        let config = config::Builder::new(4, KMeans::new(two, 1), Some(1), 1, 1)
            .build()
            .unwrap();
        let error = |result: ANNResult<Index>| result.unwrap_err().downcast::<SeedError>().unwrap();
        let seeds = rowmajor::Ref::column_vector(&[1.0]);

        let mut busy = Flat::new(one);
        busy.add(&[0.0]).unwrap().publish();
        let result = Index::with_seeds(config, packed(), busy, seeds);
        assert_eq!(error(result), SeedError::RouterNotEmpty);

        let mut busy = packed();
        busy.create_list(ListId::new(0)).unwrap();
        let result = Index::with_seeds(config, busy, Flat::new(one), seeds);
        assert_eq!(error(result), SeedError::ListsNotEmpty);

        let none = rowmajor::Ref::<f32>::try_from_data(&[], 0, 1).unwrap();
        let result = Index::with_seeds(config, packed(), Flat::new(one), none);
        assert_eq!(error(result), SeedError::NoSeeds);

        let wide = rowmajor::Ref::row_vector(&[0.0f32, 0.0]);
        let result = Index::with_seeds(config, packed(), Flat::new(two), wide);
        assert_eq!(
            error(result),
            SeedError::DimensionMismatch(DimensionMismatch {
                expected: 1,
                actual: 2
            })
        );

        let wide = Flat::new(two);
        let result = Index::with_seeds(config, packed(), wide, seeds);
        assert_eq!(
            error(result),
            SeedError::RouterDimensionMismatch(DimensionMismatch {
                expected: 1,
                actual: 2
            })
        );
    }
}
