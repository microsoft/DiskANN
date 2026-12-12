/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Posting lists: which list holds each point, the point's stored row, and the computations
//! over a list's rows that list maintenance needs.

mod batch;
mod format;
mod packed;

use std::{collections::TryReserveError, num::NonZeroUsize};

use diskann::{provider::HasId, utils::VectorId, ANNError};
use diskann_utils::views::rowmajor::LayoutError;
use thiserror::Error;

pub use batch::{Moves, MovesTo, RepeatedPoint, RoutedBatch, RoutedBatchError};
pub use format::Plain;
pub use packed::Packed;

use crate::{
    clustering::{Centers, DimensionMismatch, KMeans, KMeansError},
    ListId,
};

/// The posting lists: each live point's stored row and the list that holds it.
///
/// # Contract
///
/// * A call that returns an error changes nothing, except [`ListError::Inconsistent`], which
///   reports a bug; discard the lists after one.
/// * A call that adds points or lists reports a failure to reserve space for them as
///   [`ListError::Reserve`], rather than aborting.
/// * The caller chooses list IDs; the lists never issue or recycle them.
/// * Member order is unspecified and may change with any mutation.
pub trait Postings: HasId {
    /// The element type of an input row, which holds [`Self::dim`] elements.
    type Element;

    /// Return the number of coordinates in a row.
    fn dim(&self) -> NonZeroUsize;

    /// Return `true` if no list is live.
    fn is_empty(&self) -> bool;

    /// Return the members of `list`, or `None` if it is not live.
    fn members(&self, list: ListId) -> Option<&[Self::Id]>;

    /// Return the list that holds `id`, or `None` if `id` is not live.
    fn list_of(&self, id: Self::Id) -> Option<ListId>;

    /// Open the empty list `list`.
    ///
    /// # Errors
    ///
    /// Returns [`ListError::ListAlreadyExists`] if `list` is live.
    fn create_list(&mut self, list: ListId) -> Result<(), ListError<Self::Id>>;

    /// Retire the empty list `list`.
    ///
    /// # Errors
    ///
    /// Returns [`ListError::UnknownList`] if `list` is not live, and [`ListError::ListNotEmpty`]
    /// if it holds points.
    fn retire_list(&mut self, list: ListId) -> Result<(), ListError<Self::Id>>;

    /// Insert each of the batch's points into its destination list.
    ///
    /// # Errors
    ///
    /// Returns [`ListError::DimensionMismatch`] if the rows are not [`Self::dim`] wide,
    /// [`ListError::PointAlreadyPresent`] if a point is already live, [`ListError::UnknownList`]
    /// if a destination is not live, and [`ListError::Storage`] if the storage rejects a row.
    fn insert(
        &mut self,
        batch: &RoutedBatch<'_, Self::Id, Self::Element>,
    ) -> Result<(), ListError<Self::Id>>;

    /// Move each point to its group's destination, in group and point order. Groups may share a
    /// destination, an empty group needs no live destination, and a point already at its
    /// destination stays.
    ///
    /// # Errors
    ///
    /// Returns [`ListError::UnknownPoint`] if a point is not live, and [`ListError::UnknownList`]
    /// if a destination with points is not live.
    fn reassign(&mut self, moves: &Moves<Self::Id>) -> Result<(), ListError<Self::Id>>;

    /// Delete the points `ids` and return the distinct lists they left, in [`ListId`] order. A
    /// repeated ID is deleted once.
    ///
    /// # Errors
    ///
    /// Returns [`ListError::UnknownPoint`] if an ID is not live.
    fn delete(&mut self, ids: &[Self::Id]) -> Result<Vec<ListId>, ListError<Self::Id>>;
}

/// [`Postings`] that can fit centers to a list's stored rows.
pub trait Fit: Postings {
    /// Fit `kmeans` to the rows of `list`, in [`Postings::members`] order.
    ///
    /// # Errors
    ///
    /// Returns [`ListError::UnknownList`] if `list` is not live, [`ListError::Fit`] if
    /// [`KMeans::fit`] fails, or another error if the rows cannot be read.
    fn fit(&self, list: ListId, kmeans: &KMeans) -> Result<Centers, ListError<Self::Id>>;
}

/// [`Postings`] that can group a list's members by their nearest center.
pub trait AssignList: Postings {
    /// Return one group per center, including empty groups, without moving any point. Each
    /// member appears in the group of its nearest center by squared L2, in
    /// [`Postings::members`] order. Of centers at the same computed distance, the first wins.
    /// Computed distances may round differently from a direct squared-L2 computation, for
    /// example when one matrix product computes them all.
    ///
    /// # Errors
    ///
    /// Returns [`ListError::UnknownList`] if `list` is not live, [`ListError::DimensionMismatch`]
    /// if `centers` are not [`Postings::dim`] wide, or another error if the rows cannot be read.
    fn assign_list(
        &self,
        list: ListId,
        centers: &Centers,
    ) -> Result<Vec<Vec<Self::Id>>, ListError<Self::Id>>;
}

/// Errors from posting-list storage, fitting, and assignment, for points identified by `I`.
/// [`Self::Storage`] carries an implementation's own failure.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ListError<I> {
    #[error("{0:?} is already live")]
    ListAlreadyExists(ListId),
    #[error("unknown list {0:?}")]
    UnknownList(ListId),
    #[error("cannot retire nonempty {list:?} ({members} members)")]
    ListNotEmpty { list: ListId, members: usize },
    #[error(transparent)]
    DimensionMismatch(#[from] DimensionMismatch),
    #[error("point {0} is already live")]
    PointAlreadyPresent(I),
    #[error("unknown point {0}")]
    UnknownPoint(I),
    #[error("could not reserve space for the lists")]
    Reserve(#[from] TryReserveError),
    #[error("a posting-list matrix is too large")]
    TooLarge(#[from] LayoutError),
    #[error("could not fit centers to a list")]
    Fit(#[from] KMeansError),
    /// The storage behind the lists failed, for example because a row format rejected a row.
    /// Converting to `ANNError` forwards this error unchanged.
    #[error("the storage behind the lists failed")]
    Storage(#[source] ANNError),
    /// Internal bookkeeping is broken. This is a bug, not bad input; discard the lists.
    #[error("list bookkeeping is inconsistent for point {0}")]
    Inconsistent(I),
}

impl<I> ListError<I> {
    /// Wrap an implementation's own failure in [`Self::Storage`].
    fn storage(error: impl std::error::Error + Send + Sync + 'static) -> Self {
        Self::Storage(ANNError::new(error))
    }
}

impl<I: VectorId> From<ListError<I>> for ANNError {
    #[track_caller]
    fn from(error: ListError<I>) -> Self {
        match error {
            ListError::Storage(source) => source,
            other => Self::new(other),
        }
    }
}
