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

use diskann::ANNError;
use diskann_utils::views::rowmajor::LayoutError;
use thiserror::Error;

pub use batch::{MovesTo, RoutedInsert};
pub use format::{LengthMismatch, Plain};
pub use packed::PackedLists;

use crate::{
    clustering::{Centers, KMeans, KMeansError},
    ListId, PointId,
};

/// Owns the index's stored rows and their list membership.
///
/// # Contract
///
/// * A call that returns an error changes nothing, except [`ListError::Inconsistent`], which
///   reports a bug; discard the lists after one.
/// * A call that adds points or lists reports a failure to reserve space for them as
///   [`ListError::Reserve`], rather than aborting.
/// * The caller chooses list IDs; the lists never issue or recycle them.
/// * Member order is unspecified and may change with any mutation.
pub trait PostingLists {
    /// Element of an input row. A row holds [`Self::dim`] elements.
    type Element;

    /// Number of coordinates in a row.
    fn dim(&self) -> NonZeroUsize;

    /// `true` if no list is live.
    fn is_empty(&self) -> bool;

    /// The members of `list`, or `None` if it is not live.
    fn members(&self, list: ListId) -> Option<&[PointId]>;

    /// The list that holds `id`, or `None` if `id` is not live.
    fn list_of(&self, id: PointId) -> Option<ListId>;

    /// Open an empty list.
    ///
    /// # Errors
    /// The list is already live.
    fn create_list(&mut self, list: ListId) -> Result<(), ListError>;

    /// Retire an empty list.
    ///
    /// # Errors
    /// The list is not live, or it holds points.
    fn retire_empty_list(&mut self, list: ListId) -> Result<(), ListError>;

    /// Insert the routed points and return the distinct lists they entered, in `ListId` order.
    ///
    /// # Errors
    /// The rows are not [`Self::dim`] wide, an ID repeats or is already live, a destination is
    /// not live, or the storage rejects a row.
    fn insert(&mut self, batch: RoutedInsert<'_, Self::Element>) -> Result<Vec<ListId>, ListError>;

    /// Apply all groups as one batch, in group and point order. Groups may share a destination.
    /// An empty group needs no live destination. A point already at its destination stays.
    ///
    /// # Errors
    /// A point repeats anywhere in the batch, a point is not live, or a point's destination
    /// is not live.
    fn reassign(&mut self, groups: &[MovesTo]) -> Result<(), ListError>;

    /// Delete a set of live points and return the distinct lists they left, in `ListId` order.
    /// A repeated ID is deleted once.
    ///
    /// # Errors
    /// An ID is not live, including one that an earlier call deleted.
    fn delete(&mut self, ids: &[PointId]) -> Result<Vec<ListId>, ListError>;
}

/// Fits centers to a list's stored rows without exposing their representation.
pub trait Fit: PostingLists {
    /// Fit `kmeans` to the rows of `list` in [`PostingLists::members`] order.
    ///
    /// # Errors
    /// The list is not live, its rows cannot be read, or [`KMeans::fit`] fails.
    fn fit_centers(&self, list: ListId, kmeans: &KMeans) -> Result<Centers, ListError>;
}

/// Assigns the stored members of a list to candidate centers without moving the points.
pub trait AssignList: PostingLists {
    /// Return one group per center, including empty groups. Each member appears in the group
    /// of its nearest center by squared L2, in [`PostingLists::members`] order. Of centers at the
    /// same computed distance, the first wins. Computed distances may round differently from a
    /// direct squared-L2 computation, for example when one matrix product computes them all.
    ///
    /// # Errors
    /// The list is not live, its rows cannot be read, or the centers are not [`PostingLists::dim`]
    /// wide.
    fn assign_list(&self, list: ListId, centers: &Centers) -> Result<Vec<Vec<PointId>>, ListError>;
}

/// Errors from posting-list storage, fitting, and assignment. [`Self::Storage`] carries an
/// implementation's own failure.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum ListError {
    #[error("{0:?} is already live")]
    ListAlreadyExists(ListId),
    #[error("unknown list {0:?}")]
    UnknownList(ListId),
    #[error("cannot retire nonempty {list:?} ({members} members)")]
    ListNotEmpty { list: ListId, members: usize },
    #[error("expected one destination per point: {ids} IDs, {destinations} destinations")]
    DestinationCountMismatch { ids: usize, destinations: usize },
    #[error("expected one row per point: {ids} IDs, {rows} rows")]
    RowCountMismatch { ids: usize, rows: usize },
    #[error("expected {expected} coordinates but found {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
    #[error("{0:?} is already live")]
    PointAlreadyPresent(PointId),
    #[error("{0:?} appears more than once in the batch")]
    RepeatedPoint(PointId),
    #[error("unknown point {0:?}")]
    UnknownPoint(PointId),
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
    #[error("list bookkeeping is inconsistent for {0:?}")]
    Inconsistent(PointId),
}

impl ListError {
    fn storage(error: impl std::error::Error + Send + Sync + 'static) -> Self {
        Self::Storage(ANNError::new(error))
    }
}

impl From<ListError> for ANNError {
    #[track_caller]
    fn from(error: ListError) -> Self {
        match error {
            ListError::Storage(source) => source,
            other => Self::new(other),
        }
    }
}
