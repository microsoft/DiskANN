/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Posting lists: which list holds each point, the point's stored row, and the computations
//! over a list's rows that list maintenance needs.

mod batch;
mod format;
mod packed;

use std::num::NonZeroUsize;

use diskann::{ANNResult, HasId};

pub use batch::{Moves, MovesTo, RoutedBatch};
pub use format::Plain;
pub use packed::Packed;

use crate::{
    clustering::{Centers, KMeans},
    ListId,
};

/// The posting lists: each live point's stored row and the list that holds it.
///
/// # Contract
///
/// * A call that returns an error changes nothing. Besides the errors listed for it, any call may
///   fail if the storage behind the lists does.
/// * A panic is a bug in the caller. Discard the lists after one.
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
    /// Returns an error if space for the list cannot be reserved.
    ///
    /// # Panics
    ///
    /// Panics if `list` is live.
    fn create_list(&mut self, list: ListId) -> ANNResult<()>;

    /// Retire the empty list `list`.
    ///
    /// # Panics
    ///
    /// Panics if `list` is not live or holds points.
    fn retire_list(&mut self, list: ListId) -> ANNResult<()>;

    /// Insert each of the batch's points into its destination list.
    ///
    /// # Errors
    ///
    /// Returns an error if space for the points cannot be reserved, or if the storage rejects a
    /// row.
    ///
    /// # Preconditions
    ///
    /// No point may be live. Release builds may not check this.
    ///
    /// # Panics
    ///
    /// Panics if the rows are not [`Self::dim`] wide or a destination is not live.
    fn insert(&mut self, batch: &RoutedBatch<'_, Self::Id, Self::Element>) -> ANNResult<()>;

    /// Move each point to its group's destination. Implementations may apply the moves in any
    /// order.
    ///
    /// # Errors
    ///
    /// Returns an error if space for the points cannot be reserved.
    ///
    /// # Panics
    ///
    /// Panics if a point, or the destination of a group with points, is not live.
    fn reassign(&mut self, moves: &Moves<Self::Id>) -> ANNResult<()>;

    /// Delete the points `ids`, and return the distinct lists they left, in [`ListId`] order. A
    /// repeated ID is deleted once.
    ///
    /// # Preconditions
    ///
    /// Every point must be live. Release builds may not check this.
    fn delete(&mut self, ids: &[Self::Id]) -> ANNResult<Vec<ListId>>;
}

/// [`Postings`] that can fit centers to a list's stored rows.
pub trait Fit: Postings {
    /// Fit `kmeans` to the rows of `list`, in [`Postings::members`] order.
    ///
    /// # Errors
    ///
    /// Returns the errors described by [`KMeans::fit`].
    ///
    /// # Panics
    ///
    /// Panics if `list` is not live.
    fn fit(&self, list: ListId, kmeans: &KMeans) -> ANNResult<Centers>;
}

/// [`Postings`] that can group a list's members by their nearest center.
pub trait AssignList: Postings {
    /// Return one group per center, including empty groups, without moving any point.
    ///
    /// Each member appears in the group of its nearest center by squared L2, in
    /// [`Postings::members`] order. Of centers at the same computed distance, the first wins.
    /// Computed distances may round differently from a direct squared-L2 computation, for
    /// example when one matrix product computes them all.
    ///
    /// # Errors
    ///
    /// Returns an error if `centers` are not [`Postings::dim`] wide.
    ///
    /// # Panics
    ///
    /// Panics if `list` is not live.
    fn assign_list(&self, list: ListId, centers: &Centers) -> ANNResult<Vec<Vec<Self::Id>>>;
}
