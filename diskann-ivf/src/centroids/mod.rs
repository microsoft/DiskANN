/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Centroids of the live lists, and assignment of rows to them.

mod flat;

use diskann::error::StandardError;
use diskann_utils::views::rowmajor;

pub use flat::{FlatCentroidChange, FlatCentroids, FlatCentroidsError};

use crate::ListId;

/// A centroid change whose fallible work is done but which is not yet visible.
///
/// Dropping it without publishing abandons the change and leaves the live centroids unchanged.
pub trait CentroidChange {
    /// The list that the change adds or retires.
    fn id(&self) -> ListId;

    /// Make the change visible. This cannot fail or allocate.
    fn publish(self);
}

/// Owns the centroid of each live list.
///
/// Lists are ranked by squared L2 distance. Of equally near lists, the smaller `ListId` ranks
/// first, except in [`AssignAmong`], where the caller's order decides.
pub trait CentroidRouter {
    /// Backend failure, kept concrete until a caller needs an algorithm-level error.
    type Error: StandardError;

    /// A change made by [`Self::prepare_add`] or [`Self::prepare_retire`].
    type Prepared<'a>: CentroidChange
    where
        Self: 'a;

    /// The centroid of `id`, if it is live.
    fn get(&self, id: ListId) -> Option<&[f32]>;

    /// Every live list and its centroid, in no particular order.
    fn iter_live(&self) -> impl ExactSizeIterator<Item = (ListId, &[f32])> + '_;

    /// Prepare a new list with centroid `center`. A published ID is never issued again.
    ///
    /// # Errors
    /// `center` has the wrong length, or no list IDs are left.
    fn prepare_add(&mut self, center: &[f32]) -> Result<Self::Prepared<'_>, Self::Error>;

    /// Prepare to retire a live list.
    ///
    /// # Errors
    /// `id` is not live.
    fn prepare_retire(&mut self, id: ListId) -> Result<Self::Prepared<'_>, Self::Error>;

    /// Up to `count` eligible live lists nearest to the centroid of `anchor`, nearest first.
    /// `anchor` itself is never included.
    ///
    /// # Errors
    /// `anchor` is not live. No eligible list is an empty result, not an error.
    fn nearest_lists(
        &self,
        anchor: ListId,
        count: usize,
        eligible: impl Fn(ListId) -> bool,
    ) -> Result<Vec<ListId>, Self::Error>;
}

/// Assigns rows of `E` to their nearest live list, to route new points.
pub trait Assign<E>: CentroidRouter {
    /// The nearest live list to each row, in row order. A router may answer approximately.
    ///
    /// # Errors
    /// Rows of the wrong length, or rows but no live lists.
    fn assign(&self, rows: rowmajor::Ref<'_, E>) -> Result<Vec<ListId>, Self::Error>;
}

/// Assigns rows of `E` to the nearest of the lists that a caller names, to reassign points.
pub trait AssignAmong<E>: CentroidRouter {
    /// The nearest of `lists` to each row, in row order, computed exactly. Of equally near lists,
    /// the earlier one wins, so listing a point's current list first keeps it in place.
    ///
    /// # Errors
    /// Rows of the wrong length, a list that is not live, or rows but no lists.
    fn assign_among(
        &self,
        rows: rowmajor::Ref<'_, E>,
        lists: &[ListId],
    ) -> Result<Vec<ListId>, Self::Error>;
}
