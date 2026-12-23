/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Centroids of the live lists, and routing of new rows to them.

mod flat;

use diskann::error::StandardError;
use diskann_utils::views::rowmajor;

pub use flat::{AddChange, Flat, FlatError, RetireChange};

use crate::{clustering::Centers, ListId, Parallelism};

/// A prepared addition or retirement of a list's centroid, not yet visible.
///
/// Dropping it without publishing leaves the live centroids unchanged.
pub trait Change {
    /// Return the list that the change adds or retires.
    fn id(&self) -> ListId;

    /// Make the change visible. This must not fail or allocate.
    fn publish(self);
}

/// The centroids of the live lists, searchable by ID and by distance.
///
/// [`Self::add`] and [`Self::retire`] prepare a [`Change`]; the live centroids change only when
/// it is published.
pub trait Router {
    /// Errors from the router's operations.
    type Error: StandardError;

    /// The change prepared by [`Self::add`].
    type AddChange<'a>: Change
    where
        Self: 'a;

    /// The change prepared by [`Self::retire`].
    type RetireChange<'a>: Change
    where
        Self: 'a;

    /// Return the centroid of `id`, or `None` if `id` is not live.
    fn get(&self, id: ListId) -> Option<&[f32]>;

    /// Return every live list and its centroid, in no particular order.
    fn iter_live(&self) -> impl ExactSizeIterator<Item = (ListId, &[f32])> + '_;

    /// Return the centroids of `lists`, in order.
    ///
    /// # Errors
    ///
    /// Returns an error if a list is not live or `lists` is empty.
    fn gather(&self, lists: &[ListId]) -> Result<Centers, Self::Error>;

    /// Prepare a new list with centroid `center`. Once the change is published, the list's ID
    /// is never issued again.
    ///
    /// # Errors
    ///
    /// Returns an error if `center` is not as wide as the centroids, no list IDs are left, or
    /// space for the list cannot be reserved.
    fn add(&mut self, center: &[f32]) -> Result<Self::AddChange<'_>, Self::Error>;

    /// Prepare to retire the live list `id`.
    ///
    /// # Errors
    ///
    /// Returns an error if `id` is not live.
    fn retire(&mut self, id: ListId) -> Result<Self::RetireChange<'_>, Self::Error>;

    /// Return up to `count` live lists nearest to the centroid of `anchor`, nearest first, among
    /// those for which `eligible` returns `true`. `anchor` is never included.
    ///
    /// # Errors
    ///
    /// Returns an error if `anchor` is not live. If no list is eligible, the result is empty.
    fn nearest_lists(
        &self,
        anchor: ListId,
        count: usize,
        eligible: impl Fn(ListId) -> bool,
    ) -> Result<Vec<ListId>, Self::Error>;
}

/// A [`Router`] that routes rows of `E` to their nearest live lists.
pub trait Assign<E>: Router {
    /// Return the nearest live list to each row, in row order. Implementations may answer
    /// approximately. `parallelism` chooses where the rows are routed, and must not change the
    /// answer.
    ///
    /// # Errors
    ///
    /// Returns an error if the rows are not as wide as the centroids, or if there are rows but
    /// no live lists.
    fn assign(
        &self,
        rows: rowmajor::Ref<'_, E>,
        parallelism: Parallelism,
    ) -> Result<Vec<ListId>, Self::Error>;
}
