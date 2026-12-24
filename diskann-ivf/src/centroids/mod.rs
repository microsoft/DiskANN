/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Centroids of the live lists, and routing of new rows to them.

mod flat;

use diskann::ANNResult;
use diskann_utils::views::rowmajor;

pub use flat::Flat;

use crate::{clustering::Centers, ListId, Parallelism};

/// A prepared addition or retirement of a list's centroid, not yet visible.
///
/// Dropping it without publishing leaves the live centroids unchanged.
pub trait Change {
    /// Return the list that the change adds or retires.
    fn id(&self) -> ListId;

    /// Make the change visible. Implementations must not fail or allocate.
    fn publish(self);
}

/// The centroids of the live lists, searchable by ID and by distance.
///
/// [`Self::add`] and [`Self::retire`] prepare a [`Change`]; the live centroids change only when
/// it is published.
///
/// # Contract
///
/// * A call that returns an error leaves the live centroids unchanged.
/// * A panic is a bug in the caller. Discard the router after one.
pub trait Router {
    /// The change prepared by [`Self::add`].
    type AddChange<'a>: Change
    where
        Self: 'a;

    /// The change prepared by [`Self::retire`].
    type RetireChange<'a>: Change
    where
        Self: 'a;

    /// Return the number of coordinates in each centroid.
    fn dim(&self) -> usize;

    /// Return the centroid of `id`, or `None` if `id` is not live.
    fn get(&self, id: ListId) -> Option<&[f32]>;

    /// Return every live list and its centroid, in no particular order.
    fn iter_live(&self) -> impl ExactSizeIterator<Item = (ListId, &[f32])> + '_;

    /// Return the centroids of `lists`, in order.
    ///
    /// # Panics
    ///
    /// Panics if `lists` is empty or a list is not live.
    fn gather(&self, lists: &[ListId]) -> Centers;

    /// Prepare a new list with centroid `center`. Once the change is published, the list's ID is
    /// never issued again.
    ///
    /// # Errors
    ///
    /// Returns an error if no list IDs are left, or if space for the list cannot be reserved.
    ///
    /// # Panics
    ///
    /// Panics if `center` is not [`Self::dim`] wide.
    fn add(&mut self, center: &[f32]) -> ANNResult<Self::AddChange<'_>>;

    /// Prepare to retire the list `id`.
    ///
    /// # Panics
    ///
    /// Panics if `id` is not live.
    fn retire(&mut self, id: ListId) -> ANNResult<Self::RetireChange<'_>>;

    /// Return up to `count` live lists nearest to the centroid of `anchor`, nearest first, among
    /// those for which `eligible` returns `true`. `anchor` is never included. If no list is
    /// eligible, the result is empty.
    ///
    /// # Panics
    ///
    /// Panics if `anchor` is not live.
    fn nearest_lists(
        &self,
        anchor: ListId,
        count: usize,
        eligible: impl Fn(ListId) -> bool,
    ) -> ANNResult<Vec<ListId>>;
}

/// A [`Router`] that routes rows of `E` to their nearest live lists.
pub trait Assign<E>: Router {
    /// Return the nearest live list to each row, in row order. Implementations may answer
    /// approximately. `parallelism` chooses where the rows are routed, and must not change the
    /// answer.
    ///
    /// A row whose distances are not finite goes to an arbitrary live list.
    ///
    /// # Errors
    ///
    /// Returns an error if there are rows but no live lists.
    ///
    /// # Panics
    ///
    /// Panics if the rows are not [`Router::dim`] wide.
    fn assign(
        &self,
        rows: rowmajor::Ref<'_, E>,
        parallelism: Parallelism,
    ) -> ANNResult<Vec<ListId>>;
}
