/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Packed posting lists and their lookup by list ID.

use std::{
    collections::{HashMap, TryReserveError},
    num::NonZeroUsize,
};

use diskann::{ANNResult, Id};
use diskann_utils::views::rowmajor;

use crate::ListId;

/// The live lists, keyed by list ID. Point locations are kept by the caller.
#[derive(Debug, Default)]
#[cfg_attr(test, derive(Clone, PartialEq))]
pub(super) struct Lists<U, I> {
    /// Each live list, by its ID.
    lists: HashMap<ListId, List<U, I>>,
}

impl<U: Copy, I: Id> Lists<U, I> {
    /// Return `true` if no list is live.
    pub(super) fn is_empty(&self) -> bool {
        self.lists.is_empty()
    }

    /// Return the list `id`, or `None` if it is not live.
    pub(super) fn get(&self, id: ListId) -> Option<&List<U, I>> {
        self.lists.get(&id)
    }

    /// Return the list `id`.
    ///
    /// # Panics
    ///
    /// Panics if `id` is not live.
    #[expect(clippy::panic, reason = "using a list that is not live is a bug")]
    pub(super) fn live(&self, id: ListId) -> &List<U, I> {
        self.lists
            .get(&id)
            .unwrap_or_else(|| panic!("{id:?} is not live"))
    }

    /// Return the list `id` mutably.
    ///
    /// # Panics
    ///
    /// Panics if `id` is not live.
    #[expect(clippy::panic, reason = "using a list that is not live is a bug")]
    pub(super) fn live_mut(&mut self, id: ListId) -> &mut List<U, I> {
        self.lists
            .get_mut(&id)
            .unwrap_or_else(|| panic!("{id:?} is not live"))
    }

    /// Open the empty list `id` of rows that are `width` units wide.
    ///
    /// # Errors
    ///
    /// Returns an error if space for the list cannot be reserved.
    ///
    /// # Panics
    ///
    /// Panics if `id` is live.
    pub(super) fn insert(
        &mut self,
        id: ListId,
        width: NonZeroUsize,
    ) -> Result<(), TryReserveError> {
        self.lists.try_reserve(1)?;
        let replaced = self.lists.insert(id, List::new(width));
        assert!(replaced.is_none(), "{id:?} is already live");
        Ok(())
    }

    /// Remove the empty list `id`.
    ///
    /// # Panics
    ///
    /// Panics if `id` is not live or holds points.
    pub(super) fn remove_empty(&mut self, id: ListId) {
        let removed = self.lists.remove(&id);
        assert!(
            removed.is_some_and(|list| list.ids.is_empty()),
            "{id:?} must be live and empty to retire"
        );
    }

    /// Make room for the number of points that arrive in each list, so that pushing them does not
    /// allocate.
    ///
    /// # Errors
    ///
    /// Returns an error if the space cannot be reserved. No list's contents change.
    ///
    /// # Panics
    ///
    /// Panics if a list is not live.
    pub(super) fn reserve(
        &mut self,
        arrivals_per_list: impl IntoIterator<Item = (ListId, usize)>,
    ) -> Result<(), TryReserveError> {
        for (id, count) in arrivals_per_list {
            let list = self.live_mut(id);
            make_room(&mut list.ids, count)?;
            make_room(&mut list.units, count.saturating_mul(list.width.get()))?;
        }
        Ok(())
    }

    /// Give back the excess room of each of `lists` that is at most half full.
    ///
    /// # Panics
    ///
    /// Panics if a list is not live.
    pub(super) fn trim(&mut self, lists: impl IntoIterator<Item = ListId>) {
        for id in lists {
            let list = self.live_mut(id);
            trim(&mut list.ids);
            trim(&mut list.units);
        }
    }
}

/// Make room in `v` for `count` more elements. A vector that must grow takes a quarter more room
/// than it had, or exactly what it needs if that is more.
///
/// # Errors
///
/// Returns an error if the space cannot be reserved.
fn make_room<T>(v: &mut Vec<T>, count: usize) -> Result<(), TryReserveError> {
    let needed = v.len().saturating_add(count);
    if needed > v.capacity() {
        let grown = needed.max(v.capacity() + v.capacity() / 4);
        v.try_reserve_exact(grown - v.len())?;
    }
    Ok(())
}

/// If `v` is at most half full, leave it room for a quarter more than it holds. If that smaller
/// space cannot be reserved, `v` keeps the room it has.
fn trim<T: Copy>(v: &mut Vec<T>) {
    if v.len() <= v.capacity() / 2 {
        let mut trimmed = Vec::new();
        if trimmed.try_reserve_exact(v.len() + v.len() / 4).is_ok() {
            trimmed.extend_from_slice(v);
            *v = trimmed;
        }
    }
}

/// A list's members and their encoded rows, in the same order: row `i` encodes `ids[i]`.
#[derive(Debug)]
#[cfg_attr(test, derive(Clone, PartialEq))]
pub(super) struct List<U, I> {
    /// The members, in row order.
    ids: Vec<I>,
    /// `ids.len()` rows of `width` units each.
    units: Vec<U>,
    /// The number of units in an encoded row.
    width: NonZeroUsize,
}

impl<U: Copy, I: Id> List<U, I> {
    /// Construct an empty list of rows that are `width` units wide.
    pub(super) fn new(width: NonZeroUsize) -> Self {
        Self {
            ids: Vec::new(),
            units: Vec::new(),
            width,
        }
    }

    /// Return the members, in row order.
    pub(super) fn ids(&self) -> &[I] {
        &self.ids
    }

    /// Borrow the packed units as one matrix, with one encoded row per member.
    ///
    /// # Errors
    ///
    /// Returns an error if the units do not hold one row per member, which is a bug.
    pub(super) fn as_matrix(&self) -> ANNResult<rowmajor::Ref<'_, U>> {
        let rows = rowmajor::Ref::try_from_data(&self.units, self.ids.len(), self.width.get())?;
        Ok(rows)
    }

    /// Return the encoded row of the member at `offset`.
    ///
    /// # Panics
    ///
    /// Panics if `offset` is out of bounds.
    pub(super) fn row(&self, offset: usize) -> &[U] {
        let width = self.width.get();
        &self.units[offset * width..(offset + 1) * width]
    }

    /// Append `id` with its encoded `row`, and return its offset.
    ///
    /// # Preconditions
    ///
    /// `row` must hold `width` units. Only debug builds check this.
    pub(super) fn push(&mut self, id: I, row: &[U]) -> usize {
        debug_assert_eq!(row.len(), self.width.get());
        self.ids.push(id);
        self.units.extend_from_slice(row);
        self.ids.len() - 1
    }

    /// Remove `id` from `offset` by moving the last member and its row into the gap, and return
    /// that member, if any.
    ///
    /// # Panics
    ///
    /// Panics if `id` is not at `offset`.
    pub(super) fn swap_remove(&mut self, id: I, offset: usize) -> Option<I> {
        assert_eq!(
            self.ids.get(offset),
            Some(&id),
            "a point's recorded location must match its list"
        );
        let width = self.width.get();
        self.ids.swap_remove(offset);
        let end = self.ids.len() * width;
        self.units.copy_within(end.., offset * width);
        self.units.truncate(end);
        self.ids.get(offset).copied()
    }
}

#[cfg(test)]
mod tests {
    use diskann_utils::views::rowmajor::Matrix;

    use super::*;
    use crate::test::size;

    const LIST: ListId = ListId::new(1);

    /// The row that these tests store for `id`.
    fn row(id: u32) -> [u32; 2] {
        [10 * id, 10 * id + 1]
    }

    /// One list, `LIST`, that holds points `0..len`.
    fn one_list(len: u32) -> Lists<u32, u32> {
        let mut lists = Lists::default();
        lists.insert(LIST, size(2)).unwrap();
        push(&mut lists, len);
        lists
    }

    fn push(lists: &mut Lists<u32, u32>, count: u32) {
        let list = lists.live_mut(LIST);
        for _ in 0..count {
            let id = list.ids.len() as u32;
            assert_eq!(list.push(id, &row(id)), id as usize);
        }
    }

    /// The room in `LIST`, in members, which its IDs and its units must agree on.
    fn room(lists: &Lists<u32, u32>) -> usize {
        let list = lists.live(LIST);
        assert_eq!(list.units.capacity(), 2 * list.ids.capacity());
        list.ids.capacity()
    }

    #[test]
    fn rows_stay_with_their_members() {
        let mut lists = one_list(3);
        let list = lists.live_mut(LIST);
        for (id, offset, moved, left) in [
            // The last member and its row take the place of a removed member.
            (0, 0, Some(2), &[2, 1][..]),
            // Removing the last member moves nothing.
            (1, 1, None, &[2]),
            (2, 0, None, &[]),
        ] {
            assert_eq!(list.swap_remove(id, offset), moved);
            assert_eq!(list.ids(), left);
            let rows = list.as_matrix().unwrap();
            assert_eq!(rows.as_slice().as_ptr(), list.units.as_ptr());
            assert_eq!(rows.nrows(), left.len());
            for (offset, &id) in left.iter().enumerate() {
                assert_eq!(rows.row(offset), row(id));
                assert_eq!(list.row(offset), row(id));
            }
        }
    }

    #[test]
    fn a_full_list_grows_by_a_quarter_or_to_what_it_needs() {
        let mut lists = one_list(0);
        for (arrivals, expected, pushed) in [
            // An empty list takes exactly what it needs.
            (8, 8, 8),
            // A full list grows by a quarter, and room it already has needs no growth.
            (1, 10, 0),
            (2, 10, 0),
            // A list that needs more than a quarter grows to exactly what it needs.
            (5, 13, 0),
        ] {
            lists.reserve([(LIST, arrivals)]).unwrap();
            assert_eq!(room(&lists), expected, "{arrivals} arrivals");
            push(&mut lists, pushed);
        }
    }

    #[test]
    fn a_list_at_most_half_full_is_trimmed_to_a_quarter_more_than_it_holds() {
        let mut lists = one_list(0);
        lists.reserve([(LIST, 16)]).unwrap();
        push(&mut lists, 9);

        for (len, expected) in [(9, 16), (8, 10), (5, 6), (0, 0)] {
            let list = lists.live_mut(LIST);
            while list.ids().len() > len {
                let last = list.ids().len() - 1;
                list.swap_remove(last as u32, last);
            }
            lists.trim([LIST]);

            assert_eq!(room(&lists), expected, "{len} members");
            for id in 0..len {
                assert_eq!(lists.live(LIST).row(id), row(id as u32), "{len} members");
            }
        }
    }

    #[test]
    fn an_impossible_reservation_is_an_error() {
        let mut lists = one_list(0);
        assert!(lists.reserve([(LIST, usize::MAX / 2)]).is_err());
        assert!(lists.reserve([(LIST, 4)]).is_ok());
    }
}
