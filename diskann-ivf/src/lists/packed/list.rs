/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Packed posting lists and their lookup by list ID.

use std::{
    collections::{hash_map::Entry, HashMap, TryReserveError},
    num::NonZeroUsize,
};

use diskann_utils::views::rowmajor;

use crate::{lists::ListError, ListId, PointId};

/// The live lists, keyed by list ID. Point locations are kept by the caller.
#[derive(Debug, Default)]
#[cfg_attr(test, derive(Clone, PartialEq))]
pub(super) struct Lists<U> {
    lists: HashMap<ListId, List<U>>,
}

impl<U: Copy> Lists<U> {
    /// Return `true` if no list is live.
    pub(super) fn is_empty(&self) -> bool {
        self.lists.is_empty()
    }

    /// Return the list `id`, or [`ListError::UnknownList`] if it is not live.
    pub(super) fn get(&self, id: ListId) -> Result<&List<U>, ListError> {
        self.lists.get(&id).ok_or(ListError::UnknownList(id))
    }

    /// Return the list `id` mutably, or [`ListError::UnknownList`] if it is not live.
    pub(super) fn get_mut(&mut self, id: ListId) -> Result<&mut List<U>, ListError> {
        self.lists.get_mut(&id).ok_or(ListError::UnknownList(id))
    }

    /// Open the empty list `id` of rows that are `width` units wide. Fails with
    /// [`ListError::ListAlreadyExists`] if `id` is live.
    pub(super) fn insert(&mut self, id: ListId, width: NonZeroUsize) -> Result<(), ListError> {
        if self.lists.contains_key(&id) {
            return Err(ListError::ListAlreadyExists(id));
        }
        self.lists.try_reserve(1)?;
        self.lists.insert(id, List::new(width));
        Ok(())
    }

    /// Remove the empty list `id`. Fails with [`ListError::UnknownList`] if `id` is not live,
    /// and [`ListError::ListNotEmpty`] if it holds points.
    pub(super) fn remove_empty(&mut self, id: ListId) -> Result<(), ListError> {
        let Entry::Occupied(entry) = self.lists.entry(id) else {
            return Err(ListError::UnknownList(id));
        };
        let members = entry.get().ids.len();
        if members != 0 {
            return Err(ListError::ListNotEmpty { list: id, members });
        }
        entry.remove();
        Ok(())
    }

    /// Make room for each list's arrivals, so that pushing them does not allocate.
    pub(super) fn reserve(
        &mut self,
        arrivals: impl IntoIterator<Item = (ListId, usize)>,
    ) -> Result<(), ListError> {
        for (id, count) in arrivals {
            let list = self.get_mut(id)?;
            make_room(&mut list.ids, count)?;
            make_room(&mut list.units, count.saturating_mul(list.width.get()))?;
        }
        Ok(())
    }
}

/// Make room in `v` for `count` more elements. A vector that must grow takes a quarter more room
/// than it had, or exactly what it needs if that is more.
fn make_room<T>(v: &mut Vec<T>, count: usize) -> Result<(), TryReserveError> {
    let needed = v.len().saturating_add(count);
    if needed > v.capacity() {
        let grown = needed.max(v.capacity() + v.capacity() / 4);
        v.try_reserve_exact(grown - v.len())?;
    }
    Ok(())
}

/// A list's members and their encoded rows, in the same order: row `i` encodes `ids[i]`.
#[derive(Debug)]
#[cfg_attr(test, derive(Clone, PartialEq))]
pub(super) struct List<U> {
    ids: Vec<PointId>,
    /// `ids.len()` rows of `width` units each.
    units: Vec<U>,
    width: NonZeroUsize,
}

impl<U: Copy> List<U> {
    /// Construct an empty list of rows that are `width` units wide.
    pub(super) fn new(width: NonZeroUsize) -> Self {
        Self {
            ids: Vec::new(),
            units: Vec::new(),
            width,
        }
    }

    /// Return the members, in row order.
    pub(super) fn ids(&self) -> &[PointId] {
        &self.ids
    }

    /// Borrow the packed units as one matrix, with one encoded row per member.
    pub(super) fn as_matrix(&self) -> Result<rowmajor::Ref<'_, U>, ListError> {
        rowmajor::Ref::try_from_data(&self.units, self.ids.len(), self.width.get())
            .map_err(|err| ListError::storage(err.as_static()))
    }

    /// Append `id` with its encoded `row`, which the caller sizes, and return its offset.
    pub(super) fn push(&mut self, id: PointId, row: &[U]) -> usize {
        debug_assert_eq!(row.len(), self.width.get());
        self.ids.push(id);
        self.units.extend_from_slice(row);
        self.ids.len() - 1
    }

    /// Remove `id` from `offset` by moving the last member and its row into the gap, and
    /// return that member, if any.
    ///
    /// # Errors
    ///
    /// Returns [`ListError::Inconsistent`] if `id` is not at `offset`.
    pub(super) fn swap_remove(
        &mut self,
        id: PointId,
        offset: usize,
    ) -> Result<Option<PointId>, ListError> {
        if self.ids.get(offset) != Some(&id) {
            return Err(ListError::Inconsistent(id));
        }
        let width = self.width.get();
        self.ids.swap_remove(offset);
        let end = self.ids.len() * width;
        self.units.copy_within(end.., offset * width);
        self.units.truncate(end);
        Ok(self.ids.get(offset).copied())
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use diskann_utils::views::rowmajor::Matrix;

    use super::*;

    const LIST: ListId = ListId::new(1);

    fn id(value: u32) -> PointId {
        PointId::new(value)
    }

    /// One empty list, `LIST`, of rows that hold two units.
    fn one_list() -> Lists<u32> {
        let mut lists = Lists::default();
        lists.insert(LIST, NonZeroUsize::new(2).unwrap()).unwrap();
        lists
    }

    #[test]
    fn rows_stay_with_their_members() -> Result<(), ListError> {
        let mut lists = one_list();
        let list = lists.get_mut(LIST)?;
        assert_eq!(list.push(id(1), &[10, 11]), 0);
        assert_eq!(list.push(id(2), &[20, 21]), 1);
        assert_eq!(list.push(id(3), &[30, 31]), 2);

        // The last member and its row take the place of a removed member.
        assert_eq!(list.swap_remove(id(1), 0)?, Some(id(3)));
        assert_eq!(list.ids(), [id(3), id(2)]);
        let rows = list.as_matrix()?;
        assert_eq!(rows.as_slice().as_ptr(), list.units.as_ptr());
        assert_eq!(rows.rows().collect::<Vec<_>>(), [[30, 31], [20, 21]]);

        // Removing the last member moves nothing.
        assert_eq!(list.swap_remove(id(2), 1)?, None);
        assert_eq!(list.swap_remove(id(3), 0)?, None);
        assert!(list.ids().is_empty() && list.as_matrix()?.nrows() == 0);
        Ok(())
    }

    #[test]
    fn broken_bookkeeping_is_reported_instead_of_panicking() -> Result<(), ListError> {
        let mut lists = one_list();
        let list = lists.get_mut(LIST)?;
        list.push(id(1), &[10, 11]);
        let before = list.clone();

        assert_matches!(list.swap_remove(id(2), 0), Err(ListError::Inconsistent(bad)) if bad == id(2));
        assert_matches!(list.swap_remove(id(1), 1), Err(ListError::Inconsistent(bad)) if bad == id(1));
        assert_eq!(*list, before);
        Ok(())
    }

    #[test]
    fn a_full_list_grows_by_a_quarter_or_to_what_it_needs() -> Result<(), ListError> {
        let mut lists = one_list();
        let capacity = |lists: &Lists<u32>| {
            lists
                .get(LIST)
                .map(|list| (list.ids.capacity(), list.units.capacity()))
        };

        // An empty list takes exactly what it needs.
        lists.reserve([(LIST, 8)])?;
        assert_eq!(capacity(&lists)?, (8, 16));
        let list = lists.get_mut(LIST)?;
        for i in 0..8 {
            list.push(id(i), &[i, i]);
        }

        // A full list grows by a quarter, and room it already has needs no growth.
        lists.reserve([(LIST, 1)])?;
        assert_eq!(capacity(&lists)?, (10, 20));
        lists.reserve([(LIST, 2)])?;
        assert_eq!(capacity(&lists)?, (10, 20));

        // A list that needs more than a quarter grows to exactly what it needs.
        lists.reserve([(LIST, 5)])?;
        assert_eq!(capacity(&lists)?, (13, 26));
        Ok(())
    }

    #[test]
    fn an_impossible_reservation_is_an_error() {
        let mut lists = one_list();
        assert_matches!(
            lists.reserve([(LIST, usize::MAX / 2)]),
            Err(ListError::Reserve(_))
        );
        assert!(lists.reserve([(LIST, 4)]).is_ok());
    }
}
