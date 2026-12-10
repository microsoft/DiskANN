/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! One posting list: its members, and their encoded rows in the same order.

use std::{collections::TryReserveError, num::NonZeroUsize};

use diskann_utils::views::rowmajor;

use crate::{lists::ListError, PointId};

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
    /// An empty list of rows that are `width` units wide.
    pub(super) fn new(width: NonZeroUsize) -> Self {
        Self {
            ids: Vec::new(),
            units: Vec::new(),
            width,
        }
    }

    pub(super) fn ids(&self) -> &[PointId] {
        &self.ids
    }

    /// Borrow the packed units as one matrix, with one encoded row per member.
    pub(super) fn as_matrix(&self) -> Result<rowmajor::Ref<'_, U>, ListError> {
        rowmajor::Ref::try_from_data(&self.units, self.ids.len(), self.width.get())
            .map_err(|err| ListError::storage(err.as_static()))
    }

    pub(super) fn row(&self, offset: usize) -> Option<&[U]> {
        self.units.chunks_exact(self.width.get()).nth(offset)
    }

    /// Make room for `count` more members, so that pushing them does not allocate.
    pub(super) fn try_reserve(&mut self, count: usize) -> Result<(), TryReserveError> {
        self.ids.try_reserve(count)?;
        self.units
            .try_reserve(count.saturating_mul(self.width.get()))
    }

    /// Append `id` with its encoded `row`, and return its offset.
    ///
    /// # Errors
    /// `row` is not one row wide, which breaks the caller's bookkeeping.
    pub(super) fn push(&mut self, id: PointId, row: &[U]) -> Result<usize, ListError> {
        if row.len() != self.width.get() {
            return Err(ListError::Inconsistent(id));
        }
        self.ids.push(id);
        self.units.extend_from_slice(row);
        Ok(self.ids.len() - 1)
    }

    /// Remove `id` from `offset` by moving the last member and its row into its place, and
    /// return the member that moved, if any.
    ///
    /// # Errors
    /// `id` is not at `offset`, which breaks the caller's bookkeeping.
    pub(super) fn swap_remove(
        &mut self,
        id: PointId,
        offset: usize,
    ) -> Result<Option<PointId>, ListError> {
        if self.ids.get(offset) != Some(&id) {
            return Err(ListError::Inconsistent(id));
        }
        let width = self.width.get();
        let last = self.ids.len() - 1;
        self.ids.swap_remove(offset);
        self.units
            .copy_within(last * width..(last + 1) * width, offset * width);
        self.units.truncate(last * width);
        Ok(self.ids.get(offset).copied())
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use diskann_utils::views::rowmajor::Matrix;

    use super::*;

    fn id(value: u32) -> PointId {
        PointId::new(value)
    }

    #[test]
    fn rows_stay_with_their_members() -> Result<(), ListError> {
        let mut list = List::new(NonZeroUsize::new(2).unwrap());
        assert_eq!(list.push(id(1), &[10, 11])?, 0);
        assert_eq!(list.push(id(2), &[20, 21])?, 1);
        assert_eq!(list.push(id(3), &[30, 31])?, 2);

        // The last member and its row take the place of a removed member.
        assert_eq!(list.swap_remove(id(1), 0)?, Some(id(3)));
        assert_eq!(list.ids(), [id(3), id(2)]);
        let rows = list.as_matrix()?;
        assert_eq!(rows.as_slice().as_ptr(), list.units.as_ptr());
        assert_eq!(rows.rows().collect::<Vec<_>>(), [[30, 31], [20, 21]]);
        assert_eq!(list.row(1), Some([20, 21].as_slice()));

        // Removing the last member moves nothing.
        assert_eq!(list.swap_remove(id(2), 1)?, None);
        assert_eq!(list.swap_remove(id(3), 0)?, None);
        assert!(list.ids().is_empty() && list.as_matrix()?.nrows() == 0);
        Ok(())
    }

    #[test]
    fn broken_bookkeeping_is_reported_instead_of_panicking() {
        let mut list = List::new(NonZeroUsize::MIN);
        list.push(id(1), &[10]).unwrap();
        let before = list.clone();

        assert_matches!(list.swap_remove(id(2), 0), Err(ListError::Inconsistent(bad)) if bad == id(2));
        assert_matches!(list.swap_remove(id(1), 1), Err(ListError::Inconsistent(bad)) if bad == id(1));
        assert_matches!(list.push(id(3), &[30, 31]), Err(ListError::Inconsistent(bad)) if bad == id(3));
        assert_eq!(list, before);
    }

    #[test]
    fn an_impossible_reservation_is_an_error() {
        let mut list = List::<u32>::new(NonZeroUsize::new(2).unwrap());
        assert!(list.try_reserve(usize::MAX / 2).is_err());
        assert!(list.try_reserve(4).is_ok());
    }
}
