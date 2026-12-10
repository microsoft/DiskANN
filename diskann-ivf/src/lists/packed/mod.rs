/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Posting lists that keep each list's encoded rows together, in member order.

mod list;
mod plain;

use std::{
    collections::{hash_map::Entry, HashMap, HashSet},
    num::NonZeroUsize,
};

use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};

use super::{format::RowFormat, ListError, Move, PostingLists};
use crate::{ListId, PointId};
use list::List;

/// Posting lists that store each member's encoded row with its list, in member order.
///
/// Every live point has a location: its list and its offset among the list's members. Removing
/// a point moves its list's last member, ID and row, into its place, and moving a point copies
/// its encoded row without decoding it. Each call checks everything that can fail, encodes new
/// rows, and reserves room for every change before its first change, so committing a call
/// neither fails nor allocates.
#[derive(Debug)]
#[cfg_attr(test, derive(Clone, PartialEq))]
pub struct PackedLists<F: RowFormat> {
    format: F,
    lists: HashMap<ListId, List<F::Unit>>,
    locations: HashMap<PointId, Location>,
}

/// Where a live point is: its list, and its offset among the list's members.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Location {
    list: ListId,
    offset: usize,
}

impl<F: RowFormat> PackedLists<F> {
    /// No lists, holding rows that `format` encodes.
    pub fn new(format: F) -> Self {
        Self {
            format,
            lists: HashMap::new(),
            locations: HashMap::new(),
        }
    }

    fn list(&self, list: ListId) -> Result<&List<F::Unit>, ListError> {
        self.lists.get(&list).ok_or(ListError::UnknownList(list))
    }

    /// Check that each destination is live, and make room for its arrivals.
    fn reserve_arrivals(
        &mut self,
        destinations: impl IntoIterator<Item = ListId>,
    ) -> Result<(), ListError> {
        let mut arrivals = HashMap::<ListId, usize>::new();
        for list in destinations {
            *arrivals.entry(list).or_default() += 1;
        }
        for (list, count) in arrivals {
            self.lists
                .get_mut(&list)
                .ok_or(ListError::UnknownList(list))?
                .try_reserve(count)?;
        }
        Ok(())
    }

    /// Append `id` and its encoded `row` to `list`, which has room for them, and record where
    /// `id` is.
    fn attach(&mut self, id: PointId, list: ListId, row: &[F::Unit]) -> Result<(), ListError> {
        let offset = self
            .lists
            .get_mut(&list)
            .ok_or(ListError::Inconsistent(id))?
            .push(id, row)?;
        self.locations.insert(id, Location { list, offset });
        Ok(())
    }

    /// Remove `id` and its row from its list; the list's last member takes its place. `id`
    /// keeps its old location until the caller attaches it elsewhere or forgets it, so moving a
    /// point overwrites its location instead of allocating a new one.
    fn detach(&mut self, id: PointId) -> Result<(), ListError> {
        let at = *self.locations.get(&id).ok_or(ListError::Inconsistent(id))?;
        let moved = self
            .lists
            .get_mut(&at.list)
            .ok_or(ListError::Inconsistent(id))?
            .swap_remove(id, at.offset)?;
        if let Some(moved) = moved {
            self.locations
                .get_mut(&moved)
                .ok_or(ListError::Inconsistent(moved))?
                .offset = at.offset;
        }
        Ok(())
    }
}

impl<F: RowFormat> PostingLists for PackedLists<F> {
    type Element = F::Element;

    fn dim(&self) -> NonZeroUsize {
        self.format.logical_dim()
    }

    fn is_empty(&self) -> bool {
        self.lists.is_empty()
    }

    fn members(&self, list: ListId) -> Option<&[PointId]> {
        self.lists.get(&list).map(List::ids)
    }

    fn list_of(&self, id: PointId) -> Option<ListId> {
        self.locations.get(&id).map(|at| at.list)
    }

    fn create_list(&mut self, list: ListId) -> Result<(), ListError> {
        if self.lists.contains_key(&list) {
            return Err(ListError::ListAlreadyExists(list));
        }
        self.lists.try_reserve(1)?;
        self.lists
            .insert(list, List::new(self.format.encoded_width()));
        Ok(())
    }

    fn retire_empty_list(&mut self, list: ListId) -> Result<(), ListError> {
        let Entry::Occupied(entry) = self.lists.entry(list) else {
            return Err(ListError::UnknownList(list));
        };
        let members = entry.get().ids().len();
        if members != 0 {
            return Err(ListError::ListNotEmpty { list, members });
        }
        entry.remove();
        Ok(())
    }

    fn insert(
        &mut self,
        ids: &[PointId],
        rows: rowmajor::Ref<'_, F::Element>,
        destinations: &[ListId],
    ) -> Result<(), ListError> {
        if destinations.len() != ids.len() {
            return Err(ListError::DestinationCountMismatch {
                ids: ids.len(),
                destinations: destinations.len(),
            });
        }
        if rows.nrows() != ids.len() {
            return Err(ListError::RowCountMismatch {
                ids: ids.len(),
                rows: rows.nrows(),
            });
        }
        let dim = self.dim().get();
        if rows.ncols() != dim {
            return Err(ListError::DimensionMismatch {
                expected: dim,
                actual: rows.ncols(),
            });
        }
        let mut seen = HashSet::with_capacity(ids.len());
        for &id in ids {
            if self.locations.contains_key(&id) {
                return Err(ListError::PointAlreadyPresent(id));
            }
            if !seen.insert(id) {
                return Err(ListError::RepeatedPoint(id));
            }
        }
        self.reserve_arrivals(destinations.iter().copied())?;
        self.locations.try_reserve(ids.len())?;

        // Encode every row before the first change, so a row the format rejects changes nothing.
        let width = self.format.encoded_width().get();
        let mut encoded = rowmajor::Owned::try_from_element(ids.len(), width, F::Unit::default())?;
        for (row, out) in rows.rows().zip(encoded.rows_mut()) {
            self.format
                .write_row(row, out)
                .map_err(ListError::storage)?;
        }

        for ((&id, &list), row) in ids.iter().zip(destinations).zip(encoded.rows()) {
            self.attach(id, list, row)?;
        }
        Ok(())
    }

    fn reassign(&mut self, moves: &[Move]) -> Result<(), ListError> {
        let mut seen = HashSet::with_capacity(moves.len());
        let mut arrivals = Vec::new();
        for &Move { id, to } in moves {
            if !seen.insert(id) {
                return Err(ListError::RepeatedPoint(id));
            }
            if self.list_of(id).ok_or(ListError::UnknownPoint(id))? != to {
                arrivals.push(to);
            }
        }
        self.reserve_arrivals(arrivals)?;

        // Each move copies its encoded row, as it is, through this buffer.
        let mut row = vec![F::Unit::default(); self.format.encoded_width().get()];
        for &Move { id, to } in moves {
            // An earlier move in this batch may have shifted `id`, so look it up now.
            let at = *self.locations.get(&id).ok_or(ListError::Inconsistent(id))?;
            if at.list == to {
                continue;
            }
            let source = self
                .lists
                .get(&at.list)
                .and_then(|list| list.row(at.offset));
            row.copy_from_slice(source.ok_or(ListError::Inconsistent(id))?);
            self.detach(id)?;
            self.attach(id, to, &row)?;
        }
        Ok(())
    }

    fn delete(&mut self, ids: &[PointId]) -> Result<Vec<ListId>, ListError> {
        let mut touched = HashSet::new();
        for &id in ids {
            touched.insert(self.list_of(id).ok_or(ListError::UnknownPoint(id))?);
        }

        for &id in ids {
            // A repeated ID was deleted by its first occurrence.
            if self.locations.contains_key(&id) {
                self.detach(id)?;
                self.locations.remove(&id);
            }
        }
        Ok(touched.into_iter().collect())
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use diskann::ANNError;

    use super::*;
    use crate::lists::format::sealed::Sealed;

    const LIST: ListId = ListId::new(5);

    fn ids(values: &[u32]) -> Vec<PointId> {
        values.iter().copied().map(PointId::new).collect()
    }

    /// Writes one-coordinate `f32` rows, then rejects any row containing NaN.
    #[derive(Debug, Clone, PartialEq)]
    struct RejectNan;

    #[derive(Debug, PartialEq, thiserror::Error)]
    #[error("row contains NaN")]
    struct NanRow;

    impl Sealed for RejectNan {}

    impl RowFormat for RejectNan {
        type Element = f32;
        type Unit = f32;
        type Error = NanRow;

        fn logical_dim(&self) -> NonZeroUsize {
            NonZeroUsize::MIN
        }

        fn encoded_width(&self) -> NonZeroUsize {
            NonZeroUsize::MIN
        }

        fn write_row(&self, row: &[f32], encoded: &mut [f32]) -> Result<(), NanRow> {
            encoded.copy_from_slice(row);
            if row.iter().any(|x| x.is_nan()) {
                Err(NanRow)
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn a_rejected_row_changes_nothing_and_keeps_its_cause() -> Result<(), ListError> {
        let mut lists = PackedLists::new(RejectNan);
        lists.create_list(LIST)?;
        lists.insert(&ids(&[1]), rowmajor::Ref::column_vector(&[1.0]), &[LIST])?;
        let before = lists.clone();

        // The last row is rejected after the first was encoded.
        let rows = rowmajor::Ref::column_vector(&[2.0, f32::NAN]);
        let err = lists
            .insert(&ids(&[2, 3]), rows, &[LIST, LIST])
            .unwrap_err();
        assert_eq!(lists, before);
        assert_matches!(&err, ListError::Storage(source) if source.downcast_ref() == Some(&NanRow));
        assert_eq!(ANNError::from(err).downcast_ref(), Some(&NanRow));

        // A retry without the rejected row succeeds.
        lists.insert(&ids(&[2]), rowmajor::Ref::column_vector(&[2.0]), &[LIST])?;
        assert_eq!(lists.members(LIST), Some(ids(&[1, 2]).as_slice()));
        Ok(())
    }

    #[test]
    fn broken_bookkeeping_is_reported_instead_of_panicking() -> Result<(), ListError> {
        let mut lists = PackedLists::new(RejectNan);
        lists.create_list(LIST)?;
        let id = PointId::new(42);
        lists.insert(&[id], rowmajor::Ref::column_vector(&[1.0]), &[LIST])?;

        // Point the location past the end of the list.
        lists.locations.insert(
            id,
            Location {
                list: LIST,
                offset: 99,
            },
        );
        assert_matches!(lists.delete(&[id]), Err(ListError::Inconsistent(bad)) if bad == id);
        Ok(())
    }
}
