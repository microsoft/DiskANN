/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Posting lists that keep each list's encoded rows together, in member order.

mod list;
mod plain;

use std::{
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
    num::NonZeroUsize,
};

use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};

use super::{format::RowFormat, ListError, MovesTo, PostingLists, RoutedInsert};
use crate::{ListId, PointId};
use list::{List, Lists};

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
    lists: Lists<F::Unit>,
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
            lists: Lists::default(),
            locations: HashMap::new(),
        }
    }

    /// Append `id` and its encoded `row` to `list`, which has room for them, and record where
    /// `id` is.
    fn attach(&mut self, id: PointId, list: ListId, row: &[F::Unit]) -> Result<(), ListError> {
        let offset = self.lists.get_mut(list)?.push(id, row);
        // Unlike `insert`, the entry API never reserves room to overwrite a moving point.
        self.locations
            .entry(id)
            .insert_entry(Location { list, offset });
        Ok(())
    }

    /// Remove `id` and its row from `at`, and record where the member that fills the gap now
    /// is. The caller forgets or overwrites `id`'s own location.
    fn detach(&mut self, id: PointId, at: Location) -> Result<(), ListError> {
        if let Some(moved) = self.lists.get_mut(at.list)?.swap_remove(id, at.offset)? {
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
        self.lists.get(list).ok().map(List::ids)
    }

    fn list_of(&self, id: PointId) -> Option<ListId> {
        self.locations.get(&id).map(|at| at.list)
    }

    fn create_list(&mut self, list: ListId) -> Result<(), ListError> {
        self.lists.insert(list, self.format.encoded_width())
    }

    fn retire_empty_list(&mut self, list: ListId) -> Result<(), ListError> {
        self.lists.remove_empty(list)
    }

    fn insert(&mut self, batch: RoutedInsert<'_, F::Element>) -> Result<Vec<ListId>, ListError> {
        let rows = batch.rows();
        let dim = self.dim().get();
        if rows.ncols() != dim {
            return Err(ListError::DimensionMismatch {
                expected: dim,
                actual: rows.ncols(),
            });
        }
        let mut seen = HashSet::with_capacity(rows.nrows());
        let mut arrivals = BTreeMap::new();
        for (id, to) in batch.routes() {
            if self.locations.contains_key(&id) {
                return Err(ListError::PointAlreadyPresent(id));
            }
            if !seen.insert(id) {
                return Err(ListError::RepeatedPoint(id));
            }
            *arrivals.entry(to).or_default() += 1;
        }
        self.lists.reserve(&arrivals)?;
        self.locations.try_reserve(rows.nrows())?;

        // Encode every row before the first change, so a row the format rejects changes nothing.
        let width = self.format.encoded_width().get();
        let mut encoded =
            rowmajor::Owned::try_from_element(rows.nrows(), width, F::Unit::default())?;

        for (row, out) in rows.rows().zip(encoded.rows_mut()) {
            self.format
                .write_row(row, out)
                .map_err(ListError::storage)?;
        }

        for ((id, list), row) in batch.routes().zip(encoded.rows()) {
            self.attach(id, list, row)?;
        }
        Ok(arrivals.into_keys().collect())
    }

    fn reassign(&mut self, groups: &[MovesTo]) -> Result<(), ListError> {
        let mut seen = HashSet::new();
        let mut arrivals = BTreeMap::new();
        for group in groups {
            for &id in &group.points {
                if !seen.insert(id) {
                    return Err(ListError::RepeatedPoint(id));
                }
                let at = self.locations.get(&id).ok_or(ListError::UnknownPoint(id))?;
                if at.list != group.to {
                    *arrivals.entry(group.to).or_default() += 1;
                }
            }
        }
        self.lists.reserve(&arrivals)?;

        // Each move copies its encoded row, unchanged, through this buffer.
        let mut row = vec![F::Unit::default(); self.format.encoded_width().get()];
        for group in groups {
            for &id in &group.points {
                // An earlier move may have changed the point's offset, so look it up now.
                let from = *self.locations.get(&id).ok_or(ListError::UnknownPoint(id))?;
                if from.list != group.to {
                    let source = self.lists.get(from.list)?.as_matrix()?;
                    let stored = source.get_row(from.offset);
                    row.copy_from_slice(stored.ok_or(ListError::Inconsistent(id))?);
                    self.detach(id, from)?;
                    self.attach(id, group.to, &row)?;
                }
            }
        }
        Ok(())
    }

    fn delete(&mut self, ids: &[PointId]) -> Result<Vec<ListId>, ListError> {
        let mut touched = BTreeSet::new();
        for &id in ids {
            let at = self.locations.get(&id).ok_or(ListError::UnknownPoint(id))?;
            touched.insert(at.list);
        }
        for &id in ids {
            // A repeated ID was deleted by its first occurrence.
            if let Some(at) = self.locations.remove(&id) {
                self.detach(id, at)?;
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
    const OTHER: ListId = ListId::new(7);

    fn ids(values: &[u32]) -> Vec<PointId> {
        values.iter().copied().map(PointId::new).collect()
    }

    /// Writes a scalar's bytes before rejecting NaN. Encoded width differs from dimension.
    #[derive(Debug, Clone, PartialEq)]
    struct RejectNan;

    #[derive(Debug, PartialEq, thiserror::Error)]
    #[error("row contains NaN")]
    struct NanRow;

    impl Sealed for RejectNan {}

    impl RowFormat for RejectNan {
        type Element = f32;
        type Unit = u8;
        type Error = NanRow;

        fn logical_dim(&self) -> NonZeroUsize {
            NonZeroUsize::MIN
        }

        fn encoded_width(&self) -> NonZeroUsize {
            NonZeroUsize::new(size_of::<f32>()).unwrap()
        }

        fn write_row(&self, row: &[f32], encoded: &mut [u8]) -> Result<(), NanRow> {
            let value = row[0];
            encoded.copy_from_slice(&value.to_le_bytes());
            if value.is_nan() {
                Err(NanRow)
            } else {
                Ok(())
            }
        }
    }

    fn insert_column(
        lists: &mut PackedLists<RejectNan>,
        points: &[u32],
        values: &[f32],
        destinations: &[ListId],
    ) -> Result<Vec<ListId>, ListError> {
        let points = ids(points);
        let batch =
            RoutedInsert::try_new(&points, rowmajor::Ref::column_vector(values), destinations)?;
        lists.insert(batch)
    }

    #[test]
    fn a_rejected_row_changes_nothing_and_keeps_its_cause() -> Result<(), ListError> {
        let mut lists = PackedLists::new(RejectNan);
        lists.create_list(LIST)?;
        insert_column(&mut lists, &[1], &[1.0], &[LIST])?;
        let before = lists.clone();

        // The last row is rejected after the first was encoded.
        let err = insert_column(&mut lists, &[2, 3], &[2.0, f32::NAN], &[LIST; 2]).unwrap_err();
        assert_eq!(lists, before);
        assert_matches!(&err, ListError::Storage(source) if source.downcast_ref() == Some(&NanRow));
        assert_eq!(ANNError::from(err).downcast_ref(), Some(&NanRow));

        // A retry without the rejected row succeeds.
        insert_column(&mut lists, &[2], &[2.0], &[LIST])?;
        assert_eq!(lists.members(LIST), Some(ids(&[1, 2]).as_slice()));
        Ok(())
    }

    #[test]
    fn moves_apply_in_group_and_point_order() -> Result<(), ListError> {
        let mut lists = PackedLists::new(RejectNan);
        lists.create_list(LIST)?;
        lists.create_list(OTHER)?;
        insert_column(
            &mut lists,
            &[10, 11, 12, 13],
            &[1.0, 2.0, 3.0, 4.0],
            &[LIST; 4],
        )?;
        insert_column(&mut lists, &[20, 21], &[5.0, 6.0], &[OTHER; 2])?;
        lists.reassign(&[
            MovesTo {
                to: OTHER,
                points: ids(&[10, 13]),
            },
            MovesTo {
                to: LIST,
                points: ids(&[20]),
            },
            MovesTo {
                to: OTHER,
                points: ids(&[11]),
            },
        ])?;
        // 13 first fills 10's slot in LIST, then fills 20's slot in OTHER.
        assert_eq!(
            lists.members(OTHER),
            Some(ids(&[13, 21, 10, 11]).as_slice())
        );
        let expected = [4.0_f32, 6.0, 1.0, 2.0].map(f32::to_le_bytes);
        assert_eq!(
            lists.lists.get(OTHER)?.as_matrix()?.as_slice(),
            expected.as_flattened()
        );
        Ok(())
    }

    #[test]
    fn broken_bookkeeping_is_reported_instead_of_panicking() -> Result<(), ListError> {
        let id = PointId::new(42);
        let corrupted = || -> Result<_, ListError> {
            let mut lists = PackedLists::new(RejectNan);
            lists.create_list(LIST)?;
            lists.create_list(OTHER)?;
            insert_column(&mut lists, &[42], &[1.0], &[LIST])?;
            // Point the location past the end of its list.
            lists.locations.insert(
                id,
                Location {
                    list: LIST,
                    offset: 99,
                },
            );
            Ok(lists)
        };

        assert_matches!(corrupted()?.delete(&[id]), Err(ListError::Inconsistent(bad)) if bad == id);
        let moves = [MovesTo {
            to: OTHER,
            points: vec![id],
        }];
        assert_matches!(corrupted()?.reassign(&moves), Err(ListError::Inconsistent(bad)) if bad == id);
        Ok(())
    }
}
