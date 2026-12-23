/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Posting lists that keep each list's encoded rows together, in member order.

mod list;
mod plain;

use std::{
    collections::{BTreeSet, HashMap},
    num::NonZeroUsize,
};

use diskann::{HasId, Id};
use diskann_utils::views::rowmajor::Matrix;

use super::{format::Format, ListError, Moves, Postings, RoutedBatch};
use crate::{clustering::DimensionMismatch, ListId};
use list::{List, Lists};

/// [`Postings`] that keep each list's encoded rows together, in member order. Points are
/// identified by `I`.
///
/// Removing a point moves its list's last member into its place. Moving a point copies its
/// encoded row without decoding it. Every call checks its input, encodes new rows, and reserves
/// room before its first change, so committing a call neither fails nor allocates.
#[derive(Debug)]
#[cfg_attr(test, derive(Clone, PartialEq))]
pub struct Packed<F: Format, I: Id = u32> {
    format: F,
    lists: Lists<F::Unit, I>,
    locations: HashMap<I, Location>,
}

/// Where a live point is: its list, and its offset among the list's members.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Location {
    list: ListId,
    offset: usize,
}

impl<F: Format, I: Id> Packed<F, I> {
    /// Construct an empty [`Packed`] that stores rows encoded by `format`.
    pub fn new(format: F) -> Self {
        Self {
            format,
            lists: Lists::default(),
            locations: HashMap::new(),
        }
    }

    /// Append `id` and its encoded `row` to `list`, which has room for them, and record where
    /// `id` is.
    fn attach(&mut self, id: I, list: ListId, row: &[F::Unit]) -> Result<(), ListError<I>> {
        let offset = self.lists.get_mut(list)?.push(id, row);
        // Unlike `insert`, the entry API never reserves room to overwrite a moving point.
        self.locations
            .entry(id)
            .insert_entry(Location { list, offset });
        Ok(())
    }

    /// Remove `id` and its row from `at`, and record where the member that fills the gap now
    /// is. The caller forgets or overwrites `id`'s own location.
    fn detach(&mut self, id: I, at: Location) -> Result<(), ListError<I>> {
        if let Some(moved) = self.lists.get_mut(at.list)?.swap_remove(id, at.offset)? {
            self.locations
                .get_mut(&moved)
                .ok_or(ListError::Inconsistent(moved))?
                .offset = at.offset;
        }
        Ok(())
    }
}

impl<F: Format, I: Id> HasId for Packed<F, I> {
    type Id = I;
}

impl<F: Format, I: Id> Postings for Packed<F, I> {
    type Element = F::Element;

    fn dim(&self) -> NonZeroUsize {
        self.format.logical_dim()
    }

    fn is_empty(&self) -> bool {
        self.lists.is_empty()
    }

    fn members(&self, list: ListId) -> Option<&[I]> {
        self.lists.get(list).ok().map(List::ids)
    }

    fn list_of(&self, id: I) -> Option<ListId> {
        self.locations.get(&id).map(|at| at.list)
    }

    fn create_list(&mut self, list: ListId) -> Result<(), ListError<I>> {
        self.lists.insert(list, self.format.width())
    }

    fn retire_list(&mut self, list: ListId) -> Result<(), ListError<I>> {
        self.lists.remove_empty(list)
    }

    fn insert(&mut self, batch: &RoutedBatch<'_, I, F::Element>) -> Result<(), ListError<I>> {
        let rows = batch.rows();
        DimensionMismatch::check(self.dim().get(), rows.ncols())?;
        if let Some((id, _)) = batch
            .routes()
            .find(|(id, _)| self.locations.contains_key(id))
        {
            return Err(ListError::PointAlreadyPresent(id));
        }
        self.lists.reserve(batch.arrivals_by_list())?;
        self.locations.try_reserve(rows.nrows())?;

        // Encode every row before the first change, so a row the format rejects changes nothing.
        let width = self.format.width().get();
        let mut encoded = Vec::new();
        encoded.try_reserve_exact(rows.nrows().saturating_mul(width))?;
        encoded.resize(rows.nrows() * width, F::Unit::default());

        for (row, out) in rows.rows().zip(encoded.chunks_exact_mut(width)) {
            self.format
                .write_row(row, out)
                .map_err(ListError::storage)?;
        }

        for ((id, list), row) in batch.routes().zip(encoded.chunks_exact(width)) {
            self.attach(id, list, row)?;
        }
        Ok(())
    }

    fn reassign(&mut self, moves: &Moves<I>) -> Result<(), ListError<I>> {
        if let Some((id, _)) = moves
            .routes()
            .find(|(id, _)| !self.locations.contains_key(id))
        {
            return Err(ListError::UnknownPoint(id));
        }
        self.lists.reserve(moves.arrivals_by_list())?;

        // Each move copies its encoded row, unchanged, through this buffer.
        let mut row = vec![F::Unit::default(); self.format.width().get()];
        for (id, to) in moves.routes() {
            // An earlier move may have changed the point's offset, so look it up now.
            let from = *self.locations.get(&id).ok_or(ListError::UnknownPoint(id))?;
            if from.list != to {
                let source = self.lists.get(from.list)?.as_matrix()?;
                let stored = source.get_row(from.offset);
                row.copy_from_slice(stored.ok_or(ListError::Inconsistent(id))?);
                self.detach(id, from)?;
                self.attach(id, to, &row)?;
            }
        }
        Ok(())
    }

    fn delete(&mut self, ids: &[I]) -> Result<Vec<ListId>, ListError<I>> {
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
    use diskann_utils::views::rowmajor;

    use super::*;
    use crate::lists::{format::sealed::Sealed, MovesTo};

    const LIST: ListId = ListId::new(5);
    const OTHER: ListId = ListId::new(7);

    /// Writes a scalar's bytes before rejecting NaN. Encoded width differs from dimension.
    #[derive(Debug, Clone, PartialEq)]
    struct RejectNan;

    #[derive(Debug, PartialEq, thiserror::Error)]
    #[error("row contains NaN")]
    struct NanRow;

    impl Sealed for RejectNan {}

    impl Format for RejectNan {
        type Element = f32;
        type Unit = u8;
        type Error = NanRow;

        fn logical_dim(&self) -> NonZeroUsize {
            NonZeroUsize::MIN
        }

        fn width(&self) -> NonZeroUsize {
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
        lists: &mut Packed<RejectNan>,
        points: &[u32],
        values: &[f32],
        destinations: &[ListId],
    ) -> Result<(), ListError<u32>> {
        let batch =
            RoutedBatch::try_new(points, rowmajor::Ref::column_vector(values), destinations)
                .unwrap();
        lists.insert(&batch)
    }

    #[test]
    fn a_rejected_row_changes_nothing_and_keeps_its_cause() -> Result<(), ListError<u32>> {
        let mut lists = Packed::new(RejectNan);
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
        assert_eq!(lists.members(LIST), Some([1, 2].as_slice()));
        Ok(())
    }

    #[test]
    fn rows_follow_points_that_earlier_moves_displaced() -> Result<(), ListError<u32>> {
        let mut lists = Packed::new(RejectNan);
        lists.create_list(LIST)?;
        lists.create_list(OTHER)?;
        insert_column(
            &mut lists,
            &[10, 11, 12, 13],
            &[1.0, 2.0, 3.0, 4.0],
            &[LIST; 4],
        )?;
        insert_column(&mut lists, &[20, 21], &[5.0, 6.0], &[OTHER; 2])?;
        lists.reassign(
            &Moves::try_new(vec![
                MovesTo {
                    to: OTHER,
                    points: vec![10, 13],
                },
                MovesTo {
                    to: LIST,
                    points: vec![20],
                },
                MovesTo {
                    to: OTHER,
                    points: vec![11],
                },
            ])
            .unwrap(),
        )?;
        // Moving 10 first displaces 13, the last member, which then moves too.
        for (list, expected) in [
            (LIST, vec![(12, 3.0_f32), (20, 5.0)]),
            (OTHER, vec![(10, 1.0), (11, 2.0), (13, 4.0), (21, 6.0)]),
        ] {
            let stored = lists.lists.get(list)?;
            let mut rows: Vec<_> = std::iter::zip(stored.ids(), stored.as_matrix()?.rows())
                .map(|(&id, row)| (id, row.to_vec()))
                .collect();
            rows.sort_unstable();
            let expected: Vec<_> = expected
                .into_iter()
                .map(|(id, value)| (id, value.to_le_bytes().to_vec()))
                .collect();
            assert_eq!(rows, expected, "{list:?}");
        }
        Ok(())
    }

    #[test]
    fn broken_bookkeeping_is_reported_instead_of_panicking() -> Result<(), ListError<u32>> {
        let id = 42;
        let corrupted = || -> Result<_, ListError<u32>> {
            let mut lists = Packed::new(RejectNan);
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
        let moves = Moves::try_new(vec![MovesTo {
            to: OTHER,
            points: vec![id],
        }])
        .unwrap();
        assert_matches!(corrupted()?.reassign(&moves), Err(ListError::Inconsistent(bad)) if bad == id);
        Ok(())
    }
}
