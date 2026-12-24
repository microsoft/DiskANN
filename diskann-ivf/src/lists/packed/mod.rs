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

use diskann::{ANNError, ANNResult, HasId, Id};
use diskann_utils::views::rowmajor::Matrix;

use super::{format::Format, Moves, Postings, RoutedBatch};
use crate::ListId;
use list::{List, Lists};

/// Posting lists for an [`IVFIndex`](crate::IVFIndex) that keep each list's encoded rows together,
/// in member order. Points are identified by `I`.
///
/// Removing a point moves its list's last member into its place. Moving a point copies its
/// encoded row without decoding it. Every call encodes new rows and reserves room before its first
/// change, so committing a call neither fails nor allocates. A call that takes points out of a list
/// then gives back the list's excess room.
#[derive(Debug)]
#[cfg_attr(test, derive(Clone, PartialEq))]
pub struct Packed<F: Format, I: Id = u32> {
    /// Encodes the input rows.
    format: F,
    /// The members and encoded rows of each live list.
    lists: Lists<F::Unit, I>,
    /// Where each live point is.
    locations: HashMap<I, Location>,
}

/// Where a live point is: its list, and its offset among the list's members.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Location {
    /// The list that holds the point.
    list: ListId,
    /// The point's offset among the list's members.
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

    /// Append `id` and its encoded `row` to `list`, and record where `id` is.
    ///
    /// # Preconditions
    ///
    /// Space for the point must be reserved. Otherwise, this may allocate.
    ///
    /// # Panics
    ///
    /// Panics if `list` is not live.
    fn attach(&mut self, id: I, list: ListId, row: &[F::Unit]) {
        let offset = self.lists.live_mut(list).push(id, row);

        // Unlike `insert`, the entry API never reserves room to overwrite a moving point.
        self.locations
            .entry(id)
            .insert_entry(Location { list, offset });
    }

    /// Remove `id` and its row from `at`, and record where the member that fills the gap now
    /// is. The caller forgets or overwrites `id`'s own location.
    ///
    /// # Panics
    ///
    /// Panics if `id` is not at `at`.
    fn detach(&mut self, id: I, at: Location) {
        if let Some(moved) = self.lists.live_mut(at.list).swap_remove(id, at.offset) {
            self.locations.entry(moved).insert_entry(at);
        }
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
        self.lists.get(list).map(List::ids)
    }

    fn list_of(&self, id: I) -> Option<ListId> {
        self.locations.get(&id).map(|at| at.list)
    }

    fn create_list(&mut self, list: ListId) -> ANNResult<()> {
        self.lists.insert(list, self.format.width())?;
        Ok(())
    }

    fn retire_list(&mut self, list: ListId) -> ANNResult<()> {
        self.lists.remove_empty(list);
        Ok(())
    }

    fn insert(&mut self, batch: &RoutedBatch<'_, I, F::Element>) -> ANNResult<()> {
        let rows = batch.rows();
        assert_eq!(
            rows.ncols(),
            self.dim().get(),
            "rows must be as wide as the format's"
        );

        self.lists.reserve(batch.arrivals_by_list())?;
        self.locations.try_reserve(rows.nrows())?;

        // Encode every row before the first change, so a row the format rejects changes nothing.
        let width = self.format.width().get();
        let mut encoded = Vec::new();
        encoded.try_reserve_exact(rows.nrows().saturating_mul(width))?;
        encoded.resize(rows.nrows() * width, F::Unit::default());

        for (row, out) in rows.rows().zip(encoded.chunks_exact_mut(width)) {
            self.format.write_row(row, out).map_err(ANNError::new)?;
        }

        for ((id, list), row) in batch.routes().zip(encoded.chunks_exact(width)) {
            debug_assert!(!self.locations.contains_key(&id), "{id} is already live");
            self.attach(id, list, row);
        }
        Ok(())
    }

    fn reassign(&mut self, moves: &Moves<I>) -> ANNResult<()> {
        self.lists.reserve(moves.arrivals_by_list())?;

        let mut left = BTreeSet::new();
        // Each move copies its encoded row, unchanged, through this buffer.
        let mut row = vec![F::Unit::default(); self.format.width().get()];
        for (id, to) in moves.routes() {
            // An earlier move may have changed the point's offset, so look it up now.
            let from = self.locations[&id];
            if from.list != to {
                row.copy_from_slice(self.lists.live(from.list).row(from.offset));
                self.detach(id, from);
                self.attach(id, to, &row);
                left.insert(from.list);
            }
        }
        self.lists.trim(left);
        Ok(())
    }

    fn delete(&mut self, ids: &[I]) -> ANNResult<Vec<ListId>> {
        debug_assert!(
            ids.iter().all(|id| self.locations.contains_key(id)),
            "every deleted point must be live"
        );
        let mut touched = BTreeSet::new();
        for &id in ids {
            // A repeated ID was deleted by its first occurrence.
            if let Some(at) = self.locations.remove(&id) {
                touched.insert(at.list);
                self.detach(id, at);
            }
        }
        self.lists.trim(touched.iter().copied());
        // This rehashes only if a smaller table has room for twice the points.
        self.locations.shrink_to(2 * self.locations.len());
        Ok(touched.into_iter().collect())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::TryReserveError;

    use diskann_utils::views::rowmajor;

    use super::*;
    use crate::{
        lists::{MovesTo, Plain},
        test::alloc::{failing, LARGE},
    };

    const LIST: ListId = ListId::new(5);
    const OTHER: ListId = ListId::new(7);

    /// Writes a scalar's bytes before rejecting NaN. Encoded width differs from dimension.
    #[derive(Debug, Clone, PartialEq)]
    struct RejectNan;

    #[derive(Debug, PartialEq, thiserror::Error)]
    #[error("row contains NaN")]
    struct NanRow;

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
    ) -> ANNResult<()> {
        let rows = rowmajor::Ref::column_vector(values);
        lists.insert(&RoutedBatch::new(points, rows, destinations))
    }

    #[test]
    fn a_rejected_row_changes_nothing_and_keeps_its_cause() -> ANNResult<()> {
        let mut lists = Packed::new(RejectNan);
        lists.create_list(LIST)?;
        insert_column(&mut lists, &[1], &[1.0], &[LIST])?;
        let before = lists.clone();

        // The last row is rejected after the first was encoded.
        let err = insert_column(&mut lists, &[2, 3], &[2.0, f32::NAN], &[LIST; 2]).unwrap_err();
        assert_eq!(lists, before);
        assert_eq!(err.downcast_ref(), Some(&NanRow));

        // A retry without the rejected row succeeds.
        insert_column(&mut lists, &[2], &[2.0], &[LIST])?;
        assert_eq!(lists.members(LIST), Some([1, 2].as_slice()));
        Ok(())
    }

    #[test]
    fn rows_follow_points_that_earlier_moves_displaced() -> ANNResult<()> {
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
        lists.reassign(&Moves::new(vec![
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
        ]))?;
        // Moving 10 first displaces 13, the last member, which then moves too.
        for (list, expected) in [
            (LIST, vec![(12, 3.0_f32), (20, 5.0)]),
            (OTHER, vec![(10, 1.0), (11, 2.0), (13, 4.0), (21, 6.0)]),
        ] {
            let stored = lists.lists.live(list);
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
    fn a_batch_that_does_not_fit_is_not_inserted() {
        let row = vec![1.0f32; LARGE];
        let rows = rowmajor::Ref::row_vector(&row);
        let batch = RoutedBatch::new(&[7u32], rows, &[LIST]);

        // One large allocation holds the list's rows, and another the encoded batch.
        for n in 0..2 {
            let mut lists = Packed::new(Plain::<f32>::new(NonZeroUsize::new(LARGE).unwrap()));
            lists.create_list(LIST).unwrap();

            let (result, failed) = failing(n, || lists.insert(&batch));
            assert!(failed, "large allocation {n}");
            let err = result.unwrap_err();
            assert!(
                err.downcast_ref::<TryReserveError>().is_some(),
                "large allocation {n}: {err}"
            );
            assert_eq!(lists.members(LIST), Some([].as_slice()));

            lists.insert(&batch).unwrap();
            assert_eq!(lists.members(LIST), Some([7].as_slice()));
        }
    }

    #[test]
    fn a_list_that_cannot_be_trimmed_keeps_its_room() {
        let rows = vec![1.0f32; 4 * LARGE];
        let rows = rowmajor::Ref::try_from_data(&rows, 4, LARGE).unwrap();
        let mut lists = Packed::new(Plain::<f32>::new(NonZeroUsize::new(LARGE).unwrap()));
        lists.create_list(LIST).unwrap();
        lists.create_list(OTHER).unwrap();
        lists
            .insert(&RoutedBatch::new(&[1u32, 2, 3, 4], rows, &[LIST; 4]))
            .unwrap();

        // The first large allocations make room in the destination and buffer a row.
        let moves = Moves::new(vec![MovesTo {
            to: OTHER,
            points: vec![1, 2],
        }]);
        let (result, failed) = failing(2, || lists.reassign(&moves));
        assert!(failed, "the move should trim the list that the points left");
        result.unwrap();
        assert_eq!(lists.members(LIST), Some([4, 3].as_slice()));

        let (result, failed) = failing(0, || lists.delete(&[3]));
        assert!(failed, "the delete should trim the list");
        assert_eq!(result.unwrap(), [LIST]);
        assert_eq!(lists.members(LIST), Some([4].as_slice()));
    }

    #[test]
    fn deletes_shrink_the_location_table() {
        let ids: Vec<u32> = (0..1000).collect();
        let mut lists = Packed::new(RejectNan);
        lists.create_list(LIST).unwrap();
        insert_column(&mut lists, &ids, &[1.0; 1000], &[LIST; 1000]).unwrap();

        lists.delete(&ids[100..]).unwrap();
        let small = HashMap::<u32, Location>::with_capacity(200).capacity();
        assert!(lists.locations.capacity() <= small);
    }
}
