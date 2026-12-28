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
    use diskann_utils::views::rowmajor;

    use super::*;
    use crate::{
        lists::Plain,
        test::{
            alloc::{failing, runs_out, LARGE},
            moves, rows, size, with_lists,
        },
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
            size(1)
        }

        fn width(&self) -> NonZeroUsize {
            size(size_of::<f32>())
        }

        fn write_row(&self, row: &[f32], encoded: &mut [u8]) -> Result<(), NanRow> {
            encoded.copy_from_slice(&row[0].to_le_bytes());
            if row[0].is_nan() {
                Err(NanRow)
            } else {
                Ok(())
            }
        }
    }

    /// Insert each ID with its scalar into the list `to`.
    fn insert(lists: &mut Packed<RejectNan>, to: ListId, points: &[(u32, f32)]) -> ANNResult<()> {
        let (ids, values): (Vec<_>, Vec<_>) = points.iter().copied().unzip();
        let rows = rowmajor::Ref::column_vector(&values);
        lists.insert(&RoutedBatch::new(&ids, rows, &vec![to; ids.len()]))
    }

    /// The members of `list` and their scalars, in ID order.
    fn stored(lists: &Packed<RejectNan>, list: ListId) -> Vec<(u32, f32)> {
        let list = lists.lists.live(list);
        let scalar = |offset| f32::from_le_bytes(list.row(offset).try_into().unwrap());
        let ids = list.ids().iter().enumerate();
        let mut points: Vec<_> = ids.map(|(offset, &id)| (id, scalar(offset))).collect();
        points.sort_unstable_by_key(|&(id, _)| id);
        points
    }

    /// `LIST`, holding points `ids`, and `OTHER`, with rows of `LARGE` coordinates.
    fn large(ids: &[u32]) -> Packed<Plain<f32>> {
        let mut lists = with_lists(Packed::new(Plain::new(size(LARGE))), &[LIST, OTHER]);
        let data = vec![1.0; ids.len() * LARGE];
        let to = vec![LIST; ids.len()];
        let batch = RoutedBatch::new(ids, rows(&data, LARGE), &to);
        lists.insert(&batch).unwrap();
        lists
    }

    #[test]
    fn a_rejected_row_changes_nothing_and_keeps_its_cause() {
        let mut lists = with_lists(Packed::new(RejectNan), &[LIST]);
        insert(&mut lists, LIST, &[(1, 1.0)]).unwrap();
        let before = lists.clone();

        // The last row is rejected after the first was encoded.
        let err = insert(&mut lists, LIST, &[(2, 2.0), (3, f32::NAN)]).unwrap_err();
        assert_eq!(lists, before);
        assert_eq!(err.downcast_ref(), Some(&NanRow));

        // A retry without the rejected row succeeds.
        insert(&mut lists, LIST, &[(2, 2.0)]).unwrap();
        assert_eq!(stored(&lists, LIST), [(1, 1.0), (2, 2.0)]);
    }

    #[test]
    fn rows_follow_points_that_earlier_moves_displaced() {
        let mut lists = with_lists(Packed::new(RejectNan), &[LIST, OTHER]);
        insert(
            &mut lists,
            LIST,
            &[(10, 1.0), (11, 2.0), (12, 3.0), (13, 4.0)],
        )
        .unwrap();
        insert(&mut lists, OTHER, &[(20, 5.0), (21, 6.0)]).unwrap();

        // Moving 10 first displaces 13, the last member, which then moves too.
        let moves = moves(&[(OTHER, &[10, 13]), (LIST, &[20]), (OTHER, &[11])]);
        lists.reassign(&moves).unwrap();
        assert_eq!(stored(&lists, LIST), [(12, 3.0), (20, 5.0)]);
        assert_eq!(
            stored(&lists, OTHER),
            [(10, 1.0), (11, 2.0), (13, 4.0), (21, 6.0)]
        );
    }

    #[test]
    fn a_batch_that_does_not_fit_is_not_inserted() {
        let row = [1.0; LARGE];
        let batch = RoutedBatch::new(&[7], rowmajor::Ref::row_vector(&row), &[LIST]);

        // One large allocation holds the list's rows, and another the encoded batch.
        for n in 0..2 {
            let mut lists = large(&[]);
            runs_out(n, || lists.insert(&batch));
            assert_eq!(lists.members(LIST), Some([].as_slice()));

            lists.insert(&batch).unwrap();
            assert_eq!(lists.members(LIST), Some([7].as_slice()));
        }
    }

    #[test]
    fn a_list_that_cannot_be_trimmed_keeps_its_room() {
        let mut lists = large(&[1, 2, 3, 4]);

        // The first large allocations make room in the destination and buffer a row.
        let moves = moves(&[(OTHER, &[1, 2])]);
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
        let points: Vec<_> = (0..1000).map(|id| (id, 1.0)).collect();
        let mut lists = with_lists(Packed::new(RejectNan), &[LIST]);
        insert(&mut lists, LIST, &points).unwrap();

        lists.delete(&(100..1000).collect::<Vec<_>>()).unwrap();
        let small = HashMap::<u32, Location>::with_capacity(200).capacity();
        assert!(lists.locations.capacity() <= small);
    }
}
