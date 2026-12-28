/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Every live centroid in one dense table, searched exhaustively.

use std::{collections::HashMap, num::NonZeroUsize};

use diskann::{ANNError, ANNResult};
use diskann_linalg::Transpose;
use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};
use diskann_vector::{distance::SquaredL2, norm::FastL2NormSquared, Norm, PureDistanceFunction};

use super::{Assign, Change, Router};
use crate::{clustering::Centers, AsF32, ListId, Parallelism};

/// The number of rows that [`Flat::assign_batch`] routes at a time, which is also the unit of
/// parallel work in [`Flat::assign`](Assign::assign).
///
/// Large enough to reuse each batch of centroids while it is cached, and small enough to spread an
/// insert of a few dozen rows over a thread pool.
const ROW_BATCH: NonZeroUsize = NonZeroUsize::new(16).unwrap();

/// The number of centroids that [`Flat::assign_batch`] compares with a batch of rows before it
/// moves on.
///
/// A batch of 768-dimensional centroids is 192 KiB, so it stays in a typical per-core L2 cache,
/// together with a batch of rows, while every row is compared with it.
const CENTROID_BATCH: NonZeroUsize = NonZeroUsize::new(64).unwrap();

/// Routes points for an [`IVFIndex`](crate::IVFIndex): keeps the centroid of every live list in one
/// dense `f32` table, and searches it exhaustively.
///
/// List IDs are issued in increasing order from 0.
#[derive(Debug)]
#[cfg_attr(test, derive(Clone, PartialEq))]
pub struct Flat {
    /// Rows `0..row_to_id.len()` are live; the rest are spare.
    values: rowmajor::Resizable<f32>,
    /// The list whose centroid is in each live row.
    row_to_id: Vec<ListId>,
    /// The squared L2 norm of each live centroid, in row order.
    norms: Vec<f32>,
    /// The row that holds each live list's centroid.
    id_to_row: HashMap<ListId, usize>,
    /// The ID of the next addition, or `None` once every ID has been issued.
    next_id: Option<ListId>,
}

impl Flat {
    /// Construct an empty [`Flat`] for centroids of `dim` coordinates.
    pub fn new(dim: NonZeroUsize) -> Self {
        Self {
            values: rowmajor::Owned::from_element(0, dim.get(), 0.0).into(),
            row_to_id: Vec::new(),
            norms: Vec::new(),
            id_to_row: HashMap::new(),
            next_id: Some(ListId::new(0)),
        }
    }

    /// Return the nearest live list to each of `rows`, in row order.
    ///
    /// # Errors
    ///
    /// Returns an error if there are rows but no live lists.
    ///
    /// # Preconditions
    ///
    /// The rows must be as wide as the centroids. [`Flat::assign`](Assign::assign) checks this.
    fn assign_batch<E>(&self, rows: rowmajor::Ref<'_, E>) -> ANNResult<Vec<ListId>>
    where
        E: AsF32,
    {
        let mut nearest: Vec<Option<(f32, ListId)>> = vec![None; rows.nrows()];
        let widened = E::as_f32(rows.as_slice());
        let mut products = vec![0.0; rows.nrows() * CENTROID_BATCH.get()];

        let live = std::iter::zip(
            self.row_to_id.chunks(CENTROID_BATCH.get()),
            self.norms.chunks(CENTROID_BATCH.get()),
        );
        for ((ids, norms), centroids) in live.zip(self.values.window_iter(CENTROID_BATCH)) {
            let products = &mut products[..rows.nrows() * ids.len()];

            diskann_linalg::sgemm(
                Transpose::None,
                Transpose::Ordinary,
                rows.nrows(),
                ids.len(),
                rows.ncols(),
                -2.0,
                &widened,
                // Live centroids come first in the table; leave out spare rows.
                &centroids.as_slice()[..ids.len() * rows.ncols()],
                None,
                products,
            )
            .map_err(ANNError::new)?;

            for (products, nearest) in products.chunks_exact(ids.len()).zip(&mut nearest) {
                for ((&id, norm), product) in ids.iter().zip(norms).zip(products.iter()) {
                    let candidate = (norm + product, id);
                    if nearest.is_none_or(|nearest| candidate < nearest) {
                        *nearest = Some(candidate);
                    }
                }
            }
        }

        nearest
            .into_iter()
            .map(|nearest| {
                nearest
                    .map(|(_, id)| id)
                    .ok_or_else(|| ANNError::message("there are no live lists to route rows to"))
            })
            .collect()
    }
}

impl Router for Flat {
    type AddChange<'a> = AddChange<'a>;
    type RetireChange<'a> = RetireChange<'a>;

    fn dim(&self) -> usize {
        self.values.ncols()
    }

    fn get(&self, id: ListId) -> Option<&[f32]> {
        let &row = self.id_to_row.get(&id)?;
        self.values.get_row(row)
    }

    fn iter_live(&self) -> impl ExactSizeIterator<Item = (ListId, &[f32])> + '_ {
        self.row_to_id.iter().copied().zip(self.values.rows())
    }

    #[expect(clippy::expect_used, reason = "callers gather at least one list")]
    fn gather(&self, lists: &[ListId]) -> Centers {
        let mut values = rowmajor::Owned::from_element(lists.len(), self.dim(), 0.0);

        for (id, row) in lists.iter().zip(values.rows_mut()) {
            row.copy_from_slice(self.values.row(self.id_to_row[id]));
        }

        Centers::new(values).expect("there are no lists to gather")
    }

    fn add(&mut self, center: &[f32]) -> ANNResult<AddChange<'_>> {
        let id = self
            .next_id
            .ok_or_else(|| ANNError::message("every list ID has been issued"))?;
        self.row_to_id.try_reserve(1)?;
        self.norms.try_reserve(1)?;
        self.id_to_row.try_reserve(1)?;

        // Write the center into the first spare row, growing the table if none is left.
        let row = self.row_to_id.len();

        if row == self.values.nrows() {
            self.values.try_reserve_rows(1)?;
            self.values
                .expand_rows_with(1, |_| 0.0)
                .map_err(ANNError::new)?;
        }

        self.values.row_mut(row).copy_from_slice(center);

        Ok(AddChange {
            table: self,
            id,
            norm: FastL2NormSquared.evaluate(center),
        })
    }

    fn retire(&mut self, id: ListId) -> ANNResult<RetireChange<'_>> {
        let row = self.id_to_row[&id];
        Ok(RetireChange {
            table: self,
            id,
            row,
        })
    }

    fn nearest_lists(
        &self,
        anchor: ListId,
        count: usize,
        eligible: impl Fn(ListId) -> bool,
    ) -> ANNResult<Vec<ListId>> {
        let center = self.values.row(self.id_to_row[&anchor]);
        let mut ranked: Vec<(f32, ListId)> = self
            .iter_live()
            .filter(|&(id, _)| id != anchor && eligible(id))
            .map(|(id, centroid)| (SquaredL2::evaluate(centroid, center), id))
            .collect();

        ranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        ranked.truncate(count);
        Ok(ranked.into_iter().map(|(_, id)| id).collect())
    }
}

impl<E> Assign<E> for Flat
where
    E: AsF32 + Sync,
{
    fn assign(
        &self,
        rows: rowmajor::Ref<'_, E>,
        parallelism: Parallelism,
    ) -> ANNResult<Vec<ListId>> {
        assert_eq!(
            rows.ncols(),
            self.dim(),
            "rows must be as wide as the centroids"
        );
        parallelism.try_map_windows(rows, ROW_BATCH, |rows| self.assign_batch(rows))
    }
}

/// A prepared addition to a [`Flat`].
#[derive(Debug)]
#[must_use = "a prepared change takes effect only when published"]
pub struct AddChange<'a> {
    /// The first spare row holds the new centroid, and there is room for the list's bookkeeping.
    table: &'a mut Flat,
    /// The ID issued to the new list.
    id: ListId,
    /// The squared L2 norm of the new centroid.
    norm: f32,
}

impl Change for AddChange<'_> {
    fn id(&self) -> ListId {
        self.id
    }

    fn publish(self) {
        let Self { table, id, norm } = self;
        table.id_to_row.insert(id, table.row_to_id.len());
        table.row_to_id.push(id);
        table.norms.push(norm);
        table.next_id = id.value().checked_add(1).map(ListId::new);
    }
}

/// A prepared retirement from a [`Flat`].
#[derive(Debug)]
#[must_use = "a prepared change takes effect only when published"]
pub struct RetireChange<'a> {
    /// The table that holds the retiring centroid.
    table: &'a mut Flat,
    /// The list to retire.
    id: ListId,
    /// The live row that holds the retiring centroid.
    row: usize,
}

impl Change for RetireChange<'_> {
    fn id(&self) -> ListId {
        self.id
    }

    fn publish(self) {
        let Self { table, id, row } = self;
        table.id_to_row.remove(&id);
        table.row_to_id.swap_remove(row);
        table.norms.swap_remove(row);

        // The last live list now occupies `row`; move its centroid there too.
        if let Some(&moved) = table.row_to_id.get(row) {
            let dim = table.values.ncols();
            let last = table.row_to_id.len();

            table
                .values
                .as_mut_slice()
                .copy_within(last * dim..(last + 1) * dim, row * dim);

            table.id_to_row.insert(moved, row);
        }
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use half::f16;
    use rand::{
        rngs::StdRng,
        seq::{IndexedRandom, SliceRandom},
        Rng, SeedableRng,
    };

    use super::*;
    use crate::{
        parallel::tests::EVERY,
        test::{
            alloc::{runs_out, LARGE},
            distance, nearest, rows, size, small_integers, widen, Element, Steps,
        },
    };

    /// A table and what it should hold, changed together and checked after every step.
    struct Harness {
        /// The table under test.
        table: Flat,
        /// The centroid of each live list.
        live: BTreeMap<ListId, Vec<f32>>,
        /// Every list retired so far.
        retired: Vec<ListId>,
        /// The ID that the table should issue next.
        next_id: u32,
        /// The source of centers, rows, and choices.
        rng: StdRng,
        /// Numbers the steps in assertion messages.
        steps: Steps,
    }

    impl Harness {
        fn new(dim: usize, seed: u64, ctx: &str) -> Self {
            Self {
                table: Flat::new(size(dim)),
                live: BTreeMap::new(),
                retired: Vec::new(),
                next_id: 0,
                rng: StdRng::seed_from_u64(seed),
                steps: Steps::new(format!("{ctx} (seed {seed:#x})")),
            }
        }

        fn live_lists(&self) -> Vec<ListId> {
            self.live.keys().copied().collect()
        }

        /// Prepare a list with a random center, and publish it only if `publish`.
        fn add(&mut self, publish: bool) {
            let ctx = self.steps.begin(format_args!("add, publish = {publish}"));
            let center: Vec<f32> = small_integers(&mut self.rng, self.table.dim());
            // The table grows only when no spare row is left.
            let rows = self.table.values.nrows().max(self.live.len() + 1);

            let change = self.table.add(&center).expect(&ctx);
            let id = change.id();
            assert_eq!(id, ListId::new(self.next_id), "{ctx}: issued ID");
            if publish {
                change.publish();
                self.live.insert(id, center);
                self.next_id += 1;
            }
            self.verify(rows, &ctx);
        }

        /// Prepare to retire `id`, and publish it only if `publish`.
        fn retire(&mut self, id: ListId, publish: bool) {
            let ctx = self
                .steps
                .begin(format_args!("retire {id:?}, publish = {publish}"));
            let rows = self.table.values.nrows();

            let change = self.table.retire(id).expect(&ctx);
            assert_eq!(change.id(), id, "{ctx}: prepared ID");
            if publish {
                change.publish();
                self.live.remove(&id);
                self.retired.push(id);
            }
            self.verify(rows, &ctx);
        }

        /// Check every live and retired list, and that the table has room for `rows` centroids.
        fn verify(&self, rows: usize, ctx: &str) {
            let table = &self.table;
            assert_eq!(table.values.nrows(), rows, "{ctx}: rows");
            assert_eq!(table.iter_live().len(), self.live.len(), "{ctx}: count");
            let live = table.iter_live().map(|(id, c)| (id, c.to_vec())).collect();
            assert_eq!(self.live, live, "{ctx}: live centroids");
            let norms = table
                .iter_live()
                .map(|(_, c)| c.iter().map(|c| c * c).sum());
            assert_eq!(table.norms, norms.collect::<Vec<f32>>(), "{ctx}: norms");

            for (&id, centroid) in &self.live {
                let got = table.get(id);
                assert_eq!(got, Some(centroid.as_slice()), "{ctx}: centroid of {id:?}");
            }
            for &id in &self.retired {
                assert_eq!(table.get(id), None, "{ctx}: {id:?} should be retired");
            }
        }

        /// Check `assign` on `count` random rows, wherever they are routed. Distances are exact, so
        /// the kernels and the reference agree on every tie. Ties go to the lowest `ListId`, the
        /// first in `live`.
        fn check_assign<E: Element + AsF32 + Sync>(&mut self, count: usize) {
            let ctx = self.steps.begin(format_args!("assign {count} rows"));
            let dim = self.table.dim();
            let data: Vec<E> = small_integers(&mut self.rng, count * dim);
            let rows = rows(&data, dim);

            let ids = self.live_lists();
            let nearest = |row| nearest(self.live.values().map(Vec::as_slice), &widen(row));
            let expected: Vec<_> = rows.rows().map(|row| ids[nearest(row)]).collect();
            for &parallelism in EVERY {
                let got = self.table.assign(rows, parallelism).expect(&ctx);
                assert_eq!(got, expected, "{ctx}, {parallelism:?}");
            }
        }

        /// Check `gather` on a few shuffled live lists, one of them repeated.
        fn check_gather(&mut self) {
            let ctx = self.steps.begin(format_args!("gather"));
            let live = self.live_lists();
            let mut lists: Vec<_> = live.choose_multiple(&mut self.rng, 3).copied().collect();
            lists.extend(lists.first().copied());
            lists.shuffle(&mut self.rng);

            let centers = self.table.gather(&lists);
            assert_eq!(centers.dim(), self.table.dim(), "{ctx}: width");
            let expected = lists.iter().map(|id| self.live[id].as_slice());
            assert!(centers.rows().eq(expected), "{ctx}: lists {lists:?}");
        }

        /// Check `nearest_lists` from a random anchor, with a random pair of lists ineligible.
        fn check_nearest_lists(&mut self) {
            let ctx = self.steps.begin(format_args!("nearest_lists"));
            let live = self.live_lists();
            let anchor = *live.choose(&mut self.rng).unwrap();
            let ineligible: Vec<_> = live.choose_multiple(&mut self.rng, 2).copied().collect();
            let eligible = |id: ListId| !ineligible.contains(&id);

            // A stable sort keeps ties in `ListId` order.
            let from_anchor = |id: &ListId| distance(&self.live[id], &self.live[&anchor]);
            let mut ranked = live.clone();
            ranked.retain(|&id| id != anchor && eligible(id));
            ranked.sort_by(|a, b| from_anchor(a).total_cmp(&from_anchor(b)));

            for count in [0, 2, live.len()] {
                let got = self.table.nearest_lists(anchor, count, eligible);
                assert_eq!(
                    got.expect(&ctx),
                    ranked[..count.min(ranked.len())],
                    "{ctx}: anchor {anchor:?}, count {count}, ineligible {ineligible:?}"
                );
            }
        }
    }

    /// Random rounds of additions and retirements, some of them abandoned, with every read
    /// checked after each round.
    fn matches_reference<E: Element + AsF32 + Sync>(ctx: &str) {
        let mut h = Harness::new(5, 0x2f6b_c1d8_9e04_a735, ctx);
        for _ in 0..4 {
            h.add(true);
        }
        for _ in 0..20 {
            for _ in 0..3 {
                let publish = h.rng.random_bool(0.75);
                h.add(publish);
            }

            // Retire the oldest list, so that rows stop following `ListId` order, and one more at
            // random, keeping at least two live for the reads below.
            let live = h.live_lists();
            let (&oldest, rest) = live.split_first().unwrap();
            let mut victims = vec![oldest];
            victims.extend(rest.choose(&mut h.rng).copied());
            victims.truncate(live.len().saturating_sub(2));
            for id in victims {
                let publish = h.rng.random_bool(0.75);
                h.retire(id, publish);
            }

            h.check_assign::<E>(8);
            h.check_gather();
            h.check_nearest_lists();
        }
    }

    #[test]
    fn f32_rows_match_the_reference() {
        matches_reference::<f32>("f32");
    }

    #[test]
    fn f16_rows_match_the_reference() {
        matches_reference::<f16>("f16");
    }

    /// Rows and centroids that fill several batches, with and without a partial batch of each.
    /// Rows are wide enough that centroids rarely repeat, so every batch holds some row's nearest
    /// centroid, and distances are small enough integers that ties across batches are common.
    fn agrees_across_batches<E: Element + AsF32 + Sync>(ctx: &str) {
        let mut h = Harness::new(5, 0x7be1_50d3_c846_9f2a, ctx);
        let (rows, centroids) = (ROW_BATCH.get(), CENTROID_BATCH.get());
        let partial = centroids / 2;
        for _ in 0..2 * centroids + partial {
            h.add(true);
        }
        for count in [rows - 1, rows, 4 * rows + 1] {
            h.check_assign::<E>(count);
        }

        // Retiring the oldest lists moves the newest into their rows, so ties can't rely on the
        // table's order. Two full batches of live centroids are left, followed by spare rows.
        for oldest in 0..partial as u32 {
            h.retire(ListId::new(oldest), true);
        }
        h.check_assign::<E>(4 * rows + 1);
    }

    #[test]
    fn f32_rows_agree_across_batches() {
        agrees_across_batches::<f32>("f32 batches");
    }

    #[test]
    fn f16_rows_agree_across_batches() {
        agrees_across_batches::<f16>("f16 batches");
    }

    /// Add and publish a list with centroid `center`.
    fn add(table: &mut Flat, center: &[f32]) -> ListId {
        let change = table.add(center).unwrap();
        let id = change.id();
        change.publish();
        id
    }

    /// Distances to these rows overflow or are NaN, so no list is nearest, but the rows still get a
    /// live one.
    #[test]
    fn rows_without_finite_distances_get_a_live_list() {
        let mut table = Flat::new(size(2));
        let live = [[1.0, 2.0], [-3.0, 0.5]].map(|center| add(&mut table, &center));
        for value in [f32::MAX, f32::INFINITY, f32::NAN] {
            let got = table.assign(rows(&[value; 2], 2), Parallelism::Sequential);
            assert!(live.contains(&got.unwrap()[0]), "{value}");
        }
    }

    #[test]
    fn only_an_empty_batch_routes_without_live_lists() {
        let table = Flat::new(size(2));
        for &parallelism in EVERY {
            assert!(table.assign(rows(&[1.0, 2.0], 2), parallelism).is_err());
            let empty = table.assign(rows::<f32>(&[], 2), parallelism);
            assert_eq!(empty.unwrap(), []);
        }
    }

    #[test]
    fn the_last_list_id_is_issued_once() {
        let mut table = Flat::new(size(2));
        table.next_id = Some(ListId::new(u32::MAX));
        assert_eq!(add(&mut table, &[1.0, 1.0]), ListId::new(u32::MAX));

        let before = table.clone();
        assert!(table.add(&[1.0, 1.0]).is_err());
        assert_eq!(table, before);
    }

    #[test]
    fn a_centroid_that_does_not_fit_is_not_added() {
        let mut table = Flat::new(size(LARGE));
        let center = vec![1.0; LARGE];
        runs_out(0, || table.add(&center).map(Change::publish));
        assert_eq!(table.iter_live().len(), 0);

        let id = add(&mut table, &center);
        assert_eq!(table.get(id), Some(center.as_slice()));
    }
}
