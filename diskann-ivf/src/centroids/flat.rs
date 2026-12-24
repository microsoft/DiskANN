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
    use std::{
        collections::{BTreeMap, TryReserveError},
        fmt::Debug,
    };

    use half::f16;
    use rand::{
        rngs::StdRng,
        seq::{IndexedRandom, SliceRandom},
        Rng, SeedableRng,
    };

    use super::*;
    use crate::{
        parallel::tests::EVERY,
        test::alloc::{failing, LARGE},
    };

    /// A row element. Samples are small integers, so every distance is exact: the table's kernels
    /// and the reference agree bit for bit, including on the ties that small integers make common.
    trait Element: Copy + Debug + AsF32 + Sync {
        fn sample(rng: &mut StdRng) -> Self;

        /// The coordinate, computed without the kernels' conversion code.
        fn widen(self) -> f32;
    }

    impl Element for f32 {
        fn sample(rng: &mut StdRng) -> Self {
            f32::from(rng.random_range(-3i8..=3))
        }

        fn widen(self) -> f32 {
            self
        }
    }

    impl Element for f16 {
        fn sample(rng: &mut StdRng) -> Self {
            f16::from_f32(f32::sample(rng))
        }

        fn widen(self) -> f32 {
            self.to_f32()
        }
    }

    fn sample<E: Element>(len: usize, rng: &mut StdRng) -> Vec<E> {
        (0..len).map(|_| E::sample(rng)).collect()
    }

    /// The live centroids that the table should hold, kept independently of it.
    #[derive(Debug, Default)]
    struct Reference {
        /// The centroid of each live list.
        live: BTreeMap<ListId, Vec<f32>>,
        /// Every list retired so far.
        retired: Vec<ListId>,
        /// The ID that the table should issue next.
        next_id: u32,
    }

    impl Reference {
        fn distance<E: Element>(&self, id: ListId, row: &[E]) -> f32 {
            std::iter::zip(&self.live[&id], row)
                .map(|(&c, &x)| (c - x.widen()).powi(2))
                .sum()
        }

        /// The first of the candidates nearest to `row`.
        fn nearest<E: Element>(&self, candidates: &[ListId], row: &[E]) -> ListId {
            let mut best: Option<(f32, ListId)> = None;
            for &id in candidates {
                let distance = self.distance(id, row);
                if best.is_none_or(|(nearest, _)| distance < nearest) {
                    best = Some((distance, id));
                }
            }
            best.map(|(_, id)| id).unwrap()
        }

        /// Up to `count` eligible lists nearest to `anchor`. A stable sort keeps ties in the
        /// `ListId` order of `live`.
        fn nearest_lists(
            &self,
            anchor: ListId,
            count: usize,
            eligible: impl Fn(ListId) -> bool,
        ) -> Vec<ListId> {
            let mut ranked: Vec<(f32, ListId)> = self
                .live
                .keys()
                .filter(|&&id| id != anchor && eligible(id))
                .map(|&id| (self.distance(id, &self.live[&anchor]), id))
                .collect();
            ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
            ranked.into_iter().take(count).map(|(_, id)| id).collect()
        }
    }

    /// A table and its reference, changed together and checked after every step.
    struct Harness {
        /// The table under test.
        table: Flat,
        /// What the table should hold.
        reference: Reference,
        /// The source of centers, rows, and choices.
        rng: StdRng,
        /// Names the run in assertion messages.
        ctx: String,
        /// The number of steps so far.
        step: usize,
    }

    impl Harness {
        fn new(dim: NonZeroUsize, seed: u64, ctx: &str) -> Self {
            Self {
                table: Flat::new(dim),
                reference: Reference::default(),
                rng: StdRng::seed_from_u64(seed),
                ctx: format!("{ctx} (seed {seed:#x})"),
                step: 0,
            }
        }

        fn dim(&self) -> usize {
            self.table.values.ncols()
        }

        /// Start a numbered step and return its context for assertion messages.
        fn begin(&mut self, step: std::fmt::Arguments<'_>) -> String {
            self.step += 1;
            format!("{}, step {}: {step}", self.ctx, self.step)
        }

        /// Prepare a list with a random center, and publish it only if `publish`.
        fn add(&mut self, publish: bool) {
            let ctx = self.begin(format_args!("add, publish = {publish}"));
            let center: Vec<f32> = sample(self.dim(), &mut self.rng);
            let rows = self.table.values.nrows();
            let live = self.table.row_to_id.len();
            {
                let change = self
                    .table
                    .add(&center)
                    .unwrap_or_else(|err| panic!("{ctx}: {err}"));
                let id = change.id();
                assert_eq!(id, ListId::new(self.reference.next_id), "{ctx}: issued ID");
                if publish {
                    change.publish();
                    self.reference.live.insert(id, center);
                    self.reference.next_id += 1;
                }
                // Otherwise, leaving this block abandons the change.
            }
            assert_eq!(
                self.table.values.nrows(),
                rows.max(live + 1),
                "{ctx}: the table grows only when no spare row is left"
            );
            self.verify(&ctx);
        }

        /// Prepare to retire `id`, and publish it only if `publish`.
        fn retire(&mut self, id: ListId, publish: bool) {
            let ctx = self.begin(format_args!("retire {id:?}, publish = {publish}"));
            let rows = self.table.values.nrows();
            {
                let change = self
                    .table
                    .retire(id)
                    .unwrap_or_else(|err| panic!("{ctx}: {err}"));
                assert_eq!(change.id(), id, "{ctx}: prepared ID");
                if publish {
                    change.publish();
                    self.reference.live.remove(&id);
                    self.reference.retired.push(id);
                }
            }
            assert_eq!(
                self.table.values.nrows(),
                rows,
                "{ctx}: the table never shrinks"
            );
            self.verify(&ctx);
        }

        /// Check every live and retired list against the reference.
        fn verify(&self, ctx: &str) {
            let mut live: Vec<(ListId, Vec<f32>)> = self
                .table
                .iter_live()
                .map(|(id, centroid)| (id, centroid.to_vec()))
                .collect();
            live.sort_unstable_by_key(|&(id, _)| id);
            let expected: Vec<(ListId, Vec<f32>)> = self
                .reference
                .live
                .iter()
                .map(|(&id, centroid)| (id, centroid.clone()))
                .collect();
            assert_eq!(live, expected, "{ctx}: live centroids");
            assert_eq!(self.table.iter_live().len(), expected.len(), "{ctx}: count");
            let norms: Vec<f32> = self
                .table
                .iter_live()
                .map(|(_, centroid)| centroid.iter().map(|c| c * c).sum())
                .collect();
            assert_eq!(self.table.norms, norms, "{ctx}: squared norms in row order");

            for (&id, centroid) in &self.reference.live {
                let got = self.table.get(id);
                assert_eq!(got, Some(centroid.as_slice()), "{ctx}: centroid of {id:?}");
            }
            for &id in &self.reference.retired {
                assert_eq!(self.table.get(id), None, "{ctx}: {id:?} should be retired");
            }
        }

        /// Check `assign` on `count` random rows, wherever they are routed. The reference takes the
        /// live lists in `ListId` order, the order in which `assign` breaks ties.
        fn check_assign<E: Element>(&mut self, count: usize) {
            let ctx = self.begin(format_args!("assign {count} rows"));
            let dim = self.dim();
            let data: Vec<E> = sample(count * dim, &mut self.rng);
            let rows = rowmajor::Ref::try_from_data(data.as_slice(), count, dim).unwrap();

            let live: Vec<ListId> = self.reference.live.keys().copied().collect();
            let expected: Vec<ListId> = rows
                .rows()
                .map(|row| self.reference.nearest(&live, row))
                .collect();
            for &parallelism in EVERY {
                let got = self
                    .table
                    .assign(rows, parallelism)
                    .unwrap_or_else(|err| panic!("{ctx}, {parallelism:?}: {err}"));
                assert_eq!(got, expected, "{ctx}, {parallelism:?}");
            }
        }

        /// Check `gather` on a few shuffled live lists, one of them repeated.
        fn check_gather(&mut self) {
            let ctx = self.begin(format_args!("gather"));
            let live: Vec<ListId> = self.reference.live.keys().copied().collect();
            let mut lists: Vec<ListId> = live.choose_multiple(&mut self.rng, 3).copied().collect();
            lists.extend(lists.first().copied());
            lists.shuffle(&mut self.rng);

            let centers = self.table.gather(&lists);
            let expected: Vec<&[f32]> = lists
                .iter()
                .map(|id| self.reference.live[id].as_slice())
                .collect();
            assert_eq!(centers.dim(), self.dim(), "{ctx}: width");
            assert_eq!(
                centers.rows().collect::<Vec<_>>(),
                expected,
                "{ctx}: lists {lists:?}"
            );
        }

        /// Check `nearest_lists` from a random anchor, with a random pair of lists ineligible.
        fn check_nearest_lists(&mut self) {
            let ctx = self.begin(format_args!("nearest_lists"));
            let live: Vec<ListId> = self.reference.live.keys().copied().collect();
            let anchor = *live.choose(&mut self.rng).unwrap();
            let ineligible: Vec<ListId> = live.choose_multiple(&mut self.rng, 2).copied().collect();
            let eligible = |id: ListId| !ineligible.contains(&id);

            for count in [0, 2, live.len()] {
                let got = self
                    .table
                    .nearest_lists(anchor, count, eligible)
                    .unwrap_or_else(|err| panic!("{ctx}: {err}"));
                let expected = self.reference.nearest_lists(anchor, count, eligible);
                assert_eq!(
                    got, expected,
                    "{ctx}: anchor {anchor:?}, count {count}, ineligible {ineligible:?}"
                );
            }
        }
    }

    /// Random rounds of additions and retirements, some of them abandoned, with every read
    /// checked against the reference after each round.
    fn matches_reference<E: Element>(dim: NonZeroUsize, ctx: &str) {
        let mut h = Harness::new(dim, 0x2f6b_c1d8_9e04_a735, ctx);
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
            let live: Vec<ListId> = h.reference.live.keys().copied().collect();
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
        matches_reference::<f32>(NonZeroUsize::new(5).unwrap(), "f32");
    }

    #[test]
    fn f16_rows_match_the_reference() {
        matches_reference::<f16>(NonZeroUsize::new(5).unwrap(), "f16");
    }

    /// Rows and centroids that fill several batches, with and without a partial batch of each.
    /// Rows are wide enough that centroids rarely repeat, so every batch holds some row's nearest
    /// centroid, and distances are small enough integers that ties across batches are common.
    fn agrees_across_batches<E: Element>(ctx: &str) {
        let mut h = Harness::new(NonZeroUsize::new(5).unwrap(), 0x7be1_50d3_c846_9f2a, ctx);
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
        let mut table = Flat::new(NonZeroUsize::new(2).unwrap());
        let live = [[1.0, 2.0], [-3.0, 0.5]].map(|center| add(&mut table, &center));
        for value in [f32::MAX, f32::INFINITY, f32::NAN] {
            let row = [value; 2];
            let got = table
                .assign(rowmajor::Ref::row_vector(&row), Parallelism::Sequential)
                .unwrap();
            assert!(live.contains(&got[0]), "{value}: {got:?}");
        }
    }

    #[test]
    fn only_an_empty_batch_routes_without_live_lists() {
        let table = Flat::new(NonZeroUsize::new(2).unwrap());
        let rows = rowmajor::Ref::row_vector(&[1.0f32, 2.0]);
        let empty = rowmajor::Ref::<f32>::try_from_data(&[], 0, 2).unwrap();
        for &parallelism in EVERY {
            assert!(table.assign(rows, parallelism).is_err());
            assert_eq!(table.assign(empty, parallelism).unwrap(), []);
        }
    }

    #[test]
    fn the_last_list_id_is_issued_once() {
        let mut table = Flat::new(NonZeroUsize::new(2).unwrap());
        table.next_id = Some(ListId::new(u32::MAX));
        assert_eq!(add(&mut table, &[1.0, 1.0]), ListId::new(u32::MAX));

        let before = table.clone();
        assert!(table.add(&[1.0, 1.0]).is_err());
        assert_eq!(table, before);
    }

    #[test]
    fn a_centroid_that_does_not_fit_is_not_added() {
        let mut table = Flat::new(NonZeroUsize::new(LARGE).unwrap());
        let center = vec![1.0; LARGE];

        let (result, failed) = failing(0, || table.add(&center).map(Change::publish));
        assert!(failed);
        let err = result.unwrap_err();
        assert!(err.downcast_ref::<TryReserveError>().is_some(), "{err}");
        assert_eq!(table.iter_live().len(), 0);

        let id = add(&mut table, &center);
        assert_eq!(table.get(id), Some(center.as_slice()));
    }
}
