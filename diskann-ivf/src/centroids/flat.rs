/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Every live centroid in one dense table, searched exhaustively.

use std::{
    collections::{HashMap, TryReserveError},
    num::NonZeroUsize,
};

use diskann_linalg::{SgemmError, Transpose};
use diskann_utils::views::rowmajor::{self, ExpandRowsError, LayoutError, Matrix, MatrixMut};
use diskann_vector::{distance::SquaredL2, norm::FastL2NormSquared, Norm, PureDistanceFunction};
use thiserror::Error;

use super::{Assign, Change, Router};
use crate::{
    clustering::{Centers, DimensionMismatch},
    AsF32, ListId, Parallelism,
};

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

/// Errors from [`Flat`]. A rejected call leaves the live centroids unchanged.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum FlatError {
    #[error(transparent)]
    DimensionMismatch(#[from] DimensionMismatch),
    #[error("unknown list {0:?}")]
    UnknownList(ListId),
    #[error("no candidate lists")]
    NoCandidates,
    #[error("every list ID has been issued")]
    IdsExhausted,
    #[error("could not grow the centroid table")]
    Grow(#[from] ExpandRowsError),
    #[error("could not reserve space for centroids")]
    Reserve(#[from] TryReserveError),
    #[error("too many centroids to gather")]
    TooLarge(#[from] LayoutError),
    #[error("could not score rows against the centroids")]
    Score(#[from] SgemmError),
    /// Internal bookkeeping is broken. This is a bug, not bad input.
    #[error("centroid bookkeeping is inconsistent for {0:?}")]
    Inconsistent(ListId),
}

diskann::convert_error!(FlatError);

/// A [`Router`] that keeps every live centroid in one dense `f32` table and searches it
/// exhaustively.
///
/// List IDs are issued in increasing order from 0.
#[derive(Debug)]
#[cfg_attr(test, derive(Clone, PartialEq))]
pub struct Flat {
    /// Rows `0..row_to_id.len()` are live; the rest are spare.
    values: rowmajor::Resizable<f32>,
    row_to_id: Vec<ListId>,
    /// The squared L2 norm of each live centroid, in row order.
    norms: Vec<f32>,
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

    /// Make `edit` visible. [`Router::add`] or [`Router::retire`] validated it and the table
    /// has not changed since, so this neither fails nor allocates.
    fn apply(&mut self, edit: Edit) {
        match edit {
            Edit::Add { id, norm } => {
                self.id_to_row.insert(id, self.row_to_id.len());
                self.row_to_id.push(id);
                self.norms.push(norm);
                self.next_id = id.value().checked_add(1).map(ListId::new);
            }
            Edit::Retire { id, row } => {
                self.id_to_row.remove(&id);
                self.row_to_id.swap_remove(row);
                self.norms.swap_remove(row);
                // The last live list now occupies `row`; move its centroid there too.
                if let Some(&moved) = self.row_to_id.get(row) {
                    let dim = self.values.ncols();
                    let last = self.row_to_id.len();
                    self.values
                        .as_mut_slice()
                        .copy_within(last * dim..(last + 1) * dim, row * dim);
                    self.id_to_row.insert(moved, row);
                }
            }
        }
    }

    /// Return the nearest live list to each of `rows`, which are as wide as the centroids, in row
    /// order.
    ///
    /// # Errors
    ///
    /// Returns [`FlatError::NoCandidates`] if there are rows but no live lists.
    fn assign_batch<E>(&self, rows: rowmajor::Ref<'_, E>) -> Result<Vec<ListId>, FlatError>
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
            )?;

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
            .map(|nearest| nearest.map(|(_, id)| id).ok_or(FlatError::NoCandidates))
            .collect()
    }
}

impl Router for Flat {
    type Error = FlatError;
    type Change<'a> = FlatChange<'a>;

    fn get(&self, id: ListId) -> Option<&[f32]> {
        let &row = self.id_to_row.get(&id)?;
        self.values.get_row(row)
    }

    fn iter_live(&self) -> impl ExactSizeIterator<Item = (ListId, &[f32])> + '_ {
        self.row_to_id.iter().copied().zip(self.values.rows())
    }

    fn gather(&self, lists: &[ListId]) -> Result<Centers, Self::Error> {
        let mut values = rowmajor::Owned::try_from_element(lists.len(), self.values.ncols(), 0.0)?;
        for (&id, row) in lists.iter().zip(values.rows_mut()) {
            row.copy_from_slice(self.get(id).ok_or(FlatError::UnknownList(id))?);
        }
        Centers::new(values).ok_or(FlatError::NoCandidates)
    }

    fn add(&mut self, center: &[f32]) -> Result<FlatChange<'_>, Self::Error> {
        DimensionMismatch::check(self.values.ncols(), center.len())?;
        let id = self.next_id.ok_or(FlatError::IdsExhausted)?;
        self.row_to_id.try_reserve(1)?;
        self.norms.try_reserve(1)?;
        self.id_to_row.try_reserve(1)?;

        // Write the center into the first spare row, growing the table if none is left.
        let row = self.row_to_id.len();
        if row == self.values.nrows() {
            self.values.expand_rows_with(1, |_| 0.0)?;
        }

        self.values
            .get_row_mut(row)
            .ok_or(FlatError::Inconsistent(id))?
            .copy_from_slice(center);

        Ok(FlatChange {
            table: self,
            edit: Edit::Add {
                id,
                norm: FastL2NormSquared.evaluate(center),
            },
        })
    }

    fn retire(&mut self, id: ListId) -> Result<FlatChange<'_>, Self::Error> {
        let &row = self.id_to_row.get(&id).ok_or(FlatError::UnknownList(id))?;

        // Publishing moves the last live centroid into `row`, so both rows must exist.
        if self.row_to_id.get(row) != Some(&id) || self.row_to_id.len() > self.values.nrows() {
            return Err(FlatError::Inconsistent(id));
        }

        Ok(FlatChange {
            table: self,
            edit: Edit::Retire { id, row },
        })
    }

    fn nearest_lists(
        &self,
        anchor: ListId,
        count: usize,
        eligible: impl Fn(ListId) -> bool,
    ) -> Result<Vec<ListId>, Self::Error> {
        let center = self.get(anchor).ok_or(FlatError::UnknownList(anchor))?;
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
    ) -> Result<Vec<ListId>, Self::Error> {
        DimensionMismatch::check(self.values.ncols(), rows.ncols())?;
        parallelism.try_map_windows(rows, ROW_BATCH, |rows| self.assign_batch(rows))
    }
}

/// A prepared [`Flat`] change.
#[derive(Debug)]
#[must_use = "a prepared change takes effect only when published"]
pub struct FlatChange<'a> {
    table: &'a mut Flat,
    edit: Edit,
}

/// What a [`FlatChange`] does when published.
#[derive(Debug, Clone, Copy)]
enum Edit {
    /// The first spare row holds the new centroid.
    Add { id: ListId, norm: f32 },
    /// `row` holds the retiring centroid.
    Retire { id: ListId, row: usize },
}

impl Change for FlatChange<'_> {
    fn id(&self) -> ListId {
        match self.edit {
            Edit::Add { id, .. } | Edit::Retire { id, .. } => id,
        }
    }

    fn publish(self) {
        self.table.apply(self.edit);
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use std::{assert_matches, collections::BTreeMap, fmt::Debug};

    use half::f16;
    use rand::{
        rngs::StdRng,
        seq::{IndexedRandom, SliceRandom},
        Rng, SeedableRng,
    };

    use super::*;
    use crate::parallel::tests::EVERY;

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
        live: BTreeMap<ListId, Vec<f32>>,
        retired: Vec<ListId>,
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
        table: Flat,
        reference: Reference,
        rng: StdRng,
        ctx: String,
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

            let centers = self
                .table
                .gather(&lists)
                .unwrap_or_else(|err| panic!("{ctx}: {err}"));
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
    fn rejected_calls_change_nothing() {
        use FlatError::*;

        let mut table = Flat::new(NonZeroUsize::new(2).unwrap());
        let rows = rowmajor::Ref::row_vector(&[1.0f32, 2.0]);
        let empty = rowmajor::Ref::<f32>::try_from_data(&[], 0, 2).unwrap();

        // With no live lists, rows have no candidates, but an empty batch is fine.
        for &parallelism in EVERY {
            assert_matches!(table.assign(rows, parallelism), Err(NoCandidates));
            assert_eq!(table.assign(empty, parallelism).unwrap(), []);
        }

        let a = add(&mut table, &[0.0, 0.0]);
        let b = add(&mut table, &[4.0, 4.0]);
        table.retire(b).unwrap().publish();
        let before = table.clone();

        assert_matches!(
            table.add(&[0.0; 3]),
            Err(DimensionMismatch(crate::DimensionMismatch {
                expected: 2,
                actual: 3
            }))
        );
        assert_matches!(table.retire(b), Err(UnknownList(id)) if id == b);
        let wide = rowmajor::Ref::row_vector(&[0.0f32; 3]);
        assert_matches!(
            table.assign(wide, Parallelism::Sequential),
            Err(DimensionMismatch(crate::DimensionMismatch {
                expected: 2,
                actual: 3
            }))
        );
        assert_matches!(table.gather(&[a, b]), Err(UnknownList(id)) if id == b);
        assert_matches!(table.gather(&[]), Err(NoCandidates));
        assert_matches!(table.nearest_lists(b, 1, |_| true), Err(UnknownList(id)) if id == b);
        // The anchor is never its own neighbor.
        assert_eq!(table.nearest_lists(a, 1, |_| true).unwrap(), []);
        assert_eq!(table, before);

        // The last ID can be issued, and then none are left.
        table.next_id = Some(ListId::new(u32::MAX));
        assert_eq!(add(&mut table, &[1.0, 1.0]), ListId::new(u32::MAX));
        let before = table.clone();
        assert_matches!(table.add(&[1.0, 1.0]), Err(IdsExhausted));
        assert_eq!(table, before);
    }

    #[test]
    fn broken_bookkeeping_is_reported_instead_of_panicking() {
        use FlatError::Inconsistent;

        let mut table = Flat::new(NonZeroUsize::new(2).unwrap());
        let a = add(&mut table, &[0.0, 0.0]);

        // `a` maps to a row past the live prefix.
        let mut broken = table.clone();
        broken.id_to_row.insert(a, 5);
        assert_matches!(broken.retire(a), Err(Inconsistent(id)) if id == a);

        // A live list without a row, so there is no last centroid to move or spare row to fill.
        let mut broken = table.clone();
        let phantom = ListId::new(7);
        broken.row_to_id.push(phantom);
        broken.id_to_row.insert(phantom, 1);
        assert_matches!(broken.retire(a), Err(Inconsistent(id)) if id == a);
        assert_matches!(broken.add(&[0.0, 0.0]), Err(Inconsistent(_)));
    }
}
