/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Every live centroid in one dense table, searched exhaustively.

use std::collections::{HashMap, TryReserveError};

use diskann_utils::views::rowmajor::{self, ExpandRowsError, Matrix, MatrixMut};
use diskann_vector::{distance::SquaredL2, PureDistanceFunction};
use thiserror::Error;

use super::{Assign, AssignAmong, CentroidChange, CentroidRouter};
use crate::ListId;

/// Errors from [`FlatCentroids`]. A rejected call leaves the live centroids unchanged.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum FlatCentroidsError {
    #[error("expected {expected} coordinates but found {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
    #[error("unknown list {0:?}")]
    UnknownList(ListId),
    #[error("no candidate lists to assign rows to")]
    NoCandidates,
    #[error("every list ID has been issued")]
    IdsExhausted,
    #[error("could not grow the centroid table")]
    Grow(#[from] ExpandRowsError),
    #[error("could not reserve space for centroids")]
    Reserve(#[from] TryReserveError),
    /// Internal bookkeeping is broken. This is a bug, not bad input.
    #[error("centroid bookkeeping is inconsistent for {0:?}")]
    Inconsistent(ListId),
}

diskann::convert_error!(FlatCentroidsError);

/// Every live centroid in one dense `f32` table, searched exhaustively.
///
/// List IDs are issued in increasing order from 0. Retiring a list moves the last live centroid
/// into its row, so the table never shrinks, and the next addition fills a spare row before
/// growing.
#[derive(Debug)]
#[cfg_attr(test, derive(Clone, PartialEq))]
pub struct FlatCentroids {
    /// Rows `0..row_to_id.len()` are live; the rest are spare.
    values: rowmajor::Resizable<f32>,
    row_to_id: Vec<ListId>,
    id_to_row: HashMap<ListId, usize>,
    /// The ID of the next addition, or `None` once every ID has been issued.
    next_id: Option<ListId>,
}

impl FlatCentroids {
    /// An empty table of `dim`-dimensional centroids.
    pub fn new(dim: usize) -> Self {
        Self {
            values: rowmajor::Owned::from_element(0, dim, 0.0).into(),
            row_to_id: Vec::new(),
            id_to_row: HashMap::new(),
            next_id: Some(ListId::new(0)),
        }
    }

    fn check_dim(&self, actual: usize) -> Result<(), FlatCentroidsError> {
        let expected = self.values.ncols();
        if actual == expected {
            Ok(())
        } else {
            Err(FlatCentroidsError::DimensionMismatch { expected, actual })
        }
    }

    /// Publish a change that `prepare_add` or `prepare_retire` validated. The change has held the
    /// table exclusively since then, so nothing here can fail or allocate.
    fn apply(&mut self, change: Change) {
        match change {
            Change::Add(id) => {
                self.id_to_row.insert(id, self.row_to_id.len());
                self.row_to_id.push(id);
                self.next_id = id.value().checked_add(1).map(ListId::new);
            }
            Change::Retire { id, row } => {
                self.id_to_row.remove(&id);
                self.row_to_id.swap_remove(row);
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
}

impl CentroidRouter for FlatCentroids {
    type Error = FlatCentroidsError;
    type Prepared<'a> = FlatCentroidChange<'a>;

    fn get(&self, id: ListId) -> Option<&[f32]> {
        let &row = self.id_to_row.get(&id)?;
        self.values.get_row(row)
    }

    fn iter_live(&self) -> impl ExactSizeIterator<Item = (ListId, &[f32])> + '_ {
        self.row_to_id.iter().copied().zip(self.values.rows())
    }

    fn prepare_add(&mut self, center: &[f32]) -> Result<FlatCentroidChange<'_>, Self::Error> {
        self.check_dim(center.len())?;
        let id = self.next_id.ok_or(FlatCentroidsError::IdsExhausted)?;
        self.row_to_id.try_reserve(1)?;
        self.id_to_row.try_reserve(1)?;

        // Write the center into the first spare row, growing the table if none is left.
        let row = self.row_to_id.len();
        if row == self.values.nrows() {
            self.values.expand_rows_with(1, |_| 0.0)?;
        }

        self.values
            .get_row_mut(row)
            .ok_or(FlatCentroidsError::Inconsistent(id))?
            .copy_from_slice(center);

        Ok(FlatCentroidChange {
            table: self,
            change: Change::Add(id),
        })
    }

    fn prepare_retire(&mut self, id: ListId) -> Result<FlatCentroidChange<'_>, Self::Error> {
        let &row = self
            .id_to_row
            .get(&id)
            .ok_or(FlatCentroidsError::UnknownList(id))?;

        // Publishing moves the last live centroid into `row`, so both rows must exist.
        if self.row_to_id.get(row) != Some(&id) || self.row_to_id.len() > self.values.nrows() {
            return Err(FlatCentroidsError::Inconsistent(id));
        }

        Ok(FlatCentroidChange {
            table: self,
            change: Change::Retire { id, row },
        })
    }

    fn nearest_lists(
        &self,
        anchor: ListId,
        count: usize,
        eligible: impl Fn(ListId) -> bool,
    ) -> Result<Vec<ListId>, Self::Error> {
        let center = self
            .get(anchor)
            .ok_or(FlatCentroidsError::UnknownList(anchor))?;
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

impl<E> Assign<E> for FlatCentroids
where
    SquaredL2: for<'a, 'b> PureDistanceFunction<&'a [f32], &'b [E], f32>,
{
    fn assign(&self, rows: rowmajor::Ref<'_, E>) -> Result<Vec<ListId>, Self::Error> {
        self.check_dim(rows.ncols())?;
        rows.rows()
            .map(|row| {
                self.iter_live()
                    .map(|(id, centroid)| (SquaredL2::evaluate(centroid, row), id))
                    .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
                    .map(|(_, id)| id)
                    .ok_or(FlatCentroidsError::NoCandidates)
            })
            .collect()
    }
}

impl<E> AssignAmong<E> for FlatCentroids
where
    SquaredL2: for<'a, 'b> PureDistanceFunction<&'a [f32], &'b [E], f32>,
{
    fn assign_among(
        &self,
        rows: rowmajor::Ref<'_, E>,
        lists: &[ListId],
    ) -> Result<Vec<ListId>, Self::Error> {
        self.check_dim(rows.ncols())?;
        let candidates = lists
            .iter()
            .map(|&id| {
                self.get(id)
                    .map(|centroid| (id, centroid))
                    .ok_or(FlatCentroidsError::UnknownList(id))
            })
            .collect::<Result<Vec<_>, _>>()?;
        rows.rows()
            .map(|row| {
                candidates
                    .iter()
                    .map(|&(id, centroid)| (SquaredL2::evaluate(centroid, row), id))
                    // Of equal minimums, `min_by` returns the first: the earlier list.
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .map(|(_, id)| id)
                    .ok_or(FlatCentroidsError::NoCandidates)
            })
            .collect()
    }
}

/// A [`FlatCentroids`] change that is ready to publish.
#[derive(Debug)]
#[must_use = "a prepared change takes effect only when published"]
pub struct FlatCentroidChange<'a> {
    table: &'a mut FlatCentroids,
    change: Change,
}

#[derive(Debug, Clone, Copy)]
enum Change {
    /// The first spare row holds the new centroid.
    Add(ListId),
    /// `row` holds the retiring centroid.
    Retire { id: ListId, row: usize },
}

impl CentroidChange for FlatCentroidChange<'_> {
    fn id(&self) -> ListId {
        match self.change {
            Change::Add(id) | Change::Retire { id, .. } => id,
        }
    }

    fn publish(self) {
        self.table.apply(self.change);
    }
}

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

    /// A row element. Samples are small integers, so every distance is exact: the table's kernels
    /// and the reference agree bit for bit, including on the ties that small integers make common.
    trait Element: Copy + Debug {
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
        table: FlatCentroids,
        reference: Reference,
        rng: StdRng,
        ctx: String,
        step: usize,
    }

    impl Harness {
        fn new(dim: usize, seed: u64, ctx: &str) -> Self {
            Self {
                table: FlatCentroids::new(dim),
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
                    .prepare_add(&center)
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
                    .prepare_retire(id)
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

            for (&id, centroid) in &self.reference.live {
                let got = self.table.get(id);
                assert_eq!(got, Some(centroid.as_slice()), "{ctx}: centroid of {id:?}");
            }
            for &id in &self.reference.retired {
                assert_eq!(self.table.get(id), None, "{ctx}: {id:?} should be retired");
            }
        }

        /// Check `assign` on random rows. The reference takes the live lists in `ListId` order, the
        /// order in which `assign` breaks ties.
        fn check_assign<E: Element>(&mut self)
        where
            SquaredL2: for<'a, 'b> PureDistanceFunction<&'a [f32], &'b [E], f32>,
        {
            let ctx = self.begin(format_args!("assign"));
            let dim = self.dim();
            let data: Vec<E> = sample(8 * dim, &mut self.rng);
            let rows = rowmajor::Ref::try_from_data(data.as_slice(), 8, dim).unwrap();

            let live: Vec<ListId> = self.reference.live.keys().copied().collect();
            let got = self
                .table
                .assign(rows)
                .unwrap_or_else(|err| panic!("{ctx}: {err}"));
            let expected: Vec<ListId> = rows
                .rows()
                .map(|row| self.reference.nearest(&live, row))
                .collect();
            assert_eq!(got, expected, "{ctx}");
        }

        /// Check `assign_among` on random rows, among a few shuffled lists with one repeated.
        fn check_assign_among<E: Element>(&mut self)
        where
            SquaredL2: for<'a, 'b> PureDistanceFunction<&'a [f32], &'b [E], f32>,
        {
            let ctx = self.begin(format_args!("assign_among"));
            let dim = self.dim();
            let data: Vec<E> = sample(8 * dim, &mut self.rng);
            let rows = rowmajor::Ref::try_from_data(data.as_slice(), 8, dim).unwrap();

            let live: Vec<ListId> = self.reference.live.keys().copied().collect();
            let mut lists: Vec<ListId> = live.choose_multiple(&mut self.rng, 3).copied().collect();
            lists.extend(lists.first().copied());
            lists.shuffle(&mut self.rng);

            let got = self
                .table
                .assign_among(rows, &lists)
                .unwrap_or_else(|err| panic!("{ctx}: {err}"));
            let expected: Vec<ListId> = rows
                .rows()
                .map(|row| self.reference.nearest(&lists, row))
                .collect();
            assert_eq!(got, expected, "{ctx}: lists {lists:?}");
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
    fn matches_reference<E: Element>(dim: usize, ctx: &str)
    where
        SquaredL2: for<'a, 'b> PureDistanceFunction<&'a [f32], &'b [E], f32>,
    {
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

            h.check_assign::<E>();
            h.check_assign_among::<E>();
            h.check_nearest_lists();
        }
    }

    #[test]
    fn f32_rows_match_the_reference() {
        matches_reference::<f32>(5, "f32");
    }

    #[test]
    fn f16_rows_match_the_reference() {
        matches_reference::<f16>(5, "f16");
    }

    #[test]
    fn zero_dimensional_rows_match_the_reference() {
        matches_reference::<f32>(0, "f32, dim 0");
    }

    /// Add and publish a list with centroid `center`.
    fn add(table: &mut FlatCentroids, center: &[f32]) -> ListId {
        let change = table.prepare_add(center).unwrap();
        let id = change.id();
        change.publish();
        id
    }

    #[test]
    fn rejected_calls_change_nothing() {
        use FlatCentroidsError::*;

        let mut table = FlatCentroids::new(2);
        let rows = rowmajor::Ref::row_vector(&[1.0f32, 2.0]);
        let empty = rowmajor::Ref::<f32>::try_from_data(&[], 0, 2).unwrap();

        // With no live lists, rows have no candidates, but an empty batch is fine.
        assert_matches!(table.assign(rows), Err(NoCandidates));
        assert_eq!(table.assign(empty).unwrap(), []);
        assert_eq!(table.assign_among(empty, &[]).unwrap(), []);

        let a = add(&mut table, &[0.0, 0.0]);
        let b = add(&mut table, &[4.0, 4.0]);
        table.prepare_retire(b).unwrap().publish();
        let before = table.clone();

        assert_matches!(
            table.prepare_add(&[0.0; 3]),
            Err(DimensionMismatch {
                expected: 2,
                actual: 3
            })
        );
        assert_matches!(table.prepare_retire(b), Err(UnknownList(id)) if id == b);
        let wide = rowmajor::Ref::row_vector(&[0.0f32; 3]);
        assert_matches!(
            table.assign(wide),
            Err(DimensionMismatch {
                expected: 2,
                actual: 3
            })
        );
        assert_matches!(
            table.assign_among(wide, &[a]),
            Err(DimensionMismatch {
                expected: 2,
                actual: 3
            })
        );
        assert_matches!(table.assign_among(rows, &[a, b]), Err(UnknownList(id)) if id == b);
        assert_matches!(table.assign_among(rows, &[]), Err(NoCandidates));
        assert_matches!(table.nearest_lists(b, 1, |_| true), Err(UnknownList(id)) if id == b);
        // The anchor is never its own neighbor.
        assert_eq!(table.nearest_lists(a, 1, |_| true).unwrap(), []);
        assert_eq!(table, before);

        // The last ID can be issued, and then none are left.
        table.next_id = Some(ListId::new(u32::MAX));
        assert_eq!(add(&mut table, &[1.0, 1.0]), ListId::new(u32::MAX));
        let before = table.clone();
        assert_matches!(table.prepare_add(&[1.0, 1.0]), Err(IdsExhausted));
        assert_eq!(table, before);
    }

    #[test]
    fn broken_bookkeeping_is_reported_instead_of_panicking() {
        use FlatCentroidsError::Inconsistent;

        let mut table = FlatCentroids::new(2);
        let a = add(&mut table, &[0.0, 0.0]);

        // `a` maps to a row past the live prefix.
        let mut broken = table.clone();
        broken.id_to_row.insert(a, 5);
        assert_matches!(broken.prepare_retire(a), Err(Inconsistent(id)) if id == a);

        // A live list without a row, so there is no last centroid to move or spare row to fill.
        let mut broken = table.clone();
        let phantom = ListId::new(7);
        broken.row_to_id.push(phantom);
        broken.id_to_row.insert(phantom, 1);
        assert_matches!(broken.prepare_retire(a), Err(Inconsistent(id)) if id == a);
        assert_matches!(broken.prepare_add(&[0.0, 0.0]), Err(Inconsistent(_)));
    }
}
