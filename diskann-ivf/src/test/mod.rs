/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Tests that drive several modules together, sorted by the module they test, and the support that
//! all tests share. Tests of a single module are in that module's file.

pub(crate) mod alloc;
mod index;
mod lists;

use std::num::NonZeroUsize;

use diskann::Id;
use diskann_utils::views::rowmajor;
use half::f16;
use rand::{rngs::StdRng, Rng};

use crate::{
    clustering::Centers,
    lists::{Fit, Moves, MovesTo, Postings},
    KMeans, ListId,
};

//--------//
// Values //
//--------//

/// An input element that tests can generate and read back.
pub(crate) trait Element: Copy + std::fmt::Debug {
    /// Convert `x`, which is exact in this type.
    fn narrow(x: f32) -> Self;

    /// Convert back to `f32`, without the crate's own conversion code.
    fn widen(self) -> f32;
}

impl Element for f32 {
    fn narrow(x: f32) -> Self {
        x
    }

    fn widen(self) -> f32 {
        self
    }
}

impl Element for f16 {
    fn narrow(x: f32) -> Self {
        f16::from_f32(x)
    }

    fn widen(self) -> f32 {
        self.to_f32()
    }
}

pub(crate) fn widen<E: Element>(row: &[E]) -> Vec<f32> {
    row.iter().map(|&x| x.widen()).collect()
}

/// `count` rows of `dim` elements, one after another.
///
/// Each coordinate is a multiple of 1/64 in `[-1, 1]`, exact in `f32` and `f16`. Sums and products
/// of a few of them are exact in `f32` in any order, so assignment's matrix product ranks centers
/// exactly as direct squared distances do, and equal rows tie exactly.
pub(crate) fn sample_rows<E: Element>(rng: &mut StdRng, count: usize, dim: usize) -> Vec<E> {
    (0..count * dim)
        .map(|_| E::narrow(f32::from(rng.random_range(-64i8..=64)) / 64.0))
        .collect()
}

/// `len` integers in `[-3, 3]`, so that every distance is exact and ties are common.
pub(crate) fn small_integers<E: Element>(rng: &mut StdRng, len: usize) -> Vec<E> {
    (0..len)
        .map(|_| E::narrow(f32::from(rng.random_range(-3i8..=3))))
        .collect()
}

pub(crate) fn size(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

pub(crate) fn kmeans(k: usize, iterations: usize) -> KMeans {
    KMeans::new(size(k), iterations)
}

/// View `data` as rows of `dim` elements.
pub(crate) fn rows<T>(data: &[T], dim: usize) -> rowmajor::Ref<'_, T> {
    rowmajor::Ref::try_from_data(data, data.len() / dim, dim).unwrap()
}

/// One center per `dim` values of `data`.
pub(crate) fn centers(data: Vec<f32>, dim: usize) -> Centers {
    let count = data.len() / dim;
    Centers::new(rowmajor::Owned::try_from_data(data.into(), count, dim).unwrap()).unwrap()
}

//--------//
// Points //
//--------//

/// A point ID type whose IDs tests name by number.
pub(crate) trait TestId: Id {
    /// The ID that tests call `number`.
    fn from_number(number: u32) -> Self;

    /// The number that tests call this ID.
    fn number(self) -> u32;
}

impl TestId for u32 {
    fn from_number(number: u32) -> Self {
        number
    }

    fn number(self) -> u32 {
        self
    }
}

/// Every ID is above `u32::MAX`, so truncating one changes it.
impl TestId for u64 {
    fn from_number(number: u32) -> Self {
        u64::from(number) + (1 << 32)
    }

    fn number(self) -> u32 {
        u32::try_from(self - (1 << 32)).unwrap()
    }
}

/// The IDs that tests call `numbers`.
pub(crate) fn point_ids<I: TestId>(numbers: &[u32]) -> Vec<I> {
    numbers.iter().copied().map(I::from_number).collect()
}

/// Moves of each group of points to its list.
pub(crate) fn moves<I: TestId>(groups: &[(ListId, &[u32])]) -> Moves<I> {
    let groups = groups.iter().map(|&(to, ids)| MovesTo {
        to,
        points: point_ids(ids),
    });
    Moves::new(groups.collect())
}

/// Open the lists `live` in `lists`.
pub(crate) fn with_lists<L: Postings>(mut lists: L, live: &[ListId]) -> L {
    for &list in live {
        lists.create_list(list).unwrap();
    }
    lists
}

//------------//
// References //
//------------//

/// The squared L2 distance between `a` and `b`.
pub(crate) fn distance(a: &[f32], b: &[f32]) -> f32 {
    std::iter::zip(a, b).map(|(a, b)| (a - b).powi(2)).sum()
}

/// The position of the first of `centers` nearest to `row`.
pub(crate) fn nearest<'a>(centers: impl IntoIterator<Item = &'a [f32]>, row: &[f32]) -> usize {
    let distances = centers.into_iter().map(|center| distance(center, row));
    let (first, _) = distances
        .enumerate()
        .min_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap();
    first
}

/// The stored rows of `list`, in member order. Fitting one center per member with no iterations
/// returns them.
pub(crate) fn stored_rows<L: Fit>(lists: &L, list: ListId) -> Vec<Vec<f32>> {
    match lists.members(list).map_or(0, <[_]>::len) {
        0 => Vec::new(),
        k => {
            let centers = lists.fit(list, &kmeans(k, 0)).unwrap();
            centers.rows().map(<[f32]>::to_vec).collect()
        }
    }
}

//---------//
// Running //
//---------//

/// Numbered steps, for assertion messages.
pub(crate) struct Steps {
    /// Names the run in assertion messages.
    ctx: String,
    /// The number of steps so far.
    step: usize,
}

impl Steps {
    /// `ctx` names the run in every message, for example its configuration and seed.
    pub(crate) fn new(ctx: String) -> Self {
        Self { ctx, step: 0 }
    }

    /// Start the next step and return its context for assertion messages.
    pub(crate) fn begin(&mut self, step: std::fmt::Arguments<'_>) -> String {
        self.step += 1;
        format!("{}, step {}: {step}", self.ctx, self.step)
    }
}

/// Runs each scenario as a test on every posting-lists configuration, in a module named after the
/// configuration. A scenario takes a function that builds empty lists, and that name.
///
/// `dim` is the row width of every configuration but the one-dimensional one.
macro_rules! for_each_lists {
    (dim = $dim:literal, $scenarios:tt) => {
        $crate::test::for_each_lists!(@packed_f32: f32, u32, $dim, $scenarios);
        $crate::test::for_each_lists!(@packed_f16: half::f16, u32, $dim, $scenarios);
        $crate::test::for_each_lists!(@packed_f32_dim1: f32, u32, 1, $scenarios);
        $crate::test::for_each_lists!(@packed_f32_u64: f32, u64, $dim, $scenarios);
    };
    (@$name:ident: $element:ty, $id:ty, $dim:literal, [$($scenario:ident),+]) => {
        mod $name {
            use $crate::{lists::{Packed, Plain}, test::size};

            $(
                #[test]
                fn $scenario() {
                    let lists = || Packed::<_, $id>::new(Plain::<$element>::new(size($dim)));
                    super::$scenario(lists, stringify!($name));
                }
            )+
        }
    };
}
pub(crate) use for_each_lists;
