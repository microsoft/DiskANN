/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Tests that drive several modules together, sorted by the module they test, and the support that
//! they share. Tests of a single module are in that module's file.

pub(crate) mod alloc;
mod index;
mod lists;

use diskann::Id;
use half::f16;
use rand::{rngs::StdRng, Rng};

/// An input element that tests can generate and read back.
pub(crate) trait Element: Copy + std::fmt::Debug {
    /// A coordinate from [`grid`].
    fn sample(rng: &mut StdRng) -> Self;

    /// The coordinate of this element, computed without the row formats' conversion code.
    fn widen(self) -> f32;
}

/// A multiple of 1/64 in `[-1, 1]`, exact in `f32` and `f16`. Sums and products of a few such
/// coordinates are exact in `f32` in any order, so assignment's matrix product ranks centers
/// exactly as direct squared distances do, and equal rows tie exactly.
fn grid(rng: &mut StdRng) -> f32 {
    f32::from(rng.random_range(-64i8..=64)) / 64.0
}

impl Element for f32 {
    fn sample(rng: &mut StdRng) -> Self {
        grid(rng)
    }

    fn widen(self) -> f32 {
        self
    }
}

impl Element for f16 {
    fn sample(rng: &mut StdRng) -> Self {
        f16::from_f32(grid(rng))
    }

    fn widen(self) -> f32 {
        self.to_f32()
    }
}

/// `count` rows of `dim` elements from `rng`, one after another.
pub(crate) fn sample_rows<E: Element>(rng: &mut StdRng, count: usize, dim: usize) -> Vec<E> {
    (0..count * dim).map(|_| E::sample(rng)).collect()
}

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

/// Invokes `$scenarios!` with every posting-lists configuration, so that each set of
/// scenarios runs on all of them. `dim` is the row width of every configuration but the
/// one-dimensional one, and point IDs are `u32` in every configuration but the `u64` one.
///
/// A configuration names everything by its full path, so it builds in whatever module
/// `$scenarios!` puts it.
macro_rules! for_each_lists {
    ($scenarios:ident, dim = $dim:literal) => {
        $scenarios! {
            packed_f32 => $crate::test::for_each_lists!(@packed f32, u32, $dim),
            packed_f16 => $crate::test::for_each_lists!(@packed ::half::f16, u32, $dim),
            packed_f32_dim1 => $crate::test::for_each_lists!(@packed f32, u32, 1),
            packed_f32_u64 => $crate::test::for_each_lists!(@packed f32, u64, $dim),
        }
    };
    (@packed $element:ty, $id:ty, $dim:literal) => {
        $crate::lists::Packed::<_, $id>::new($crate::lists::Plain::<$element>::new(
            ::std::num::NonZeroUsize::new($dim).unwrap(),
        ))
    };
}
pub(crate) use for_each_lists;
