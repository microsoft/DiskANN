/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Test support shared by the integration test targets.

use diskann_ivf::PointId;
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

pub(crate) fn point_ids(ids: &[u32]) -> Vec<PointId> {
    ids.iter().copied().map(PointId::new).collect()
}

/// Numbered steps, for assertion messages.
pub(crate) struct Steps {
    ctx: String,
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

/// Invokes `$scenarios!` with every posting-lists configuration, so that each test target runs
/// its scenarios on all of them. `dim` is the row width of every configuration but the
/// one-dimensional one.
///
/// A configuration names everything by its full path, so it builds in whatever module
/// `$scenarios!` puts it.
macro_rules! for_each_lists {
    ($scenarios:ident, dim = $dim:literal) => {
        $scenarios! {
            packed_f32 => $crate::common::for_each_lists!(@packed f32, $dim),
            packed_f16 => $crate::common::for_each_lists!(@packed ::half::f16, $dim),
            packed_f32_dim1 => $crate::common::for_each_lists!(@packed f32, 1),
        }
    };
    (@packed $element:ty, $dim:literal) => {
        ::diskann_ivf::lists::PackedLists::new(::diskann_ivf::lists::Plain::<$element>::new(
            ::std::num::NonZeroUsize::new($dim).unwrap(),
        ))
    };
}
pub(crate) use for_each_lists;
