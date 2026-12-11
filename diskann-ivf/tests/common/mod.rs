/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Test support shared by the integration test targets.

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
