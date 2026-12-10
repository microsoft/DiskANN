/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Test support shared by the integration test targets.

use half::f16;
use rand::{rngs::StdRng, Rng};

/// An input element that tests can generate and read back.
pub(crate) trait Element: Copy + std::fmt::Debug {
    fn sample(rng: &mut StdRng) -> Self;

    /// The coordinate of this element, computed without the row formats' conversion code.
    fn widen(self) -> f32;
}

impl Element for f32 {
    fn sample(rng: &mut StdRng) -> Self {
        rng.random_range(-1.0..1.0)
    }

    fn widen(self) -> f32 {
        self
    }
}

impl Element for f16 {
    fn sample(rng: &mut StdRng) -> Self {
        f16::from_f32(rng.random_range(-1.0..1.0))
    }

    fn widen(self) -> f32 {
        self.to_f32()
    }
}
