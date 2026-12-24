/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Fixed-width row encodings for packed posting lists.

mod plain;

use std::num::NonZeroUsize;

pub use plain::Plain;

/// A fixed-width encoding of input rows into storage units.
pub trait Format {
    /// The element type of an input row.
    type Element;

    /// The storage unit. An encoded row holds [`Self::width`] of them.
    type Unit: Copy + Default;

    /// Errors from [`Self::write_row`].
    type Error: std::error::Error + Send + Sync + 'static;

    /// Return the number of elements in an input row.
    fn logical_dim(&self) -> NonZeroUsize;

    /// Return the number of units in an encoded row.
    fn width(&self) -> NonZeroUsize;

    /// Encode `row` into `encoded`, overwriting every unit.
    ///
    /// # Errors
    ///
    /// Returns an error if the format cannot encode `row`. The contents of `encoded` are then
    /// unspecified.
    ///
    /// # Preconditions
    ///
    /// `row` must hold [`Self::logical_dim`] elements, and `encoded` must hold [`Self::width`]
    /// units. Implementations may panic otherwise.
    fn write_row(
        &self,
        row: &[Self::Element],
        encoded: &mut [Self::Unit],
    ) -> Result<(), Self::Error>;
}
