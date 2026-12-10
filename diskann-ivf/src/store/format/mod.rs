/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Fixed-width row encodings for the flat store.

mod plain;

use std::num::NonZeroUsize;

use thiserror::Error;

pub use plain::Plain;

/// Visible to the store so its tests can define failing formats.
pub(super) mod sealed {
    pub trait Sealed {}
}

/// Writes input rows into fixed-width slots and decodes slots back into `f32` coordinates.
///
/// The store checks each row's length and sizes every slice before calling the format, which
/// never sees point IDs, list IDs, or free slots. The trait is sealed rather than private
/// because the store's public `Element` type names [`Self::Element`].
pub trait RowFormat: sealed::Sealed {
    /// Element of an input row.
    type Element;

    /// Storage unit; each slot holds [`Self::slot_width`] of them.
    type Unit: Copy + Default;

    /// A low-level failure that the store wraps; it need not convert to `ANNError` itself.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Number of elements in an input row and of coordinates decoded from a slot.
    fn logical_dim(&self) -> NonZeroUsize;

    /// Number of units in each slot.
    fn slot_width(&self) -> usize;

    /// Encode `row` into `slot`. On success every unit of `slot` holds the encoding; on failure
    /// its contents are unspecified.
    fn write_row(&self, row: &[Self::Element], slot: &mut [Self::Unit]) -> Result<(), Self::Error>;

    /// Decode `slot` into `out`, one coordinate per element of an input row.
    fn decode(&self, slot: &[Self::Unit], out: &mut [f32]) -> Result<(), Self::Error>;
}

/// A row, slot, or output buffer whose length does not match its format.
///
/// The store sizes every slice it passes to a format, so this reports a bug rather than bad
/// input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("expected {expected} elements but found {actual}")]
pub struct LengthMismatch {
    expected: usize,
    actual: usize,
}

impl LengthMismatch {
    fn check(expected: usize, actual: usize) -> Result<(), Self> {
        if expected == actual {
            Ok(())
        } else {
            Err(Self { expected, actual })
        }
    }
}
