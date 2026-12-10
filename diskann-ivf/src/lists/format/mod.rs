/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Fixed-width row encodings for packed posting lists.

mod plain;

use std::num::NonZeroUsize;

use thiserror::Error;

pub use plain::Plain;

/// Visible to the lists so that their tests can define failing formats.
pub(super) mod sealed {
    pub trait Sealed {}
}

/// Encodes each input row into a fixed number of storage units.
///
/// The lists check each row's length and size every slice before calling the format, which
/// never sees point or list IDs. The trait is sealed rather than private because the lists'
/// public `Element` type names [`Self::Element`].
pub trait RowFormat: sealed::Sealed {
    /// Element of an input row.
    type Element;

    /// Storage unit; an encoded row holds [`Self::encoded_width`] of them.
    type Unit: Copy + Default;

    /// A low-level failure that the lists wrap; it need not convert to `ANNError` itself.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Number of coordinates in an input row.
    fn logical_dim(&self) -> NonZeroUsize;

    /// Number of units in an encoded row.
    fn encoded_width(&self) -> NonZeroUsize;

    /// Encode `row` into `encoded`. On success every unit of `encoded` holds the encoding; on
    /// failure its contents are unspecified.
    fn write_row(
        &self,
        row: &[Self::Element],
        encoded: &mut [Self::Unit],
    ) -> Result<(), Self::Error>;
}

/// An input row or encoding buffer whose length does not match its format.
///
/// The lists size every slice they pass to a format, so this reports a bug rather than bad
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
