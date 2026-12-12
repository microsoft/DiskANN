/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Fixed-width row encodings for packed posting lists.

mod plain;

use std::num::NonZeroUsize;

use thiserror::Error;

pub use plain::Plain;

// Visible to the lists so that their tests can define failing formats.
pub(super) mod sealed {
    /// Restricts [`Format`](super::Format) to this crate's formats.
    pub trait Sealed {}
}

/// A fixed-width encoding of input rows into storage units.
///
/// The posting lists pass `row` slices of [`Self::logical_dim`] elements and `encoded` slices of
/// [`Self::width`] units.
pub trait Format: sealed::Sealed {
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
    /// Return an error unless `actual == expected`.
    fn check(expected: usize, actual: usize) -> Result<(), Self> {
        if expected == actual {
            Ok(())
        } else {
            Err(Self { expected, actual })
        }
    }
}
