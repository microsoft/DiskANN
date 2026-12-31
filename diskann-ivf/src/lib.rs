/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Online, in-memory inverted-file (IVF) indexing for DiskANN.

#![cfg_attr(
    not(test),
    warn(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

use std::ops::Deref;

use diskann_vector::conversion::CastFromSlice;
use half::f16;

// The router and the posting lists trust their caller, so only the index may call them. Export
// their types for building an index, but not the traits that operate on them.
mod centroids;
mod lists;

pub mod clustering;
mod index;
mod parallel;

#[cfg(test)]
mod test;

pub use centroids::Flat;
pub use clustering::{DimensionMismatch, KMeans};
pub use index::{config, BatchError, Config, IVFIndex, InvalidBatch, SeedError};
pub use lists::{Packed, Plain};
pub use parallel::Parallelism;

/// The identifier of a posting list and its centroid, independent of where either is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct ListId(u32);

impl ListId {
    /// Construct a new [`ListId`].
    pub const fn new(id: u32) -> Self {
        Self(id)
    }

    /// Return the underlying value.
    pub const fn value(self) -> u32 {
        self.0
    }
}

/// A borrowed or owned `T`, which may be unsized. [`AsF32`] returns one so that `f32` coordinates
/// are borrowed, and only narrower ones are copied.
pub(crate) enum MaybeOwned<'a, T: ?Sized> {
    Owned(Box<T>),
    Borrowed(&'a T),
}

impl<T: ?Sized> Deref for MaybeOwned<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        match self {
            Self::Owned(owned) => owned,
            Self::Borrowed(borrowed) => borrowed,
        }
    }
}

/// A coordinate that can be read as `f32`, the type that centers are fitted and compared in.
pub(crate) trait AsF32: Copy {
    /// Borrow `units` if they are `f32`, and widen a copy otherwise.
    fn as_f32(units: &[Self]) -> MaybeOwned<'_, [f32]>;
}

impl AsF32 for f32 {
    fn as_f32(units: &[f32]) -> MaybeOwned<'_, [f32]> {
        MaybeOwned::Borrowed(units)
    }
}

impl AsF32 for f16 {
    fn as_f32(units: &[f16]) -> MaybeOwned<'_, [f32]> {
        let mut widened = vec![0.0; units.len()];
        widened.as_mut_slice().cast_from_slice(units);
        MaybeOwned::Owned(widened.into_boxed_slice())
    }
}
