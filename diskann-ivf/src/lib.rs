/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Online, in-memory inverted-file (IVF) indexing for DiskANN.

pub mod centroids;
pub mod clustering;
mod index;
pub mod lists;
mod parallel;

pub use clustering::{DimensionMismatch, KMeans};
pub use index::{config, BatchError, Config, IVFIndex, SeedError};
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
