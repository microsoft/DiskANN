/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Stored rows, and the computations over them that list maintenance needs.

mod flat;
mod format;

use std::num::NonZeroUsize;

use diskann::error::StandardError;

pub use flat::{FlatStore, FlatStoreError};
pub use format::{LengthMismatch, Plain};

use crate::{
    clustering::{Centers, KMeans},
    ListId, PointId,
};

/// A point and the list in which the partition places it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Placement {
    id: PointId,
    list: ListId,
}

impl Placement {
    pub const fn new(id: PointId, list: ListId) -> Self {
        Self { id, list }
    }

    pub const fn id(&self) -> PointId {
        self.id
    }

    pub const fn list(&self) -> ListId {
        self.list
    }
}

/// A change of membership, not a change to the point's stored representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Relocation {
    id: PointId,
    from: ListId,
    to: ListId,
}

impl Relocation {
    pub const fn new(id: PointId, from: ListId, to: ListId) -> Self {
        Self { id, from, to }
    }

    pub const fn id(&self) -> PointId {
        self.id
    }

    pub const fn source(&self) -> ListId {
        self.from
    }

    pub const fn destination(&self) -> ListId {
        self.to
    }
}

/// The members of one list, in the partition's member order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Members<'a> {
    list: ListId,
    ids: &'a [PointId],
}

impl<'a> Members<'a> {
    pub const fn new(list: ListId, ids: &'a [PointId]) -> Self {
        Self { list, ids }
    }

    pub const fn list(&self) -> ListId {
        self.list
    }

    pub const fn ids(&self) -> &'a [PointId] {
        self.ids
    }
}

/// Owns stored rows, and computes over them for list maintenance so that rows never leave the
/// store. Routing, posting-list membership and search are separate concerns.
///
/// Each mutating call changes at most one point and is all-or-nothing: on `Err`, live rows and
/// their placements must be unchanged. The partition relies on this to publish each membership
/// change *after* the store accepts it.
pub trait VectorStore {
    /// Element of an input row. A row holds [`Self::logical_dim`] elements.
    type Element;

    /// Backend failure, kept concrete until a caller needs an algorithm-level error.
    type Error: StandardError;

    /// Number of coordinates per row, not the size of its encoded payload.
    fn logical_dim(&self) -> NonZeroUsize;

    /// Open an empty list. An ID-keyed store need not change its layout.
    fn create_list(&mut self, list: ListId) -> Result<(), Self::Error>;

    /// Release any list-local storage. The partition has already verified the list is empty.
    fn retire_empty_list(&mut self, list: ListId) -> Result<(), Self::Error>;

    /// Own the contents of `row` under `point`.
    ///
    /// # Errors
    /// Reject a row of the wrong length, an already-stored point, or an unencodable row.
    fn insert(&mut self, point: Placement, row: &[Self::Element]) -> Result<(), Self::Error>;

    /// Relocate a live point without re-encoding it or changing its interpretation.
    fn relocate(&mut self, change: Relocation) -> Result<(), Self::Error>;

    /// Remove a live point from its source list in the store.
    fn remove(&mut self, point: Placement) -> Result<(), Self::Error>;

    /// Fit `kmeans` to the rows of `members`, taken in member order.
    ///
    /// # Errors
    /// A member is not stored, a row cannot be decoded, or the fit fails.
    fn fit_centers(&self, members: Members<'_>, kmeans: &KMeans) -> Result<Centers, Self::Error>;

    /// The index of each member's nearest center, in member order, as [`Centers::nearest`]
    /// chooses it. A store that keeps rows encoded may compare them approximately.
    ///
    /// # Errors
    /// The centers are not [`Self::logical_dim`] wide, a member is not stored, or a row cannot
    /// be decoded.
    fn nearest_centers(
        &self,
        members: Members<'_>,
        centers: &Centers,
    ) -> Result<Vec<usize>, Self::Error>;
}
