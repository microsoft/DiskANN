/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Build-side storage for points whose destinations have already been chosen.

use diskann::error::StandardError;
use diskann_utils::views::rowmajor;

use crate::{ListId, PointId};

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

/// Owns stored rows. Routing, posting-list membership and search are separate concerns.
///
/// Each mutating call is all-or-nothing: on `Err`, live rows and their placements must be
/// unchanged. The partition relies on this to publish its membership changes *after* success.
pub trait VectorStore {
    /// Input batch accepted by this store. The partition forwards it without inspecting rows.
    type Vectors<'a>;

    /// Backend failure, kept concrete until a caller needs an algorithm-level error.
    type Error: StandardError;

    /// Number of fitting coordinates per row, not the size of its encoded payload.
    fn logical_dim(&self) -> usize;

    /// Open an empty list. An ID-keyed store need not change its layout.
    fn create_list(&mut self, list: ListId) -> Result<(), Self::Error>;

    /// Release any list-local storage. The partition has already verified the list is empty.
    fn retire_empty_list(&mut self, list: ListId) -> Result<(), Self::Error>;

    /// Own the contents of row `i` under `placements[i]`.
    ///
    /// # Errors
    /// Reject mismatched row counts, invalid dimensions, or unencodable rows before publishing
    /// any point in this call. This includes a nonempty batch with no placements.
    fn insert(
        &mut self,
        placements: &[Placement],
        vectors: Self::Vectors<'_>,
    ) -> Result<(), Self::Error>;

    /// Relocate live points without re-encoding them or changing their interpretation.
    fn relocate(&mut self, moves: &[Relocation]) -> Result<(), Self::Error>;

    /// Remove the listed live points from their source lists in the store.
    fn remove(&mut self, points: &[Placement]) -> Result<(), Self::Error>;

    /// Gather fitting coordinates into caller scratch in placement order.
    ///
    /// # Errors
    /// Return an error if a point is unavailable, decoding fails, or the output shape is not
    /// `points.len()` by [`Self::logical_dim`]. Values for encoded points may be approximate.
    fn read_for_fit(
        &self,
        points: &[Placement],
        out: rowmajor::Mut<'_, f32>,
    ) -> Result<(), Self::Error>;
}
