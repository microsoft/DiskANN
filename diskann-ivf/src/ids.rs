/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

/// The caller's identifier for a point, independent of where the point is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct PointId(u32);

impl PointId {
    /// Construct a new [`PointId`].
    pub const fn new(id: u32) -> Self {
        Self(id)
    }

    /// Return the underlying value.
    pub const fn value(self) -> u32 {
        self.0
    }
}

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
