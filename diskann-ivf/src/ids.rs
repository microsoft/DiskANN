/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

/// Caller-supplied identity of a point. It is not a storage slot or a posting-list offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct PointId(u32);

impl PointId {
    pub const fn new(id: u32) -> Self {
        Self(id)
    }

    pub const fn value(self) -> u32 {
        self.0
    }
}

/// Identity of a posting list and its centroid, independent of the centroid's physical row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(transparent)]
pub struct ListId(u32);

impl ListId {
    pub const fn new(id: u32) -> Self {
        Self(id)
    }

    pub const fn value(self) -> u32 {
        self.0
    }
}
