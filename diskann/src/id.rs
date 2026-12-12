/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_vector::contains::ContainsSimd;

///
pub trait Id:
    FindIn
    + std::cmp::Ord
    + std::hash::Hash
    + std::fmt::Debug
    + std::fmt::Display
    + bytemuck::Pod
    + Default
    + Send
    + Sync
{
}

impl<T> Id for T where
    T: FindIn
        + std::cmp::Ord
        + std::hash::Hash
        + std::fmt::Debug
        + std::fmt::Display
        + FindIn
        + bytemuck::Pod
        + Default
        + Send
        + Sync
{
}

pub trait FindIn: Sized {
    #[must_use]
    fn find_in(&self, haystack: &[Self]) -> bool;
}

impl FindIn for u32 {
    fn find_in(&self, haystack: &[Self]) -> bool {
        Self::contains_simd(haystack, *self)
    }
}

impl FindIn for u64 {
    fn find_in(&self, haystack: &[Self]) -> bool {
        Self::contains_simd(haystack, *self)
    }
}

///////////
// HasId //
///////////

/// Indicate an association with an id type.
pub trait HasId {
    type Id: Id;
}

impl<T> HasId for &T
where
    T: HasId,
{
    type Id = T::Id;
}

impl<T> HasId for &mut T
where
    T: HasId,
{
    type Id = T::Id;
}

#[cfg(any(test, feature = "testing"))]
macro_rules! has_id {
    ($T:ty = $Id:ty) => {
        impl $crate::HasId for $T {
            type Id = $Id;
        }
    };
}

#[cfg(any(test, feature = "testing"))]
pub(crate) use has_id;
