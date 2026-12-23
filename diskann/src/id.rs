/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_vector::contains::ContainsSimd;

//----//
// Id //
//----//

/// DiskANN uses [`Id`]s to uniquely identify vector elements.
///
/// These are used to obtain unique elements and perform general book-keeping within workspace
/// data structure. Thus, they need to be orderable, hashable, and cheap to move around.
pub trait Id:
    FindIn
    + std::cmp::Ord
    + std::hash::Hash
    + std::fmt::Debug
    + std::fmt::Display
    + Copy
    + Default
    + Send
    + Sync
    + 'static
{
}

impl<T> Id for T where
    T: FindIn
        + std::cmp::Ord
        + std::hash::Hash
        + std::fmt::Debug
        + std::fmt::Display
        + Copy
        + Default
        + Send
        + Sync
        + 'static
{
}

//-------//
// HasId //
//-------//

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

//--------//
// FindIn //
//--------//

/// Efficiently report whether `self` is present in a slice.
///
/// This is a hot function within DiskANN algorithms and should be efficient over a range
/// of slice sizes.
pub trait FindIn: PartialEq + Sized {
    /// Return `true` if and only if `self` is in `haystack`.
    ///
    /// The implementation must agree with [`PartialEq`].
    #[must_use]
    fn find_in(&self, haystack: &[Self]) -> bool {
        haystack.contains(self)
    }
}

impl FindIn for u32 {
    #[inline]
    fn find_in(&self, haystack: &[Self]) -> bool {
        Self::contains_simd(haystack, *self)
    }
}

impl FindIn for u64 {
    #[inline]
    fn find_in(&self, haystack: &[Self]) -> bool {
        Self::contains_simd(haystack, *self)
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, std::hash::Hash, Default)]
    struct Wrapper(u32);

    impl FindIn for Wrapper {}

    #[test]
    fn find_in_defaults() {
        let empty: &[Wrapper] = &[];
        let haystack = &[Wrapper(10), Wrapper(20), Wrapper(30)];

        assert!(!Wrapper(1).find_in(empty));

        assert!(Wrapper(10).find_in(haystack));
        assert!(Wrapper(20).find_in(haystack));
        assert!(Wrapper(30).find_in(haystack));

        assert!(!Wrapper(0).find_in(haystack));
    }
}
