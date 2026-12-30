/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::num::NonZeroUsize;

/// An unsigned number of bytes.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Bytes(usize);

impl Bytes {
    /// The approximate number of bytes in a CPU cache line.
    pub const CACHELINE: Self = Self::new(64);

    /// Zero bytes.
    pub const ZERO: Self = Self::new(0);

    /// Construct a new [`Bytes`].
    #[inline]
    pub const fn new(bytes: usize) -> Self {
        Self(bytes)
    }

    /// Return the current value of `self`.
    #[inline]
    pub const fn value(self) -> usize {
        self.0
    }

    /// Add `self` and `other`, returning `None` if the sum would overflow `usize`.
    #[inline]
    #[cfg(any(test, feature = "quantization", feature = "integration-test"))]
    pub(crate) const fn checked_add(self, other: Bytes) -> Option<Bytes> {
        match self.value().checked_add(other.value()) {
            Some(v) => Some(Bytes::new(v)),
            None => None,
        }
    }

    /// Multiply `self` and `other`, returning `None` if the sum would overflow `usize`.
    #[inline]
    pub(crate) const fn checked_mul(self, other: usize) -> Option<Bytes> {
        match self.value().checked_mul(other) {
            Some(v) => Some(Bytes::new(v)),
            None => None,
        }
    }

    /// Subtract `other` from `self` without checking for underflow.
    #[inline]
    pub(crate) const fn unchecked_sub(self, other: Bytes) -> Bytes {
        Self::new(self.value() - other.value())
    }

    /// Return the smallest multiple of `other` greater-than or equal to `self`.
    ///
    /// Returns `None` if the next multiple exceeds `usize::MAX`.
    #[inline]
    pub(crate) const fn checked_next_multiple_of(self, other: Bytes) -> Option<Bytes> {
        match self.value().checked_next_multiple_of(other.value()) {
            Some(v) => Some(Bytes::new(v)),
            None => None,
        }
    }

    /// Return the size of `T` in [`Bytes`].
    #[inline]
    pub const fn size_of<T>() -> Self {
        Self::new(std::mem::size_of::<T>())
    }

    /// Return `true` if `self` is zero.
    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }
}

impl std::fmt::Display for Bytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} bytes", self.value())
    }
}

/// An alignment for an allocation.
///
/// All alignments are guaranteed to be powers of two.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(transparent)]
pub struct Align(NonZeroUsize);

impl Align {
    /// Construct a new [`Align`] from `value`, returning `None` if `value` is not a power
    /// of two.
    pub const fn new(value: usize) -> Option<Self> {
        match NonZeroUsize::new(value) {
            Some(value) => {
                if value.is_power_of_two() {
                    Some(Self(value))
                } else {
                    None
                }
            }
            None => None,
        }
    }

    /// Return the raw value of `self`.
    pub const fn value(self) -> usize {
        self.0.get()
    }

    /// Construct a new [`Align`] with the raw `value`.
    ///
    /// # Safety
    ///
    /// `value` must be a power of two.
    pub const unsafe fn new_unchecked(value: usize) -> Self {
        debug_assert!(value.is_power_of_two());

        // SAFETY: powers of two must be non-zero.
        Self(unsafe { NonZeroUsize::new_unchecked(value) })
    }

    /// Return the alignment of a type `T`.
    pub const fn of<T>() -> Self {
        // SAFETY: `std::mem::align_of` is guaranteed to return a power of 2.
        unsafe { Self::new_unchecked(std::mem::align_of::<T>()) }
    }

    /// Construct a new [`Align`] from a [`std::alloc::Layout`].
    pub const fn from_layout(layout: std::alloc::Layout) -> Self {
        // SAFETY: `Layout::align` is guaranteed to be a power of 2.
        unsafe { Self::new_unchecked(layout.align()) }
    }

    // Constants.
    pub const _1: Self = Self::new(1).unwrap();
    pub const _2: Self = Self::new(2).unwrap();
    pub const _4: Self = Self::new(4).unwrap();
    pub const _8: Self = Self::new(8).unwrap();
    pub const _16: Self = Self::new(16).unwrap();
    pub const _32: Self = Self::new(32).unwrap();
    pub const _64: Self = Self::new(64).unwrap();
    pub const _128: Self = Self::new(128).unwrap();
    pub const _256: Self = Self::new(256).unwrap();
    pub const _512: Self = Self::new(512).unwrap();
    pub const _1024: Self = Self::new(1024).unwrap();
    pub const _2048: Self = Self::new(2048).unwrap();
    pub const _4096: Self = Self::new(4096).unwrap();
}

impl std::fmt::Display for Align {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

//-------------------------//
// General Number Wrappers //
//-------------------------//

macro_rules! typed_int {
    ($(#[$doc:meta])* $vis:vis $name:ident ($vis_inner:vis $T:ty)) => {
        $(#[$doc])*
        #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
        #[repr(transparent)]
        $vis struct $name($vis_inner $T);

        impl $name {
            #[allow(unused)]
            $vis const fn new(value: $T) -> Self {
                Self(value)
            }

            $vis const fn value(self) -> $T {
                self.0
            }
        }

        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, concat!(stringify!($name), "({})"), self.value())
            }
        }
    };
}

typed_int!(
    /// The number of distinct slots a [`crate::Index`] has capacity for. This is logically
    /// distinct from [`IdLimit`], which may be greater due to immutable points within a
    /// storage container.
    pub Capacity(usize)
);

typed_int!(
    /// The maximum degree of an adjacency list.
    pub MaxDegree(usize)
);

typed_int!(
    /// One larger than the maximum ID that a [`crate::Index`], or other such store in this
    /// crate can access in-bounds.
    ///
    /// This implies that access to ids `[0..self)` are in-bounds.
    ///
    /// [`Capacity`] is related, but the [`IdLimit`] for a collection may be larger due to
    /// immutable points.
    pub IdLimit(u32)
);

impl IdLimit {
    /// An [`IdLimit`] value that can never be [`Self::is_in_bounds`].
    ///
    /// As such, this constant can be used as a sentinel value, indicating a slot reservation
    /// or uninitialized slot.
    ///
    /// This is enabled by the exclusive upper-bound on ranges described by [`IdLimit`].
    pub(crate) const SENTINEL: IdLimit = IdLimit::new(u32::MAX);

    /// Return `true` if `i` is within `[0..self)`.
    pub const fn is_in_bounds(self, i: u32) -> bool {
        i < self.value()
    }

    /// Return the [`Self::value`] as a [`usize`].
    pub const fn as_usize(self) -> usize {
        // We cannot use the `IntoUsize` trait in a const function unfortunately.
        //
        // Instead, we need to re-create the check that makes this conversion safe.
        const {
            assert!(std::mem::size_of::<u32>() <= std::mem::size_of::<usize>());
        }

        self.value() as usize
    }
}

//-----------//
// Test Only //
//-----------//

#[cfg(test)]
typed_int!(
    /// Used in test data structures to track the logical ID of an entry.
    #[derive(Hash)]
    pub(crate) LogicalId(pub(crate) usize)
);

#[cfg(test)]
typed_int!(
    /// Used in test data structures to track the logical ID of an entry.
    #[derive(Hash)]
    pub(crate) SlotId(pub(crate) u32)
);

///////////
// Range //
///////////

/// A specialization of `std::ops::Range` containing points in `[start, end)` with the
/// following properties:
///
/// 1. Start and end are guaranteed to be non-decreasing.
/// 2. It is [`Copy`].
/// 3. It does not implement [`Iterator`].
#[derive(Debug, Clone, Copy)]
pub struct Range {
    start: u32,
    end: u32,
}

impl Range {
    /// Construct a new [`Range`] if `end >= start`.
    pub const fn new(start: u32, end: u32) -> Option<Self> {
        if end < start {
            None
        } else {
            Some(Self { start, end })
        }
    }

    /// Construct a new range over `[start, start + offset)`.
    ///
    /// Returns `None` if `start + offset` overflows `u32::MAX`.
    pub const fn start_plus(start: u32, offset: u32) -> Option<Self> {
        match start.checked_add(offset) {
            Some(end) => Some(Self { start, end }),
            None => None,
        }
    }

    /// Construct a new range over `[start, start + offset)`.
    ///
    /// Returns `None` if `start`, `offset`, or `start + offset` exceed `u32::MAX`.
    pub const fn start_plus_usize(start: usize, offset: usize) -> Option<Self> {
        let start = match const_convert(start) {
            Some(start) => start,
            None => return None,
        };

        let offset = match const_convert(offset) {
            Some(offset) => offset,
            None => return None,
        };

        Self::start_plus(start, offset)
    }

    /// Return the length of the [`Range`].
    pub const fn len(&self) -> usize {
        const { assert!(std::mem::size_of::<usize>() >= std::mem::size_of::<u32>()) };
        (self.end - self.start) as usize
    }

    /// Return `true` only if `self.len() == 0`.
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return the start of the range.
    pub const fn start(&self) -> u32 {
        self.start
    }

    /// Return the end of the range.
    pub const fn end(&self) -> u32 {
        self.end
    }

    /// Return `true` only if `id` is within `self`.
    #[must_use = "this function has no side-effects"]
    pub const fn contains(&self, id: u32) -> bool {
        id >= self.start && id < self.end
    }

    /// Return an iterator over all items in the range.
    pub const fn iter(&self) -> std::ops::Range<u32> {
        self.start()..self.end()
    }
}

const fn const_convert(x: usize) -> Option<u32> {
    if x > (u32::MAX as usize) {
        None
    } else {
        Some(x as u32)
    }
}

impl IntoIterator for Range {
    type Item = u32;
    type IntoIter = std::ops::Range<u32>;

    fn into_iter(self) -> std::ops::Range<u32> {
        self.iter()
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_and_value_roundtrip() {
        assert_eq!(Bytes::new(42).value(), 42);
        assert_eq!(Bytes::new(0).value(), 0);
    }

    #[test]
    fn cacheline_constant() {
        assert_eq!(Bytes::CACHELINE, Bytes::new(64));
    }

    #[test]
    fn size_of_returns_correct_size() {
        assert_eq!(Bytes::size_of::<u8>(), Bytes::new(1));
        assert_eq!(Bytes::size_of::<u64>(), Bytes::new(8));
        assert_eq!(Bytes::size_of::<[u8; 128]>(), Bytes::new(128));
    }

    #[test]
    fn checked_add_success() {
        assert_eq!(
            Bytes::new(10).checked_add(Bytes::new(20)),
            Some(Bytes::new(30))
        );
    }

    #[test]
    fn checked_add_overflow() {
        assert_eq!(Bytes::new(usize::MAX).checked_add(Bytes::new(1)), None);
    }

    #[test]
    fn checked_mul_success() {
        assert_eq!(Bytes::new(64).checked_mul(4), Some(Bytes::new(256)));
    }

    #[test]
    fn checked_mul_overflow() {
        assert_eq!(Bytes::new(usize::MAX).checked_mul(2), None);
    }

    #[test]
    fn checked_mul_by_zero() {
        assert_eq!(Bytes::new(100).checked_mul(0), Some(Bytes::new(0)));
    }

    #[test]
    fn unchecked_sub() {
        assert_eq!(
            Bytes::new(100).unchecked_sub(Bytes::new(30)),
            Bytes::new(70)
        );
    }

    #[test]
    fn checked_next_multiple_of_already_aligned() {
        assert_eq!(
            Bytes::new(128).checked_next_multiple_of(Bytes::new(64)),
            Some(Bytes::new(128))
        );
    }

    #[test]
    fn checked_next_multiple_of_rounds_up() {
        assert_eq!(
            Bytes::new(100).checked_next_multiple_of(Bytes::new(64)),
            Some(Bytes::new(128))
        );
    }

    #[test]
    fn checked_next_multiple_of_overflow() {
        assert_eq!(
            Bytes::new(usize::MAX).checked_next_multiple_of(Bytes::new(2)),
            None
        );
    }

    #[test]
    fn ordering() {
        assert!(Bytes::new(10) < Bytes::new(20));
        assert!(Bytes::new(20) > Bytes::new(10));
        assert_eq!(Bytes::new(5), Bytes::new(5));
    }

    #[test]
    fn display() {
        assert_eq!(format!("{}", Bytes::new(256)), "256 bytes");
    }

    // Align tests

    #[test]
    fn align_new_power_of_two() {
        assert_eq!(Align::new(1).unwrap().value(), 1);
        assert_eq!(Align::new(2).unwrap().value(), 2);
        assert_eq!(Align::new(64).unwrap().value(), 64);
        assert_eq!(Align::new(4096).unwrap().value(), 4096);
    }

    #[test]
    fn align_new_rejects_zero() {
        assert!(Align::new(0).is_none());
    }

    #[test]
    fn align_new_rejects_non_power_of_two() {
        assert!(Align::new(3).is_none());
        assert!(Align::new(5).is_none());
        assert!(Align::new(6).is_none());
        assert!(Align::new(100).is_none());
    }

    #[test]
    fn align_of_matches_std() {
        assert_eq!(Align::of::<()>().value(), 1);
        assert_eq!(Align::of::<u8>().value(), std::mem::align_of::<u8>());
        assert_eq!(Align::of::<u64>().value(), std::mem::align_of::<u64>());
        assert_eq!(Align::of::<u128>().value(), std::mem::align_of::<u128>());
    }

    #[test]
    fn align_from_layout() {
        let layout = std::alloc::Layout::from_size_align(256, 128).unwrap();
        assert_eq!(Align::from_layout(layout).value(), 128);
    }

    #[test]
    fn align_constants() {
        assert_eq!(Align::_1.value(), 1);
        assert_eq!(Align::_2.value(), 2);
        assert_eq!(Align::_4.value(), 4);
        assert_eq!(Align::_8.value(), 8);
        assert_eq!(Align::_16.value(), 16);
        assert_eq!(Align::_32.value(), 32);
        assert_eq!(Align::_64.value(), 64);
        assert_eq!(Align::_128.value(), 128);
        assert_eq!(Align::_256.value(), 256);
        assert_eq!(Align::_512.value(), 512);
        assert_eq!(Align::_1024.value(), 1024);
        assert_eq!(Align::_2048.value(), 2048);
        assert_eq!(Align::_4096.value(), 4096);
    }

    #[test]
    fn align_ordering() {
        assert!(Align::_1 < Align::_64);
        assert!(Align::_128 > Align::_64);
        assert_eq!(Align::_32, Align::new(32).unwrap());
    }

    #[test]
    fn align_display() {
        assert_eq!(format!("{}", Align::_64), "64");
    }

    //-------//
    // Range //
    //-------//

    #[test]
    fn test_range() {
        // Constructors.
        for (start, end) in [
            (0, 0),
            (0, 1),
            (3, 7),
            (7, 7),
            (0, u32::MAX),
            (u32::MAX - 1, u32::MAX),
            (u32::MAX, u32::MAX),
        ] {
            let offset = end - start;
            for range in [
                Range::new(start, end).unwrap(),
                Range::start_plus(start, offset).unwrap(),
                Range::start_plus_usize(start as usize, offset as usize).unwrap(),
            ] {
                assert_eq!(range.start(), start);
                assert_eq!(range.end(), end);
                assert_eq!(range.len(), offset as usize);
                assert_eq!(range.is_empty(), start == end);
                assert_eq!(range.iter(), start..end);
                assert_eq!(range.into_iter(), start..end);
            }
        }

        for (start, end) in [(1, 0), (7, 3), (u32::MAX, 0)] {
            assert!(Range::new(start, end).is_none());
        }

        for (start, offset) in [(u32::MAX, 1), (1, u32::MAX), (u32::MAX, u32::MAX)] {
            assert!(Range::start_plus(start, offset).is_none());
            assert!(Range::start_plus_usize(start as usize, offset as usize).is_none());
        }

        // Values outside u32 are only representable on wider targets.
        if let Some(too_large) = (u32::MAX as usize).checked_add(1) {
            assert!(Range::start_plus_usize(too_large, 0).is_none());
            assert!(Range::start_plus_usize(0, too_large).is_none());
            assert!(Range::start_plus_usize(usize::MAX, usize::MAX).is_none());
        }

        let cases: [(u32, u32, &[u32]); _] = [
            (0, 0, &[]),
            (7, 7, &[]),
            (3, 7, &[3, 4, 5, 6]),
            (u32::MAX - 1, u32::MAX, &[u32::MAX - 1]),
            (u32::MAX, u32::MAX, &[]),
        ];

        // Iteration includes the start but excludes the end.
        for (start, end, expected) in cases {
            let range = Range::new(start, end).unwrap();
            assert_eq!(range.iter().collect::<Vec<_>>(), expected);
            assert_eq!(range.into_iter().collect::<Vec<_>>(), expected);
        }
    }
}
