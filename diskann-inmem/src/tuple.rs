/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Utilities for applying operations across heterogeneous tuples.

use diskann::{ANNError, ANNResult};

/// Apply the operation specified by `T`.
pub(crate) trait Apply<T> {
    type Output;
    fn apply(self, op: &T) -> Self::Output;
}

/// Try to apply the operation specified by `T`.
pub(crate) trait TryApply<T> {
    type Output;
    type Error: std::error::Error + Send + Sync + 'static;

    fn try_apply(self, op: &T) -> Result<Self::Output, Self::Error>;
}

/// A container for tuples that implements [`Apply`] and [`TryApply`] as member-wise operations.
#[derive(Debug)]
#[repr(transparent)]
pub(crate) struct Map<T>(T);

impl<T> Map<T> {
    /// Construct a new [`Map`] around `v` (where `v` is usually a tuple).
    #[inline]
    pub(crate) fn new(v: T) -> Self {
        Self(v)
    }

    /// Consume `self`, returning the inner `T` directly.
    #[inline]
    pub(crate) fn into_inner(self) -> T {
        self.0
    }

    /// Return a [`Map`] referencing `self`'s contents.
    pub(crate) fn as_ref(&self) -> Map<&T> {
        Map(&self.0)
    }
}

macro_rules! map {
    (
        { $($Ts:ident),+ $(,)? }
        { $($vars:tt),+ $(,)? }
    ) => {
        /// Apply the operator `T` to all elements in a tuple by-value.
        impl<T, $($Ts,)+> Apply<T> for Map<($($Ts,)+)>
        where
            $($Ts: Apply<T>,)+
        {
            type Output = Map<($($Ts::Output,)+)>;

            fn apply(self, op: &T) -> Self::Output {
                Map::new((
                    $(
                        self.0.$vars.apply(op),
                    )+
                ))
            }
        }

        /// Apply the operator `T` to all elements in a tuple by-reference.
        impl<'a, T, $($Ts,)+> Apply<T> for Map<&'a ($($Ts,)+)>
        where
            $(&'a $Ts: Apply<T>,)+
        {
            type Output = Map<($(<&'a $Ts as Apply<T>>::Output,)+)>;

            fn apply(self, op: &T) -> Self::Output {
                Map::new((
                    $(
                        self.0.$vars.apply(op),
                    )+
                ))
            }
        }

        /// Try to apply the operator `T` to all elements in a tuple by-value.
        impl<T, $($Ts,)+> TryApply<T> for Map<($($Ts,)+)>
        where
            $($Ts: TryApply<T>,)+
        {
            type Output = Map<($(<$Ts as TryApply<T>>::Output,)+)>;
            type Error = ANNError;

            fn try_apply(self, op: &T) -> ANNResult<Self::Output> {
                Ok(Map::new((
                    $(
                        <_ as diskann::error::ErrorContext<_>>::context(
                            self
                                .0
                                .$vars
                                .try_apply(op)
                                .map_err(ANNError::new),
                            concat!("on item ", stringify!($vars)),
                        )?,
                    )+
                )))
            }
        }
    }
}

map!({T0} {0});
map!({T0, T1} {0, 1});
map!({T0, T1, T2} {0, 1, 2});

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::atomic::{AtomicUsize, Ordering};

    use diskann_utils::assert_contains;
    use thiserror::Error;

    //-------//
    // Apply //
    //-------//

    struct Double;

    impl Apply<Double> for usize {
        type Output = usize;

        fn apply(self, _: &Double) -> Self {
            2 * self
        }
    }

    impl Apply<Double> for f32 {
        type Output = f32;

        fn apply(self, _: &Double) -> Self {
            2.0 * self
        }
    }

    #[test]
    fn test_apply() {
        assert_eq!(Map::new((1,)).apply(&Double).into_inner(), (2,));
        assert_eq!(Map::new((1.0,)).apply(&Double).into_inner(), (2.0,));

        assert_eq!(Map::new((1, 2.0)).apply(&Double).into_inner(), (2, 4.0));
        assert_eq!(Map::new((2.0, 4)).apply(&Double).into_inner(), (4.0, 8));

        assert_eq!(
            Map::new((1, 2.0, 4)).apply(&Double).into_inner(),
            (2, 4.0, 8)
        );
    }

    //-----------------//
    // Apply Reference //
    //-----------------//

    struct Increment(AtomicUsize);

    impl Increment {
        fn new() -> Self {
            Self(AtomicUsize::new(0))
        }

        fn increment(&self, by: usize) {
            self.0.fetch_add(by, Ordering::Relaxed);
        }

        fn get(&self) -> usize {
            self.0.load(Ordering::Relaxed)
        }
    }

    impl Apply<Increment> for &usize {
        type Output = usize;

        fn apply(self, inc: &Increment) -> usize {
            inc.increment(*self);
            *self
        }
    }

    #[test]
    fn test_apply_ref() {
        let increment = Increment::new();
        assert_eq!(Map::new((1,)).as_ref().apply(&increment).into_inner(), (1,));
        assert_eq!(increment.get(), 1);

        let increment = Increment::new();
        assert_eq!(
            Map::new((2, 1)).as_ref().apply(&increment).into_inner(),
            (2, 1)
        );
        assert_eq!(increment.get(), 3);

        let increment = Increment::new();
        assert_eq!(
            Map::new((2, 1, 3)).as_ref().apply(&increment).into_inner(),
            (2, 1, 3)
        );
        assert_eq!(increment.get(), 6);
    }

    //----------//
    // TryApply //
    //----------//

    #[derive(Debug, Error)]
    #[error("boom!")]
    struct Boom;

    impl TryApply<Boom> for usize {
        type Output = usize;
        type Error = Boom;

        fn try_apply(self, _: &Boom) -> Result<usize, Boom> {
            if self.is_multiple_of(2) {
                Err(Boom)
            } else {
                Ok(self)
            }
        }
    }

    #[test]
    fn test_try_apply() {
        // One item
        assert_eq!(Map::new((1,)).try_apply(&Boom).unwrap().into_inner(), (1,));

        let err = Map::new((2,)).try_apply(&Boom).unwrap_err();
        assert!(err.is::<Boom>());
        let msg = err.to_string();
        assert_contains!(msg, "boom!");
        assert_contains!(msg, "on item 0");

        // Two items
        assert_eq!(
            Map::new((1, 3)).try_apply(&Boom).unwrap().into_inner(),
            (1, 3)
        );

        let cases = [((2, 3), "on item 0"), ((3, 2), "on item 1")];

        for (input, expected) in cases {
            let err = Map::new(input).try_apply(&Boom).unwrap_err();
            assert!(err.is::<Boom>());
            let msg = err.to_string();
            assert_contains!(msg, "boom!");
            assert_contains!(msg, expected);
        }

        // Three items
        assert_eq!(
            Map::new((1, 3, 5)).try_apply(&Boom).unwrap().into_inner(),
            (1, 3, 5)
        );

        let cases = [
            ((2, 3, 5), "on item 0"),
            ((1, 2, 5), "on item 1"),
            ((1, 3, 4), "on item 2"),
        ];

        for (input, expected) in cases {
            let err = Map::new(input).try_apply(&Boom).unwrap_err();
            assert!(err.is::<Boom>());
            let msg = err.to_string();
            assert_contains!(msg, "boom!");
            assert_contains!(msg, expected);
        }
    }
}
