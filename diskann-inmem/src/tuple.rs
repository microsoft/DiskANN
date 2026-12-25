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
    #[inline]
    pub(crate) fn new(inner: T) -> Self {
        Self(inner)
    }

    #[inline]
    pub(crate) fn into_inner(self) -> T {
        self.0
    }

    pub(crate) fn by_ref(&self) -> Map<&T> {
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
                        self.0.$vars.try_apply(op).map_err(ANNError::new)?,
                    )+
                )))
            }
        }
    }
}

map!({T0, T1} {0, 1});
map!({T0, T1, T2} {0, 1, 2});

// ///////////
// // Tests //
// ///////////
//
// #[cfg(test)]
// mod tests {
//     use super::*;
//
//     use std::sync::atomic::AtomicUsize;
//
//     struct Double;
//
//     struct Record<'a>(&'a AtomicUsize);
//
// }
