/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{marker::PhantomData, num::NonZeroUsize};

use diskann_vector::conversion::CastFromSlice;
use half::f16;

use super::{sealed::Sealed, LengthMismatch, RowFormat};

/// Rows stored as their input elements, one per coordinate.
///
/// Implemented for `f32` and `f16`. Decoding widens `f16` coordinates exactly.
#[derive(Debug, Clone, Copy)]
pub struct Plain<T> {
    dim: NonZeroUsize,
    element: PhantomData<fn() -> T>,
}

impl<T> Plain<T> {
    pub const fn new(dim: NonZeroUsize) -> Self {
        Self {
            dim,
            element: PhantomData,
        }
    }
}

/// Implements [`RowFormat`] for one element type. The plain formats differ only in how
/// `decode` converts a length-checked slot into `f32` coordinates.
macro_rules! plain_format {
    ($T:ty, |$slot:ident, $out:ident| $widen:expr) => {
        impl Sealed for Plain<$T> {}

        impl RowFormat for Plain<$T> {
            type Element = $T;
            type Unit = $T;
            type Error = LengthMismatch;

            fn logical_dim(&self) -> NonZeroUsize {
                self.dim
            }

            fn slot_width(&self) -> usize {
                self.dim.get()
            }

            fn write_row(&self, row: &[$T], slot: &mut [$T]) -> Result<(), LengthMismatch> {
                LengthMismatch::check(self.dim.get(), row.len())?;
                LengthMismatch::check(self.dim.get(), slot.len())?;
                slot.copy_from_slice(row);
                Ok(())
            }

            fn decode(&self, $slot: &[$T], $out: &mut [f32]) -> Result<(), LengthMismatch> {
                LengthMismatch::check(self.dim.get(), $slot.len())?;
                LengthMismatch::check(self.dim.get(), $out.len())?;
                $widen;
                Ok(())
            }
        }
    };
}

plain_format!(f32, |slot, out| out.copy_from_slice(slot));
plain_format!(f16, |slot, out| out.cast_from_slice(slot));

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip<T: Copy + Default>(format: Plain<T>, row: &[T]) -> Vec<f32>
    where
        Plain<T>: RowFormat<Element = T, Unit = T, Error = LengthMismatch>,
    {
        let mut slot = vec![T::default(); format.slot_width()];
        format.write_row(row, &mut slot).unwrap();
        let mut out = vec![0.0; format.logical_dim().get()];
        format.decode(&slot, &mut out).unwrap();
        out
    }

    #[test]
    fn f32_rows_round_trip_exactly() {
        let row = [1.5, -0.25, 3.0e7, f32::MIN_POSITIVE];
        let format = Plain::<f32>::new(NonZeroUsize::new(row.len()).unwrap());
        assert_eq!(round_trip(format, &row), row);
    }

    #[test]
    fn f16_rows_widen_exactly() {
        // Ten coordinates cover a full SIMD chunk and a remainder.
        let row: Vec<f16> = (0..10)
            .map(|i| f16::from_f32(i as f32 * 0.375 - 1.0))
            .collect();
        let expected: Vec<f32> = row.iter().map(|x| x.to_f32()).collect();
        let format = Plain::<f16>::new(NonZeroUsize::new(row.len()).unwrap());
        assert_eq!(round_trip(format, &row), expected);
    }

    #[test]
    fn wrong_lengths_are_errors_and_write_nothing() {
        let format = Plain::<f32>::new(NonZeroUsize::new(3).unwrap());
        let mismatch = |actual| {
            Err(LengthMismatch {
                expected: 3,
                actual,
            })
        };

        let mut slot = [7.0; 3];
        assert_eq!(format.write_row(&[1.0, 2.0], &mut slot), mismatch(2));
        assert_eq!(slot, [7.0; 3]);
        assert_eq!(format.write_row(&[1.0; 3], &mut [0.0; 4]), mismatch(4));

        let mut out = [7.0; 2];
        assert_eq!(format.decode(&slot, &mut out), mismatch(2));
        assert_eq!(out, [7.0; 2]);
    }
}
