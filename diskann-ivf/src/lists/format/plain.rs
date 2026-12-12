/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{marker::PhantomData, num::NonZeroUsize};

use half::f16;

use super::{sealed::Sealed, Format, LengthMismatch};

/// A row format that stores `f32` or `f16` rows unchanged, one unit per coordinate.
#[derive(Debug, Clone, Copy)]
pub struct Plain<T> {
    dim: NonZeroUsize,
    element: PhantomData<fn() -> T>,
}

impl<T> Plain<T> {
    /// Construct a new [`Plain`] format for rows of `dim` coordinates.
    pub const fn new(dim: NonZeroUsize) -> Self {
        Self {
            dim,
            element: PhantomData,
        }
    }
}

impl Sealed for Plain<f32> {}
impl Sealed for Plain<f16> {}

impl<T: Copy + Default> Format for Plain<T>
where
    Self: Sealed,
{
    type Element = T;
    type Unit = T;
    type Error = LengthMismatch;

    fn logical_dim(&self) -> NonZeroUsize {
        self.dim
    }

    fn width(&self) -> NonZeroUsize {
        self.dim
    }

    fn write_row(&self, row: &[T], encoded: &mut [T]) -> Result<(), LengthMismatch> {
        LengthMismatch::check(self.dim.get(), row.len())?;
        LengthMismatch::check(self.dim.get(), encoded.len())?;
        encoded.copy_from_slice(row);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrong_lengths_are_errors_and_write_nothing() {
        let format = Plain::<f32>::new(NonZeroUsize::new(3).unwrap());
        let mismatch = |actual| {
            Err(LengthMismatch {
                expected: 3,
                actual,
            })
        };

        let mut encoded = [7.0; 3];
        assert_eq!(format.write_row(&[1.0, 2.0], &mut encoded), mismatch(2));
        assert_eq!(encoded, [7.0; 3]);
        let mut wide = [7.0; 4];
        assert_eq!(format.write_row(&[1.0; 3], &mut wide), mismatch(4));
        assert_eq!(wide, [7.0; 4]);
    }
}
