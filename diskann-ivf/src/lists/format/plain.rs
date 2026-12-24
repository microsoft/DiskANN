/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{convert::Infallible, marker::PhantomData, num::NonZeroUsize};

use super::Format;
use crate::AsF32;

/// A row format that stores `f32` or `f16` rows unchanged, one unit per coordinate.
#[derive(Debug, Clone, Copy)]
pub struct Plain<T> {
    /// The number of coordinates in a row.
    dim: NonZeroUsize,
    /// Marks the coordinate type, which no field stores.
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

impl<T: AsF32 + Default> Format for Plain<T> {
    type Element = T;
    type Unit = T;
    type Error = Infallible;

    fn logical_dim(&self) -> NonZeroUsize {
        self.dim
    }

    fn width(&self) -> NonZeroUsize {
        self.dim
    }

    fn write_row(&self, row: &[T], encoded: &mut [T]) -> Result<(), Infallible> {
        encoded.copy_from_slice(row);
        Ok(())
    }
}
