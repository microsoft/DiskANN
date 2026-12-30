/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Lossless, row-addressable storage with a contiguous raw-sign scan.
//!
//! The sign and residual strides sum to the original row width. A codec can put
//! exceptional data in a separate pool. Only decoding reads that pool. Sign bits
//! are positive iff the logical coordinate is strictly positive, LSB first.
//! Bits past the dimension in the final byte belong to the codec. Both Hamming
//! kernels ignore them. The layout is for in-memory use.

use std::collections::TryReserveError;

use bytemuck::Pod;
use thiserror::Error;

use crate::bits::{Binary, BitSlice};

mod blocks;
pub(crate) use blocks::{blocks, expand, put_seven, suffix};
mod half;
pub use half::F16Codec;

#[derive(Debug, Error)]
pub enum SplitError {
    #[error("unsupported split layout for {0} dimensions")]
    Dimension(usize),
    #[error("expected {expected} elements, got {actual}")]
    Length { expected: usize, actual: usize },
    #[error("invalid or non-finite vector")]
    InvalidVector,
    #[error("split row {0} out of bounds")]
    Index(usize),
    #[error("split storage exceeds addressable capacity")]
    Capacity,
    #[error(transparent)]
    Allocation(#[from] TryReserveError),
}

/// Codec for a fixed-width record and its logical sign bits.
///
/// The store supplies exact-size buffers and passes only successfully encoded
/// rows back to the same codec. Encoding must append to the overflow pool only,
/// and decoding must restore the original bit pattern, including metadata.
pub trait SignSplitCodec {
    type Element: Pod;

    /// Number of source elements per record. Return None for unsupported shapes.
    fn elements(&self, dim: usize) -> Option<usize>;

    /// Write a row into zeroed buffers. Use the first dim bits for the signs.
    fn encode(
        &self,
        dim: usize,
        row: &[Self::Element],
        signs: &mut [u8],
        residual: &mut [u8],
        overflow: &mut Vec<u8>,
    ) -> Result<(), SplitError>;

    /// Restore a row into a caller-owned buffer. The input must come from encode.
    fn decode(
        &self,
        dim: usize,
        signs: &[u8],
        residual: &[u8],
        overflow: &[u8],
        out: &mut [Self::Element],
    );
}

/// Append-only rows. Share the finished store across searches and reuse one
/// decoded row per query. Row IDs are zero-based insertion positions.
pub struct SignSplitStorage<C> {
    codec: C,
    dim: usize,
    elements: usize,
    stride: usize,
    signs: Vec<u8>,
    residuals: Vec<u8>,
    overflow: Vec<u8>,
    overflow_rows: usize,
}

impl<C: SignSplitCodec> SignSplitStorage<C> {
    /// Reserve the two fixed-width arrays. Overflow is allocated only when needed.
    pub fn new(codec: C, dim: usize, capacity: usize) -> Result<Self, SplitError> {
        let elements = codec.elements(dim).ok_or(SplitError::Dimension(dim))?;
        let width = elements
            .checked_mul(size_of::<C::Element>())
            .ok_or(SplitError::Capacity)?;
        let sig = dim.div_ceil(8);
        if dim == 0 || dim > u32::MAX as usize || dim > usize::MAX / 8 || width < sig {
            return Err(SplitError::Dimension(dim));
        }
        let stride = width - sig;
        let mut signs = Vec::new();
        let mut residuals = Vec::new();
        signs.try_reserve_exact(sig.checked_mul(capacity).ok_or(SplitError::Capacity)?)?;
        residuals.try_reserve_exact(stride.checked_mul(capacity).ok_or(SplitError::Capacity)?)?;
        Ok(Self {
            codec,
            dim,
            elements,
            stride,
            signs,
            residuals,
            overflow: Vec::new(),
            overflow_rows: 0,
        })
    }
    pub fn dim(&self) -> usize {
        self.dim
    }
    pub fn row_len(&self) -> usize {
        self.elements
    }
    pub fn len(&self) -> usize {
        self.signs.len() / self.dim.div_ceil(8)
    }
    pub fn is_empty(&self) -> bool {
        self.signs.is_empty()
    }
    pub fn signatures(&self) -> &[u8] {
        &self.signs
    }
    pub fn overflow_rows(&self) -> usize {
        self.overflow_rows
    }
    pub fn overflow_bytes(&self) -> usize {
        self.overflow.len()
    }
    /// Populated payload, including overflow, excluding allocator slack.
    pub fn storage_bytes(&self) -> usize {
        self.signs.len() + self.residuals.len() + self.overflow.len()
    }
    /// Allocated array capacity, excluding the store itself and allocator headers.
    pub fn capacity_bytes(&self) -> usize {
        self.signs.capacity() + self.residuals.capacity() + self.overflow.capacity()
    }
    pub fn shrink_to_fit(&mut self) {
        self.signs.shrink_to_fit();
        self.residuals.shrink_to_fit();
        self.overflow.shrink_to_fit();
    }
    fn check_len(&self, n: usize) -> Result<(), SplitError> {
        if n != self.elements {
            return Err(SplitError::Length {
                expected: self.elements,
                actual: n,
            });
        }
        Ok(())
    }
    /// Returns the new row ID. A failed append leaves all existing rows intact.
    pub fn push(&mut self, row: &[C::Element]) -> Result<usize, SplitError> {
        self.check_len(row.len())?;
        let id = self.len();
        let sig = self.dim.div_ceil(8);
        let (s, b, o) = (self.signs.len(), self.residuals.len(), self.overflow.len());
        self.signs.try_reserve(sig)?;
        self.residuals.try_reserve(self.stride)?;
        self.signs.resize(s + sig, 0);
        self.residuals.resize(b + self.stride, 0);
        if let Err(e) = self.codec.encode(
            self.dim,
            row,
            &mut self.signs[s..],
            &mut self.residuals[b..],
            &mut self.overflow,
        ) {
            self.signs.truncate(s);
            self.residuals.truncate(b);
            self.overflow.truncate(o);
            return Err(e);
        }
        self.overflow_rows += usize::from(self.overflow.len() != o);
        Ok(id)
    }
    pub fn signature(&self, id: usize) -> Option<BitSlice<'_, 1, Binary>> {
        let n = self.dim.div_ceil(8);
        let start = id.checked_mul(n)?;
        BitSlice::new(self.signs.get(start..)?.get(..n)?, self.dim).ok()
    }

    /// Hint that a row will be decoded soon. Out-of-range IDs are ignored.
    #[inline]
    pub fn prefetch(&self, id: usize) {
        if id < self.len() {
            let s = self.dim.div_ceil(8);
            let b = self.stride;
            let signs = &self.signs[id * s..(id + 1) * s];
            let residual = &self.residuals[id * b..(id + 1) * b];
            diskann_vector::prefetch_hint_all(signs);
            diskann_vector::prefetch_hint_all(residual);
            // A misaligned row can touch one more line than its length implies.
            if let Some(last) = residual.last() {
                diskann_vector::prefetch_hint_all(std::slice::from_ref(last));
            }
        }
    }

    /// Decode one row with no heap allocation.
    #[inline(always)]
    pub fn decode_into(&self, id: usize, out: &mut [C::Element]) -> Result<(), SplitError> {
        self.check_len(out.len())?;
        if id >= self.len() {
            return Err(SplitError::Index(id));
        }
        let s = self.dim.div_ceil(8);
        let b = self.stride;
        self.codec.decode(
            self.dim,
            &self.signs[id * s..(id + 1) * s],
            &self.residuals[id * b..(id + 1) * b],
            &self.overflow,
            out,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests;
