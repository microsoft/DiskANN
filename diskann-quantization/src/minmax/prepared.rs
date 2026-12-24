/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_vector::{
    PreprocessedDistanceFunction,
    distance::simd::{SIMDSchema, Strategy4x1, simd_op},
};
use diskann_wide::{ARCH, Architecture, Const, SIMDDotProduct, SIMDSumTree, SIMDVector};

use super::{Coefficients, DataRef};
use crate::distances;

/// A MinMax8 query for repeated inner products against 8-bit vectors.
///
/// The query is widened once so each dot product only widens the stored codes.
/// The stored representation is unchanged. As with [`super::MinMaxIP`],
/// [`PreprocessedDistanceFunction`] returns the negated inner product.
#[derive(Debug)]
pub struct MinMax8Query {
    codes: Box<[i16]>,
    coefficients: Coefficients<f32>,
}

impl MinMax8Query {
    pub fn new(query: DataRef<'_, 8>) -> Self {
        Self {
            codes: query
                .vector()
                .as_slice()
                .iter()
                .copied()
                .map(i16::from)
                .collect(),
            coefficients: query.meta().into(),
        }
    }

    /// Return the mathematical inner product.
    ///
    /// # Errors
    /// Returns [`distances::UnequalLengths`] when the dimensions differ.
    #[inline]
    pub fn inner_product(&self, other: DataRef<'_, 8>) -> distances::Result<f32> {
        let len = self.codes.len();
        if len != other.len() {
            return Err(distances::UnequalLengths);
        }
        let codes = other.vector();
        let rhs = codes.as_slice();
        let dot = match len {
            256 => simd_op(&ExpandedIP, ARCH, &self.codes[..256], &rhs[..256]),
            896 => simd_op(&ExpandedIP, ARCH, &self.codes[..896], &rhs[..896]),
            _ => simd_op(&ExpandedIP, ARCH, &*self.codes, rhs),
        };
        Ok(self
            .coefficients
            .compensate_inner_product(other.meta().into(), dot, len as f32))
    }
}

impl PreprocessedDistanceFunction<DataRef<'_, 8>, distances::Result<f32>> for MinMax8Query {
    #[inline]
    fn evaluate_similarity(&self, other: DataRef<'_, 8>) -> distances::Result<f32> {
        self.inner_product(other).map(|ip| -ip)
    }
}

#[derive(Clone, Copy)]
struct ExpandedIP;

impl<A: Architecture> SIMDSchema<i16, u8, A> for ExpandedIP {
    type SIMDWidth = Const<16>;
    type Left = A::i16x16;
    type Right = A::u8x16;
    type Accumulator = A::i32x8;
    type Return = f32;
    type Main = Strategy4x1;

    #[inline(always)]
    fn init(&self, arch: A) -> Self::Accumulator {
        Self::Accumulator::default(arch)
    }

    #[inline(always)]
    fn accumulate(
        &self,
        x: Self::Left,
        y: Self::Right,
        acc: Self::Accumulator,
    ) -> Self::Accumulator {
        acc.dot_simd(x, A::i16x16::from(y))
    }

    #[inline(always)]
    fn reduce(&self, x: Self::Accumulator) -> f32 {
        x.sum_tree() as f32
    }
}
