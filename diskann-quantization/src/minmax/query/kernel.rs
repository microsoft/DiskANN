/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_utils::Reborrow;
use diskann_vector::{
    PreprocessedDistanceFunction, PureDistanceFunction,
    distance::simd::{IP, simd_op},
};
use diskann_wide::ARCH;

use super::prepared::{Codes, MinMaxQuery};
use crate::{
    bits::{BitSlice, Representation, Unsigned},
    distances::{self, InnerProduct},
    minmax::{DataRef, MinMaxCosine, MinMaxCosineNormalized, MinMaxIP, MinMaxL2Squared},
};

impl<const NBITS: usize> MinMaxQuery<NBITS>
where
    Unsigned: Representation<NBITS>,
    InnerProduct: for<'a, 'b> PureDistanceFunction<
            BitSlice<'a, NBITS, Unsigned>,
            BitSlice<'b, NBITS, Unsigned>,
            distances::MathematicalResult<u32>,
        >,
{
    /// Return the mathematical inner product regardless of the selected metric.
    ///
    /// # Errors
    /// Returns [`distances::UnequalLengths`] if the dimensions differ.
    #[inline(always)]
    pub fn inner_product(&self, row: DataRef<'_, NBITS>) -> distances::Result<f32> {
        let rhs = row.vector();
        let dot = match &self.codes {
            Codes::Packed(bits) => {
                InnerProduct::evaluate(bits.reborrow(), rhs)?.into_inner() as f32
            }
            Codes::Expanded(codes) => expanded_ip(codes, rhs.as_slice())?,
        };
        Ok(self
            .coefficients
            .compensate_inner_product(row.meta().into(), dot, row.len() as f32))
    }
}

#[inline(always)]
fn expanded_ip(x: &[i16], y: &[u8]) -> distances::Result<f32> {
    let len = distances::check_lengths!(x, y)?;
    // Keep constant lengths visible to the compiler for these common dimensions.
    Ok(match len {
        256 => simd_op(&IP, ARCH, &x[..256], &y[..256]),
        896 => simd_op(&IP, ARCH, &x[..896], &y[..896]),
        _ => simd_op(&IP, ARCH, x, y),
    })
}

impl<const NBITS: usize> PreprocessedDistanceFunction<DataRef<'_, NBITS>, distances::Result<f32>>
    for MinMaxQuery<NBITS>
where
    Unsigned: Representation<NBITS>,
{
    #[inline(always)]
    fn evaluate_similarity(&self, row: DataRef<'_, NBITS>) -> distances::Result<f32> {
        (self.score)(self, row)
    }
}

// Inline the metric and dot product into the selected scoring function. An
// extra call per candidate can outweigh the savings from query preparation.
macro_rules! impl_distance {
    ($metric:ty, |$query:ident, $row:ident, $ip:ident| $score:expr) => {
        impl<const NBITS: usize>
            PureDistanceFunction<&MinMaxQuery<NBITS>, DataRef<'_, NBITS>, distances::Result<f32>>
            for $metric
        where
            Unsigned: Representation<NBITS>,
            InnerProduct: for<'a, 'b> PureDistanceFunction<
                    BitSlice<'a, NBITS, Unsigned>,
                    BitSlice<'b, NBITS, Unsigned>,
                    distances::MathematicalResult<u32>,
                >,
        {
            #[inline(always)]
            fn evaluate(
                $query: &MinMaxQuery<NBITS>,
                $row: DataRef<'_, NBITS>,
            ) -> distances::Result<f32> {
                let $ip = $query.inner_product($row)?;
                Ok($score)
            }
        }
    };
}

impl_distance!(MinMaxIP, |query, row, ip| -ip);
impl_distance!(MinMaxCosineNormalized, |query, row, ip| 1.0 - ip);
impl_distance!(MinMaxCosine, |query, row, ip| Self::from_inner_product(
    ip,
    query.norm,
    row.meta().norm_squared.sqrt()
));
impl_distance!(MinMaxL2Squared, |query, row, ip| Self::from_inner_product(
    ip,
    query.norm_squared,
    row.meta().norm_squared
));
