/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_vector::{PreprocessedDistanceFunction, PureDistanceFunction};

use super::{
    Coefficients, DataRef, MinMaxCosine, MinMaxCosineNormalized, MinMaxIP, MinMaxL2Squared,
    vectors::expanded_ip_8,
};
use crate::distances;

/// A MinMax8 query for repeated distance computations against 8-bit vectors.
///
/// The query is widened once so each dot product only widens the stored codes.
/// The stored representation is unchanged. As with [`super::MinMaxIP`],
/// [`PreprocessedDistanceFunction`] returns the negated inner product.
#[derive(Debug)]
pub struct MinMax8Query {
    codes: Box<[i16]>,
    coefficients: Coefficients<f32>,
    norm_squared: f32,
    norm: f32,
}

impl MinMax8Query {
    pub fn new(query: DataRef<'_, 8>) -> Self {
        let meta = query.meta();
        Self {
            codes: query
                .vector()
                .as_slice()
                .iter()
                .copied()
                .map(i16::from)
                .collect(),
            coefficients: meta.into(),
            norm_squared: meta.norm_squared,
            norm: meta.norm_squared.sqrt(),
        }
    }

    /// Return the mathematical inner product.
    ///
    /// # Errors
    /// Returns [`distances::UnequalLengths`] when the dimensions differ.
    #[inline]
    pub fn inner_product(&self, other: DataRef<'_, 8>) -> distances::Result<f32> {
        let dot = expanded_ip_8(&self.codes, other.vector().as_slice())?;
        Ok(self.coefficients.compensate_inner_product(
            other.meta().into(),
            dot,
            self.codes.len() as f32,
        ))
    }
}

impl PreprocessedDistanceFunction<DataRef<'_, 8>, distances::Result<f32>> for MinMax8Query {
    #[inline]
    fn evaluate_similarity(&self, other: DataRef<'_, 8>) -> distances::Result<f32> {
        self.inner_product(other).map(|ip| -ip)
    }
}

impl PureDistanceFunction<&MinMax8Query, DataRef<'_, 8>, distances::Result<f32>> for MinMaxIP {
    #[inline]
    fn evaluate(query: &MinMax8Query, row: DataRef<'_, 8>) -> distances::Result<f32> {
        query.evaluate_similarity(row)
    }
}

impl PureDistanceFunction<&MinMax8Query, DataRef<'_, 8>, distances::Result<f32>>
    for MinMaxCosineNormalized
{
    #[inline]
    fn evaluate(query: &MinMax8Query, row: DataRef<'_, 8>) -> distances::Result<f32> {
        Ok(1.0 - query.inner_product(row)?)
    }
}

impl PureDistanceFunction<&MinMax8Query, DataRef<'_, 8>, distances::Result<f32>> for MinMaxCosine {
    #[inline]
    fn evaluate(query: &MinMax8Query, row: DataRef<'_, 8>) -> distances::Result<f32> {
        Ok(Self::from_inner_product(
            query.inner_product(row)?,
            query.norm,
            row.meta().norm_squared.sqrt(),
        ))
    }
}

impl PureDistanceFunction<&MinMax8Query, DataRef<'_, 8>, distances::Result<f32>>
    for MinMaxL2Squared
{
    #[inline]
    fn evaluate(query: &MinMax8Query, row: DataRef<'_, 8>) -> distances::Result<f32> {
        Ok(Self::from_inner_product(
            query.inner_product(row)?,
            query.norm_squared,
            row.meta().norm_squared,
        ))
    }
}
