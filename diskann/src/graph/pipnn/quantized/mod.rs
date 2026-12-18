/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Integer ranking for a prepared collection of MinMax or spherical codes.
//! Only this module knows which distance estimator belongs to the codes.
//! All backends use the same split, leaf merge and RobustPrune policies.

mod encode;
#[cfg(target_arch = "x86_64")]
mod fused;
mod input;
mod product;
mod pruning;
mod ranking;
mod score;

use diskann_quantization::integer::IntegerGemm;
use diskann_vector::distance::Metric;
use diskann_wide::{
    SIMDSelect, SIMDVector,
    arch::{self, Target},
};

use self::{ranking::Integer, score::Scoring};
use super::{Backend, Dataset, IntoBackend, dataset::BuildInput, kernels::Kernels, simd::Simd};
use crate::{ANNError, ANNResult, graph::config::PruneKind};

#[doc(inline)]
pub use input::QuantizedRows;

impl QuantizedRows<'_> {
    /// Use the encoded rows for ranking and final pruning without retaining the source.
    pub fn backend(&self) -> Backend<'_> {
        Backend::new(self)
    }

    /// Check that the graph can use the row IDs of `data`.
    ///
    /// The caller must ensure that the two datasets have the same point order.
    /// This check reads no coordinates.
    ///
    /// # Errors
    ///
    /// Returns an error for a different row count, input dimension or metric.
    pub fn validate_source(&self, data: &dyn Dataset) -> ANNResult<()> {
        let count = data.nrows();
        let dim = data.dimensions();
        let expected = self.source_dimensions();
        if count != self.nrows() || dim != expected {
            return Err(ANNError::message(format!(
                "quantized rows expect a {} x {expected} source, got {count} x {dim}",
                self.nrows(),
            )));
        }
        // Spherical encoding maps both cosine metrics to the unit sphere.
        let metric = data.metric();
        let normalized = matches!(self.scoring, Scoring::Spherical(_))
            && self.metric() == Metric::Cosine
            && metric == Metric::CosineNormalized;
        if metric != self.metric() && !normalized {
            return Err(ANNError::message("source and encoded metrics differ"));
        }
        Ok(())
    }
}

impl BuildInput for &QuantizedRows<'_> {
    fn point_count(&self) -> ANNResult<usize> {
        // Construction checks both axes and the ID range.
        Ok(self.nrows())
    }

    fn kernels(&self) -> Box<dyn Kernels + '_> {
        arch::dispatch_no_features(Select(self))
    }
}

impl<'a> IntoBackend<'a> for &'a QuantizedRows<'_> {
    fn into_backend(self) -> Backend<'a> {
        self.backend()
    }
}

/// A comparison must select both the distance and the corresponding ID.
trait TileArch:
    IntegerGemm + Simd<Vector: SIMDVector<Mask: SIMDSelect<Self::Vector> + SIMDSelect<Self::u32x16>>>
{
}
impl<A> TileArch for A where
    A: IntegerGemm + Simd<Vector: SIMDVector<Mask: SIMDSelect<A::Vector> + SIMDSelect<A::u32x16>>>
{
}

struct Select<'a>(&'a QuantizedRows<'a>);

impl<'a, A: TileArch> Target<A, Box<dyn Kernels + 'a>> for Select<'a> {
    fn run(self, arch: A) -> Box<dyn Kernels + 'a> {
        let kind = PruneKind::from_metric(self.0.metric());
        let codes = self.0.codes.matrix();
        match &self.0.scoring {
            Scoring::MinMax(terms) => Box::new(Integer::new(arch, codes, terms, kind)),
            Scoring::Spherical(terms) => Box::new(Integer::new(arch, codes, terms, kind)),
        }
    }
}

#[cfg(test)]
mod tests;
