/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Convert logical unsigned inner products to quantized distances.

use diskann_quantization::{
    minmax::MinMaxCompensation,
    spherical::{DataMeta, SphericalQuantizer, SupportedMetric},
};
use diskann_vector::{Norm, distance::Metric, norm::FastL2NormSquared};
use diskann_wide::{ARCH, SIMDVector};

use crate::{
    ANNError, ANNResult,
    graph::pipnn::{
        cosine_distance,
        simd::{LANES, Simd},
    },
};

/// Select a concrete correction once per build, outside the tile loops.
#[derive(Debug)]
pub(super) enum Scoring {
    Spherical(Spherical),
    MinMax(MinMax),
}

impl Scoring {
    pub(super) fn metric(&self) -> Metric {
        match self {
            Self::Spherical(s) => s.metric,
            Self::MinMax(s) => s.metric,
        }
    }
}

/// Convert a complete integer product to distances before ranking.
///
/// Each valid lane holds the dot product of two unsigned code vectors.
/// Bit shifts from the integer kernel do not enter the distance formula.
pub(super) trait Compensation: Sync + std::fmt::Debug {
    type Row: Copy + Send + Sync;
    type Panel: Clone + Send + Sync;
    type Loaded<A: Simd>: Copy;

    fn row(&self, id: u32) -> Self::Row;
    fn panel(&self, ids: &[u32]) -> Self::Panel;
    fn load<A: Simd>(&self, arch: A, panel: &Self::Panel) -> Self::Loaded<A>;
    fn score<A: Simd>(
        &self,
        arch: A,
        acc: A::u32x16,
        row: Self::Row,
        panel: Self::Loaded<A>,
    ) -> A::Vector;
}

fn corrections<M, T>(
    metadata: impl ExactSizeIterator<Item = (M, u32)>,
    prepare: impl Fn(M, u32) -> ANNResult<T>,
) -> ANNResult<Vec<T>> {
    // A one-bit row can be smaller than its corrections. Check the allocation
    // separately from the layout of the input matrix.
    let mut terms = Vec::new();
    terms
        .try_reserve_exact(metadata.len())
        .map_err(ANNError::new)?;
    for (id, (meta, sum)) in metadata.enumerate() {
        let term = prepare(meta, sum)
            .map_err(|error| error.context(format!("invalid quantized point {id}")))?;
        terms.push(term);
    }
    Ok(terms)
}

#[derive(Debug)]
pub(super) struct Spherical {
    pub(super) input_dim: usize,
    metric: Metric,
    constant: f32,
    factor: f32,
    terms: Vec<SphericalPoint>,
}

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct SphericalPoint {
    addend: f32,
    correction: f32,
    twice_center: u32,
    row_offset: f32,
}

#[derive(Clone, Copy, Default)]
pub(super) struct SphericalTerms<T, O = T> {
    addend: T,
    correction: T,
    offset: O,
}

/// Both input paths expand the same metadata. Only external records
/// need an independent check of the unsigned code sum.
pub(super) struct SphericalSetup {
    input_dim: usize,
    metric: Metric,
    constant: f32,
    factor: f32,
    sign: f32,
    offset: f32,
    base: f32,
}

impl SphericalSetup {
    pub(super) fn new(quantizer: &SphericalQuantizer, bits: usize) -> ANNResult<Self> {
        // The common shift cancels in L2. Its squared norm can overflow even
        // when the residual vectors and all their distances are small.
        let shift = || FastL2NormSquared.evaluate(quantizer.shift());
        let (metric, constant, factor, sign) = match quantizer.metric() {
            SupportedMetric::SquaredL2 => (Metric::L2, 0.0, -2.0, 1.0),
            SupportedMetric::InnerProduct => (Metric::InnerProduct, -shift(), -1.0, -1.0),
            SupportedMetric::Cosine => (Metric::Cosine, 1.0 - shift(), -1.0, -1.0),
        };
        if !constant.is_finite() {
            return Err(ANNError::message(
                "nonfinite spherical centroid squared norm",
            ));
        }
        // Center both operands at the same lattice midpoint o. Split
        // dot - o * (sum(row) + sum(column)) + o² * K between the two
        // vectors. Keep the two sums separate to preserve rounding order.
        let offset = ((1 << bits) - 1) as f32 / 2.0;
        let base = offset * offset * quantizer.output_dim() as f32;
        Ok(Self {
            input_dim: quantizer.input_dim(),
            metric,
            constant,
            factor,
            sign,
            offset,
            base,
        })
    }

    pub(super) fn point(&self, meta: DataMeta) -> ANNResult<SphericalPoint> {
        // Express the column center in half units. The largest stored
        // sum is u16::MAX and the largest code is 255.
        let twice_center = (2.0 * self.offset) as u32 * u32::from(meta.bit_sum);
        let meta = meta.to_full(ARCH);
        if !meta.metric_specific.is_finite() || !meta.inner_product_correction.is_finite() {
            return Err(ANNError::message("nonfinite spherical coefficient"));
        }
        Ok(SphericalPoint {
            addend: self.sign * meta.metric_specific,
            correction: meta.inner_product_correction,
            twice_center,
            row_offset: self.base - self.offset * meta.bit_sum,
        })
    }

    pub(super) fn finish(self, terms: Vec<SphericalPoint>) -> Spherical {
        Spherical {
            input_dim: self.input_dim,
            metric: self.metric,
            constant: self.constant,
            factor: self.factor,
            terms,
        }
    }
}

impl Spherical {
    pub(super) fn new(
        quantizer: &SphericalQuantizer,
        bits: usize,
        metadata: impl ExactSizeIterator<Item = (DataMeta, u32)>,
    ) -> ANNResult<Self> {
        let setup = SphericalSetup::new(quantizer, bits)?;
        let terms = corrections(metadata, |meta, sum| {
            let mut point = setup.point(meta)?;
            if u32::from(meta.bit_sum) != sum {
                if meta != DataMeta::default() {
                    return Err(ANNError::message(
                        "spherical code sum does not match the payload",
                    ));
                }
                // A centroid can retain an old payload under a zero header.
                // Its correction is zero. Preserve the sign of that zero:
                // only the integral part of the old center used the payload
                // sum. The half step used the stored sum, which is zero.
                point.twice_center = sum << bits;
            }
            Ok(point)
        })?;
        Ok(setup.finish(terms))
    }
}

impl Compensation for Spherical {
    type Row = SphericalTerms<f32>;
    type Panel = SphericalTerms<[f32; LANES], [u32; LANES]>;
    type Loaded<A: Simd> = SphericalTerms<A::Vector, ([u32; LANES], A::Vector)>;

    #[inline]
    fn row(&self, id: u32) -> Self::Row {
        let point = self.terms[id as usize];
        SphericalTerms {
            addend: self.constant + point.addend,
            correction: self.factor * point.correction,
            offset: point.row_offset,
        }
    }

    fn panel(&self, ids: &[u32]) -> Self::Panel {
        let mut panel = Self::Panel::default();
        for (lane, &id) in ids.iter().enumerate() {
            let point = self.terms[id as usize];
            panel.addend[lane] = point.addend;
            panel.correction[lane] = point.correction;
            panel.offset[lane] = point.twice_center;
        }
        panel
    }

    #[inline(always)]
    fn load<A: Simd>(&self, arch: A, panel: &Self::Panel) -> Self::Loaded<A> {
        SphericalTerms {
            addend: A::Vector::from_array(arch, panel.addend),
            correction: A::Vector::from_array(arch, panel.correction),
            offset: (
                panel.offset.map(|value| value >> 1),
                A::Vector::from_array(arch, panel.offset.map(|value| (value & 1) as f32 * 0.5)),
            ),
        }
    }

    #[inline(always)]
    fn score<A: Simd>(
        &self,
        arch: A,
        acc: A::u32x16,
        row: Self::Row,
        panel: Self::Loaded<A>,
    ) -> A::Vector {
        // Subtract the whole part before converting to f32. Even a stale
        // column has centered magnitude at most 128 * 255 * MAX_K. The
        // unsigned product itself can exceed i32::MAX. Subtract the last
        // half step before adding the row offset to preserve tie rounding.
        let (whole, half) = panel.offset;
        let dots = acc.to_array();
        let dot = A::Vector::from_array(
            arch,
            std::array::from_fn(|i| dots[i].wrapping_sub(whole[i]) as i32 as f32),
        );
        A::Vector::splat(arch, row.addend)
            + panel.addend
            + A::Vector::splat(arch, row.correction)
                * panel.correction
                * (dot - half + A::Vector::splat(arch, row.offset))
    }
}

#[derive(Debug)]
pub(super) struct MinMax {
    metric: Metric,
    dim: f32,
    factor: f32,
    offset: f32,
    normalize: bool,
    terms: Vec<Affine<f32>>,
}

/// Reconstruct one coordinate as a * code + b. The cross term n is
/// a * sum(codes), already stored by the encoder.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Affine<F> {
    a: F,
    b: F,
    n: F,
    norm: F,
}

impl MinMax {
    pub(super) fn new(
        metric: Metric,
        bits: usize,
        dim: usize,
        metadata: impl ExactSizeIterator<Item = (MinMaxCompensation, u32)>,
    ) -> ANNResult<Self> {
        // The additive identity must be -0.0. Adding +0.0 to a negated
        // zero inner product would discard its sign.
        let (factor, offset, normalize) = match metric {
            Metric::L2 => (-2.0, -0.0, false),
            Metric::InnerProduct => (-1.0, -0.0, false),
            Metric::CosineNormalized => (-1.0, 1.0, false),
            Metric::Cosine => (-1.0, -0.0, true),
        };
        // Bound the absolute sum of all four dot terms by MAX/8. L2 then
        // doubles the dot and adds two norms of at most MAX/4 each. This
        // leaves room for rounding and prevents a winning negative infinity.
        let max_code = ((1_u32 << bits) - 1) as f32;
        let limit = (f32::MAX / (8.0 * dim as f32)).sqrt();
        let terms = corrections(metadata, |meta, sum| {
            if meta.dim as usize != dim {
                return Err(ANNError::message(format!(
                    "MinMax dimension {} does not match {dim}",
                    meta.dim
                )));
            }
            if !meta.a.is_finite()
                || !meta.b.is_finite()
                || !meta.n.is_finite()
                || !meta.norm_squared.is_finite()
                || meta.a < 0.0
                || meta.norm_squared < 0.0
            {
                return Err(ANNError::message(
                    "invalid MinMax scale, offset, cross term or norm",
                ));
            }
            if meta.a * max_code + meta.b.abs() > limit || meta.norm_squared > f32::MAX / 4.0 {
                return Err(ANNError::message(
                    "rescale MinMax input to prevent distance overflow",
                ));
            }
            // Even at 65,536 dimensions the code sum is below 2^24. The
            // encoder rounds n = a * sum. Dividing n by a can lose a code.
            if meta.n != meta.a * sum as f32 {
                return Err(ANNError::message(
                    "MinMax cross term does not match the payload",
                ));
            }
            let norm = match metric {
                Metric::L2 => meta.norm_squared,
                Metric::Cosine => meta.norm_squared.sqrt(),
                Metric::CosineNormalized | Metric::InnerProduct => -0.0,
            };
            Ok(Affine {
                a: meta.a,
                b: meta.b,
                n: meta.n,
                norm,
            })
        })?;
        Ok(Self {
            metric,
            dim: dim as f32,
            factor,
            offset,
            normalize,
            terms,
        })
    }
}

impl Compensation for MinMax {
    type Row = Affine<f32>;
    type Panel = Affine<[f32; LANES]>;
    type Loaded<A: Simd> = Affine<A::Vector>;

    #[inline]
    fn row(&self, id: u32) -> Self::Row {
        let mut row = self.terms[id as usize];
        row.norm += self.offset;
        row
    }

    fn panel(&self, ids: &[u32]) -> Self::Panel {
        let mut panel = Self::Panel::default();
        for (lane, &id) in ids.iter().enumerate() {
            let point = self.terms[id as usize];
            panel.a[lane] = point.a;
            panel.b[lane] = point.b;
            panel.n[lane] = point.n;
            panel.norm[lane] = point.norm;
        }
        panel
    }

    #[inline(always)]
    fn load<A: Simd>(&self, arch: A, panel: &Self::Panel) -> Self::Loaded<A> {
        Affine {
            a: A::Vector::from_array(arch, panel.a),
            b: A::Vector::from_array(arch, panel.b),
            n: A::Vector::from_array(arch, panel.n),
            norm: A::Vector::from_array(arch, panel.norm),
        }
    }

    #[inline(always)]
    fn score<A: Simd>(
        &self,
        arch: A,
        acc: A::u32x16,
        row: Self::Row,
        panel: Self::Loaded<A>,
    ) -> A::Vector {
        let dot = A::Vector::from_array(arch, acc.to_array().map(|v| v as f32));
        let splat = |v| A::Vector::splat(arch, v);
        // Match MinMaxIP(panel, row), including the order of the cross terms.
        let ip = (panel.a * splat(row.a)) * dot
            + panel.n * splat(row.b)
            + splat(row.n) * panel.b
            + (panel.b * splat(row.b)) * splat(self.dim);
        if self.normalize {
            // Use the same zero-norm rule as floating-point PiPNN. A NaN
            // assignment would drop the point from every child of a split.
            let norms = panel.norm.to_array();
            let ip = ip.to_array();
            return A::Vector::from_array(
                arch,
                std::array::from_fn(|i| cosine_distance(ip[i], norms[i], row.norm)),
            );
        }
        splat(self.factor) * ip + panel.norm + splat(row.norm)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use diskann_quantization::{
        CompressInto,
        algorithms::{
            Transform,
            transforms::{NullTransform, TransformKind},
        },
        alloc::{GlobalAllocator, Poly},
        bits::{BitSlice, Representation, Unsigned},
        distances::{self, InnerProduct},
        minmax::{
            self, MinMaxCosine, MinMaxCosineNormalized, MinMaxIP, MinMaxL2Squared, MinMaxQuantizer,
        },
        num::POSITIVE_ONE_F32,
        spherical,
    };
    use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};
    use diskann_vector::PureDistanceFunction;
    use rand::{SeedableRng, rngs::StdRng};
    use rstest::rstest;

    use super::super::input::QuantizedRows;
    use super::*;
    use crate::graph::pipnn::test_support::{ArchCheck, for_each_arch};

    struct Check<'a, S> {
        scorer: &'a S,
        row: u32,
        // One (point ID, logical unsigned product, expected distance) per active lane.
        lanes: &'a [(u32, u32, f32)],
    }

    impl<S: Compensation> ArchCheck for Check<'_, S> {
        fn check<A: Simd>(&self, arch: A) {
            let ids: Vec<_> = self.lanes.iter().map(|&(id, _, _)| id).collect();
            let panel = self.scorer.panel(&ids);
            let row = self.scorer.row(self.row);
            let mut products = [u32::MAX; LANES];
            for (slot, &(_, dot, _)) in products.iter_mut().zip(self.lanes) {
                *slot = dot;
            }
            let scores = arch.run(|| {
                let loaded = self.scorer.load(arch, &panel);
                let acc = A::u32x16::from_array(arch, products);
                self.scorer.score(arch, acc, row, loaded).to_array()
            });
            for (score, &(id, _, expected)) in scores.into_iter().zip(self.lanes) {
                assert!(
                    score.to_bits() == expected.to_bits() || (score.is_nan() && expected.is_nan()),
                    "{arch:?}: row {}, panel ID {id}: {score:?} != {expected:?}",
                    self.row,
                );
            }
        }
    }

    fn quantizer(metric: SupportedMetric, shift: f32) -> SphericalQuantizer {
        SphericalQuantizer::generate(
            Poly::from_iter([shift, 0.0, 0.0].into_iter(), GlobalAllocator).unwrap(),
            1.0,
            TransformKind::Null,
            metric,
            None,
            &mut StdRng::seed_from_u64(42),
            GlobalAllocator,
        )
        .unwrap()
    }

    fn spherical_case<const B: usize>(metric: SupportedMetric)
    where
        Unsigned: Representation<B>,
    {
        // The first two coordinates cancel in the centered product. Only
        // the third contributes: (1 - midpoint) * (-midpoint).
        let max = (1_i64 << B) - 1;
        let mut records =
            rowmajor::Owned::from_element(2, spherical::DataRef::<B>::canonical_bytes(3), 0xff);
        let mut fill = |id, codes: [i64; 3], correction, addend| {
            let mut record =
                spherical::DataMut::<B>::from_canonical_front_mut(records.row_mut(id), 3).unwrap();
            for (i, code) in codes.into_iter().enumerate() {
                record.vector_mut().set(i, code).unwrap();
            }
            record.set_meta(
                DataMeta::new(correction, addend, codes.iter().sum::<i64>() as u32).unwrap(),
            );
        };
        fill(0, [0, max, 0], 1.5, 4.0);
        fill(1, [max, max, 1], 0.25, 2.0);
        let input =
            QuantizedRows::from_spherical::<B>(records.as_view(), &quantizer(metric, 0.5)).unwrap();
        let Scoring::Spherical(scorer) = &input.scoring else {
            unreachable!()
        };
        let midpoint = max as f32 / 2.0;
        let dot = 0.375 * midpoint * (midpoint - 1.0);
        let (reported, expected) = match metric {
            SupportedMetric::SquaredL2 => (Metric::L2, 6.0 - 2.0 * dot),
            SupportedMetric::InnerProduct => (Metric::InnerProduct, -(6.25 + dot)),
            SupportedMetric::Cosine => (Metric::Cosine, 1.0 - (6.25 + dot)),
        };
        assert_eq!(input.metric(), reported);
        let product = max * max;
        for_each_arch(&Check {
            scorer,
            row: 0,
            lanes: &[(1, product as u32, expected); LANES - 1],
        });
    }

    #[rstest]
    fn spherical_centers_both_operands_at_the_lattice_midpoint(
        #[values(
            SupportedMetric::SquaredL2,
            SupportedMetric::InnerProduct,
            SupportedMetric::Cosine
        )]
        metric: SupportedMetric,
        #[values(spherical_case::<1>, spherical_case::<2>, spherical_case::<4>, spherical_case::<8>)]
        check: fn(SupportedMetric),
    ) {
        check(metric);
    }

    #[test]
    fn spherical_adds_the_row_before_the_panel() {
        // -4096² - 1 rounds to -4096². The panel then adds 1 exactly.
        // Adding the two terms together first would return -4096².
        let q = quantizer(SupportedMetric::InnerProduct, 4096.0);
        let terms = [1.0, -1.0].map(|a| (DataMeta::new(0.0, a, 0).unwrap(), 0));
        let scorer = Spherical::new(&q, 4, terms.into_iter()).unwrap();
        for_each_arch(&Check {
            scorer: &scorer,
            row: 0,
            lanes: &[(1, 0, -16_777_215.0)],
        });
    }

    #[test]
    fn pruning_keeps_operand_order_across_the_matrix_cutoff() {
        use super::super::pruning::Pruner;
        use crate::{
            graph::{config::PruneKind, internal::SortedNeighbors, pipnn::finalization::Distances},
            neighbor::Neighbor,
        };
        use diskann_quantization::integer::CodeMatrix;

        // Row 18 subtracts one from -4096² before column 17 adds one.
        // Reversing the terms, or reusing the first panel, loses that unit.
        let q = quantizer(SupportedMetric::InnerProduct, 4096.0);
        let records = rowmajor::Owned::from_element(513, 2, 0u8);
        let codes = CodeMatrix::new(records.as_view(), 0, 3, 4).unwrap();
        let terms = (0..513).map(|i| {
            let addend = if i == 0 || i == 17 { -1.0 } else { 1.0 };
            (DataMeta::new(0.0, addend, 0).unwrap(), 0)
        });
        let scorer = Spherical::new(&q, 4, terms).unwrap();
        let mut pruner = Pruner::new(
            diskann_wide::arch::Scalar::new(),
            codes,
            &scorer,
            PruneKind::from_metric(Metric::InnerProduct),
        );
        let mut ranked: Vec<_> = (0..513u32).map(|i| Neighbor::new(i, i as f32)).collect();
        for limit in [512, 513] {
            let sorted = SortedNeighbors::new(&mut ranked, limit);
            let distance = pruner.pairs(sorted).unwrap();
            for (a, b) in [(18, 17), (17, 18)] {
                assert_eq!(distance(a, b).to_bits(), (-16_777_215.0f32).to_bits());
            }
        }
    }

    #[test]
    fn spherical_centroid_ignores_stale_codes_and_keeps_negative_zero() {
        use diskann_quantization::{CompressIntoWith, alloc::ScopedAllocator};

        let q = quantizer(SupportedMetric::InnerProduct, 0.0);
        let mut bytes = vec![0xff; spherical::DataRef::<8>::canonical_bytes(3)];
        q.compress_into_with(
            &[0.0; 3][..],
            spherical::DataMut::<8>::from_canonical_front_mut(&mut bytes, 3).unwrap(),
            ScopedAllocator::global(),
        )
        .unwrap();
        let records = rowmajor::Ref::try_from_data(bytes.as_slice(), 1, bytes.len()).unwrap();
        let input = QuantizedRows::from_spherical::<8>(records, &q).unwrap();
        let Scoring::Spherical(scorer) = &input.scoring else {
            unreachable!()
        };
        assert_eq!(scorer.panel(&[0]).offset[0], 3 * 255 * 256);
        assert_eq!(scorer.row(0).offset, 127.5 * 127.5 * 3.0);
        for_each_arch(&Check {
            scorer,
            row: 0,
            lanes: &[(0, 3 * 255 * 255, -0.0)],
        });
    }

    #[test]
    fn borrowed_centroids_preserve_the_zero_sign_in_both_orientations() {
        // The encoder clears the metadata, not the last payload. A zero
        // correction cancels the magnitude but not the sign of its term.
        let q = quantizer(SupportedMetric::InnerProduct, 0.0);
        let mut bytes =
            rowmajor::Owned::from_element(2, spherical::DataRef::<8>::canonical_bytes(3), 0);
        bytes.row_mut(0)[size_of::<DataMeta>()..].fill(255);
        let input = QuantizedRows::from_spherical::<8>(bytes.as_view(), &q).unwrap();
        let Scoring::Spherical(scorer) = &input.scoring else {
            unreachable!()
        };
        for (row, col, expected) in [(0, 1, -0.0), (1, 0, 0.0)] {
            for_each_arch(&Check {
                scorer,
                row,
                lanes: &[(col, 0, expected)],
            });
        }
    }

    #[test]
    fn only_shift_dependent_metrics_require_a_finite_squared_centroid_norm() {
        let prepare = |metric| {
            let q = quantizer(metric, 1.0e20);
            Spherical::new(&q, 4, [(DataMeta::default(), 0)].into_iter())
        };
        assert!(prepare(SupportedMetric::SquaredL2).is_ok());
        assert!(prepare(SupportedMetric::InnerProduct).is_err());
        assert!(prepare(SupportedMetric::Cosine).is_err());
    }

    fn minmax_case<const B: usize>(dim: usize, count: usize, metric: Metric)
    where
        Unsigned: Representation<B>,
        InnerProduct: for<'a, 'b> PureDistanceFunction<
                BitSlice<'a, B, Unsigned>,
                BitSlice<'b, B, Unsigned>,
                distances::MathematicalResult<u32>,
            >,
    {
        let quantizer = MinMaxQuantizer::new(
            Transform::Null(NullTransform::new(NonZeroUsize::new(dim).unwrap())),
            POSITIVE_ONE_F32,
        );
        let canonical = minmax::DataRef::<B>::canonical_bytes(dim);
        let mut records = rowmajor::Owned::from_element(count + 1, canonical + 3, 0xff);
        for (id, record) in records.rows_mut().enumerate() {
            let mut values: Vec<_> = (0..dim)
                .map(|d| ((id + 7) * (d + 3) % 29) as f32 - 9.0)
                .collect();
            if metric == Metric::CosineNormalized {
                crate::graph::pipnn::test_support::normalize(&mut values, dim);
            }
            let dst =
                minmax::DataMutRef::<B>::from_canonical_front_mut(&mut record[..canonical], dim)
                    .unwrap();
            quantizer.compress_into(values.as_slice(), dst).unwrap();
        }
        let input = QuantizedRows::from_minmax::<B>(records.as_view(), metric).unwrap();
        let Scoring::MinMax(scorer) = &input.scoring else {
            unreachable!()
        };
        let view = |id| {
            minmax::DataRef::<B>::from_canonical_front(&records.row(id)[..canonical], dim).unwrap()
        };
        let lanes: Vec<_> = (1..=count)
            .rev()
            .map(|id| {
                let (panel, row) = (view(id), view(0));
                // Check the compensation independently of packing and SIMD.
                let product: i64 = (0..dim)
                    .map(|i| panel.vector().get(i).unwrap() * row.vector().get(i).unwrap())
                    .sum();
                let expected: distances::Result<f32> = match metric {
                    Metric::L2 => MinMaxL2Squared::evaluate(panel, row),
                    Metric::InnerProduct => MinMaxIP::evaluate(panel, row),
                    Metric::Cosine => MinMaxCosine::evaluate(panel, row),
                    Metric::CosineNormalized => MinMaxCosineNormalized::evaluate(panel, row),
                };
                (id as u32, product as u32, expected.unwrap())
            })
            .collect();
        for_each_arch(&Check {
            scorer,
            row: 0,
            lanes: &lanes,
        });
    }

    #[rstest]
    #[case::binary_tail(minmax_case::<1>, 9, 15)]
    #[case::two_bit_tail(minmax_case::<2>, 7, 16)]
    #[case::nibble_tail(minmax_case::<4>, 129, 1)]
    #[case::full_nibbles(minmax_case::<4>, 128, 16)]
    #[case::byte_quad_tail(minmax_case::<8>, 33, 15)]
    #[case::no_active_lanes(minmax_case::<4>, 1, 0)]
    fn minmax_matches_repository_distances(
        #[case] check: fn(usize, usize, Metric),
        #[case] dim: usize,
        #[case] count: usize,
        #[values(
            Metric::L2,
            Metric::InnerProduct,
            Metric::Cosine,
            Metric::CosineNormalized
        )]
        metric: Metric,
    ) {
        check(dim, count, metric);
    }

    #[test]
    fn minmax_interprets_full_width_unsigned_products() {
        const DIM: usize = 65_536;
        let mut records =
            rowmajor::Owned::from_element(2, minmax::DataRef::<8>::canonical_bytes(DIM), 0);
        let sum = DIM as u32 * 255;
        let full_dot = sum * 255;
        for (i, record) in records.rows_mut().enumerate() {
            let (header, codes) = record.split_at_mut(size_of::<MinMaxCompensation>());
            if i == 0 {
                codes[0] = 1;
            } else {
                codes.fill(255);
            }
            header.copy_from_slice(bytemuck::bytes_of(&MinMaxCompensation {
                dim: DIM as u32,
                a: 1.0,
                b: 0.0,
                n: if i == 0 { 1.0 } else { sum as f32 },
                norm_squared: if i == 0 { 1.0 } else { full_dot as f32 },
            }));
        }
        let input =
            QuantizedRows::from_minmax::<8>(records.as_view(), Metric::InnerProduct).unwrap();
        let Scoring::MinMax(scorer) = &input.scoring else {
            unreachable!()
        };
        // The product against itself exceeds i32::MAX.
        for_each_arch(&Check {
            scorer,
            row: 0,
            lanes: &[(1, 255, -255.0)],
        });
        for_each_arch(&Check {
            scorer,
            row: 1,
            lanes: &[(1, full_dot, -(full_dot as f32))],
        });
    }

    #[rstest]
    #[case::negated_zero(Metric::InnerProduct, -0.0)]
    #[case::zero_norm(Metric::Cosine, 1.0)]
    #[case::normalized_zero(Metric::CosineNormalized, 1.0)]
    fn minmax_preserves_zero_vector_metric_conventions(
        #[case] metric: Metric,
        #[case] expected: f32,
    ) {
        let meta = MinMaxCompensation {
            dim: 1,
            a: 1.0,
            ..Default::default()
        };
        let scorer = MinMax::new(metric, 1, 1, [(meta, 0)].into_iter()).unwrap();
        for_each_arch(&Check {
            scorer: &scorer,
            row: 0,
            lanes: &[(0, 0, expected)],
        });
    }
}
