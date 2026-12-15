/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Convert logical unsigned inner products to quantized distances.

use diskann_quantization::minmax::MinMaxCompensation;
use diskann_vector::distance::Metric;
use diskann_wide::SIMDVector;

use crate::{
    ANNError, ANNResult,
    graph::pipnn::{
        cosine_distance,
        simd::{LANES, Simd},
    },
};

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
    pub(super) fn metric(&self) -> Metric {
        self.metric
    }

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
        algorithms::{Transform, transforms::NullTransform},
        bits::{BitSlice, Representation, Unsigned},
        distances::{self, InnerProduct},
        minmax::{
            self, MinMaxCosine, MinMaxCosineNormalized, MinMaxIP, MinMaxL2Squared, MinMaxQuantizer,
        },
        num::POSITIVE_ONE_F32,
    };
    use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};
    use diskann_vector::PureDistanceFunction;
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
        let scorer = &input.scoring;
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
        let scorer = &input.scoring;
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
