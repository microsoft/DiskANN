/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_vector::{PureDistanceFunction, distance::Metric};
use thiserror::Error;

use super::prepared::{Codes, MinMaxQuery};
use crate::{
    bits::{BitSlice, Representation, Unsigned},
    distances::{self, InnerProduct},
    matrix_kernels::maxsim::packed_minmax_x_unpacked_minmax::max_k,
    minmax::{DataRef, MinMaxCosine, MinMaxCosineNormalized, MinMaxIP, MinMaxL2Squared},
};

/// The query dimension exceeds the safe range for the signed accumulator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("MinMax dimension {dim} exceeds the maximum of {limit}")]
pub struct DimTooLarge {
    pub dim: usize,
    pub limit: usize,
}

// Match the compile-time backend used by simd_op, even on a newer host CPU.
fn use_v3() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use diskann_wide::{Architecture, arch};
        arch::Current::level() == arch::x86_64::V3::level() && !cfg!(target_feature = "avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Prepare a reusable query for same-bit-width MinMax rows.
///
/// # Errors
/// Returns [`DimTooLarge`] if the logical dimension exceeds the accumulator
/// limit for this bit width. Validation precedes allocation and backend selection.
pub fn build_minmax_query<const NBITS: usize>(
    query: DataRef<'_, NBITS>,
    metric: Metric,
) -> Result<MinMaxQuery<NBITS>, DimTooLarge>
where
    Unsigned: Representation<NBITS>,
    InnerProduct: for<'a, 'b> PureDistanceFunction<
            BitSlice<'a, NBITS, Unsigned>,
            BitSlice<'b, NBITS, Unsigned>,
            distances::MathematicalResult<u32>,
        >,
{
    let dim = query.len();
    let limit = max_k(NBITS, NBITS);
    if dim > limit {
        return Err(DimTooLarge { dim, limit });
    }

    let bits = query.vector();
    let codes = if NBITS == 8 && use_v3() && dim >= 256 && dim.is_multiple_of(64) {
        // Four 16-lane vectors per iteration. Keep partial blocks packed.
        Codes::Expanded(bits.as_slice().iter().copied().map(i16::from).collect())
    } else {
        Codes::packed(bits)
    };
    let meta = query.meta();
    Ok(MinMaxQuery {
        codes,
        coefficients: meta.into(),
        norm_squared: meta.norm_squared,
        norm: meta.norm_squared.sqrt(),
        score: match metric {
            Metric::InnerProduct => |q, x| MinMaxIP::evaluate(q, x),
            Metric::CosineNormalized => |q, x| MinMaxCosineNormalized::evaluate(q, x),
            Metric::Cosine => |q, x| MinMaxCosine::evaluate(q, x),
            Metric::L2 => |q, x| MinMaxL2Squared::evaluate(q, x),
        },
    })
}

#[cfg(test)]
mod tests {
    use diskann_utils::Reborrow;
    use diskann_vector::PreprocessedDistanceFunction;

    use super::*;
    use crate::minmax::{Data, MinMax8Query, MinMaxCompensation};

    #[test]
    fn selects_backend_by_width_and_logical_dimension() {
        for dim in [192, 255, 257, 319, 33_025] {
            let q = MinMax8Query::new(Data::<8>::new_boxed(dim).reborrow());
            assert!(matches!(q.codes, Codes::Packed(_)), "dim={dim}");
        }
        for dim in [256, 320, 384, 768, 896, 1024, 33_024] {
            let q = MinMax8Query::new(Data::<8>::new_boxed(dim).reborrow());
            assert_eq!(matches!(q.codes, Codes::Expanded(_)), use_v3(), "dim={dim}");
        }
        for dim in [256, 33_088] {
            let q = MinMaxQuery::new(Data::<4>::new_boxed(dim).reborrow());
            assert!(matches!(q.codes, Codes::Packed(_)), "dim={dim}");
        }
    }

    #[test]
    fn rejects_oversized_queries_before_backend_selection() {
        for dim in [33_026, 33_088] {
            let data = Data::<8>::new_boxed(dim);
            // The query construction limit does not apply to the existing
            // pairwise API. Zero codes keep the actual dot product in range.
            let pairwise: distances::Result<f32> =
                MinMaxIP::evaluate(data.reborrow(), data.reborrow());
            assert_eq!(pairwise.unwrap(), 0.0);
            for metric in [
                Metric::InnerProduct,
                Metric::CosineNormalized,
                Metric::Cosine,
                Metric::L2,
            ] {
                assert_eq!(
                    build_minmax_query(data.reborrow(), metric).unwrap_err(),
                    DimTooLarge { dim, limit: 33_025 },
                );
            }
        }
        let data = Data::<7>::new_boxed(133_145);
        assert_eq!(
            build_minmax_query(data.reborrow(), Metric::InnerProduct).unwrap_err(),
            DimTooLarge {
                dim: 133_145,
                limit: 133_144
            },
        );
    }

    #[test]
    #[should_panic(expected = "MinMax dimension 33026 exceeds the maximum of 33025")]
    fn infallible_constructor_rejects_oversized_query() {
        MinMax8Query::new(Data::<8>::new_boxed(33_026).reborrow());
    }

    #[test]
    fn packed_query_owns_codes_and_metadata_for_every_bit_width() {
        fn check<const N: usize>()
        where
            Unsigned: Representation<N>,
            InnerProduct: for<'a, 'b> PureDistanceFunction<
                    BitSlice<'a, N, Unsigned>,
                    BitSlice<'b, N, Unsigned>,
                    distances::MathematicalResult<u32>,
                >,
        {
            let mut vector = Data::<N>::new_boxed(17);
            vector.set_meta(MinMaxCompensation {
                a: 1.0,
                dim: 17,
                n: 1.0,
                norm_squared: 1.0,
                ..Default::default()
            });
            vector.vector_mut().set(16, 1).unwrap();
            let query = build_minmax_query(vector.reborrow(), Metric::L2).unwrap();
            vector.vector_mut().set(0, 1).unwrap();
            vector.set_meta(MinMaxCompensation {
                a: 1.0,
                dim: 17,
                n: 2.0,
                norm_squared: 2.0,
                ..Default::default()
            });
            assert_eq!(query.evaluate_similarity(vector.reborrow()).unwrap(), 1.0);
            assert_eq!(MinMaxIP::evaluate(&query, vector.reborrow()).unwrap(), -1.0);
            assert_eq!(query.inner_product(vector.reborrow()).unwrap(), 1.0);
            assert!(
                query
                    .evaluate_similarity(Data::<N>::new_boxed(18).reborrow())
                    .is_err()
            );
        }
        check::<1>();
        check::<2>();
        check::<3>();
        check::<4>();
        check::<5>();
        check::<6>();
        check::<7>();
        check::<8>();
    }
}
