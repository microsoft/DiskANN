/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::num::NonZeroUsize;

use diskann_quantization::{
    CompressInto,
    algorithms::transforms::{DoubleHadamard, TargetDim},
    alloc::{GlobalAllocator, ScopedAllocator},
    binary::{BinaryQuantizer, QueryWeightedHamming},
    bits::{Binary, MutBitSlice},
};
use num_traits::{AsPrimitive, Bounded};
use rand::{SeedableRng, rngs::StdRng};

use crate::{ANNError, ANNResult};

/// The coordinate system of an index's packed sign signatures. Construct once at
/// ingest and expose the same encoder from the search visitor. Use the *decoded
/// logical coordinate type* when the storage format is a container of bytes.
#[derive(Debug, Default)]
pub enum BinarySignatureEncoder {
    /// Original-coordinate signs (also the format of legacy sign indexes).
    #[default]
    Raw,
    /// Same-dimensional SphericalQ transform, shared by every row and query.
    Rotated(DoubleHadamard<GlobalAllocator>),
}

impl BinarySignatureEncoder {
    /// Select a signed DoubleHadamard for unsigned numeric coordinates and raw
    /// signs for floating-point and signed coordinates. A zero-dimensional vector
    /// has an empty signature in either basis. Retain the transform with the rows;
    /// changing the basis requires rebuilding the signatures.
    ///
    /// # Errors
    /// Returns an error for unsupported dimensions or transform allocation failure.
    pub fn for_type<T: Bounded + AsPrimitive<f64>>(dim: usize, seed: u64) -> ANNResult<Self> {
        if dim > u32::MAX as usize {
            return Err(ANNError::message(
                "binary signature dimension exceeds u32::MAX",
            ));
        }
        if T::min_value().as_() < 0.0 {
            return Ok(Self::Raw);
        }
        let Some(dim) = NonZeroUsize::new(dim) else {
            return Ok(Self::Raw);
        };
        let rotation = DoubleHadamard::new(
            dim,
            TargetDim::Same,
            &mut StdRng::seed_from_u64(seed),
            GlobalAllocator,
        )
        .map_err(ANNError::new)?;
        Ok(Self::Rotated(rotation))
    }

    fn rotate<T: AsPrimitive<f64>>(
        transform: &DoubleHadamard<GlobalAllocator>,
        values: &[T],
    ) -> ANNResult<Vec<f32>> {
        if values.len() != transform.input_dim() || values.len() != transform.output_dim() {
            return Err(ANNError::message(
                "binary signature rotation must preserve the input dimension",
            ));
        }
        let src: Vec<f32> = values.iter().map(|&x| x.as_() as f32).collect();
        let mut rotated = vec![0.; transform.output_dim()];
        transform
            .transform_into(&mut rotated, &src, ScopedAllocator::new(&GlobalAllocator))
            .map_err(ANNError::new)?;
        if !rotated.iter().all(|x| x.is_finite()) {
            return Err(ANNError::message("non-finite rotated binary coordinates"));
        }
        Ok(rotated)
    }

    /// Encode a base row into packed storage in this index's basis.
    ///
    /// # Errors
    /// Returns an error for unequal dimensions, non-finite rotated coordinates,
    /// or a failed transform. Query preparation uses the identical operation.
    pub fn encode_into<T: AsPrimitive<f64> + Default + PartialOrd>(
        &self,
        values: &[T],
        dst: MutBitSlice<'_, 1, Binary>,
    ) -> ANNResult<()> {
        if dst.len() != values.len() {
            return Err(ANNError::message(
                "signature destination dimension mismatch",
            ));
        }
        match self {
            Self::Raw => {
                let Ok(()) = BinaryQuantizer.compress_into(values, dst);
            }
            Self::Rotated(t) => {
                let rotated = Self::rotate(t, values)?;
                let Ok(()) = BinaryQuantizer.compress_into(rotated.as_slice(), dst);
            }
        }
        Ok(())
    }

    pub(super) fn weighted_query<T: AsPrimitive<f64>>(
        &self,
        query: &[T],
    ) -> ANNResult<QueryWeightedHamming> {
        match self {
            Self::Raw => QueryWeightedHamming::new(query),
            Self::Rotated(t) => QueryWeightedHamming::new(&Self::rotate(t, query)?),
        }
        .map_err(ANNError::new)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use diskann_quantization::bits::BoxedBitSlice;
    use diskann_utils::{Reborrow, ReborrowMut};

    #[test]
    fn dimension_changing_rotations_fail_before_encoding() {
        let values = [1u8; 8];
        for output_dim in [4, 16] {
            let rotation = DoubleHadamard::new(
                NonZeroUsize::new(values.len()).unwrap(),
                TargetDim::Override(NonZeroUsize::new(output_dim).unwrap()),
                &mut StdRng::seed_from_u64(42),
                GlobalAllocator,
            )
            .unwrap();
            let encoder = BinarySignatureEncoder::Rotated(rotation);
            let mut bytes = [0x55];
            let dst = MutBitSlice::new(&mut bytes[..], values.len()).unwrap();
            assert!(encoder.encode_into(&values, dst).is_err());
            assert_eq!(bytes, [0x55]);
            assert!(encoder.weighted_query(&values).is_err());
        }
    }

    #[test]
    fn basis_follows_the_logical_type_and_the_seed() {
        let dim = 19;
        let values: Vec<u8> = (1..=dim as u8).collect();
        let unsigned = BinarySignatureEncoder::for_type::<u8>(dim, 42).unwrap();
        assert!(matches!(unsigned, BinarySignatureEncoder::Rotated(_)));
        assert!(matches!(
            BinarySignatureEncoder::for_type::<u16>(dim, 42).unwrap(),
            BinarySignatureEncoder::Rotated(_)
        ));
        assert!(matches!(
            BinarySignatureEncoder::for_type::<i8>(dim, 42).unwrap(),
            BinarySignatureEncoder::Raw
        ));
        assert!(matches!(
            BinarySignatureEncoder::for_type::<f32>(dim, 42).unwrap(),
            BinarySignatureEncoder::Raw
        ));
        assert!(matches!(
            BinarySignatureEncoder::for_type::<u8>(0, 42).unwrap(),
            BinarySignatureEncoder::Raw
        ));
        let query = unsigned.weighted_query(&values).unwrap();
        let other = BinarySignatureEncoder::for_type::<u8>(dim, 42).unwrap();
        let mut code = BoxedBitSlice::<1, Binary>::new_boxed(dim);
        other.encode_into(&values, code.reborrow_mut()).unwrap();
        assert_eq!(query.distance(code.reborrow()).unwrap(), 0);
        assert!(
            unsigned
                .encode_into(&values[..dim - 1], code.reborrow_mut())
                .is_err()
        );
        assert!(unsigned.weighted_query(&values[..dim - 1]).is_err());
        assert!(unsigned.weighted_query(&[f32::INFINITY; 19]).is_err());
    }
}
