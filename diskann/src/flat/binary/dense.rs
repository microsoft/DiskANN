/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_quantization::{
    bits::{Binary, BitSlice},
    distances::UnequalLengths,
};

use super::shortlist::Scores;
use crate::{ANNError, ANNResult};

/// A packed, row-major snapshot of eligible sign codes, ordered by increasing ID.
/// Row numbers must map infallibly to the IDs that the visitor accepts for rescoring.
#[derive(Debug)]
pub struct DenseSignatures<'a, I> {
    bytes: &'a [u8],
    rows: usize,
    dim: usize,
    row_id: fn(usize) -> I,
}

impl<'a, I> DenseSignatures<'a, I> {
    /// A zero-dimensional signature occupies zero bytes; the explicit row count
    /// disambiguates this case. Each other row occupies exactly ceil(dim/8) bytes.
    ///
    /// # Errors
    /// Returns an error if the byte count disagrees with the shape or would overflow.
    pub fn new(
        bytes: &'a [u8],
        rows: usize,
        dim: usize,
        row_id: fn(usize) -> I,
    ) -> ANNResult<Self> {
        if rows.checked_mul(dim.div_ceil(8)) != Some(bytes.len()) {
            return Err(ANNError::message(
                "packed signature matrix has an invalid shape",
            ));
        }
        Ok(Self {
            bytes,
            rows,
            dim,
            row_id,
        })
    }

    pub(super) fn select<D, F>(
        &self,
        query_dim: usize,
        limit: usize,
        max: u16,
        scorer: &Scores<F>,
    ) -> ANNResult<(Vec<I>, usize)>
    where
        F: Fn(BitSlice<'_, 1, Binary>) -> diskann_quantization::distances::Result<D>,
        D: Into<u64>,
    {
        if self.rows != 0 && self.dim != query_dim {
            return Err(ANNError::new(UnequalLengths));
        }
        let count = limit.min(self.rows);
        if count == self.rows || self.dim == 0 {
            return Ok(((0..count).map(self.row_id).collect(), self.rows));
        }
        let stride = self.dim.div_ceil(8);
        // The constructor validates the entire matrix, and the query dimension was
        // checked above. Each row therefore satisfies both scalar kernels' length
        // contract. Keeping errors outside this loop lets Vec preallocate once and
        // the compiler specialize the packed loads and bit counting together.
        macro_rules! fixed_words {
            ($($bits:literal),+) => {
                match self.dim {
                    $( $bits => self.bytes.as_chunks::<{ $bits / 8 }>().0.iter()
                        .map(|row| score(row, $bits, &scorer.distance)).collect::<Vec<_>>(), )+
                    _ => self.bytes.chunks_exact(stride)
                        .map(|row| score(row, self.dim, &scorer.distance)).collect(),
                }
            }
        }
        let values = fixed_words!(
            64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 704, 768, 832, 896, 960, 1024, 1536,
            2048
        );
        let mut hist = vec![0usize; usize::from(max) + 1];
        for &v in &values {
            hist[usize::from(v)] += 1;
        }
        let (cutoff, mut remaining) = super::shortlist::cutoff(&hist, count);
        let cutoff = cutoff as u16;
        let mut ids = Vec::with_capacity(count);
        for (row, v) in values.into_iter().enumerate() {
            if v < cutoff {
                ids.push((self.row_id)(row));
            } else if v == cutoff && remaining != 0 {
                remaining -= 1;
                ids.push((self.row_id)(row));
            }
        }
        Ok((ids, self.rows))
    }
}

#[inline(always)]
fn score<D: Into<u64>>(
    bytes: &[u8],
    dim: usize,
    distance: &impl Fn(BitSlice<'_, 1, Binary>) -> diskann_quantization::distances::Result<D>,
) -> u16 {
    // Both checks follow from validated shape/query length and an exact-size row.
    // A failure here is an internal invariant violation, not a row read error.
    #[expect(clippy::expect_used)]
    let bits = BitSlice::new(bytes, dim).expect("validated packed row width");
    #[expect(clippy::expect_used)]
    let d = distance(bits).expect("validated packed query dimension");
    d.into() as u16
}
#[cfg(test)]
mod tests {
    use super::*;
    use diskann_quantization::{
        CompressInto, binary::BinaryQuantizer, binary::QueryWeightedHamming, bits::BoxedBitSlice,
        distances::Hamming,
    };
    use diskann_utils::{Reborrow, ReborrowMut};
    use diskann_vector::PureDistanceFunction;

    #[test]
    fn packed_selection_matches_score_and_id_for_full_and_partial_bytes() {
        let rows = 73;
        let row_id = |i: usize| 9000u64 + 3 * i as u64;
        for dim in [
            0usize, 1, 7, 9, 64, 127, 128, 255, 256, 301, 900, 1536, 2056,
        ] {
            // Deliberate duplicates, nonzero padding, and only 13 distinct rows.
            let stride = dim.div_ceil(8);
            let data: Vec<_> = (0..rows)
                .flat_map(|i| (0..stride).map(move |j| ((i % 13) * 19 + j * 37) as u8))
                .collect();
            let view = DenseSignatures::new(&data, rows, dim, row_id).unwrap();
            let q: Vec<_> = (0..dim).map(|i| (i % 11) as f32 - 5.).collect();
            let mut query = BoxedBitSlice::<1, Binary>::new_boxed(dim);
            let Ok(()) = BinaryQuantizer.compress_into(q.as_slice(), query.reborrow_mut());
            let w = QueryWeightedHamming::new(&q).unwrap();
            for weighted in [false, true] {
                let scorer = Scores::new((dim * 15) as u64, |b: BitSlice<'_, 1, Binary>| {
                    if weighted {
                        w.distance(b)
                    } else {
                        Hamming::evaluate(query.reborrow(), b).map(|x| u64::from(x.into_inner()))
                    }
                });
                let mut reference: Vec<_> = (0..rows)
                    .map(|i| {
                        let bits = BitSlice::new(&data[i * stride..(i + 1) * stride], dim).unwrap();
                        ((scorer.distance)(bits).unwrap(), row_id(i))
                    })
                    .collect();
                reference.sort_unstable();
                for limit in [1, 12, 23, rows, usize::MAX] {
                    let mut want: Vec<_> = reference.iter().take(limit).map(|r| r.1).collect();
                    want.sort_unstable();
                    let (ids, n) = view.select(dim, limit, scorer.max as u16, &scorer).unwrap();
                    assert_eq!(n, rows);
                    assert_eq!(ids, want);
                }
            }
        }
        assert!(DenseSignatures::new(&[0], usize::MAX, 9, row_id).is_err());
        assert!(DenseSignatures::new(&[0], 1, 9, row_id).is_err());
    }
}
