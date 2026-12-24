/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_quantization::{bits::BitSlice, distances::UnequalLengths};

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

    pub(super) fn select(
        &self,
        query_dim: usize,
        limit: usize,
        max: u16,
        scorer: &Scores<'_>,
    ) -> ANNResult<(Vec<I>, usize)> {
        if self.rows != 0 && self.dim != query_dim {
            return Err(ANNError::new(UnequalLengths));
        }
        let count = limit.min(self.rows);
        if count == self.rows || self.dim == 0 {
            return Ok(((0..count).map(self.row_id).collect(), self.rows));
        }
        let mut values = vec![0u16; self.rows];
        match scorer {
            Scores::Weighted(weighted) => {
                weighted
                    .score_rows(self.bytes, &mut values)
                    .ok_or_else(|| ANNError::new(UnequalLengths))?;
            }
            Scores::Unweighted(_) => {
                let stride = self.dim.div_ceil(8);
                for (row, score) in self.bytes.chunks_exact(stride).zip(&mut values) {
                    let bits = BitSlice::new(row, self.dim).map_err(ANNError::new)?;
                    *score = scorer.distance(bits).map_err(ANNError::new)? as u16;
                }
            }
        }
        let mut hist = vec![0usize; usize::from(max) + 1];
        for &v in &values {
            hist[usize::from(v)] += 1;
        }
        let (cutoff, mut remaining) = super::shortlist::cutoff(&hist, count);
        let cutoff = cutoff as u16;
        let mut ids = Vec::with_capacity(count);
        let mut first = 0;
        // Signed comparisons are sufficient for ordinary embedding widths.
        // Iterate the set bits in row order, including any ties at the cutoff.
        if max <= i16::MAX as u16 {
            use diskann_wide::{ARCH, SIMDMask, SIMDPartialEq, SIMDPartialOrd, SIMDVector};
            diskann_wide::alias!(Scores16 = i16x16);
            let threshold = Scores16::splat(ARCH, cutoff as i16);
            for group in values.as_chunks::<64>().0 {
                // One extraction loop per 64 rows keeps sparse shortlists from
                // branching on many small groups that contain no winners.
                let mut mask = 0u64;
                let mut ties = 0u64;
                for (i, chunk) in group.as_chunks::<16>().0.iter().enumerate() {
                    let scores = Scores16::from_array(ARCH, chunk.map(|v| v as i16));
                    mask |= u64::from(scores.lt_simd(threshold).bitmask().0) << (16 * i);
                    ties |= u64::from(scores.eq_simd(threshold).bitmask().0) << (16 * i);
                }
                if remaining != 0 {
                    let n = ties.count_ones() as usize;
                    if n <= remaining {
                        remaining -= n;
                        mask |= ties;
                    } else {
                        // Only one group can straddle the last accepted tie.
                        for _ in 0..remaining {
                            mask |= ties & ties.wrapping_neg();
                            ties &= ties - 1;
                        }
                        remaining = 0;
                    }
                }
                while mask != 0 {
                    ids.push((self.row_id)(first + mask.trailing_zeros() as usize));
                    mask &= mask - 1;
                }
                first += 64;
            }
        }
        for (row, &v) in values.iter().enumerate().skip(first) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use diskann_quantization::{
        CompressInto,
        binary::BinaryQuantizer,
        binary::QueryWeightedHamming,
        bits::{Binary, BoxedBitSlice},
    };
    use diskann_utils::{Reborrow, ReborrowMut};

    #[test]
    fn packed_selection_matches_score_and_id_for_full_and_partial_bytes() {
        let rows = 259;
        let row_id = |i: usize| 9000u64 + 3 * i as u64;
        for dim in [
            0usize, 1, 7, 9, 64, 127, 128, 255, 256, 257, 301, 900, 1536, 2056, 4096, 4369,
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
            for scorer in [Scores::Unweighted(query.reborrow()), Scores::Weighted(&w)] {
                let mut reference: Vec<_> = (0..rows)
                    .map(|i| {
                        let bits = BitSlice::new(&data[i * stride..(i + 1) * stride], dim).unwrap();
                        (scorer.distance(bits).unwrap(), row_id(i))
                    })
                    .collect();
                reference.sort_unstable();
                for limit in [1, 12, 16, 23, 64, 72, 128, 257, rows, usize::MAX] {
                    let mut want: Vec<_> = reference.iter().take(limit).map(|r| r.1).collect();
                    want.sort_unstable();
                    let (ids, n) = view
                        .select(dim, limit, scorer.max(dim) as u16, &scorer)
                        .unwrap();
                    assert_eq!(n, rows);
                    assert_eq!(ids, want);
                }
            }
        }
        assert!(DenseSignatures::new(&[0], usize::MAX, 9, row_id).is_err());
        assert!(DenseSignatures::new(&[0], 1, 9, row_id).is_err());
    }
}
