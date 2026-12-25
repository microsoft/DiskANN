/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use crate::{
    bits::{Binary, BitSlice},
    distances::UnequalLengths,
};

#[derive(Debug, thiserror::Error)]
pub enum WeightedQueryError {
    #[error("weighted binary query exceeds u32::MAX dimensions")]
    TooLong,
    #[error("weighted binary query has a non-finite coordinate")]
    NonFinite,
}

#[derive(Debug, Default)]
struct Word {
    signs: u64,
    planes: [u64; 4],
}

impl Word {
    #[inline]
    fn score(&self, bits: u64) -> u64 {
        let mismatch = bits ^ self.signs;
        let [a, b, c, d] = self.planes;
        u64::from(
            (mismatch & a).count_ones()
                + 2 * (mismatch & b).count_ones()
                + 4 * (mismatch & c).count_ones()
                + 8 * (mismatch & d).count_ones(),
        )
    }
}

/// A query-side weighted Hamming scorer for existing one-bit sign codes.
/// Each sign mismatch costs the coordinate's absolute query value scaled to
/// 0..=15 relative to the largest magnitude and rounded to nearest, ties to even.
/// Zero queries give every code distance zero. Padding bits have zero weight.
#[derive(Debug)]
pub struct QueryWeightedHamming {
    dim: usize,
    words: Vec<Word>,
}

impl QueryWeightedHamming {
    /// # Errors
    /// Returns an error for non-finite values or dimensions exceeding `u32::MAX`.
    pub fn new<T: num_traits::AsPrimitive<f64>>(query: &[T]) -> Result<Self, WeightedQueryError> {
        if query.len() > u32::MAX as usize {
            return Err(WeightedQueryError::TooLong);
        }
        let mut max = 0.0f64;
        for &x in query {
            let x = x.as_();
            if !x.is_finite() {
                return Err(WeightedQueryError::NonFinite);
            }
            max = max.max(x.abs());
        }
        let words = query
            .chunks(64)
            .map(|chunk| {
                let mut word = Word::default();
                if max > 0.0 {
                    for (i, &x) in chunk.iter().enumerate() {
                        let x = x.as_();
                        let weight = (15.0 * (x.abs() / max)).round_ties_even() as u8;
                        word.signs |= u64::from(x > 0.0) << i;
                        for (p, plane) in word.planes.iter_mut().enumerate() {
                            *plane |= u64::from((weight >> p) & 1) << i;
                        }
                    }
                }
                word
            })
            .collect();
        Ok(Self {
            dim: query.len(),
            words,
        })
    }

    /// Compute u16 distances for contiguous byte-aligned rows. Padding bits
    /// have zero weight. Returns `None` if the matrix shape or score range is invalid.
    pub fn score_rows(&self, bytes: &[u8], scores: &mut [u16]) -> Option<()> {
        let stride = self.dim.div_ceil(8);
        if self.dim > u16::MAX as usize / 15 || stride.checked_mul(scores.len())? != bytes.len() {
            return None;
        }
        if stride == 0 {
            scores.fill(0);
            return Some(());
        }
        // Keep rows hot while reusing four query words at a time. Process any
        // leftover whole words and trailing bytes without reading the next row.
        const ROWS: usize = 128;
        let full = stride / 8;
        let (groups, last) = self.words[..full].as_chunks::<4>();
        for (matrix, sums) in bytes.chunks(ROWS * stride).zip(scores.chunks_mut(ROWS)) {
            if groups.is_empty() {
                sums.fill(0);
            }
            for (i, group) in groups.iter().enumerate() {
                let start = i * 32;
                score_group(matrix, stride, start, group, sums, i == 0);
            }
            for (i, word) in last.iter().enumerate() {
                let start = groups.len() * 32 + i * 8;
                for (row, sum) in matrix.chunks_exact(stride).zip(&mut *sums) {
                    let mut b = [0; 8];
                    b.copy_from_slice(&row[start..start + 8]);
                    *sum += word.score(u64::from_le_bytes(b)) as u16;
                }
            }
            if let Some(word) = self.words.get(full) {
                for (row, sum) in matrix.chunks_exact(stride).zip(&mut *sums) {
                    let mut padded = [0; 8];
                    padded[..stride % 8].copy_from_slice(&row[full * 8..]);
                    *sum += word.score(u64::from_le_bytes(padded)) as u16;
                }
            }
        }
        Some(())
    }

    /// # Errors
    /// Returns an error if the code and query have different logical dimensions.
    #[inline]
    pub fn distance(&self, code: BitSlice<'_, 1, Binary>) -> Result<u64, UnequalLengths> {
        if code.len() != self.dim {
            return Err(UnequalLengths);
        }
        let (blocks, tail) = code.as_slice().as_chunks::<8>();
        let mut score: u64 = self
            .words
            .iter()
            .zip(blocks)
            .map(|(w, b)| w.score(u64::from_le_bytes(*b)))
            .sum();
        if !tail.is_empty() {
            let mut padded = [0u8; 8];
            padded[..tail.len()].copy_from_slice(tail);
            score += self.words[blocks.len()].score(u64::from_le_bytes(padded));
        }
        Ok(score)
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline(always)]
fn score_group(
    matrix: &[u8],
    stride: usize,
    start: usize,
    group: &[Word; 4],
    sums: &mut [u16],
    first: bool,
) {
    for (row, sum) in matrix.chunks_exact(stride).zip(sums) {
        let words = row[start..start + 32].as_chunks::<8>().0;
        let mut v = 0;
        for j in 0..4 {
            v += group[j].score(u64::from_le_bytes(words[j]));
        }
        *sum = if first { v as u16 } else { *sum + v as u16 };
    }
}

// Each lane in vpshufb uses a separate 16-entry table. A complete byte
// contributes at most 8 * 15, so the four plane sums fit in u8.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn score_group(
    matrix: &[u8],
    stride: usize,
    start: usize,
    group: &[Word; 4],
    sums: &mut [u16],
    first: bool,
) {
    use std::arch::x86_64::*;
    const TABLES: [[u8; 32]; 4] = {
        let mut tables = [[0u8; 32]; 4];
        let mut i: usize = 0;
        while i < 32 {
            let mut bit = 0;
            while bit < 4 {
                tables[bit][i] = ((i & 15).count_ones() << bit) as u8;
                bit += 1;
            }
            i += 1;
        }
        tables
    };
    // SAFETY: The build target provides AVX2. Each unaligned load reads a
    // complete 32-byte table or a bounds-checked sub-slice of one row.
    unsafe {
        let signs = _mm256_set_epi64x(
            group[3].signs as i64,
            group[2].signs as i64,
            group[1].signs as i64,
            group[0].signs as i64,
        );
        let planes: [__m256i; 4] = std::array::from_fn(|j| {
            _mm256_set_epi64x(
                group[3].planes[j] as i64,
                group[2].planes[j] as i64,
                group[1].planes[j] as i64,
                group[0].planes[j] as i64,
            )
        });
        // Split the masks once per tile. The four-bit mask also discards
        // any bits shifted in from the next byte of the same 16-bit lane.
        let low_mask = _mm256_set1_epi8(15);
        let low = planes.map(|v| _mm256_and_si256(v, low_mask));
        let high = planes.map(|v| _mm256_and_si256(_mm256_srli_epi16::<4>(v), low_mask));
        let tables: [__m256i; 4] =
            std::array::from_fn(|j| _mm256_loadu_si256(TABLES[j].as_ptr().cast()));
        for (row, sum) in matrix.chunks_exact(stride).zip(sums) {
            let bytes = &row[start..start + 32];
            let diff = _mm256_xor_si256(_mm256_loadu_si256(bytes.as_ptr().cast()), signs);
            let upper = _mm256_srli_epi16::<4>(diff);
            let mut counts = _mm256_setzero_si256();
            for p in 0..4 {
                let a = _mm256_shuffle_epi8(tables[p], _mm256_and_si256(diff, low[p]));
                let b = _mm256_shuffle_epi8(tables[p], _mm256_and_si256(upper, high[p]));
                counts = _mm256_add_epi8(counts, _mm256_add_epi8(a, b));
            }
            // Sum the bytes in groups of eight, then combine both halves.
            let parts = _mm256_sad_epu8(counts, _mm256_setzero_si256());
            let halves = _mm_add_epi64(
                _mm256_extracti128_si256::<1>(parts),
                _mm256_castsi256_si128(parts),
            );
            let v = _mm_cvtsi128_si32(_mm_add_epi64(halves, _mm_srli_si128::<8>(halves))) as u16;
            *sum = if first { v } else { *sum + v };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_rows_match_individual_distances() {
        for dim in (0..=521).chain([767, 768, 769, 896, 1536, 2057, 4369]) {
            let query: Vec<_> = (0..dim).map(|i| (i * 37 % 103) as f32 - 50.).collect();
            let w = QueryWeightedHamming::new(&query).unwrap();
            let stride = query.len().div_ceil(8);
            let mut scores = [u16::MAX; 131];
            let bytes: Vec<_> = (0..scores.len() * stride)
                .map(|i| (i * 103 + 59) as u8)
                .collect();
            w.score_rows(&bytes, &mut scores).unwrap();
            for (i, &score) in scores.iter().enumerate() {
                let bits = BitSlice::new(&bytes[i * stride..(i + 1) * stride], dim).unwrap();
                assert_eq!(
                    u64::from(score),
                    w.distance(bits).unwrap(),
                    "dim={dim} row={i}"
                );
            }
        }
        let w = QueryWeightedHamming::new(&[1.0; 4369]).unwrap();
        let mut score = [0];
        w.score_rows(&[0; 547], &mut score).unwrap();
        assert_eq!(score, [u16::MAX]);
        assert!(w.score_rows(&[0; 546], &mut score).is_none());
        let wide = QueryWeightedHamming::new(&[1.0; 4370]).unwrap();
        assert!(wide.score_rows(&[0; 547], &mut score).is_none());
    }

    #[test]
    fn packed_scores_include_all_planes_and_ignore_unused_bits() {
        for dim in [
            31usize, 63, 249, 255, 256, 257, 503, 511, 512, 513, 777, 1537, 4096,
        ] {
            let query: Vec<_> = (0..dim)
                .map(|i| if i % 3 == 0 { -1.0 } else { 1.0 })
                .collect();
            let w = QueryWeightedHamming::new(&query).unwrap();
            let stride = dim.div_ceil(8);
            // Deliberately misalign both row storage and the output. Include a
            // final incomplete tile, with nonzero padding in partial bytes.
            let mut rows = vec![0xff; 1 + stride * 129];
            for (row_id, row) in rows[1..].chunks_exact_mut(stride).enumerate() {
                for (j, &x) in query.iter().enumerate() {
                    if (x < 0.) ^ (row_id % 2 == 1) {
                        row[j / 8] &= !(1 << (j % 8));
                    }
                }
            }
            let mut result = [u16::MAX; 130];
            w.score_rows(&rows[1..], &mut result[1..]).unwrap();
            assert_eq!(result[0], u16::MAX);
            for (i, &value) in result[1..].iter().enumerate() {
                assert_eq!(value, if i % 2 == 0 { 0 } else { (dim * 15) as u16 });
            }
        }
    }

    #[test]
    fn matches_coordinate_sum_including_partial_words() {
        for dim in [0, 1, 4, 7, 8, 9, 62, 63, 64, 65, 71, 129, 256, 384] {
            let query: Vec<_> = (0..dim)
                .map(|i| ((i * 7 % 29) as f32 - 14.0) * 0.25)
                .collect();
            let max = query.iter().copied().map(f32::abs).fold(0.0, f32::max);
            for byte in [0u8, 0x35, 0x80, 0xff] {
                let bytes = vec![byte; query.len().div_ceil(8)];
                let code = BitSlice::new(bytes.as_slice(), dim).unwrap();
                let expected = query
                    .iter()
                    .enumerate()
                    .filter(|(i, x)| ((byte >> (i % 8)) & 1 != 0) != (**x > 0.))
                    .map(|(_, x)| (15. * x.abs() / max).round_ties_even() as u64)
                    .sum::<u64>();
                assert_eq!(
                    QueryWeightedHamming::new(&query)
                        .unwrap()
                        .distance(code)
                        .unwrap(),
                    expected
                );
            }
        }
    }

    #[test]
    fn handles_zero_extreme_magnitudes_and_invalid_input() {
        let bytes = [0xff];
        let code = BitSlice::new(bytes.as_slice(), 3).unwrap();
        assert_eq!(
            QueryWeightedHamming::new(&[0., -0., 0.])
                .unwrap()
                .distance(code)
                .unwrap(),
            0
        );
        for max in [f32::MAX, f32::from_bits(2)] {
            assert_eq!(
                QueryWeightedHamming::new(&[-max, -max / 2., 0.])
                    .unwrap()
                    .distance(code)
                    .unwrap(),
                23
            );
        }
        assert!(
            QueryWeightedHamming::new(&[1.])
                .unwrap()
                .distance(code)
                .is_err()
        );
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                QueryWeightedHamming::new(&[x]),
                Err(WeightedQueryError::NonFinite)
            ));
        }
    }
}
