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

#[cfg(test)]
mod tests {
    use super::*;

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
