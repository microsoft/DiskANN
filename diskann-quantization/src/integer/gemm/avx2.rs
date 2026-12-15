/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! AVX2 byte-pair sums for a checked, prepared GEMM only.

use diskann_wide::{
    SIMDDotProduct, SIMDVector, SplitJoin,
    arch::x86_64::{
        V3,
        v3::{i8x32, i16x16, i32x8, i32x16, u8x64},
    },
};

#[derive(Clone, Copy)]
pub(super) struct Delayed {
    arch: V3,
    chunk: usize,
}

// A maddubs lane adds two products. unsigned_abs represents -128 as 128.
#[inline(always)]
fn pair_bound(rows: &[i8], panels: &[u8]) -> usize {
    let signed = rows.iter().map(|x| x.unsigned_abs()).fold(0, u8::max);
    let unsigned = panels.iter().copied().fold(0, u8::max);
    2 * usize::from(signed) * usize::from(unsigned)
}

impl Delayed {
    #[inline(always)]
    pub(super) fn plan(arch: V3, rows: &[[i8; 4]], panels: &[[u8; 64]]) -> Option<Self> {
        let first = panels.first()?;
        let rows = rows.as_flattened();
        let limit = i16::MAX as usize;
        // A small prefix can rule out i16 accumulation, never enable it.
        if let Some(prefix) = rows.first_chunk::<16>()
            && pair_bound(prefix, first) > limit
        {
            return None;
        }
        // Include unused columns and K padding. The chunk bound prevents
        // saturation in maddubs and wraparound in every partial sum. A zero
        // operand imposes no limit and MAX_K fits in one such chunk.
        Self::bounded(arch, pair_bound(rows, panels.as_flattened()))
    }

    // Either the packer proves the bound for all decoded fields or
    // plan scans every byte. An underestimate can saturate a pair.
    #[inline(always)]
    pub(super) fn bounded(arch: V3, bound: usize) -> Option<Self> {
        let chunk = i16::MAX as usize / bound.max(1);
        (chunk > 0).then_some(Self { arch, chunk })
    }

    // The plan covers both complete operands. Every tile uses those bytes
    // unchanged, including the unsigned representation of biased panels.
    #[inline(always)]
    pub(super) fn tile<const R: usize>(
        self,
        rows: &[[i8; 4]],
        panel: &[[u8; 64]],
        quads: usize,
    ) -> [i32x16; R] {
        let arch = self.arch;
        let ones = i16x16::splat(arch, 1);
        let mut wide = [[i32x8::default(arch); 2]; R];
        for (index, group) in panel[..quads].chunks(self.chunk).enumerate() {
            let start = index * self.chunk;
            let sources: [_; R] =
                std::array::from_fn(|r| &rows[r * quads + start..][..group.len()]);
            let mut pairs = [[i16x16::default(arch); 2]; R];
            for q in 0..group.len() {
                let a = u8x64::from_array(arch, group[q]).split();
                for r in 0..R {
                    let b = i8x32::from_array(arch, bytemuck::cast([sources[r][q]; 8]));
                    pairs[r][0] = pairs[r][0] + arch.mm256_maddubs_epi16(a.lo, b);
                    pairs[r][1] = pairs[r][1] + arch.mm256_maddubs_epi16(a.hi, b);
                }
            }
            // Sum adjacent pairs in i32, not i16. Each pair of pairs
            // belongs to one output column. Only complete dots leave the tile.
            for r in 0..R {
                for half in 0..2 {
                    wide[r][half] = wide[r][half].dot_simd(pairs[r][half], ones);
                }
            }
        }
        wide.map(|[lo, hi]| i32x16::new(lo, hi))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integer::{Epilogue, Gemm};
    use diskann_wide::arch::Scalar;

    struct Visits<'a> {
        expected: &'a [i32],
        m: usize,
        n: usize,
        calls: usize,
    }

    impl Epilogue<V3> for Visits<'_> {
        fn apply<const R: usize, const P: usize>(
            &mut self,
            _: V3,
            row: usize,
            col: usize,
            valid: usize,
            products: [[i32x16; P]; R],
        ) {
            let panels = self.n.div_ceil(16);
            assert_eq!(
                (row, col),
                (4 * (self.calls / panels), 16 * (self.calls % panels))
            );
            assert_eq!(
                (R, P, valid),
                ((self.m - row).min(4), 1, (self.n - col).min(16))
            );
            for (r, lanes) in products.iter().enumerate() {
                let start = (row + r) * self.n + col;
                assert_eq!(
                    &lanes[0].to_array()[..valid],
                    &self.expected[start..][..valid]
                );
            }
            self.calls += 1;
        }
    }

    fn check(arch: V3, m: usize, n: usize, k: usize, rows: &[[i8; 4]], panels: &[[u8; 64]]) {
        let gemm = Gemm::new(m, n, k, rows, panels).unwrap();
        for product in [gemm, gemm.with_signed_panels()] {
            let mut expected = vec![0; m * n];
            product.write(Scalar::new(), &mut expected).unwrap();
            let mut visits = Visits {
                expected: &expected,
                m,
                n,
                calls: 0,
            };
            product.run(arch, &mut visits);
            assert_eq!(visits.calls, m.div_ceil(4) * n.div_ceil(16), "K = {k}");
        }
    }

    #[test]
    fn signed_and_unsigned_magnitudes_set_the_pair_limit() {
        let Some(arch) = V3::new_checked() else {
            return;
        };
        let chunk = |x, y| Delayed::plan(arch, &[[x; 4]; 4], &[[y; 64]]).map(|p| p.chunk);
        assert_eq!(chunk(-8, 15), Some(136));
        assert_eq!(chunk(-128, 127), Some(1));
        assert_eq!(chunk(-128, 128), None);
        assert_eq!(chunk(127, 129), Some(1));
        assert_eq!(chunk(127, 130), None);
        assert_eq!(chunk(-128, 255), None);
        // These pairs fit individually, but two adjacent quads cannot
        // share an i16 sum. Widen every quad before the final correction.
        check(arch, 1, 1, 8, &[[-128; 4]; 2], &[[127; 64]; 2]);
        assert!(Delayed::plan(arch, &[], &[]).is_none());
    }

    #[test]
    fn chunk_edges_deliver_complete_dots_and_one_bias_correction_per_tile() {
        let Some(arch) = V3::new_checked() else {
            return;
        };
        // The first pair at column 0 adds -240 per quad. It fits for
        // 136 quads and overflows at 137. Other lanes detect permutations.
        for quads in [135, 136, 137, 271, 272, 273] {
            let m = 4 + quads % 4;
            let mut rows = vec![[-8; 4]; m * quads];
            rows[quads..2 * quads].fill([7; 4]);
            for (i, x) in rows[2 * quads..].as_flattened_mut().iter_mut().enumerate() {
                *x = ((i * 7 % 16) as i8) - 8;
            }
            let mut panels = vec![[15; 64]; 2 * quads];
            for (q, group) in panels.iter_mut().enumerate() {
                for (i, byte) in group.iter_mut().enumerate().skip(4) {
                    *byte = ((i + 3 * q) % 16) as u8;
                }
            }
            check(arch, m, 21, 4 * quads, &rows, &panels);
        }
    }

    #[test]
    fn row_padding_cancels_arbitrary_panel_padding() {
        let Some(arch) = V3::new_checked() else {
            return;
        };
        for tail in 1..4 {
            let mut rows = vec![[-8; 4]; 6 * 137];
            for row in rows.chunks_exact_mut(137) {
                row[136][tail..].fill(0);
            }
            let mut panels = vec![[15; 64]; 2 * 137];
            for panel in panels.chunks_exact_mut(137) {
                for lane in panel[136].chunks_exact_mut(4) {
                    lane[tail..].fill(255);
                }
            }
            assert_eq!(Delayed::plan(arch, &rows, &panels).unwrap().chunk, 8);
            check(arch, 6, 17, 544 + tail, &rows, &panels);
        }
    }

    #[test]
    fn an_extreme_pair_after_the_prefix_requires_full_widening() {
        let Some(arch) = V3::new_checked() else {
            return;
        };
        let mut rows = [[-8; 4]; 10];
        let mut panels = [[15; 64]; 4];
        rows[9] = [i8::MIN; 4];
        panels[3][..4].fill(255);
        assert!(Delayed::plan(arch, &rows, &panels).is_none());
        check(arch, 5, 17, 8, &rows, &panels);
    }

    #[test]
    fn zero_operands_and_zero_k_still_visit_each_tile() {
        let Some(arch) = V3::new_checked() else {
            return;
        };
        check(arch, 5, 17, 0, &[], &[]);
        check(arch, 1, 1, 8, &[[0; 4]; 2], &[[255; 64]; 2]);
        // The unsigned product vanishes but signed correction does not.
        check(arch, 1, 1, 8, &[[-128; 4]; 2], &[[0; 64]; 2]);
    }
}
