/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Signed byte products. The backend chooses the representation for both
//! operands. An unsigned query requires a correction for each document.

use diskann_utils::views::rowmajor;
use diskann_wide::{Architecture, SIMDDotProduct, SIMDVector, arch::Scalar};

use super::{
    contraction::{self, Dot},
    gemm::{Panel, PanelProduct},
    plan::Tile,
};
use crate::{
    integer::{Gemm, IntegerGemm},
    multi_vector::{BlockTransposed, Overflow},
};

/// Bound every prefix, including the remaining signed-row bias on V4.
pub(crate) const MAX_K: usize = (i32::MAX / (128 * 128)) as usize;

#[derive(Debug)]
pub(crate) struct Packed<A: Operands, const MR: usize, const NR: usize, const PACK: usize> {
    pub(super) arch: A,
    pub(super) codes: BlockTransposed<A::AElem, MR, PACK>,
}

impl<A: Operands, const MR: usize, const NR: usize, const PACK: usize> Packed<A, MR, NR, PACK> {
    pub(crate) fn new(
        tile: Tile<A, MR, NR, PACK>,
        columns: rowmajor::Ref<'_, i8>,
    ) -> Result<Self, Overflow> {
        Ok(Self {
            arch: tile.0,
            codes: A::pack(columns)?,
        })
    }
}

// Keep the bias with its source rows. Cache tiling can change the row
// order between preparations, but never between a dot and its correction.
pub(crate) struct Prepared<'a, A: Operands> {
    rows: rowmajor::Ref<'a, A::Elem>,
    #[cfg(target_arch = "x86_64")]
    bias: &'a [i32],
}

impl<'a, A: Operands> Prepared<'a, A> {
    #[inline(always)]
    pub(super) fn bind<const MR: usize, const NR: usize, const PACK: usize>(
        &'a self,
        codes: &'a [[[A::AElem; PACK]; MR]],
        valid: usize,
    ) -> Gemm<'a, A::Elem, Panel<Signed<'a, A, MR, PACK>, NR>>
    where
        Signed<'a, A, MR, PACK>: PanelProduct<Arch = A, Elem = A::Elem>,
    {
        let panel = Signed {
            codes,
            #[cfg(target_arch = "x86_64")]
            bias: self.bias,
        };
        Gemm::from_panel(panel, self.rows, valid)
    }
}

pub(super) struct Signed<'a, A: Operands, const MR: usize, const PACK: usize> {
    codes: &'a [[[A::AElem; PACK]; MR]],
    #[cfg(target_arch = "x86_64")]
    bias: &'a [i32],
}

pub(crate) trait Operands: IntegerGemm {
    type Elem: Copy;
    type AElem: Copy + Default + std::fmt::Debug + Send + Sync;
    type Scratch: Default;

    fn pack<const MR: usize, const PACK: usize>(
        columns: rowmajor::Ref<'_, i8>,
    ) -> Result<BlockTransposed<Self::AElem, MR, PACK>, Overflow>;

    fn prepare<'a>(
        self,
        rows: rowmajor::Ref<'a, i8>,
        scratch: &'a mut Self::Scratch,
    ) -> Prepared<'a, Self>;
}

impl Operands for Scalar {
    type Elem = i8;
    type AElem = i8;
    type Scratch = ();

    fn pack<const MR: usize, const PACK: usize>(
        columns: rowmajor::Ref<'_, i8>,
    ) -> Result<BlockTransposed<i8, MR, PACK>, Overflow> {
        BlockTransposed::try_from_matrix_view(columns)
    }

    fn prepare<'a>(self, rows: rowmajor::Ref<'a, i8>, _: &'a mut ()) -> Prepared<'a, Self> {
        Prepared {
            rows,
            #[cfg(target_arch = "x86_64")]
            bias: &[],
        }
    }
}

// Widen inside the scalar dot to avoid a second copy of the tile.
struct SignedPairs;

impl Dot<Scalar, 8, 2> for SignedPairs {
    type AElem = i8;
    type BElem = i8;
    type Wide = <Scalar as Architecture>::i8x16;
    type Splat = <Scalar as Architecture>::i16x16;
    type Acc = <Scalar as Architecture>::i32x8;

    #[inline(always)]
    fn broadcast(arch: Scalar, pair: [i8; 2]) -> Self::Splat {
        Self::Splat::from_array(arch, bytemuck::cast([pair.map(i16::from); 8]))
    }

    #[inline(always)]
    fn dot(_: Scalar, acc: Self::Acc, a: Self::Wide, b: Self::Splat) -> Self::Acc {
        acc.dot_simd(Self::Splat::from(a), b)
    }
}

impl PanelProduct for Signed<'_, Scalar, 8, 2> {
    type Arch = Scalar;
    type Elem = i8;
    type Acc = [i32; 8];

    #[inline(always)]
    fn product<const R: usize>(
        &self,
        arch: Scalar,
        rows: rowmajor::Ref<'_, i8>,
        _: usize,
    ) -> [Self::Acc; R] {
        contraction::product::<_, SignedPairs, 8, 2, 1, R>(
            arch,
            #[inline(always)]
            |q| [SIMDVector::from_array(arch, bytemuck::cast(self.codes[q]))],
            rows,
            [[SIMDVector::default(arch)]; R],
        )
        .map(|[v]| v.to_array())
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_64 {
    use super::super::{
        contraction::{ByteQuads, WordPairs},
        gemm::{Padded, Scratch, store_packs},
    };
    use super::*;
    use diskann_utils::views::rowmajor::Matrix;
    use diskann_wide::{
        LoHi, SIMDSumTree,
        arch::x86_64::{V3, V4},
    };
    use std::num::NonZeroUsize;

    fn mapped<T: Copy + Default, const MR: usize, const PACK: usize>(
        columns: rowmajor::Ref<'_, i8>,
        convert: impl Fn(i8) -> T,
    ) -> Result<BlockTransposed<T, MR, PACK>, Overflow> {
        let mut packed = BlockTransposed::try_new(columns.nrows(), columns.ncols())?;
        if columns.ncols() != 0 {
            for (i, row) in columns.rows().enumerate() {
                store_packs(&mut packed, i, row, &convert);
            }
        }
        Ok(packed)
    }

    impl Operands for V3 {
        type Elem = i16;
        type AElem = i16;
        type Scratch = Vec<i16>;

        fn pack<const MR: usize, const PACK: usize>(
            columns: rowmajor::Ref<'_, i8>,
        ) -> Result<BlockTransposed<i16, MR, PACK>, Overflow> {
            mapped(columns, i16::from)
        }

        #[inline(always)]
        fn prepare<'a>(
            self,
            rows: rowmajor::Ref<'_, i8>,
            scratch: &'a mut Vec<i16>,
        ) -> Prepared<'a, Self> {
            // Keep the document tile dense. Only a final incomplete pack
            // needs a zero, not a new stride for every row.
            scratch.clear();
            scratch.extend(rows.as_slice().iter().copied().map(i16::from));
            let rows = rowmajor::Ref::try_from_data(scratch, rows.nrows(), rows.ncols())
                .unwrap_or_else(|_| unreachable!("widening preserves the document shape"));
            Prepared { rows, bias: &[] }
        }
    }

    impl PanelProduct for Signed<'_, V3, 16, 2> {
        type Arch = V3;
        type Elem = i16;
        type Acc = [i32; 16];

        #[inline(always)]
        fn product<const R: usize>(
            &self,
            arch: V3,
            rows: rowmajor::Ref<'_, i16>,
            _: usize,
        ) -> [Self::Acc; R] {
            Padded::<V3, WordPairs, 16, 2>(self.codes)
                .product::<R>(arch, rows, 0)
                .map(|v| v.to_array())
        }
    }

    impl Operands for V4 {
        type Elem = i8;
        type AElem = u8;
        // One short document tile needs only one bias per row.
        type Scratch = Scratch<i32, 64>;

        fn pack<const MR: usize, const PACK: usize>(
            columns: rowmajor::Ref<'_, i8>,
        ) -> Result<BlockTransposed<u8, MR, PACK>, Overflow> {
            mapped(columns, |v| (v as u8) ^ 0x80)
        }

        #[inline(always)]
        fn prepare<'a>(
            self,
            rows: rowmajor::Ref<'a, i8>,
            scratch: &'a mut Self::Scratch,
        ) -> Prepared<'a, Self> {
            // Walk 16 independent sums together. The last few rows need
            // no temporary padding or access to a following document.
            let bias = scratch.resize(rows.nrows());
            const BATCH: NonZeroUsize = const { NonZeroUsize::new(16).unwrap() };
            for (batch, to) in rows.window_iter(BATCH).zip(bias.chunks_mut(BATCH.get())) {
                if let Some(full) = to.first_chunk_mut::<{ BATCH.get() }>() {
                    *full = column_sums(self, batch);
                } else {
                    for (out, row) in to.iter_mut().zip(batch.window_iter(NonZeroUsize::MIN)) {
                        [*out] = column_sums(self, row);
                    }
                }
            }
            Prepared { rows, bias }
        }
    }

    #[inline(always)]
    fn column_sums<const N: usize>(arch: V4, columns: rowmajor::Ref<'_, i8>) -> [i32; N] {
        use diskann_wide::arch::x86_64::v4::{i8x64, i32x16, u8x64};
        let k = columns.ncols();
        let ones = u8x64::splat(arch, 1);
        let mut sums = [i32x16::default(arch); N];
        for chunk in 0..k / 64 {
            for (j, sum) in sums.iter_mut().enumerate() {
                let blocks = columns.row(j).as_chunks::<64>().0;
                *sum = sum.dot_simd(ones, i8x64::from_array(arch, blocks[chunk]));
            }
        }
        if !k.is_multiple_of(64) {
            for (j, sum) in sums.iter_mut().enumerate() {
                let tail = columns.row(j).as_chunks::<64>().1;
                // SAFETY: The masked load reads only the initialized remainder.
                // Loading a full group could overrun the final row.
                let x = unsafe { i8x64::load_simd_first(arch, tail.as_ptr(), tail.len()) };
                *sum = sum.dot_simd(ones, x);
            }
        }
        sums.map(|v| -128 * v.sum_tree())
    }

    impl PanelProduct for Signed<'_, V4, 32, 4> {
        type Arch = V4;
        type Elem = i8;
        type Acc = [i32; 32];

        #[inline(always)]
        fn product<const R: usize>(
            &self,
            arch: V4,
            rows: rowmajor::Ref<'_, i8>,
            first: usize,
        ) -> [Self::Acc; R] {
            assert_eq!(self.codes.len(), rows.ncols().div_ceil(4));
            // Start at -128 * sum(document) to cancel the shifted query.
            // Every prefix then contains signed products for visited fields
            // and -128 * document for the rest. MAX_K bounds both in i32.
            let acc = std::array::from_fn(|i| [SIMDVector::splat(arch, self.bias[first + i]); 2]);
            contraction::product::<_, ByteQuads, 16, 4, 2, R>(
                arch,
                #[inline(always)]
                |q| {
                    let halves: [[u8; 64]; 2] = bytemuck::cast(self.codes[q]);
                    halves.map(|x| SIMDVector::from_array(arch, x))
                },
                rows,
                acc,
            )
            .map(|[lo, hi]| LoHi::new(lo.to_array(), hi.to_array()).join())
        }
    }

    #[cfg(test)]
    #[test]
    fn test_prepare_v4() {
        use crate::matrix_kernels::test_util::TestDistr;
        use rand::{SeedableRng, rngs::StdRng};

        if let Some(arch) = V4::new_checked_miri() {
            let mut rng = StdRng::seed_from_u64(0x5d0b8e3f7a1c6942);
            let mut scratch = <V4 as Operands>::Scratch::default();

            for k in [1, 63, 64, 65, 128, 131] {
                // Cross both the sum batch and the inline bias limit in a reused tile.
                for n in [1, 15, 16, 17, 33, 63, 64, 65, 128, 1] {
                    let b = TestDistr::matrix::<i8>(n, k, &mut rng);
                    let expected: Vec<i32> = b
                        .rows()
                        .map(|col| -128 * col.iter().map(|&x| i32::from(x)).sum::<i32>())
                        .collect();

                    let prepared = arch.prepare(b.as_view(), &mut scratch);
                    assert_eq!(prepared.rows.as_slice(), b.as_slice(), "k = {k}, n = {n}");
                    assert_eq!(prepared.bias, &*expected, "k = {k}, n = {n}");
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use super::*;
    use diskann_wide::arch::aarch64::Neon;

    impl Operands for Neon {
        type Elem = i8;
        type AElem = i8;
        type Scratch = ();

        fn pack<const MR: usize, const PACK: usize>(
            columns: rowmajor::Ref<'_, i8>,
        ) -> Result<BlockTransposed<i8, MR, PACK>, Overflow> {
            BlockTransposed::try_from_matrix_view(columns)
        }

        fn prepare<'a>(self, rows: rowmajor::Ref<'a, i8>, _: &'a mut ()) -> Prepared<'a, Self> {
            Prepared { rows }
        }
    }

    struct SignedQuads;
    impl Dot<Neon, 4, 4> for SignedQuads {
        type AElem = i8;
        type BElem = i8;
        type Wide = <Neon as Architecture>::i8x16;
        type Splat = Self::Wide;
        type Acc = <Neon as Architecture>::i32x4;

        #[inline(always)]
        fn broadcast(arch: Neon, quad: [i8; 4]) -> Self::Splat {
            Self::Splat::from_array(arch, bytemuck::cast([quad; 4]))
        }

        #[inline(always)]
        fn dot(_: Neon, acc: Self::Acc, a: Self::Wide, b: Self::Splat) -> Self::Acc {
            acc.dot_simd(a, b)
        }
    }

    macro_rules! panel {
        ($width:literal) => {
            impl PanelProduct for Signed<'_, Neon, $width, 4> {
                type Arch = Neon;
                type Elem = i8;
                type Acc = [i32; $width];

                #[inline(always)]
                fn product<const R: usize>(
                    &self,
                    arch: Neon,
                    rows: rowmajor::Ref<'_, i8>,
                    _: usize,
                ) -> [Self::Acc; R] {
                    const GROUPS: usize = $width / 4;
                    contraction::product::<_, SignedQuads, 4, 4, GROUPS, R>(
                        arch,
                        #[inline(always)]
                        |q| {
                            let parts: [[i8; 16]; GROUPS] = bytemuck::cast(self.codes[q]);
                            parts.map(|x| SIMDVector::from_array(arch, x))
                        },
                        rows,
                        [[SIMDVector::default(arch); GROUPS]; R],
                    )
                    .map(|v| bytemuck::cast(v.map(|x| x.to_array())))
                }
            }
        };
    }
    panel!(8);
    panel!(16);
}
