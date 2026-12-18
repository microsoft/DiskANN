/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Unreduced integer products of packed panels and contiguous rows.
//!
//! One pack covers `PACK` consecutive coordinates of `MR` independent lanes.
//! The panel stores the coordinates of each lane together. The row supplies
//! the same pack to all lanes. Only the caller knows how to reduce the tile.

use diskann_wide::{Architecture, SIMDDotProduct, SIMDVector};

use diskann_utils::views::rowmajor::{self, Matrix};

/// The operand representation selects the dot instruction, not just the ISA.
/// In particular, V3 has both a bounded pair sum and a full-range widening path.
pub(crate) trait Dot<A: Architecture, const MR: usize, const PACK: usize> {
    type AElem: Copy;
    type BElem: Copy + Default;
    type Wide: SIMDVector<Arch = A, Scalar = Self::AElem>;
    type Splat: Copy;
    type Acc: SIMDVector<Arch = A>;

    fn broadcast(arch: A, pack: [Self::BElem; PACK]) -> Self::Splat;
    fn dot(arch: A, acc: Self::Acc, a: Self::Wide, b: Self::Splat) -> Self::Acc;
}

// The panel supplies one SIMD vector per register group. A group can be
// a whole panel or a segment of a wider panel. Broadcast each row pack
// once across all groups. Only the last pack can need zero extension.
#[inline(always)]
pub(super) fn product<
    A: Architecture,
    D: Dot<A, MR, PACK>,
    const MR: usize,
    const PACK: usize,
    const P: usize,
    const R: usize,
>(
    arch: A,
    panels: impl Fn(usize) -> [D::Wide; P],
    rows: rowmajor::Ref<'_, D::BElem>,
    mut acc: [[D::Acc; P]; R],
) -> [[D::Acc; P]; R] {
    const {
        assert!(D::Wide::LANES == MR * PACK);
        assert!(D::Acc::LANES == MR);
    }
    let full = rows.ncols() / PACK;
    for q in 0..full {
        accumulate::<A, D, MR, PACK, P, R>(
            arch,
            panels(q),
            |r| rows.row(r).as_chunks::<PACK>().0[q],
            &mut acc,
        );
    }
    if !rows.ncols().is_multiple_of(PACK) {
        accumulate::<A, D, MR, PACK, P, R>(
            arch,
            panels(full),
            |r| last_pack(rows.row(r)),
            &mut acc,
        );
    }
    acc
}

// Zero-extend the final incomplete pack without reading the next row.
// A variable-length copy here can force live accumulators onto the stack.
#[inline(always)]
pub(super) fn last_pack<T: Copy + Default, const PACK: usize>(row: &[T]) -> [T; PACK] {
    let rest = row.as_chunks::<PACK>().1;
    std::array::from_fn(|i| rest.get(i).copied().unwrap_or_default())
}

#[inline(always)]
pub(super) fn accumulate<
    A: Architecture,
    D: Dot<A, MR, PACK>,
    const MR: usize,
    const PACK: usize,
    const P: usize,
    const R: usize,
>(
    arch: A,
    tiles: [D::Wide; P],
    row: impl Fn(usize) -> [D::BElem; PACK],
    acc: &mut [[D::Acc; P]; R],
) {
    for (r, sums) in acc.iter_mut().enumerate() {
        let value = D::broadcast(arch, row(r));
        for p in 0..P {
            sums[p] = D::dot(arch, sums[p], tiles[p], value);
        }
    }
}

/// Full-range unsigned panel bytes and signed row bytes.
pub(crate) struct ByteQuads;

impl<A: Architecture> Dot<A, 16, 4> for ByteQuads {
    type AElem = u8;
    type BElem = i8;
    type Wide = A::u8x64;
    type Splat = A::i8x64;
    type Acc = A::i32x16;

    #[inline(always)]
    fn broadcast(arch: A, pack: [i8; 4]) -> A::i8x64 {
        A::i8x64::from_array(arch, bytemuck::cast([pack; 16]))
    }

    #[inline(always)]
    fn dot(_: A, acc: A::i32x16, a: A::u8x64, b: A::i8x64) -> A::i32x16 {
        // V4 uses VNNI. V3 must widen: 2 * 255 * -128 does not fit in i16.
        acc.dot_simd(a, b)
    }
}

/// One row broadcast contributes to all P column panels at this depth.
#[inline(always)]
pub(crate) fn byte_tile<A: Architecture, const R: usize, const P: usize>(
    arch: A,
    rows: rowmajor::Ref<'_, i8>,
    panels: rowmajor::Ref<'_, [u8; 64]>,
) -> [[A::i32x16; P]; R] {
    let columns: [_; P] = std::array::from_fn(|p| panels.row(p));
    product::<A, ByteQuads, 16, 4, P, R>(
        arch,
        #[inline(always)]
        |q| columns.map(|column| A::u8x64::from_array(arch, column[q])),
        rows,
        [[A::i32x16::default(arch); P]; R],
    )
}

/// Pairs of widened coordinates avoid saturation for two unsigned byte inputs.
pub(crate) struct WordPairs;

impl<A: Architecture> Dot<A, 8, 2> for WordPairs {
    type AElem = i16;
    type BElem = i16;
    type Wide = A::i16x16;
    type Splat = A::i16x16;
    type Acc = A::i32x8;

    #[inline(always)]
    fn broadcast(arch: A, pair: [i16; 2]) -> A::i16x16 {
        A::i16x16::from_array(arch, bytemuck::cast([pair; 8]))
    }

    #[inline(always)]
    fn dot(_: A, acc: A::i32x8, a: A::i16x16, b: A::i16x16) -> A::i32x8 {
        acc.dot_simd(a, b)
    }
}

impl<A: Architecture> Dot<A, 16, 2> for WordPairs
where
    A::i32x16: SIMDDotProduct<A::i16x32>,
{
    type AElem = i16;
    type BElem = i16;
    type Wide = A::i16x32;
    type Splat = A::i16x32;
    type Acc = A::i32x16;

    #[inline(always)]
    fn broadcast(arch: A, pair: [i16; 2]) -> A::i16x32 {
        A::i16x32::from_array(arch, bytemuck::cast([pair; 16]))
    }

    #[inline(always)]
    fn dot(_: A, acc: A::i32x16, a: A::i16x32, b: A::i16x32) -> A::i32x16 {
        acc.dot_simd(a, b)
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2 {
    use super::*;
    use diskann_wide::{SplitJoin, arch::x86_64::V3};

    /// Only for row bytes in 0..=63. Each pair sum is at most 2 * 255 * 63
    /// (32130). Larger magnitudes can saturate before widening to i32.
    pub(crate) struct BoundedQuads;

    impl Dot<V3, 8, 4> for BoundedQuads {
        type AElem = u8;
        type BElem = i8;
        type Wide = <V3 as Architecture>::u8x32;
        type Splat = <V3 as Architecture>::i8x32;
        type Acc = <V3 as Architecture>::i32x8;

        #[inline(always)]
        fn broadcast(arch: V3, pack: [i8; 4]) -> Self::Splat {
            Self::Splat::from_array(arch, bytemuck::cast([pack; 8]))
        }

        #[inline(always)]
        fn dot(arch: V3, acc: Self::Acc, a: Self::Wide, b: Self::Splat) -> Self::Acc {
            let ones = <V3 as Architecture>::i16x16::splat(arch, 1);
            acc.dot_simd(arch.mm256_maddubs_epi16(a, b), ones)
        }
    }

    impl Dot<V3, 16, 4> for BoundedQuads {
        type AElem = u8;
        type BElem = i8;
        type Wide = <V3 as Architecture>::u8x64;
        type Splat = <V3 as Architecture>::i8x64;
        type Acc = <V3 as Architecture>::i32x16;

        #[inline(always)]
        fn broadcast(arch: V3, pack: [i8; 4]) -> Self::Splat {
            let half = <Self as Dot<V3, 8, 4>>::broadcast(arch, pack);
            Self::Splat::new(half, half)
        }

        #[inline(always)]
        fn dot(arch: V3, acc: Self::Acc, a: Self::Wide, b: Self::Splat) -> Self::Acc {
            let a = a.split();
            let b = b.split();
            let acc = acc.split();
            Self::Acc::new(
                <Self as Dot<V3, 8, 4>>::dot(arch, acc.lo, a.lo, b.lo),
                <Self as Dot<V3, 8, 4>>::dot(arch, acc.hi, a.hi, b.hi),
            )
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) mod neon {
    use super::*;
    use diskann_wide::arch::aarch64::Neon;

    pub(crate) struct UnsignedQuads;

    impl Dot<Neon, 8, 4> for UnsignedQuads {
        type AElem = u8;
        type BElem = u8;
        type Wide = <Neon as Architecture>::u8x32;
        type Splat = Self::Wide;
        type Acc = <Neon as Architecture>::u32x8;

        #[inline(always)]
        fn broadcast(arch: Neon, pack: [u8; 4]) -> Self::Splat {
            Self::Splat::from_array(arch, bytemuck::cast([pack; 8]))
        }

        #[inline(always)]
        fn dot(_: Neon, acc: Self::Acc, a: Self::Wide, b: Self::Splat) -> Self::Acc {
            acc.dot_simd(a, b)
        }
    }

    impl Dot<Neon, 16, 4> for UnsignedQuads {
        type AElem = u8;
        type BElem = u8;
        type Wide = <Neon as Architecture>::u8x64;
        type Splat = Self::Wide;
        type Acc = <Neon as Architecture>::u32x16;

        #[inline(always)]
        fn broadcast(arch: Neon, pack: [u8; 4]) -> Self::Splat {
            let half = <Self as Dot<Neon, 8, 4>>::broadcast(arch, pack);
            Self::Splat::new(half, half)
        }

        #[inline(always)]
        fn dot(_: Neon, acc: Self::Acc, a: Self::Wide, b: Self::Splat) -> Self::Acc {
            acc.dot_simd(a, b)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use diskann_wide::arch::Scalar;

    #[test]
    fn word_pair_broadcast_preserves_order_and_signed_bits() {
        let arch = Scalar::new();
        for pair in [[1, 255], [255, 1], [-1, i16::MIN]] {
            let narrow = <WordPairs as Dot<Scalar, 8, 2>>::broadcast(arch, pair);
            let wide = <WordPairs as Dot<Scalar, 16, 2>>::broadcast(arch, pair);
            assert_eq!(narrow.to_array().as_chunks::<2>().0, &[pair; 8]);
            assert_eq!(wide.to_array().as_chunks::<2>().0, &[pair; 16]);
        }
    }
}
