/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Exact products of unsigned codes. Row bounds depend on the physical
//! multiply instruction, not on the packed columns' original bit width.

use super::contraction::{ByteQuads, Dot, WordPairs};
use crate::{integer::IntegerGemm, multi_vector::BlockTransposed};
use diskann_wide::{SIMDVector, arch::Scalar};

/// Bound the exact dot by the signed accumulator even on unsigned backends.
pub(crate) const fn max_k(a_bits: usize, b_bits: usize) -> usize {
    assert!(a_bits > 0 && a_bits <= 8 && b_bits > 0 && b_bits <= 8);
    (i32::MAX as usize) / (((1 << a_bits) - 1) * ((1 << b_bits) - 1))
}

/// Convert an unsigned code to the backend's decoded storage type.
pub(crate) trait UnpackedCode: Copy + Default {
    fn from_code(code: u8) -> Self;
}

impl UnpackedCode for i8 {
    fn from_code(code: u8) -> Self {
        code as i8
    }
}

impl UnpackedCode for i16 {
    fn from_code(code: u8) -> Self {
        i16::from(code)
    }
}

impl UnpackedCode for u8 {
    fn from_code(code: u8) -> Self {
        code
    }
}

/// Backends accept A codes in 0..=255; B is limited by `MAX_B_BITS`.
pub(crate) trait UnsignedDot<const MR: usize, const PACK: usize>: IntegerGemm {
    /// Largest unsigned B width valid for every A code.
    const MAX_B_BITS: usize;

    type AElem: Copy + Default + From<u8> + std::fmt::Debug + Send + Sync + 'static;
    type BElem: UnpackedCode;
    type Acc: SIMDVector<Arch = Self>;
    type Kernel: Dot<Self, MR, PACK, AElem = Self::AElem, BElem = Self::BElem, Acc = Self::Acc>;
}

// All unsigned widths share one store loop per physical layout.
// A decoded row has full packs, including the zero suffix.
#[inline(never)]
pub(super) fn store_packs<T: Copy, const MR: usize, const PACK: usize>(
    codes: &mut BlockTransposed<T, MR, PACK>,
    i: usize,
    decoded: &[T],
) {
    debug_assert_eq!(decoded.len(), codes.padded_ncols());
    let packs = decoded.as_chunks::<PACK>().0;
    let start = (i / MR) * packs.len();
    let rows = codes
        .as_mut_slice()
        .as_chunks_mut::<PACK>()
        .0
        .as_chunks_mut::<MR>()
        .0;
    for (dst, &pack) in rows[start..].iter_mut().zip(packs) {
        dst[i % MR] = pack;
    }
}

// The signed byte operand allows at most 7 bits. AVX2 saturates adjacent
// byte pairs before widening, so 2 * 255 * 63 is its largest safe range.
// Neon has an unsigned dot instruction for both operands.
macro_rules! kernel {
    ($arch:ty, $mr:literal, $pack:literal, $dot:ty, $bits:literal) => {
        impl UnsignedDot<$mr, $pack> for $arch {
            const MAX_B_BITS: usize = $bits;
            type Kernel = $dot;
            type AElem = <$dot as Dot<Self, $mr, $pack>>::AElem;
            type BElem = <$dot as Dot<Self, $mr, $pack>>::BElem;
            type Acc = <$dot as Dot<Self, $mr, $pack>>::Acc;
        }
    };
}
kernel!(Scalar, 16, 4, ByteQuads, 7);
kernel!(Scalar, 16, 2, WordPairs, 8);
kernel!(Scalar, 8, 2, WordPairs, 8);

#[cfg(target_arch = "x86_64")]
mod x86_64 {
    use super::super::contraction::avx2::BoundedQuads;
    use super::*;
    use diskann_wide::arch::x86_64::{V3, V4};
    kernel!(V3, 8, 4, BoundedQuads, 6);
    kernel!(V3, 16, 4, BoundedQuads, 6);
    kernel!(V3, 8, 2, WordPairs, 8);
    kernel!(V3, 16, 2, WordPairs, 8);
    kernel!(V4, 16, 4, ByteQuads, 7);
    kernel!(V4, 16, 2, WordPairs, 8);
}

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use super::super::contraction::neon::UnsignedQuads;
    use super::*;
    use diskann_wide::arch::aarch64::Neon;
    kernel!(Neon, 8, 4, UnsignedQuads, 8);
    kernel!(Neon, 16, 4, UnsignedQuads, 8);
}
