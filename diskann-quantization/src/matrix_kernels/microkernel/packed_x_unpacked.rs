/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! The packed f32 dot microkernel and its reduction-specific SIMD operations.

use diskann_wide::{LoHi, SIMDMinMax, SIMDMulAdd, SIMDVector, SplitJoin, arch::Scalar};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use diskann_wide::{SIMDMask, SIMDPartialOrd};

use crate::matrix_kernels::{
    blocks::{packed, unpacked},
    bounds,
    num::{DimK, Elements},
    ptr::Slice,
};

/// Compute complete dots without reducing the candidate columns.
///
/// # Safety
///
/// Both panels must have contraction dimension `k`.
#[inline(always)]
pub(in crate::matrix_kernels) unsafe fn dot_tile<W, const MR: usize, const NR: usize>(
    wide: W,
    a: packed::Panel<'_, f32, MR>,
    b: unpacked::Panel<'_, f32, NR>,
    k: DimK,
) -> [W::Wide; NR]
where
    W: ExtraWide<MR>,
{
    // Check that everyone agrees.
    bounds::check_eq!(a.k(), k);
    bounds::check_eq!(b.k(), k);

    let ap = a.as_ptr();
    let bp = b.as_ptr();

    let mut acc = [wide.default(); NR];

    let astride = Elements::<f32>::new(MR);
    let bstride = b.stride(k);

    for i in 0..k.value().get() {
        // SAFETY: By preconditions, `ap.len() == astride * k`. Since `i < k` and `astride == MR`:
        //
        // * The pointer offset is valid.
        // * The subsequent truncation is valid.
        // * The slice passed to `wide.load` has a length equal to `astride` (and hence `MR`).
        let ai = unsafe { wide.load(ap.add(astride * i).truncate(astride)) };

        for (j, acc) in acc.iter_mut().enumerate() {
            // SAFETY: By preconditions, `bp.len() == bstride * NR`. Since `i < k` and `j < NR`:
            //
            // * The pointer offset is valid and readable.
            let bj =
                wide.splat(*unsafe { bp.add(bstride * j + Elements::new(i)).as_unit().as_ref() });

            *acc = W::mul_add_splat(ai, bj, *acc);
        }
    }

    acc
}

diskann_wide::alias!(f32x4<A> = f32x4);
diskann_wide::alias!(f32x8<A> = f32x8);
diskann_wide::alias!(f32x16<A> = f32x16);

pub(in crate::matrix_kernels) trait ExtraWide<const ELEMENTS: usize>:
    Copy
{
    type Wide: Copy;
    type Splat: Copy;

    /// # Safety
    ///
    /// `slice.len()` must be exactly `ELEMENTS`.
    unsafe fn load(self, slice: Slice<'_, f32>) -> Self::Wide;

    #[inline(always)]
    fn load_array(self, values: &[f32; ELEMENTS]) -> Self::Wide {
        // SAFETY: `values` has static length `ELEMENTS`.
        unsafe { self.load(Slice::new(values)) }
    }

    fn default(self) -> Self::Wide;
    fn splat(self, value: f32) -> Self::Splat;
    fn mul_add_splat(a: Self::Wide, b: Self::Splat, acc: Self::Wide) -> Self::Wide;
}

pub(in crate::matrix_kernels) trait MaxReduce<const ELEMENTS: usize>:
    ExtraWide<ELEMENTS>
{
    fn max(lhs: Self::Wide, rhs: Self::Wide) -> Self::Wide;
    fn max_into(self, max: Self::Wide, into: &mut [f32; ELEMENTS]);
}

/// TopK-specific wide vector operations layered over shared [`ExtraWide`].
pub(in crate::matrix_kernels) trait TopKWide<const ELEMENTS: usize>:
    ExtraWide<ELEMENTS>
{
    fn add_splat(a: Self::Wide, b: Self::Splat) -> Self::Wide;
    fn mul_splat(a: Self::Wide, b: Self::Splat) -> Self::Wide;
    fn sub(lhs: Self::Wide, rhs: Self::Wide) -> Self::Wide;
    fn lt_mask(lhs: Self::Wide, rhs: Self::Wide) -> u64;
    fn to_array(value: Self::Wide) -> [f32; ELEMENTS];
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
fn mask_bits<M>(mask: M) -> u64
where
    M: SIMDMask,
    u64: From<<M::BitMask as SIMDMask>::Underlying>,
{
    u64::from(mask.bitmask().to_underlying())
}

impl ExtraWide<8> for Scalar {
    type Wide = [f32x4<Scalar>; 2];
    type Splat = f32x4<Scalar>;

    #[inline(always)]
    fn default(self) -> Self::Wide {
        [SIMDVector::default(self), SIMDVector::default(self)]
    }

    #[inline(always)]
    unsafe fn load(self, slice: Slice<'_, f32>) -> Self::Wide {
        bounds::check_eq!(slice.len(), 8);

        // SAFETY: Since `slice.len()` must be 8, the pointer offset and 4-wide SIMD loads
        // are valid.
        unsafe {
            [
                SIMDVector::load_simd(self, slice.as_ptr()),
                SIMDVector::load_simd(self, slice.add(Elements::new(4)).as_ptr()),
            ]
        }
    }

    #[inline(always)]
    fn splat(self, value: f32) -> Self::Splat {
        SIMDVector::splat(self, value)
    }

    #[inline(always)]
    fn mul_add_splat(a: Self::Wide, b: Self::Splat, acc: Self::Wide) -> Self::Wide {
        core::array::from_fn(|i| (a[i] * b) + acc[i])
    }
}

impl MaxReduce<8> for Scalar {
    #[inline(always)]
    fn max(lhs: Self::Wide, rhs: Self::Wide) -> Self::Wide {
        core::array::from_fn(|i| lhs[i].max_simd(rhs[i]))
    }

    #[inline(always)]
    fn max_into(self, lhs: Self::Wide, into: &mut [f32; 8]) {
        let previous = self.load_array(into);
        let max = Self::max(lhs, previous);

        // SAFETY: Since `into.len()` is 8, the pointer offset and 4-wide SIMD stores are valid.
        unsafe {
            max[0].store_simd(into.as_mut_ptr());
            max[1].store_simd(into.as_mut_ptr().add(4));
        }
    }
}

impl TopKWide<8> for Scalar {
    #[inline(always)]
    fn add_splat(a: Self::Wide, b: Self::Splat) -> Self::Wide {
        core::array::from_fn(|i| a[i] + b)
    }

    #[inline(always)]
    fn mul_splat(a: Self::Wide, b: Self::Splat) -> Self::Wide {
        core::array::from_fn(|i| a[i] * b)
    }

    #[inline(always)]
    fn sub(lhs: Self::Wide, rhs: Self::Wide) -> Self::Wide {
        core::array::from_fn(|i| lhs[i] - rhs[i])
    }

    #[inline(always)]
    fn lt_mask(lhs: Self::Wide, rhs: Self::Wide) -> u64 {
        let mut mask = 0u8;
        for (g, (l, r)) in lhs.into_iter().zip(rhs).enumerate() {
            for (i, (a, b)) in l.to_array().into_iter().zip(r.to_array()).enumerate() {
                mask |= u8::from(a < b) << (g * 4 + i);
            }
        }
        u64::from(mask)
    }

    #[inline(always)]
    fn to_array(value: Self::Wide) -> [f32; 8] {
        SplitJoin::join(LoHi::new(value[0].to_array(), value[1].to_array()))
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_64 {
    use super::*;

    use diskann_wide::arch::x86_64::{V3, V4};

    impl ExtraWide<16> for V3 {
        type Wide = [f32x8<V3>; 2];
        type Splat = f32x8<V3>;

        #[inline(always)]
        fn default(self) -> Self::Wide {
            [SIMDVector::default(self), SIMDVector::default(self)]
        }

        #[inline(always)]
        unsafe fn load(self, slice: Slice<'_, f32>) -> Self::Wide {
            bounds::check_eq!(slice.len(), 16);

            // SAFETY: Since `slice.len()` must be 16, the pointer offset and 8-wide SIMD loads
            // are valid.
            unsafe {
                [
                    SIMDVector::load_simd(self, slice.as_ptr()),
                    SIMDVector::load_simd(self, slice.add(Elements::new(8)).as_ptr()),
                ]
            }
        }

        #[inline(always)]
        fn splat(self, value: f32) -> Self::Splat {
            SIMDVector::splat(self, value)
        }

        #[inline(always)]
        fn mul_add_splat(a: Self::Wide, b: Self::Splat, acc: Self::Wide) -> Self::Wide {
            core::array::from_fn(|i| a[i].mul_add_simd(b, acc[i]))
        }
    }

    impl MaxReduce<16> for V3 {
        #[inline(always)]
        fn max(lhs: Self::Wide, rhs: Self::Wide) -> Self::Wide {
            core::array::from_fn(|i| lhs[i].max_simd(rhs[i]))
        }

        #[inline(always)]
        fn max_into(self, lhs: Self::Wide, into: &mut [f32; 16]) {
            let previous = self.load_array(into);
            let max = Self::max(lhs, previous);

            // SAFETY: Since `into.len()` is 16, the pointer offset and 8-wide SIMD stores are valid.
            unsafe {
                max[0].store_simd(into.as_mut_ptr());
                max[1].store_simd(into.as_mut_ptr().add(8));
            }
        }
    }

    impl TopKWide<16> for V3 {
        #[inline(always)]
        fn add_splat(a: Self::Wide, b: Self::Splat) -> Self::Wide {
            core::array::from_fn(|i| a[i] + b)
        }

        #[inline(always)]
        fn mul_splat(a: Self::Wide, b: Self::Splat) -> Self::Wide {
            core::array::from_fn(|i| a[i] * b)
        }

        #[inline(always)]
        fn sub(lhs: Self::Wide, rhs: Self::Wide) -> Self::Wide {
            core::array::from_fn(|i| lhs[i] - rhs[i])
        }

        #[inline(always)]
        fn lt_mask(lhs: Self::Wide, rhs: Self::Wide) -> u64 {
            mask_bits(lhs[0].lt_simd(rhs[0])) | (mask_bits(lhs[1].lt_simd(rhs[1])) << 8)
        }

        #[inline(always)]
        fn to_array(value: Self::Wide) -> [f32; 16] {
            SplitJoin::join(LoHi::new(value[0].to_array(), value[1].to_array()))
        }
    }

    impl ExtraWide<16> for V4 {
        type Wide = f32x16<V4>;
        type Splat = f32x16<V4>;

        #[inline(always)]
        fn default(self) -> Self::Wide {
            SIMDVector::default(self)
        }

        #[inline(always)]
        unsafe fn load(self, slice: Slice<'_, f32>) -> Self::Wide {
            bounds::check_eq!(slice.len(), 16);

            // SAFETY: Since `slice.len()` must be 16, the 16-wide SIMD load is safe.
            unsafe { SIMDVector::load_simd(self, slice.as_ptr()) }
        }

        #[inline(always)]
        fn splat(self, value: f32) -> Self::Splat {
            SIMDVector::splat(self, value)
        }

        #[inline(always)]
        fn mul_add_splat(a: Self::Wide, b: Self::Splat, acc: Self::Wide) -> Self::Wide {
            a.mul_add_simd(b, acc)
        }
    }

    impl MaxReduce<16> for V4 {
        #[inline(always)]
        fn max(lhs: Self::Wide, rhs: Self::Wide) -> Self::Wide {
            lhs.max_simd(rhs)
        }

        #[inline(always)]
        fn max_into(self, lhs: Self::Wide, into: &mut [f32; 16]) {
            let previous = ExtraWide::<16>::load_array(self, into);
            let max = <Self as MaxReduce<16>>::max(lhs, previous);

            // SAFETY: Since `into.len()` is 16, the store is valid.
            unsafe {
                max.store_simd(into.as_mut_ptr());
            }
        }
    }

    impl ExtraWide<32> for V4 {
        type Wide = [f32x16<V4>; 2];
        type Splat = f32x16<V4>;

        #[inline(always)]
        fn default(self) -> Self::Wide {
            [SIMDVector::default(self), SIMDVector::default(self)]
        }

        #[inline(always)]
        unsafe fn load(self, slice: Slice<'_, f32>) -> Self::Wide {
            bounds::check_eq!(slice.len(), 32);

            // SAFETY: Since `slice.len()` must be 32, the pointer offset and 16-wide SIMD loads
            // are valid.
            unsafe {
                [
                    SIMDVector::load_simd(self, slice.as_ptr()),
                    SIMDVector::load_simd(self, slice.add(Elements::new(16)).as_ptr()),
                ]
            }
        }

        #[inline(always)]
        fn splat(self, value: f32) -> Self::Splat {
            SIMDVector::splat(self, value)
        }

        #[inline(always)]
        fn mul_add_splat(a: Self::Wide, b: Self::Splat, acc: Self::Wide) -> Self::Wide {
            core::array::from_fn(|i| a[i].mul_add_simd(b, acc[i]))
        }
    }

    impl MaxReduce<32> for V4 {
        #[inline(always)]
        fn max(lhs: Self::Wide, rhs: Self::Wide) -> Self::Wide {
            core::array::from_fn(|i| lhs[i].max_simd(rhs[i]))
        }

        #[inline(always)]
        fn max_into(self, lhs: Self::Wide, into: &mut [f32; 32]) {
            let previous = ExtraWide::<32>::load_array(self, into);
            let max = <Self as MaxReduce<32>>::max(lhs, previous);

            // SAFETY: Since `into.len()` is 32, the pointer offset and 16-wide SIMD stores
            // are valid.
            unsafe {
                max[0].store_simd(into.as_mut_ptr());
                max[1].store_simd(into.as_mut_ptr().add(16));
            }
        }
    }

    impl TopKWide<32> for V4 {
        #[inline(always)]
        fn add_splat(a: Self::Wide, b: Self::Splat) -> Self::Wide {
            core::array::from_fn(|i| a[i] + b)
        }

        #[inline(always)]
        fn mul_splat(a: Self::Wide, b: Self::Splat) -> Self::Wide {
            core::array::from_fn(|i| a[i] * b)
        }

        #[inline(always)]
        fn sub(lhs: Self::Wide, rhs: Self::Wide) -> Self::Wide {
            core::array::from_fn(|i| lhs[i] - rhs[i])
        }

        #[inline(always)]
        fn lt_mask(lhs: Self::Wide, rhs: Self::Wide) -> u64 {
            mask_bits(lhs[0].lt_simd(rhs[0])) | (mask_bits(lhs[1].lt_simd(rhs[1])) << 16)
        }

        #[inline(always)]
        fn to_array(value: Self::Wide) -> [f32; 32] {
            SplitJoin::join(LoHi::new(value[0].to_array(), value[1].to_array()))
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use super::*;

    use diskann_wide::arch::aarch64::Neon;

    impl ExtraWide<8> for Neon {
        type Wide = [f32x4<Neon>; 2];
        type Splat = f32x4<Neon>;

        #[inline(always)]
        fn default(self) -> Self::Wide {
            [SIMDVector::default(self), SIMDVector::default(self)]
        }

        #[inline(always)]
        unsafe fn load(self, slice: Slice<'_, f32>) -> Self::Wide {
            bounds::check_eq!(slice.len(), 8);

            // SAFETY: Since `slice.len()` must be 8, the pointer offset and 4-wide SIMD loads
            // are valid.
            unsafe {
                [
                    SIMDVector::load_simd(self, slice.as_ptr()),
                    SIMDVector::load_simd(self, slice.add(Elements::new(4)).as_ptr()),
                ]
            }
        }

        #[inline(always)]
        fn splat(self, value: f32) -> Self::Splat {
            SIMDVector::splat(self, value)
        }

        #[inline(always)]
        fn mul_add_splat(a: Self::Wide, b: Self::Splat, acc: Self::Wide) -> Self::Wide {
            core::array::from_fn(|i| a[i].mul_add_simd(b, acc[i]))
        }
    }

    impl MaxReduce<8> for Neon {
        #[inline(always)]
        fn max(lhs: Self::Wide, rhs: Self::Wide) -> Self::Wide {
            core::array::from_fn(|i| lhs[i].max_simd(rhs[i]))
        }

        #[inline(always)]
        fn max_into(self, lhs: Self::Wide, into: &mut [f32; 8]) {
            let previous = self.load_array(into);
            let max = Self::max(lhs, previous);

            // SAFETY: Since `into.len()` is 8, the pointer offset and 8-wide SIMD stores are
            // valid.
            unsafe {
                max[0].store_simd(into.as_mut_ptr());
                max[1].store_simd(into.as_mut_ptr().add(4));
            }
        }
    }

    impl TopKWide<8> for Neon {
        #[inline(always)]
        fn add_splat(a: Self::Wide, b: Self::Splat) -> Self::Wide {
            core::array::from_fn(|i| a[i] + b)
        }

        #[inline(always)]
        fn mul_splat(a: Self::Wide, b: Self::Splat) -> Self::Wide {
            core::array::from_fn(|i| a[i] * b)
        }

        #[inline(always)]
        fn sub(lhs: Self::Wide, rhs: Self::Wide) -> Self::Wide {
            core::array::from_fn(|i| lhs[i] - rhs[i])
        }

        #[inline(always)]
        fn lt_mask(lhs: Self::Wide, rhs: Self::Wide) -> u64 {
            mask_bits(lhs[0].lt_simd(rhs[0])) | (mask_bits(lhs[1].lt_simd(rhs[1])) << 4)
        }

        #[inline(always)]
        fn to_array(value: Self::Wide) -> [f32; 8] {
            SplitJoin::join(LoHi::new(value[0].to_array(), value[1].to_array()))
        }
    }
}
