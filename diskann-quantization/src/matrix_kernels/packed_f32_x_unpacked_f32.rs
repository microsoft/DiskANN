/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_wide::{SIMDMulAdd, SIMDVector, arch::Scalar};

use super::{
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
pub(super) unsafe fn dot_tile<W, const MR: usize, const NR: usize>(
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
            // SAFETY: By precionditions, `bp.len() == bstride * NR`. Since `i < k` and `j < NR`:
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

pub(super) trait ExtraWide<const ELEMENTS: usize>: Copy {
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
}
