/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! The integer counterpart of [`super::packed_f32_x_unpacked_f32`], accumulating in `i32`.
//!
//! The blocking strategy is identical. The difference is that `a` interleaves `PACK`
//! consecutive contraction indices within each pack so that a single lane of the
//! widening dot-product instructions consumes `PACK` products at a time. `PACK` is chosen
//! per architecture to match the instruction used.
//!
//! Each product is bounded by `128 * 128`, so the `i32` accumulator is exact and cannot
//! overflow for contraction dimensions up to `131_071`.

use diskann_wide::arch::{Architecture, Scalar, Target};
use diskann_wide::{SIMDDotProduct, SIMDMinMax, SIMDReinterpret, SIMDVector};

use crate::matrix_kernels::{
    Cache, blocking,
    blocks::{packed, unpacked},
    bounds, driver,
    num::{DimK, Elements},
    ptr::{MutSlice, Slice},
    util::{self, Fold, Folder},
};

diskann_wide::alias!(i8x16<A> = i8x16);
diskann_wide::alias!(i8x64<A> = i8x64);
diskann_wide::alias!(i16x16<A> = i16x16);
diskann_wide::alias!(i32x4<A> = i32x4);
diskann_wide::alias!(i32x8<A> = i32x8);
diskann_wide::alias!(i32x16<A> = i32x16);
diskann_wide::alias!(u8x64<A> = u8x64);
diskann_wide::alias!(u32x4<A> = u32x4);
diskann_wide::alias!(u32x8<A> = u32x8);
diskann_wide::alias!(u32x16<A> = u32x16);

/// Pack a `PACK = 2` group into the little-endian `i16` lane pair consumed by the 16-bit dot
/// products.
#[inline(always)]
fn i16_pair([lo, hi]: [i16; 2]) -> u32 {
    u32::from(lo as u16) | (u32::from(hi as u16) << 16)
}

/// Pack a `PACK = 4` group into the little-endian byte quad consumed by the 8-bit dot
/// products.
///
/// Broadcasting through `u32` lowers to a single `ld1r` on Neon.
#[inline(always)]
fn i8_quad(group: [i8; 4]) -> u32 {
    u32::from_le_bytes(group.map(|x| x as u8))
}

//--------//
// Driver //
//--------//

/// A driver for prepacked by unpacked integer "maxsim" computations.
///
/// See [`super::packed_f32_x_unpacked_f32::Driver`] for the blocking strategy and for the
/// rationale behind invariant (2).
///
/// # Class Invariants
///
/// 1. `a.k()` and `b.k()` must be equal to `k`.
/// 2. `c.len().div_ceil(MR)` must be equal to `a.blocks()`.
pub(crate) struct Driver<'a, A, const MR: usize, const NR: usize, const PACK: usize>
where
    A: PrepareB,
{
    arch: A,
    a: packed::View<'a, A::AElem, MR, PACK>,
    b: unpacked::View<'a, i8>,
    c: &'a mut [i32],
    k: DimK,
    params: blocking::PackedUnpacked,
}

impl<'a, A, const MR: usize, const NR: usize, const PACK: usize> Driver<'a, A, MR, NR, PACK>
where
    A: PrepareB,
{
    /// Prepare for a maxsim on `a` and `b` with the results stored directly into `c`.
    ///
    /// `c` does not require any specific initial value.
    ///
    /// # Safety
    ///
    /// 1. `a.k()` and `b.k()` must be equal to `k`.
    /// 2. `c.len().div_ceil(MR)` must be equal to `a.blocks()`.
    pub(crate) unsafe fn new(
        arch: A,
        a: packed::View<'a, A::AElem, MR, PACK>,
        b: unpacked::View<'a, i8>,
        c: &'a mut [i32],
        k: DimK,
        cache: Cache,
    ) -> Self {
        bounds::check_eq!(a.k(), k, "contraction dimensions do not agree");
        bounds::check_eq!(b.k(), k, "contraction dimensions do not agree");
        bounds::check_eq!(
            bounds::Bound::new(a.blocks().get()),
            c.len().div_ceil(MR),
            "output length must occupy exactly the packed A blocks",
        );

        let params = blocking::PackedUnpacked::new(
            cache,
            a.block_stride(k).bytes(),
            b.stride(k).cast::<A::Elem>().bytes(),
            NR,
        );

        // SAFETY: Inherited from caller.
        unsafe { Self::new_inner(arch, a, b, c, k, params) }
    }

    /// # Safety
    ///
    /// 1. `a.k()` and `b.k()` must be equal to `k`.
    /// 2. `c.len().div_ceil(MR)` must be equal to `a.blocks()`.
    unsafe fn new_inner(
        arch: A,
        a: packed::View<'a, A::AElem, MR, PACK>,
        b: unpacked::View<'a, i8>,
        c: &'a mut [i32],
        k: DimK,
        params: blocking::PackedUnpacked,
    ) -> Self {
        bounds::check_eq!(a.k(), k, "contraction dimensions do not agree");
        bounds::check_eq!(b.k(), k, "contraction dimensions do not agree");
        bounds::check_eq!(
            bounds::Bound::new(a.blocks().get()),
            c.len().div_ceil(MR),
            "output length must occupy exactly the packed A blocks",
        );

        Self {
            arch,
            a,
            b,
            c,
            k,
            params,
        }
    }
}

impl<A, const MR: usize, const NR: usize, const PACK: usize> driver::Drive
    for Driver<'_, A, MR, NR, PACK>
where
    A: util::LoadStore<i32, MR> + PrepareB + Architecture,
    for<'a> PanelKernel<'a, A, MR, NR, PACK>: driver::PanelKernel,
{
    fn drive(&mut self) {
        self.arch.run(
            #[inline]
            || {
                // Pre-fill `c`.
                self.c.fill(i32::MIN);

                // We allow `c` to be slightly under-filled.
                //
                // These variables track if under-fill is happening.
                let remainder = self.c.len() % MR;
                let last_a_block = self.a.blocks().get() - 1;

                let mut c = MutSlice::new(self.c);
                let mut b_scratch = A::Scratch::default();

                let on_a_panels =
                    |a_panels: packed::View<'_, A::AElem, MR, PACK>,
                     a_block_base: packed::PanelIndex| {
                        let on_b_panels = |b_panels: unpacked::View<'_, i8>, _| {
                            // SAFETY: By class invariant, `b_panels.k()` is equal to `self.k`.
                            let (b_panels, side) =
                                unsafe { self.arch.prepare(b_panels, &mut b_scratch, self.k) };

                            let panel_kernel = |a_panel: packed::Panel<'_, A::AElem, MR, PACK>,
                                            a_block_offset: packed::PanelIndex| {
                                // If we are in the very last block and we need to sub-fill, do
                                // that. Otherwise, reference the output in place.
                                let a_block = (a_block_base + a_block_offset).value();
                                let handling_tail = a_block == last_a_block && remainder != 0;

                                let bound = bounds::Bound::from_fn(|| {
                                    if handling_tail { remainder } else { MR }
                                });

                                // SAFETY: By class invariant,
                                //
                                // `MR * (self.a.blocks() - 1) < c.len() <= MR * self.a.blocks()`.
                                //
                                // From the visitor, `a_block <= self.a.blocks()`.
                                let mut region = unsafe { c.subslice(MR * a_block, bound) };
                                let c = if handling_tail {
                                    util::LoadStore::<i32, MR>::load(
                                        self.arch,
                                        // SAFETY: `region` as length exactly `remainder`.
                                        unsafe { region.as_std_slice(remainder) },
                                    )
                                } else {
                                    // SAFETY: `region` has length exactly `MR`.
                                    unsafe { *region.as_array::<MR>() }
                                };

                                // run the kernel
                                //
                                // SAFETY: By class invariant, `a_panel.k()` and `b_panels.k()`
                                // are both equal to `self.k`, and `side` was returned with
                                // `b_panels`.
                                let kernel = unsafe {
                                    PanelKernel::new(self.arch, a_panel, b_panels, side, c, self.k)
                                };

                                // Re-enter `arch` so the kernel keeps the target features of
                                // `A` even if the closures above are not inlined.
                                let c_final = self.arch.run(kernel);

                                // Put back `C`.
                                if handling_tail {
                                    util::LoadStore::<i32, MR>::store(
                                        self.arch,
                                        c_final,
                                        // SAFETY: `region` has length exactly `remainder`.
                                        unsafe { region.as_std_mut_slice(remainder) },
                                    );
                                } else {
                                    // SAFETY: `region` has length exactly `MR`.
                                    unsafe { *region.as_array::<MR>() = c_final };
                                }
                            };

                            // SAFETY: By class invariant, `a_panels.k() == self.k`.
                            unsafe {
                                a_panels.visit_panels(self.k, panel_kernel);
                            }
                        };

                        // SAFETY: By class invariant, `self.b.k() == self.k`.
                        unsafe {
                            self.b
                                .visit_sub_views(self.params.b_cols_in_l1, self.k, on_b_panels);
                        }
                    };

                // SAFETY: By class invariant, `self.a.k() == self.k`.
                unsafe {
                    self.a
                        .visit_sub_views(self.params.a_panels_in_l2, self.k, on_a_panels)
                };
            },
        );
    }
}

//----------//
// PrepareB //
//----------//

/// Converts sub-views of `b` into the element type streamed by the micro-kernels.
///
/// Architectures whose dot products consume elements wider than `i8` widen `b` here, once
/// per sub-view, instead of in the micro-kernel's inner loop.
pub(crate) trait PrepareB: Copy {
    type Elem: Copy;

    /// The element type of the packed `a`, which callers convert from `i8` when packing.
    type AElem: Copy;

    type Scratch: Default;

    /// Return `b` as [`Self::Elem`], using `scratch` as storage if a conversion is needed.
    ///
    /// Also return the per-column data read by [`ExtraWide::init`], which is empty for
    /// architectures that do not need any.
    ///
    /// # Safety
    ///
    /// `b.k()` must be equal to `k`.
    unsafe fn prepare<'a>(
        self,
        b: unpacked::View<'a, i8>,
        scratch: &'a mut Self::Scratch,
        k: DimK,
    ) -> (unpacked::View<'a, Self::Elem>, Slice<'a, i32>);
}

impl PrepareB for Scalar {
    type Elem = i8;
    type AElem = i8;
    type Scratch = ();

    #[inline(always)]
    unsafe fn prepare<'a>(
        self,
        b: unpacked::View<'a, i8>,
        _: &'a mut (),
        _: DimK,
    ) -> (unpacked::View<'a, i8>, Slice<'a, i32>) {
        (b, Slice::new(&[]))
    }
}

//-------------//
// PanelKernel //
//-------------//

#[derive(Debug)]
pub(super) struct PanelKernel<'a, A, const MR: usize, const NR: usize, const PACK: usize>
where
    A: PrepareB,
{
    arch: A,
    a: packed::Panel<'a, A::AElem, MR, PACK>,
    b: unpacked::View<'a, A::Elem>,
    side: Slice<'a, i32>,
    c: [i32; MR],
    k: DimK,
}

impl<'a, A, const MR: usize, const NR: usize, const PACK: usize> PanelKernel<'a, A, MR, NR, PACK>
where
    A: PrepareB,
{
    /// Construct a new kernel.
    ///
    /// # Safety
    ///
    /// Bounds `a.k()` and `b.k()` must both be equal to `k`, and `side` must be returned with
    /// `b` by [`PrepareB::prepare`].
    pub(super) unsafe fn new(
        arch: A,
        a: packed::Panel<'a, A::AElem, MR, PACK>,
        b: unpacked::View<'a, A::Elem>,
        side: Slice<'a, i32>,
        c: [i32; MR],
        k: DimK,
    ) -> Self {
        bounds::check_eq!(a.k(), k);
        bounds::check_eq!(b.k(), k);

        Self {
            arch,
            a,
            b,
            side,
            c,
            k,
        }
    }
}

/// Unlike the closure impl of [`Target`], this is `#[inline(always)]`, so the kernel
/// reliably inherits the target features of `A`.
impl<'a, A, const MR: usize, const NR: usize, const PACK: usize> Target<A, [i32; MR]>
    for PanelKernel<'a, A, MR, NR, PACK>
where
    A: PrepareB + Architecture,
    PanelKernel<'a, A, MR, NR, PACK>: driver::PanelKernel,
{
    #[inline(always)]
    fn run(mut self, _: A) -> [i32; MR] {
        driver::PanelKernel::panel_kernel(&mut self);
        self.c
    }
}

/// A custom visitor for the [`MicroKernel`].
///
/// This is needed to ensure the visitor body is inlined to inherit target features.
#[derive(Debug)]
struct Visitor<'a, A, const MR: usize, const NR: usize, const PACK: usize>
where
    A: PrepareB,
{
    arch: A,
    a: packed::Panel<'a, A::AElem, MR, PACK>,
    side: Slice<'a, i32>,
    c: &'a mut [i32; MR],
    k: DimK,
}

impl<A, const MR: usize, const NR: usize, const PACK: usize> unpacked::PanelVisitor<A::Elem, NR>
    for Visitor<'_, A, MR, NR, PACK>
where
    A: PrepareB,
    for<'a> MicroKernel<'a, A, MR, NR, PACK>: driver::MicroKernel,
{
    #[inline(always)]
    fn visit(&mut self, b: unpacked::Panel<'_, A::Elem, NR>, start: unpacked::BandIndex) {
        // SAFETY: This is only used on contexts where `self.a.k()`, `b.k()`, and `self.k`
        // are all equal, and where `b` is the panel at column `start` of the view returned
        // with `self.side`.
        let mut micro = unsafe {
            MicroKernel::new(
                self.arch,
                self.a,
                b,
                self.side,
                start.value(),
                self.c,
                self.k,
            )
        };
        driver::MicroKernel::micro_kernel(&mut micro);
    }
}

macro_rules! panel_kernel {
    ($arch:ty, $mr:literal, $nr:literal, $pack:literal, [ $($ns:literal),+ $(,)? ]) => {
        impl driver::PanelKernel for PanelKernel<'_, $arch, $mr, $nr, $pack> {
            #[inline(always)]
            fn panel_kernel(&mut self) {
                // NOTE: A `Visitor` is used here instead of a closure because a `Visitor`
                // is more reliably inlined, which means that target-features are inherited
                // more reliably.
                let on_b_panels = Visitor {
                    arch: self.arch,
                    a: self.a,
                    side: self.side,
                    c: &mut self.c,
                    k: self.k,
                };

                // SAFETY: By class invariant, `self.k` is equal to `self.b.k()`.
                let b_tail = unsafe { self.b.visit_panels::<$nr>(self.k, on_b_panels) };

                if let Some(b_tail) = b_tail {
                    // Repetition Pattern.
                    $(
                        const { assert!($ns < $nr) };
                        if let Some(b_panel) = b_tail.try_as_panel::<$ns>() {
                            // SAFETY: By class invariant, `self.a.k()` and `self.b.k()`
                            // are equal to `self.k`, and `self.side` was returned with
                            // `self.b`, whose column `b_tail.start()` starts `b_panel`.
                            let mut micro = unsafe {
                                MicroKernel::new(
                                    self.arch,
                                    self.a,
                                    b_panel,
                                    self.side,
                                    b_tail.start().value(),
                                    &mut self.c,
                                    self.k,
                                )
                            };

                            driver::MicroKernel::micro_kernel(&mut micro);
                        }
                    )+
                }
            }
        }
    }
}

panel_kernel!(Scalar, 8, 2, 2, [1]);

//--------------//
// Micro Kernel //
//--------------//

/// # Class Invariants
///
/// `a.k()` and `b.k()` are equal to `k`, and `b` is the panel at column `start` of the view
/// returned with `side` by [`PrepareB::prepare`].
struct MicroKernel<'a, A, const MR: usize, const NR: usize, const PACK: usize>
where
    A: PrepareB,
{
    arch: A,
    a: packed::Panel<'a, A::AElem, MR, PACK>,
    b: unpacked::Panel<'a, A::Elem, NR>,
    side: Slice<'a, i32>,
    start: usize,
    c: &'a mut [i32; MR],
    k: DimK,
}

impl<'a, A, const MR: usize, const NR: usize, const PACK: usize> MicroKernel<'a, A, MR, NR, PACK>
where
    A: PrepareB,
{
    /// # Safety
    ///
    /// Bounds `a.k()` and `b.k()` must be equal to `k`, and `b` must be the panel at column
    /// `start` of the view returned with `side` by [`PrepareB::prepare`].
    unsafe fn new(
        arch: A,
        a: packed::Panel<'a, A::AElem, MR, PACK>,
        b: unpacked::Panel<'a, A::Elem, NR>,
        side: Slice<'a, i32>,
        start: usize,
        c: &'a mut [i32; MR],
        k: DimK,
    ) -> Self {
        bounds::check_eq!(a.k(), k);
        bounds::check_eq!(b.k(), k);

        Self {
            arch,
            a,
            b,
            side,
            start,
            c,
            k,
        }
    }
}

/// Gather the `PACK` contraction indices starting at `ptr` for a single column of `b`,
/// zero filling the last group when `k` is not a multiple of `PACK`.
///
/// # Safety
///
/// `valid` must not exceed `PACK` and the first `valid` elements of `ptr` must be readable.
#[inline(always)]
unsafe fn group<T, const PACK: usize>(ptr: Slice<'_, T>, valid: usize) -> [T; PACK]
where
    T: Copy + Default,
{
    core::array::from_fn(|p| {
        if p < valid {
            // SAFETY: Since `p < valid`, the pointer offset is valid and readable.
            unsafe { *ptr.add(Elements::new(p)).as_unit().as_ref() }
        } else {
            T::default()
        }
    })
}

/// Accumulate one pack of `a`, held in `ai`, against every column of `b`, whose
/// contraction offset `bp` already points at.
///
/// # Safety
///
/// `valid` must not exceed `PACK`, and for every `j < NR` the first `valid` elements at
/// `bp.add(bstride * j)` must be readable.
#[inline(always)]
unsafe fn accumulate_pack<W, const MR: usize, const NR: usize, const PACK: usize>(
    wide: W,
    ai: W::Wide,
    bp: Slice<'_, W::Elem>,
    bstride: Elements<W::Elem>,
    valid: usize,
    acc: &mut [W::Acc; NR],
) where
    W: ExtraWide<MR, PACK>,
{
    for (j, acc) in acc.iter_mut().enumerate() {
        // SAFETY: By preconditions, the pointer offset is valid and its first `valid`
        // elements are readable.
        let bj = unsafe { wide.splat(bp.add(bstride * j), valid) };

        *acc = W::dot(ai, bj, *acc);
    }
}

/// # Safety
///
/// Bounds `a.k()` and `b.k()` must be equal to `k`, and `b` must be the panel at column
/// `start` of the view returned with `side` by [`PrepareB::prepare`].
#[inline(always)]
unsafe fn micro_kernel<W, const MR: usize, const NR: usize, const PACK: usize>(
    wide: W,
    a: packed::Panel<'_, W::AElem, MR, PACK>,
    b: unpacked::Panel<'_, W::Elem, NR>,
    side: Slice<'_, i32>,
    start: usize,
    c: &mut [i32; MR],
    k: DimK,
) where
    W: ExtraWide<MR, PACK>,
    Folder: Fold<NR>,
{
    // Check that everyone agrees.
    bounds::check_eq!(a.k(), k);
    bounds::check_eq!(b.k(), k);

    let ap = a.as_ptr();
    let bp = b.as_ptr();

    // SAFETY: By preconditions, `start + j` is a column of the view returned with `side`
    // for every `j < NR`.
    let mut acc: [W::Acc; NR] = core::array::from_fn(|j| unsafe { wide.init(side, start + j) });

    let astride = a.pack_stride();
    let bstride = b.stride(k);

    let packs = a.packs(k);
    let k = k.value().get();

    // Loads pack `pack` of `a`, which callers must keep below `packs`.
    //
    // SAFETY: By preconditions, `ap.len() == astride * packs`. Since `pack < packs`:
    //
    // * The pointer offset is valid.
    // * The subsequent truncation is valid.
    // * The slice passed to `wide.load` has a length equal to `astride`.
    let load = |pack| unsafe { wide.load(ap.add(astride * pack).truncate(astride)) };

    // Packs whose group lies entirely within `k`. Peeling the trailing partial group keeps
    // `valid` constant here, folding away the zero-fill branch in `group` on the hot path.
    let full = k / PACK;

    for pack in 0..full {
        let i = pack * PACK;

        // SAFETY: `pack < full <= packs`, and since `i + PACK <= k`, every column of `b` has
        // `PACK` readable elements at offset `i`.
        unsafe {
            accumulate_pack(
                wide,
                load(pack),
                bp.add(Elements::new(i)),
                bstride,
                PACK,
                &mut acc,
            )
        };
    }

    // The trailing pack of `a` is zero padded, so zero filling `b` past `k` keeps every
    // padded product at zero.
    if full < packs {
        let i = full * PACK;

        // SAFETY: `full < packs`, and every column of `b` has `k - i` readable elements at
        // offset `i`.
        unsafe {
            accumulate_pack(
                wide,
                load(full),
                bp.add(Elements::new(i)),
                bstride,
                k - i,
                &mut acc,
            )
        };
    }

    wide.max_into(Folder::fold(acc, W::max), c);
}

macro_rules! micro_kernel {
    ($arch:ty, $mr:literal, $nr:literal, $pack:literal) => {
        impl driver::MicroKernel for MicroKernel<'_, $arch, $mr, $nr, $pack> {
            #[inline(always)]
            fn micro_kernel(&mut self) {
                // SAFETY: By class invariant, `self.a.k()` and `self.b.k()` equal `self.k`,
                // and `self.b` is the panel at column `self.start` of the view returned with
                // `self.side`.
                unsafe {
                    micro_kernel(
                        self.arch, self.a, self.b, self.side, self.start, self.c, self.k,
                    )
                }
            }
        }
    };
    ($arch:ty, $mr:literal, $pack:literal, { $($nr:literal),+ $(,)? }) => {
        $(micro_kernel!($arch, $mr, $nr, $pack);)+
    }
}

micro_kernel!(Scalar, 8, 2, { 2, 1 });

trait ExtraWide<const ELEMENTS: usize, const PACK: usize>: PrepareB {
    type Wide: Copy;
    type Splat: Copy;
    type Acc: Copy;

    /// # Safety
    ///
    /// `slice.len()` must be exactly `ELEMENTS * PACK`.
    unsafe fn load(self, slice: Slice<'_, Self::AElem>) -> Self::Wide;

    /// Return the starting accumulator for `column`.
    ///
    /// # Safety
    ///
    /// `column` must be a column of the view returned with `side` by [`PrepareB::prepare`].
    unsafe fn init(self, side: Slice<'_, i32>, column: usize) -> Self::Acc;

    /// Broadcast the `PACK` elements at `b`, treating those past `valid` as zero.
    ///
    /// # Safety
    ///
    /// `valid` must not exceed `PACK` and the first `valid` elements of `b` must be readable.
    unsafe fn splat(self, b: Slice<'_, Self::Elem>, valid: usize) -> Self::Splat;

    fn dot(a: Self::Wide, b: Self::Splat, acc: Self::Acc) -> Self::Acc;
    fn max(lhs: Self::Acc, rhs: Self::Acc) -> Self::Acc;
    fn max_into(self, max: Self::Acc, into: &mut [i32; ELEMENTS]);
}

impl ExtraWide<8, 2> for Scalar {
    type Wide = i16x16<Scalar>;
    type Splat = i16x16<Scalar>;
    type Acc = i32x8<Scalar>;

    #[inline(always)]
    unsafe fn init(self, _: Slice<'_, i32>, _: usize) -> Self::Acc {
        SIMDVector::default(self)
    }

    #[inline(always)]
    unsafe fn load(self, slice: Slice<'_, i8>) -> Self::Wide {
        bounds::check_eq!(slice.len(), 16);

        // SAFETY: Since `slice.len()` must be 16, the 16-wide SIMD load is valid.
        let bytes: i8x16<Scalar> = unsafe { SIMDVector::load_simd(self, slice.as_ptr()) };

        Self::Wide::from(bytes)
    }

    #[inline(always)]
    unsafe fn splat(self, b: Slice<'_, i8>, valid: usize) -> Self::Splat {
        // SAFETY: Inherited from caller.
        let pair = i16_pair(unsafe { group(b, valid) }.map(i16::from));
        u32x8::<Scalar>::splat(self, pair).reinterpret_simd()
    }

    #[inline(always)]
    fn dot(a: Self::Wide, b: Self::Splat, acc: Self::Acc) -> Self::Acc {
        acc.dot_simd(a, b)
    }

    #[inline(always)]
    fn max(lhs: Self::Acc, rhs: Self::Acc) -> Self::Acc {
        lhs.max_simd(rhs)
    }

    #[inline(always)]
    fn max_into(self, lhs: Self::Acc, into: &mut [i32; 8]) {
        // SAFETY: Since `into.len()` is 8, the 8-wide SIMD load is valid.
        let previous: Self::Acc = unsafe { SIMDVector::load_simd(self, into.as_ptr()) };

        // SAFETY: Since `into.len()` is 8, the 8-wide SIMD store is valid.
        unsafe { Self::max(lhs, previous).store_simd(into.as_mut_ptr()) };
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_64 {
    use super::*;

    use diskann_wide::{
        SIMDSumTree,
        arch::x86_64::{V3, V4},
    };

    panel_kernel!(V3, 16, 6, 2, [1, 2, 3, 4, 5]);
    panel_kernel!(V4, 32, 6, 4, [1, 2, 3, 4, 5]);

    micro_kernel!(V3, 16, 2, { 6, 5, 4, 3, 2, 1 });
    micro_kernel!(V4, 32, 4, { 6, 5, 4, 3, 2, 1 });

    //----------//
    // PrepareB //
    //----------//

    impl PrepareB for V3 {
        type Elem = i16;
        type AElem = i16;
        type Scratch = Vec<i16>;

        #[inline(always)]
        unsafe fn prepare<'a>(
            self,
            b: unpacked::View<'a, i8>,
            scratch: &'a mut Vec<i16>,
            k: DimK,
        ) -> (unpacked::View<'a, i16>, Slice<'a, i32>) {
            // SAFETY: Inherited from caller.
            let from = unsafe { b.as_std_slice(k) };

            scratch.resize(from.len(), 0);
            for (to, from) in std::iter::zip(scratch.iter_mut(), from) {
                *to = (*from).into();
            }

            // SAFETY: `scratch` has length `b.extent() * k`.
            let b = unsafe { unpacked::View::new(Slice::new(scratch), b.extent(), k) };

            (b, Slice::new(&[]))
        }
    }

    /// `a` is packed as `x + 128` in `u8` for the unsigned by signed dot product, so each
    /// accumulator starts at `-128` times the sum of its column of `b` to cancel the shift.
    impl PrepareB for V4 {
        type Elem = i8;
        type AElem = u8;
        type Scratch = Vec<i32>;

        #[inline(always)]
        unsafe fn prepare<'a>(
            self,
            b: unpacked::View<'a, i8>,
            scratch: &'a mut Vec<i32>,
            k: DimK,
        ) -> (unpacked::View<'a, i8>, Slice<'a, i32>) {
            // SAFETY: Inherited from caller.
            let from = unsafe { b.as_std_slice(k) };
            let k = k.value().get();

            scratch.resize(b.extent().get(), 0);

            let (to_blocks, to_tail) = scratch.as_chunks_mut::<16>();
            let (from_blocks, from_tail) = from.split_at(16 * k * to_blocks.len());

            // Plain loops rather than closures, which may not inherit the target features.
            for (to, cols) in std::iter::zip(to_blocks, from_blocks.chunks_exact(16 * k)) {
                for (to, sum) in std::iter::zip(to, column_sums::<16>(self, cols)) {
                    *to = -128 * sum;
                }
            }
            for (to, col) in std::iter::zip(to_tail, from_tail.chunks_exact(k)) {
                let [sum] = column_sums::<1>(self, col);
                *to = -128 * sum;
            }

            (b, Slice::new(scratch))
        }
    }

    /// Sum each of the `N` equal length columns in `cols`, walking them together so that
    /// their dot products overlap.
    #[inline(always)]
    fn column_sums<const N: usize>(arch: V4, cols: &[i8]) -> [i32; N] {
        let k = cols.len() / N;
        let cols = Slice::new(cols);

        let ones = u8x64::<V4>::splat(arch, 1);
        let mut sums: [i32x16<V4>; N] = [SIMDVector::default(arch); N];

        let full = k / 64;
        for chunk in 0..full {
            for (j, sum) in sums.iter_mut().enumerate() {
                // SAFETY: Since `j < N`, `j * k + 64 * (chunk + 1) <= (j + 1) * k` is at most
                // `cols.len()`.
                let x: i8x64<V4> = unsafe {
                    SIMDVector::load_simd(
                        arch,
                        cols.add(Elements::new(j * k + 64 * chunk)).as_ptr(),
                    )
                };
                *sum = sum.dot_simd(ones, x);
            }
        }

        let rest = k - 64 * full;
        if rest != 0 {
            for (j, sum) in sums.iter_mut().enumerate() {
                // SAFETY: Since `j < N`, `j * k + 64 * full + rest == (j + 1) * k` is at most
                // `cols.len()`.
                let x: i8x64<V4> = unsafe {
                    SIMDVector::load_simd_first(
                        arch,
                        cols.add(Elements::new(j * k + 64 * full)).as_ptr(),
                        rest,
                    )
                };
                *sum = sum.dot_simd(ones, x);
            }
        }

        let mut out = [0; N];
        for (out, sum) in std::iter::zip(&mut out, &sums) {
            *out = sum.sum_tree();
        }
        out
    }

    //-----------//
    // ExtraWide //
    //-----------//

    impl ExtraWide<16, 2> for V3 {
        type Wide = [i16x16<V3>; 2];
        type Splat = i16x16<V3>;
        type Acc = [i32x8<V3>; 2];

        #[inline(always)]
        unsafe fn init(self, _: Slice<'_, i32>, _: usize) -> Self::Acc {
            [SIMDVector::default(self), SIMDVector::default(self)]
        }

        #[inline(always)]
        unsafe fn load(self, slice: Slice<'_, i16>) -> Self::Wide {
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
        unsafe fn splat(self, b: Slice<'_, i16>, valid: usize) -> Self::Splat {
            // SAFETY: Inherited from caller.
            let pair = i16_pair(unsafe { group(b, valid) });
            u32x8::<V3>::splat(self, pair).reinterpret_simd()
        }

        #[inline(always)]
        fn dot(a: Self::Wide, b: Self::Splat, acc: Self::Acc) -> Self::Acc {
            core::array::from_fn(|i| acc[i].dot_simd(a[i], b))
        }

        #[inline(always)]
        fn max(lhs: Self::Acc, rhs: Self::Acc) -> Self::Acc {
            core::array::from_fn(|i| lhs[i].max_simd(rhs[i]))
        }

        #[inline(always)]
        fn max_into(self, lhs: Self::Acc, into: &mut [i32; 16]) {
            // SAFETY: Since `into.len()` is 16, the pointer offset and 8-wide SIMD loads are
            // valid.
            let previous: Self::Acc = unsafe {
                [
                    SIMDVector::load_simd(self, into.as_ptr()),
                    SIMDVector::load_simd(self, into.as_ptr().add(8)),
                ]
            };

            let max = Self::max(lhs, previous);

            // SAFETY: Since `into.len()` is 16, the pointer offset and 8-wide SIMD stores are
            // valid.
            unsafe {
                max[0].store_simd(into.as_mut_ptr());
                max[1].store_simd(into.as_mut_ptr().add(8));
            }
        }
    }

    impl ExtraWide<32, 4> for V4 {
        type Wide = [u8x64<V4>; 2];
        type Splat = i8x64<V4>;
        type Acc = [i32x16<V4>; 2];

        #[inline(always)]
        unsafe fn init(self, side: Slice<'_, i32>, column: usize) -> Self::Acc {
            // SAFETY: `prepare` returns one value per column in `side`, and by preconditions
            // `column` is one of those columns.
            let start = unsafe { *side.add(Elements::new(column)).as_unit().as_ref() };
            [SIMDVector::splat(self, start); 2]
        }

        #[inline(always)]
        unsafe fn load(self, slice: Slice<'_, u8>) -> Self::Wide {
            bounds::check_eq!(slice.len(), 128);

            // SAFETY: Since `slice.len()` must be 128, the pointer offset and 64-wide SIMD
            // loads are valid.
            unsafe {
                [
                    SIMDVector::load_simd(self, slice.as_ptr()),
                    SIMDVector::load_simd(self, slice.add(Elements::new(64)).as_ptr()),
                ]
            }
        }

        #[inline(always)]
        unsafe fn splat(self, b: Slice<'_, i8>, valid: usize) -> Self::Splat {
            // SAFETY: Inherited from caller.
            let quad = i8_quad(unsafe { group(b, valid) });
            u32x16::<V4>::splat(self, quad).reinterpret_simd()
        }

        #[inline(always)]
        fn dot(a: Self::Wide, b: Self::Splat, acc: Self::Acc) -> Self::Acc {
            core::array::from_fn(|i| acc[i].dot_simd(a[i], b))
        }

        #[inline(always)]
        fn max(lhs: Self::Acc, rhs: Self::Acc) -> Self::Acc {
            core::array::from_fn(|i| lhs[i].max_simd(rhs[i]))
        }

        #[inline(always)]
        fn max_into(self, lhs: Self::Acc, into: &mut [i32; 32]) {
            // SAFETY: Since `into.len()` is 32, the pointer offset and 16-wide SIMD loads are
            // valid.
            let previous: Self::Acc = unsafe {
                [
                    SIMDVector::load_simd(self, into.as_ptr()),
                    SIMDVector::load_simd(self, into.as_ptr().add(16)),
                ]
            };

            let max = Self::max(lhs, previous);

            // SAFETY: Since `into.len()` is 32, the pointer offset and 16-wide SIMD stores
            // are valid.
            unsafe {
                max[0].store_simd(into.as_mut_ptr());
                max[1].store_simd(into.as_mut_ptr().add(16));
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use super::*;

    use diskann_wide::arch::aarch64::Neon;

    panel_kernel!(Neon, 8, 6, 4, [1, 2, 3, 4, 5]);
    panel_kernel!(Neon, 16, 6, 4, [1, 2, 3, 4, 5]);

    micro_kernel!(Neon, 8, 4, { 6, 5, 4, 3, 2, 1 });
    micro_kernel!(Neon, 16, 4, { 6, 5, 4, 3, 2, 1 });

    //----------//
    // PrepareB //
    //----------//

    impl PrepareB for Neon {
        type Elem = i8;
        type AElem = i8;
        type Scratch = ();

        #[inline(always)]
        unsafe fn prepare<'a>(
            self,
            b: unpacked::View<'a, i8>,
            _: &'a mut (),
            _: DimK,
        ) -> (unpacked::View<'a, i8>, Slice<'a, i32>) {
            (b, Slice::new(&[]))
        }
    }

    //-----------//
    // ExtraWide //
    //-----------//

    impl ExtraWide<8, 4> for Neon {
        type Wide = [i8x16<Neon>; 2];
        type Splat = i8x16<Neon>;
        type Acc = [i32x4<Neon>; 2];

        #[inline(always)]
        unsafe fn init(self, _: Slice<'_, i32>, _: usize) -> Self::Acc {
            [SIMDVector::default(self), SIMDVector::default(self)]
        }

        #[inline(always)]
        unsafe fn load(self, slice: Slice<'_, i8>) -> Self::Wide {
            bounds::check_eq!(slice.len(), 32);

            // SAFETY: Since `slice.len()` must be 32, the pointer offset and 16-wide SIMD
            // loads are valid.
            unsafe {
                [
                    SIMDVector::load_simd(self, slice.as_ptr()),
                    SIMDVector::load_simd(self, slice.add(Elements::new(16)).as_ptr()),
                ]
            }
        }

        #[inline(always)]
        unsafe fn splat(self, b: Slice<'_, i8>, valid: usize) -> Self::Splat {
            // SAFETY: Inherited from caller.
            let quad = i8_quad(unsafe { group(b, valid) });
            u32x4::<Neon>::splat(self, quad).reinterpret_simd()
        }

        #[inline(always)]
        fn dot(a: Self::Wide, b: Self::Splat, acc: Self::Acc) -> Self::Acc {
            core::array::from_fn(|i| acc[i].dot_simd(a[i], b))
        }

        #[inline(always)]
        fn max(lhs: Self::Acc, rhs: Self::Acc) -> Self::Acc {
            core::array::from_fn(|i| lhs[i].max_simd(rhs[i]))
        }

        #[inline(always)]
        fn max_into(self, lhs: Self::Acc, into: &mut [i32; 8]) {
            // SAFETY: Since `into.len()` is 8, the pointer offset and 4-wide SIMD loads are
            // valid.
            let previous: Self::Acc = unsafe {
                [
                    SIMDVector::load_simd(self, into.as_ptr()),
                    SIMDVector::load_simd(self, into.as_ptr().add(4)),
                ]
            };

            let max = <Self as ExtraWide<8, 4>>::max(lhs, previous);

            // SAFETY: Since `into.len()` is 8, the pointer offset and 4-wide SIMD stores are
            // valid.
            unsafe {
                max[0].store_simd(into.as_mut_ptr());
                max[1].store_simd(into.as_mut_ptr().add(4));
            }
        }
    }

    impl ExtraWide<16, 4> for Neon {
        type Wide = [i8x16<Neon>; 4];
        type Splat = i8x16<Neon>;
        type Acc = [i32x4<Neon>; 4];

        #[inline(always)]
        unsafe fn init(self, _: Slice<'_, i32>, _: usize) -> Self::Acc {
            [SIMDVector::default(self); 4]
        }

        #[inline(always)]
        unsafe fn load(self, slice: Slice<'_, i8>) -> Self::Wide {
            bounds::check_eq!(slice.len(), 64);

            // SAFETY: Since `slice.len()` must be 64, the pointer offsets and 16-wide SIMD
            // loads are valid.
            core::array::from_fn(|i| unsafe {
                SIMDVector::load_simd(self, slice.add(Elements::new(16 * i)).as_ptr())
            })
        }

        #[inline(always)]
        unsafe fn splat(self, b: Slice<'_, i8>, valid: usize) -> Self::Splat {
            // SAFETY: Inherited from caller.
            let quad = i8_quad(unsafe { group(b, valid) });
            u32x4::<Neon>::splat(self, quad).reinterpret_simd()
        }

        #[inline(always)]
        fn dot(a: Self::Wide, b: Self::Splat, acc: Self::Acc) -> Self::Acc {
            core::array::from_fn(|i| acc[i].dot_simd(a[i], b))
        }

        #[inline(always)]
        fn max(lhs: Self::Acc, rhs: Self::Acc) -> Self::Acc {
            core::array::from_fn(|i| lhs[i].max_simd(rhs[i]))
        }

        #[inline(always)]
        fn max_into(self, lhs: Self::Acc, into: &mut [i32; 16]) {
            // SAFETY: Since `into.len()` is 16, the pointer offsets and 4-wide SIMD loads
            // are valid.
            let previous: Self::Acc = core::array::from_fn(|i| unsafe {
                SIMDVector::load_simd(self, into.as_ptr().add(4 * i))
            });

            let max = <Self as ExtraWide<16, 4>>::max(lhs, previous);

            for (i, max) in max.into_iter().enumerate() {
                // SAFETY: Since `into.len()` is 16, the pointer offsets and 4-wide SIMD
                // stores are valid.
                unsafe { max.store_simd(into.as_mut_ptr().add(4 * i)) };
            }
        }
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    use std::num::NonZeroUsize;

    use rand::{SeedableRng, rngs::StdRng};

    #[cfg(target_arch = "x86_64")]
    use diskann_wide::arch::x86_64::{V3, V4};

    #[cfg(target_arch = "aarch64")]
    use diskann_wide::arch::aarch64::Neon;

    use diskann_utils::views::{
        block_transposed::{self, BlockTransposed},
        rowmajor::{self, Matrix},
    };

    use crate::matrix_kernels::maxsim;

    /// Convert an element of `a` into [`PrepareB::AElem`] before packing.
    trait ConvertA: PrepareB<AElem: Default> {
        fn convert_a(x: i8) -> Self::AElem;
    }

    impl ConvertA for Scalar {
        fn convert_a(x: i8) -> i8 {
            x
        }
    }

    #[cfg(target_arch = "x86_64")]
    impl ConvertA for V3 {
        fn convert_a(x: i8) -> i16 {
            i16::from(x)
        }
    }

    #[cfg(target_arch = "x86_64")]
    impl ConvertA for V4 {
        fn convert_a(x: i8) -> u8 {
            (x as u8) ^ 0x80
        }
    }

    #[cfg(target_arch = "aarch64")]
    impl ConvertA for Neon {
        fn convert_a(x: i8) -> i8 {
            x
        }
    }

    fn pack_a<A, const MR: usize, const PACK: usize>(
        a: &rowmajor::Owned<i8>,
    ) -> block_transposed::Owned<A::AElem, MR, PACK>
    where
        A: ConvertA,
    {
        block_transposed::Owned::try_from_rowmajor(a.map(|x| A::convert_a(*x)).as_view()).unwrap()
    }

    /////////////////
    // MicroKernel //
    /////////////////

    fn test_micro_kernel<A, const MR: usize, const NR: usize, const PACK: usize>(
        arch: A,
        k: DimK,
        rng: &mut impl rand::Rng,
        ctx: std::fmt::Arguments<'_>,
    ) where
        A: ConvertA,
        for<'a> MicroKernel<'a, A, MR, NR, PACK>: driver::MicroKernel,
    {
        let (ref_a, ref_b, ref_c) = maxsim::test::generate_i8(MR, k.value().get(), NR, rng);

        // From the reference problem, `ref_a` needs to be packed and `ref_b` transposed to
        // get them into the desired format.
        let a_bt = pack_a::<A, MR, PACK>(&ref_a);
        let ref_b = ref_b.transpose();

        let mut scratch = A::Scratch::default();

        // SAFETY: Test builds will verify the bounds we passed.
        let (b, side) = unsafe {
            arch.prepare(
                unpacked::View::from_matrix_view(ref_b.as_view()).unwrap(),
                &mut scratch,
                k,
            )
        };

        let mut c = [i32::MIN; MR];

        // Run the test kernel.
        //
        // SAFETY: Test builds will verify the bounds we passed.
        let mut kernel = unsafe {
            MicroKernel::new(
                arch,
                packed::Panel::new(Slice::new(a_bt.as_slice()), k),
                unpacked::Panel::new(Slice::new(b.as_std_slice(k)), k),
                side,
                0,
                &mut c,
                k,
            )
        };

        driver::MicroKernel::micro_kernel(&mut kernel);
        assert_eq!(&*ref_c, kernel.c, "{ctx}");

        // Try again - but this time use a value that is much bigger than what should
        // be generated by the test problem.
        //
        // This checks that we don't just overwrite existing contents.
        let new_c = kernel.c.map(|i| i + 1);
        *kernel.c = new_c;

        driver::MicroKernel::micro_kernel(&mut kernel);
        assert_eq!(new_c, *kernel.c, "{ctx}");
    }

    macro_rules! test_micro_kernel {
        (
            $fn:ident,
            $arch:expr,
            $seed:literal,
            $PACK:literal,
            $(
                $MR:literal => { $($NR:literal),+ $(,)? }
            ),+ $(,)?
        ) => {
            #[test]
            fn $fn() {
                if let Some(arch) = $arch {
                    let mut rng = StdRng::seed_from_u64($seed);

                    for k in [1, 2, 5, 8] {
                        let k = DimK::new(NonZeroUsize::new(k).unwrap());

                        $(
                            $(
                                test_micro_kernel::<_, $MR, $NR, $PACK>(
                                    arch,
                                    k,
                                    &mut rng,
                                    format_args!("k = {:?}", k),
                                );
                            )+
                        )+
                    }
                }
            }
        }
    }

    test_micro_kernel!(
        test_micro_kernel_scalar,
        Some(Scalar::new()),
        0x4b1d09c2a77e5310,
        2,
        8 => { 2, 1 },
    );

    #[cfg(target_arch = "x86_64")]
    test_micro_kernel!(
        test_micro_kernel_v3,
        V3::new_checked(),
        0xe0a5c31f8b62d94a,
        2,
        16 => { 6, 5, 4, 3, 2, 1 },
    );

    #[cfg(target_arch = "x86_64")]
    test_micro_kernel!(
        test_micro_kernel_v4,
        V4::new_checked_miri(),
        0x2c9e5b7a41f0d863,
        4,
        32 => { 6, 5, 4, 3, 2, 1 },
    );

    #[cfg(target_arch = "aarch64")]
    test_micro_kernel!(
        test_micro_kernel_neon,
        Neon::new_checked(),
        0x7d4a1e6c93b0f582,
        4,
        8 => { 6, 5, 4, 3, 2, 1 },
        16 => { 6, 5, 4, 3, 2, 1 },
    );

    /////////////////
    // PanelKernel //
    /////////////////

    // The panel kernel operates on a single A-panel with multiple B-panels.
    //
    // This test sweeps over a number of rows for the B-panels to exercise all possible
    // corner cases.
    fn test_panel_kernel<A, const MR: usize, const NR: usize, const PACK: usize>(
        arch: A,
        k: DimK,
        rng: &mut impl rand::Rng,
        ctx: std::fmt::Arguments<'_>,
    ) where
        A: ConvertA,
        for<'a> PanelKernel<'a, A, MR, NR, PACK>: driver::PanelKernel,
    {
        for blocks in 0..4 {
            for remainder in 0..NR {
                let cols = NR * blocks + remainder;
                if cols == 0 {
                    continue;
                }

                let (ref_a, ref_b, ref_c) =
                    maxsim::test::generate_i8(MR, k.value().get(), cols, rng);

                let a_bt = pack_a::<A, MR, PACK>(&ref_a);
                let ref_b = ref_b.transpose();

                let extent = NonZeroUsize::new(cols).unwrap();

                let mut scratch = A::Scratch::default();

                // SAFETY: Test builds will verify the bounds we passed.
                let (b, side) = unsafe {
                    arch.prepare(
                        unpacked::View::new(Slice::new(ref_b.as_slice()), extent, k),
                        &mut scratch,
                        k,
                    )
                };

                let c = [i32::MIN; MR];

                // SAFETY: Test builds will verify the bounds we passed.
                let mut kernel = unsafe {
                    PanelKernel::new(
                        arch,
                        packed::Panel::new(Slice::new(a_bt.as_slice()), k),
                        b,
                        side,
                        c,
                        k,
                    )
                };

                driver::PanelKernel::panel_kernel(&mut kernel);
                assert_eq!(&*ref_c, kernel.c, "{ctx}");

                // Try again - but this time use a value that is much bigger than what
                // should be generated by the test problem.
                //
                // This checks that we don't just overwrite existing contents.
                let new_c = kernel.c.map(|i| i + 1);
                kernel.c = new_c;

                driver::PanelKernel::panel_kernel(&mut kernel);
                assert_eq!(new_c, kernel.c, "{ctx}");
            }
        }
    }

    macro_rules! test_panel_kernel {
        (
            $fn:ident,
            $arch:expr,
            $seed:literal,
            $(
                (
                    $MR:literal, $NR:literal, $PACK:literal
                )
            ),+ $(,)?
        ) => {
            #[test]
            fn $fn() {
                if let Some(arch) = $arch {
                    let mut rng = StdRng::seed_from_u64($seed);

                    for k in [1, 2, 5, 8] {
                        let k = DimK::new(NonZeroUsize::new(k).unwrap());

                        $(
                            test_panel_kernel::<_, $MR, $NR, $PACK>(
                                arch,
                                k,
                                &mut rng,
                                format_args!("k = {:?}", k),
                            );
                        )+
                    }
                }
            }
        }
    }

    test_panel_kernel!(
        test_panel_kernel_scalar,
        Some(Scalar::new()),
        0x9f3e7ab4c05d1268,
        (8, 2, 2),
    );

    #[cfg(target_arch = "x86_64")]
    test_panel_kernel!(
        test_panel_kernel_v3,
        V3::new_checked(),
        0x9f3e7ab4c05d1268,
        (16, 6, 2),
    );

    #[cfg(target_arch = "x86_64")]
    test_panel_kernel!(
        test_panel_kernel_v4,
        V4::new_checked_miri(),
        0x9f3e7ab4c05d1268,
        (32, 6, 4),
    );

    #[cfg(target_arch = "aarch64")]
    test_panel_kernel!(
        test_panel_kernel_neon,
        Neon::new_checked(),
        0x9f3e7ab4c05d1268,
        (8, 6, 4),
        (16, 6, 4),
    );

    ////////////
    // Driver //
    ////////////

    fn test_driver<A, const MR: usize, const NR: usize, const PACK: usize>(
        arch: A,
        rng: &mut impl rand::Rng,
    ) where
        A: ConvertA,
        for<'a> Driver<'a, A, MR, NR, PACK>: driver::Drive,
    {
        let mut cases = maxsim::test::packed_x_unpacked_test_dims(MR, NR);

        // Sub-views of 17 and 16 columns reach the 16-column blocks in `PrepareB for V4`.
        cases.push(maxsim::test::TestDims {
            a_panels_per_tile: 1,
            total_a_rows: MR + 1,
            b_cols_per_tile: 17,
            total_b_cols: 33,
            k: 5,
        });

        for case in cases {
            let maxsim::test::TestDims {
                a_panels_per_tile,
                total_a_rows,
                b_cols_per_tile,
                total_b_cols,
                k,
            } = case.clone();

            let k = DimK::new(NonZeroUsize::new(k).unwrap());

            let (ref_a, ref_b, ref_c) =
                maxsim::test::generate_i8(total_a_rows, k.value().get(), total_b_cols, rng);

            // Massage the input data in the form needed by the kernel.
            let a_bt = pack_a::<A, MR, PACK>(&ref_a);
            let b = ref_b.transpose();

            let mut c = vec![i32::MAX; a_bt.nrows()];

            // SAFETY: Test builds will verify the bounds we passed.
            let mut driver = unsafe {
                Driver::new_inner(
                    arch,
                    packed::View::from_block_transposed(a_bt.as_view()).unwrap(),
                    unpacked::View::from_matrix_view(b.as_view()).unwrap(),
                    &mut c,
                    k,
                    blocking::PackedUnpacked {
                        a_panels_in_l2: NonZeroUsize::new(a_panels_per_tile).unwrap(),
                        b_cols_in_l1: NonZeroUsize::new(b_cols_per_tile).unwrap(),
                    },
                )
            };

            driver::Drive::drive(&mut driver);

            assert_eq!(ref_c, c, "setup: {:?}", case)
        }
    }

    macro_rules! test_driver {
        (
            $fn:ident,
            $arch:expr,
            $seed:literal,
            $(
                (
                    $MR:literal, $NR:literal, $PACK:literal
                )
            ),+ $(,)?
        ) => {
            #[test]
            fn $fn() {
                if let Some(arch) = $arch {
                    let mut rng = StdRng::seed_from_u64($seed);

                    $(test_driver::<_, $MR, $NR, $PACK>(arch, &mut rng);)+
                }
            }
        }
    }

    test_driver!(
        test_driver_scalar,
        Some(Scalar::new()),
        0x63c8ed19f4720ab5,
        (8, 2, 2),
    );

    #[cfg(target_arch = "x86_64")]
    test_driver!(
        test_driver_v3,
        V3::new_checked(),
        0x63c8ed19f4720ab5,
        (16, 6, 2),
    );

    #[cfg(target_arch = "x86_64")]
    test_driver!(
        test_driver_v4,
        V4::new_checked_miri(),
        0x63c8ed19f4720ab5,
        (32, 6, 4),
    );

    #[cfg(target_arch = "aarch64")]
    test_driver!(
        test_driver_neon,
        Neon::new_checked(),
        0x63c8ed19f4720ab5,
        (8, 6, 4),
        (16, 6, 4),
    );

    //////////////
    // PrepareB //
    //////////////

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_prepare_v4() {
        use crate::matrix_kernels::test_util::TestDistr;

        if let Some(arch) = V4::new_checked_miri() {
            let mut rng = StdRng::seed_from_u64(0x5d0b8e3f7a1c6942);
            let mut scratch = Vec::new();

            for k in [1, 63, 64, 65, 128, 131] {
                for n in [1, 15, 16, 17, 33] {
                    let b = TestDistr::matrix::<i8>(n, k, &mut rng);
                    let expected: Vec<i32> = b
                        .rows()
                        .map(|col| -128 * col.iter().map(|&x| i32::from(x)).sum::<i32>())
                        .collect();

                    let dim = DimK::new(NonZeroUsize::new(k).unwrap());

                    // SAFETY: Test builds will verify the bounds we passed.
                    unsafe {
                        let (view, side) = arch.prepare(
                            unpacked::View::from_matrix_view(b.as_view()).unwrap(),
                            &mut scratch,
                            dim,
                        );

                        assert_eq!(view.as_std_slice(dim), b.as_slice(), "k = {k}, n = {n}");
                        assert_eq!(side.as_std_slice(n), &*expected, "k = {k}, n = {n}");
                    }
                }
            }
        }
    }
}
