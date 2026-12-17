/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::num::NonZeroUsize;

use diskann_utils::views::block_transposed::{self, BlockTransposed};

use crate::matrix_kernels::{
    bounds::{self, Bound},
    num::{DimK, Elements},
    ptr::Slice,
};

/// Index of a packed panel/block within its parent [`View`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::matrix_kernels) struct PanelIndex(usize);

impl PanelIndex {
    pub(in crate::matrix_kernels) const fn new(value: usize) -> Self {
        Self(value)
    }

    pub(in crate::matrix_kernels) const fn value(self) -> usize {
        self.0
    }
}

impl std::ops::Add for PanelIndex {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }
}

/// Round the logical contraction dimension up to the extent physically stored per band.
#[inline]
fn padded_k<const PACK: usize>(k: usize) -> usize {
    k.next_multiple_of(PACK)
}

/// A view over packed memory.
///
/// Elements are gathered into groups of size `SZ`. A collection of `self.k` groups forms
/// a "block". `self.blocks` tracks how many such blocks are in the view.
///
/// `PACK` interleaves that many consecutive columns within each group, so one pack spans
/// `SZ * PACK` elements. `k` stays the logical dimension; a trailing pack that `PACK`
/// does not fill is zero-padded.
///
/// This layout requires that no block is partially filled.
///
/// # Class Invariants
///
/// * The tracked length `ptr.len()` must be equal to `SZ * blocks * padded_k::<PACK>(k)`.
/// * `SZ` may not be zero.
#[derive(Debug, Clone, Copy)]
pub(crate) struct View<'a, T, const SZ: usize, const PACK: usize = 1> {
    ptr: Slice<'a, T>,
    blocks: NonZeroUsize,
    k: Bound,
}

impl<'a, T, const SZ: usize, const PACK: usize> View<'a, T, SZ, PACK> {
    const _ASSERTIONS: () = {
        assert!(PACK > 0, "packing factor PACK must be positive");
        assert!(SZ.is_multiple_of(PACK), "SZ must be divisible by PACK");
    };

    /// Construct a [`View`] from a [`block_transposed::Ref`].
    ///
    /// The mapping of parameters is as follows:
    ///
    /// * The group size `SZ` is taken from the `GROUP` const-generic on [`block_transposed::Ref`].
    /// * The number of groups in each block is [`BlockTransposed::ncols`].
    /// * The number of blocks is [`BlockTransposed::num_blocks`].
    ///
    /// Returns `None` if any of the runtime values is zero.
    pub(crate) fn from_block_transposed(v: block_transposed::Ref<'a, T, SZ, PACK>) -> Option<Self> {
        if SZ == 0 {
            return None;
        }

        let blocks = NonZeroUsize::new(v.num_blocks())?;
        let k = DimK::new(NonZeroUsize::new(v.ncols())?);

        // SAFETY: `block_transposed::Ref` sizes its allocation as `SZ * blocks * padded_ncols`,
        // and `padded_ncols` is `padded_k::<PACK>(ncols)`.
        Some(unsafe { Self::new(Slice::new(v.into_slice()), blocks, k) })
    }

    /// # Safety
    ///
    /// `ptr.len()` must be exactly equal to `SZ * blocks * padded_k::<PACK>(k)`.
    pub(in crate::matrix_kernels) unsafe fn new(
        ptr: Slice<'a, T>,
        blocks: NonZeroUsize,
        k: DimK,
    ) -> Self {
        let () = Self::_ASSERTIONS;
        bounds::check_eq!(
            ptr.len(),
            blocks.get() * SZ * padded_k::<PACK>(k.value().get()),
            "invalid block-transposed access",
        );
        bounds::check_lt!(Bound::new(0), SZ, "group size may not be zero.",);

        // SAFETY: Inherited from caller.
        unsafe { Self::new_inner(ptr, blocks, Bound::new(k.value().get())) }
    }

    /// # Safety
    ///
    /// `ptr.len()` must be exactly equal to `SZ * blocks * padded_k::<PACK>(k)`.
    unsafe fn new_inner(ptr: Slice<'a, T>, blocks: NonZeroUsize, k: Bound) -> Self {
        k.with(|k| {
            bounds::check_eq!(
                ptr.len(),
                blocks.get() * SZ * padded_k::<PACK>(k),
                "invalid block-transposed access",
            );
        });
        bounds::check_lt!(Bound::new(0), SZ, "group size may not be zero.",);

        Self { ptr, blocks, k }
    }

    /// Return the number of blocks in the [`View`].
    pub(in crate::matrix_kernels) const fn blocks(&self) -> NonZeroUsize {
        self.blocks
    }

    /// Return the contraction dimension of `self`.
    ///
    /// This is inherited from all constructors.
    pub(in crate::matrix_kernels) const fn k(&self) -> Bound {
        self.k
    }

    /// Return the number of elements in each block.
    ///
    /// `k` must be equal to the contraction dimension tracked by [`Self::k`].
    pub(in crate::matrix_kernels) fn block_stride(&self, k: DimK) -> Elements<T> {
        bounds::check_eq!(self.k, k.value());
        Elements::new(SZ * padded_k::<PACK>(k.value().get()))
    }

    /// Return the number of bands stored in `self`.
    ///
    /// This is equal to `Self::blocks() * SZ`.
    #[cfg(test)]
    fn extent(&self) -> NonZeroUsize {
        const { assert!(SZ != 0) };
        self.blocks.saturating_mul(NonZeroUsize::new(SZ).unwrap())
    }

    /// Partition the view into sub-views each containing at most `sub_blocks` blocks, with
    /// the last one potentially containing fewer.
    ///
    /// Provide all sub-views to `f` in memory order. The second argument to `f` is the index
    /// of the first **block** in the sub-view within `self`.
    ///
    /// # Safety
    ///
    /// The bound [`Self::k`] must be equal to `k`.
    #[inline(always)]
    pub(in crate::matrix_kernels) unsafe fn visit_sub_views<F>(
        &self,
        sub_blocks: NonZeroUsize,
        k: DimK,
        mut f: F,
    ) where
        F: FnMut(View<'_, T, SZ, PACK>, PanelIndex),
    {
        let stride = self.block_stride(k);

        let mut i = 0;

        // The loop bound is a bit funky because it is setup to give us a `NonZeroUsize` for
        // free. Once it returns `None`, we know `i == self.blocks()` and we're done.
        while let Some(remaining) = NonZeroUsize::new(self.blocks().get() - i) {
            let this_blocks = remaining.min(sub_blocks);

            // SAFETY: By class invariant, `self.ptr.len() == SZ * self.blocks * self.k`.
            //
            // The caller asserts that `k == self.k`.
            //
            // Since `i < self.blocks()`:
            //
            // * The pointer offset is valid.
            // * The truncation is valid.
            // * The size of the resulting slice is equal to `SZ * this_blocks * self.k`.
            let sub = unsafe {
                Self::new_inner(
                    self.ptr
                        .add(stride * i)
                        .truncate(stride * this_blocks.get()),
                    this_blocks,
                    self.k(),
                )
            };

            f(sub, PanelIndex::new(i));

            i += this_blocks.get();
        }
    }

    /// Partition the view into panels each containing exactly `SZ` bands and `SZ * k` elements.
    ///
    /// Provide all panels to `f` in memory order. The callback receives the index of
    /// each panel's first block within `self`.
    ///
    /// # Safety
    ///
    /// The bound [`Self::k`] must be equal to `k`.
    #[inline(always)]
    pub(in crate::matrix_kernels) unsafe fn visit_panels<F>(&self, k: DimK, mut f: F)
    where
        F: FnMut(Panel<'_, T, SZ, PACK>, PanelIndex),
    {
        let stride = self.block_stride(k);
        for b in 0..self.blocks().get() {
            // SAFETY: By class invariant, `self.ptr.len() == SZ * self.blocks * self.k`.
            //
            // The caller asserts that `k == self.k`.
            //
            // Since `b < self.blocks()`:
            //
            // * The pointer offset is valid.
            // * The truncation is valid.
            // * The size of the resulting slice is equal to `SZ * self.k`.
            let panel =
                unsafe { Panel::new_inner(self.ptr.add(stride * b).truncate(stride), self.k) };
            f(panel, PanelIndex::new(b));
        }
    }
}

#[cfg(test)]
impl<T, const SZ: usize, const PACK: usize> View<'_, T, SZ, PACK> {
    fn checked_visit_sub_views<F>(&self, sub_blocks: NonZeroUsize, f: F)
    where
        F: FnMut(View<'_, T, SZ, PACK>, PanelIndex),
    {
        let k = DimK::from_bound(self.k());
        // SAFETY: Checked in test builds.
        unsafe { self.visit_sub_views(sub_blocks, k, f) }
    }

    fn checked_visit_panels<F>(&self, f: F)
    where
        F: FnMut(Panel<'_, T, SZ, PACK>, PanelIndex),
    {
        let k = DimK::from_bound(self.k());
        // SAFETY: Checked in test builds.
        unsafe { self.visit_panels(k, f) }
    }
}

//-------//
// Panel //
//-------//

/// A block containing `k` contiguous groups of size `SZ`.
///
/// `PACK` consecutive groups are interleaved into one pack of `SZ * PACK` elements.
///
/// # Class Invariants
///
/// The bound `ptr.len()` must be equal to `SZ * padded_k::<PACK>(k)`.
#[derive(Debug, Clone, Copy)]
pub(in crate::matrix_kernels) struct Panel<'a, T, const SZ: usize, const PACK: usize = 1> {
    ptr: Slice<'a, T>,
    k: Bound,
}

impl<'a, T, const SZ: usize, const PACK: usize> Panel<'a, T, SZ, PACK> {
    /// # Safety
    ///
    /// `ptr.len()` must be equal to `SZ * padded_k::<PACK>(k)`.
    #[cfg(test)]
    pub(in crate::matrix_kernels) unsafe fn new(ptr: Slice<'a, T>, k: DimK) -> Self {
        bounds::check_eq!(ptr.len(), SZ * padded_k::<PACK>(k.value().get()));
        // SAFETY: Inherited from caller.
        unsafe { Self::new_inner(ptr, Bound::new(k.value().get())) }
    }

    /// # Safety
    ///
    /// `ptr.len()` must be equal to `SZ * padded_k::<PACK>(k)`.
    unsafe fn new_inner(ptr: Slice<'a, T>, k: Bound) -> Self {
        k.with(|k| bounds::check_eq!(ptr.len(), SZ * padded_k::<PACK>(k)));

        Self { ptr, k }
    }

    /// Return the base span of this panel as a [`Slice`].
    pub(in crate::matrix_kernels) const fn as_ptr(&self) -> Slice<'_, T> {
        self.ptr
    }

    /// Return the contraction dimension of `self`.
    ///
    /// This is inherited from all constructors.
    pub(in crate::matrix_kernels) const fn k(&self) -> Bound {
        self.k
    }

    /// Return the number of elements spanned by one pack.
    pub(in crate::matrix_kernels) const fn pack_stride(&self) -> Elements<T> {
        Elements::new(SZ * PACK)
    }

    /// Return the number of packs in `self`.
    ///
    /// `k` must be equal to the contraction dimension tracked by [`Self::k`].
    pub(in crate::matrix_kernels) fn packs(&self, k: DimK) -> usize {
        bounds::check_eq!(self.k, k.value());
        padded_k::<PACK>(k.value().get()) / PACK
    }
}

#[cfg(test)]
impl<'a, T, const SZ: usize, const PACK: usize> Panel<'a, T, SZ, PACK> {
    fn checked_as_std_slice(self) -> &'a [T] {
        let len = SZ * padded_k::<PACK>(self.k().value());
        // SAFETY: Bounds are retained under `cfg(test)`.
        unsafe { self.ptr.as_std_slice(len) }
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    use diskann_utils::{
        assert_contains,
        views::{
            block_transposed::{self, BlockTransposed},
            rowmajor::{self, Matrix},
        },
    };

    use crate::matrix_kernels::test_util::panic_message_for;

    /// Pin the physical element order against the source matrix, rather than inferring it
    /// from the layout documentation. Kernels index panel memory with this offset formula.
    #[test]
    fn test_pack_layout() {
        for ncols in 1..20 {
            assert_pack_layout::<1, 1>(3, ncols);
            assert_pack_layout::<4, 1>(9, ncols);
            assert_pack_layout::<8, 2>(20, ncols);
            assert_pack_layout::<8, 4>(20, ncols);
            assert_pack_layout::<16, 4>(33, ncols);
        }
    }

    fn assert_pack_layout<const SZ: usize, const PACK: usize>(nrows: usize, ncols: usize) {
        let ctx = format_args!("SZ = {SZ}, PACK = {PACK}, nrows = {nrows}, ncols = {ncols}");

        // Values start at one so that zero unambiguously marks a padded slot.
        let mut value = 0.0;
        let matrix = rowmajor::Owned::from_fn(nrows, ncols, |_| {
            value += 1.0;
            value
        });

        let bt =
            block_transposed::Owned::<f32, SZ, PACK>::try_from_rowmajor(matrix.as_view()).unwrap();
        let padded = bt.padded_ncols();

        let view = View::<f32, SZ, PACK>::from_block_transposed(bt.as_view()).unwrap();
        assert_eq!(view.blocks().get(), nrows.div_ceil(SZ), "{ctx}");
        assert_eq!(view.k().value(), ncols, "{ctx}");

        let dim_k = DimK::from_bound(view.k());
        let mut blocks = 0;

        view.checked_visit_panels(|panel, block| {
            let block = block.value();
            assert_eq!(block, blocks, "{ctx}");
            assert_eq!(panel.packs(dim_k), padded / PACK, "{ctx}");
            assert_eq!(panel.pack_stride().value(), SZ * PACK, "{ctx}");

            let flat = panel.checked_as_std_slice();
            assert_eq!(flat.len(), SZ * padded, "{ctx}");

            for col in 0..padded {
                for row in 0..SZ {
                    let global_row = block * SZ + row;
                    let expected = if col < ncols && global_row < nrows {
                        *matrix.element(global_row, col)
                    } else {
                        0.0
                    };

                    let offset = (col / PACK) * SZ * PACK + row * PACK + (col % PACK);
                    assert_eq!(
                        flat[offset], expected,
                        "{ctx}, block = {block}, row = {row}, col = {col}",
                    );
                }
            }

            blocks += 1;
        });

        assert_eq!(blocks, nrows.div_ceil(SZ), "{ctx}");
    }

    #[test]
    fn test_visit_panels() {
        for blocks in (1..50).step_by(7) {
            for k in (1..20).step_by(3) {
                let blocks = NonZeroUsize::new(blocks).unwrap();
                let k = NonZeroUsize::new(k).unwrap();
                let ctx = format_args!("blocks = {blocks}, k = {k}");

                test_visit_panels_inner::<1>(blocks, k, ctx);
                test_visit_panels_inner::<3>(blocks, k, ctx);
                test_visit_panels_inner::<4>(blocks, k, ctx);
            }
        }
    }

    fn test_visit_panels_inner<const SZ: usize>(
        blocks: NonZeroUsize,
        k: NonZeroUsize,
        ctx: std::fmt::Arguments<'_>,
    ) {
        let matrix = test_matrix(blocks.get() * SZ, k.get());
        let packed = pack::<SZ>(matrix.as_view());
        let dim_k = DimK::new(k);

        // SAFETY: `packed` contains `blocks` complete blocks of `SZ` rows and `k` columns.
        let view = unsafe { View::<_, SZ>::new(Slice::new(&packed), blocks, dim_k) };

        assert_eq!(view.blocks(), blocks, "{ctx}");
        assert_eq!(view.extent().get(), matrix.nrows(), "{ctx}");
        assert_eq!(view.k().value(), matrix.ncols(), "{ctx}");
        assert_eq!(
            view.block_stride(dim_k).value(),
            SZ * matrix.ncols(),
            "{ctx}",
        );

        let mut count = 0;
        view.checked_visit_panels(|panel, start| {
            assert_eq!(start.value(), count, "{ctx}");
            assert_panel(panel, matrix.as_view(), start.value(), ctx);
            count += 1;
        });

        assert_eq!(count, blocks.get(), "{ctx}");
    }

    #[test]
    fn test_visit_sub_views() {
        for blocks in (1..50).step_by(7) {
            for k in (1..20).step_by(3) {
                let blocks = NonZeroUsize::new(blocks).unwrap();
                let k = NonZeroUsize::new(k).unwrap();
                let ctx = format_args!("blocks = {blocks}, k = {k}");

                test_visit_sub_views_inner::<1>(blocks, k, ctx);
                test_visit_sub_views_inner::<3>(blocks, k, ctx);
                test_visit_sub_views_inner::<4>(blocks, k, ctx);
            }
        }
    }

    fn test_visit_sub_views_inner<const SZ: usize>(
        blocks: NonZeroUsize,
        k: NonZeroUsize,
        ctx: std::fmt::Arguments<'_>,
    ) {
        let matrix = test_matrix(blocks.get() * SZ, k.get());
        let packed = pack::<SZ>(matrix.as_view());

        // SAFETY: `packed` contains `blocks` complete blocks of `SZ` rows and `k` columns.
        let view = unsafe { View::<_, SZ>::new(Slice::new(&packed), blocks, DimK::new(k)) };

        let sub_blocks = [
            1,
            blocks.get().div_ceil(10) + 1,
            blocks.get() / 2,
            blocks.get() - 1,
            blocks.get(),
            blocks.get() + 1,
        ]
        .map(NonZeroUsize::new)
        .into_iter()
        .flatten();

        for sub_blocks in sub_blocks {
            let mut count = 0;

            view.checked_visit_sub_views(sub_blocks, |sub_view, start| {
                assert_eq!(start.value(), count, "{ctx}");
                assert!(sub_view.blocks() <= sub_blocks, "{ctx}");
                assert_eq!(
                    sub_view.extent().get(),
                    sub_view.blocks().get() * SZ,
                    "{ctx}",
                );
                assert_eq!(sub_view.k().value(), view.k().value(), "{ctx}");

                let mut panel_count = 0;
                sub_view.checked_visit_panels(|panel, panel_start| {
                    assert_eq!(panel_start.value(), panel_count, "{ctx}");
                    assert_panel(panel, matrix.as_view(), (start + panel_start).value(), ctx);
                    panel_count += 1;
                });

                assert_eq!(panel_count, sub_view.blocks().get(), "{ctx}");
                count += sub_view.blocks().get();
            });

            assert_eq!(count, blocks.get(), "{ctx}");
        }
    }

    fn assert_panel<const SZ: usize>(
        panel: Panel<'_, f32, SZ>,
        reference: rowmajor::Ref<'_, f32>,
        block: usize,
        ctx: std::fmt::Arguments<'_>,
    ) {
        let k = reference.ncols();
        let packed = panel.checked_as_std_slice();

        assert_eq!(panel.k().value(), k, "{ctx}");

        for col in 0..k {
            for row in 0..SZ {
                assert_eq!(
                    packed[col * SZ + row],
                    *reference.element(block * SZ + row, col),
                    "{ctx}, block = {block}, row = {row}, col = {col}",
                );
            }
        }
    }

    #[test]
    fn test_rejects_inconsistent_lengths() {
        let data = [0u8; 25];
        let blocks = NonZeroUsize::new(2).unwrap();

        let k = DimK::new(NonZeroUsize::new(3).unwrap());

        for len in [23, 25] {
            let message = panic_message_for(|| {
                // SAFETY: The deliberate length mismatch is caught while bounds are retained.
                let _ = unsafe { View::<_, 4>::new(Slice::new(&data[..len]), blocks, k) };
            });
            assert_contains!(message, "invalid block-transposed access");
        }

        let data = [0u8; 13];
        for len in [11, 13] {
            let message = panic_message_for(|| {
                // SAFETY: The deliberate length mismatch is caught while bounds are retained.
                let _ = unsafe { Panel::<_, 4>::new(Slice::new(&data[..len]), k) };
            });
            assert_contains!(message, "equal to 12");
        }
    }

    #[test]
    fn test_rejects_inconsistent_k() {
        let data = [0u8; 24];
        let actual_k = DimK::new(NonZeroUsize::new(3).unwrap());
        let wrong_k = DimK::new(NonZeroUsize::new(2).unwrap());

        // SAFETY: `data` contains two complete blocks of four rows and three columns.
        let view = unsafe {
            View::<_, 4>::new(Slice::new(&data), NonZeroUsize::new(2).unwrap(), actual_k)
        };

        assert_k_mismatch(|| {
            let _ = view.block_stride(wrong_k);
        });
        assert_k_mismatch(|| {
            // SAFETY: The deliberate K mismatch is caught before pointer arithmetic.
            unsafe {
                view.visit_sub_views(NonZeroUsize::new(1).unwrap(), wrong_k, |_, _| {});
            }
        });
        assert_k_mismatch(|| {
            // SAFETY: The deliberate K mismatch is caught before pointer arithmetic.
            unsafe {
                view.visit_panels(wrong_k, |_, _| {});
            }
        });
    }

    fn assert_k_mismatch(f: impl FnOnce() + std::panic::UnwindSafe) {
        let message = panic_message_for(f);
        assert_contains!(message, "equal to 2");
    }

    fn test_matrix(nrows: usize, ncols: usize) -> rowmajor::Owned<f32> {
        let mut value = 0.0;
        rowmajor::Owned::from_fn(nrows, ncols, |_| {
            let current = value;
            value += 1.0;
            current
        })
    }

    fn pack<const SZ: usize>(matrix: rowmajor::Ref<'_, f32>) -> Vec<f32> {
        assert!(matrix.nrows().is_multiple_of(SZ));

        let mut packed = Vec::with_capacity(matrix.as_slice().len());
        for block in 0..matrix.nrows() / SZ {
            for col in 0..matrix.ncols() {
                for row in 0..SZ {
                    packed.push(*matrix.element(block * SZ + row, col));
                }
            }
        }

        packed
    }
}
