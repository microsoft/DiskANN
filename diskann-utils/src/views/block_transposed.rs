/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Block-transposed matrix views with configurable packing.
//!
//! This module mirrors [`super::rowmajor`] for matrices where groups of `GROUP` logical
//! rows are stored in transposed panels to support wide SIMD loads. An optional packing
//! factor `PACK` interleaves adjacent columns within each group (for example, `PACK = 2`
//! for packed-pair instructions such as `vpmaddwd`).
//!
//! # Layout
//!
//! ## `PACK = 1` (standard block-transpose)
//!
//! Given a logical matrix with rows `a`, `b`, `c`, `d`, `e` (each with `K` columns)
//! and `GROUP = 3`:
//!
//! ```text
//!            Group Size (3)
//!            <---------->
//!
//!            +----------+    ^
//!            | a0 b0 c0 |    |
//!            | a1 b1 c1 |    |
//!            | a2 b2 c2 |    | Block Size (K)
//!  Block 0   | ...      |    |
//!  (Full)    | aK bK cK |    |
//!            +----------+    v
//!            +----------+
//!            | d0 e0 XX |
//!  Block 1   | d1 e1 XX |
//!  (Partial) | ...      |
//!            | dK eK XX |
//!            +----------+
//! ```
//!
//! ## `PACK = 2` (super-packed)
//!
//! With `GROUP = 4`, `PACK = 2`, and a logical matrix with rows `a`, `b`, `c`, `d`,
//! `e`, `f` (each with 5 columns), adjacent column-pairs are interleaved per row within
//! each group panel:
//!
//! ```text
//!              GROUP x PACK (4 x 2 = 8)
//!              <----------------------------->
//!
//!              +-----------------------------+    ^
//!              | a0 a1  b0 b1  c0 c1  d0 d1  |    |  col-pair (0, 1)
//!              | a2 a3  b2 b3  c2 c3  d2 d3  |    |  col-pair (2, 3)
//!    Block 0   | a4 __  b4 __  c4 __  d4 __  |    |  col-pair (4, pad)
//!    (Full)    +-----------------------------+    v
//!              +-----------------------------+
//!              | e0 e1  f0 f1  XX XX  XX XX  |       col-pair (0, 1)
//!    Block 1   | e2 e3  f2 f3  XX XX  XX XX  |       col-pair (2, 3)
//!    (Partial) | e4 __  f4 __  XX XX  XX XX  |       col-pair (4, pad)
//!              +-----------------------------+
//!
//!    __ = column padding    XX = row padding
//!    padded_ncols = 6  (5 rounded up to next multiple of PACK)
//!    Block Size   = padded_ncols / PACK = 3 physical rows per block
//! ```
//!
//! # Constraints
//!
//! - `GROUP > 0`
//! - `PACK > 0`
//! - `GROUP % PACK == 0`
//!
//! # Alignment
//!
//! [`Owned`] allocations are aligned to at least [`ALIGNMENT`] (64 bytes) so wide SIMD
//! loads do not split cache lines. Borrowed views ([`Ref`] and [`Mut`]) accept any
//! properly aligned slice of the required padded length.

use std::{
    alloc::Layout as AllocLayout,
    marker::PhantomData,
    mem::{ManuallyDrop, MaybeUninit},
    num::NonZeroUsize,
    ptr::NonNull,
};

use thiserror::Error;

pub mod iter;

use crate::{internal, strided::Strided, views::rowmajor, Reborrow, ReborrowMut};

/// Minimum byte alignment guaranteed for [`Owned`] backing allocations.
pub const ALIGNMENT: usize = 64;

/// Round `ncols` up to the next multiple of `PACK`.
#[inline]
fn padded_ncols<const PACK: usize>(ncols: usize) -> usize {
    ncols.next_multiple_of(PACK)
}

/// Unchecked total number of `T` elements (including row and column padding).
///
/// Compile-time constraints (`GROUP > 0`, `PACK > 0`, `GROUP % PACK == 0`) are enforced
/// by [`Layout::_ASSERTIONS`].
#[inline]
fn compute_capacity<const GROUP: usize, const PACK: usize>(nrows: usize, ncols: usize) -> usize {
    nrows.next_multiple_of(GROUP) * padded_ncols::<PACK>(ncols)
}

/// Checked variant of [`compute_capacity`], returning `None` on arithmetic overflow.
#[inline]
fn checked_compute_capacity<const GROUP: usize, const PACK: usize>(
    nrows: usize,
    ncols: usize,
) -> Option<usize> {
    nrows
        .checked_next_multiple_of(GROUP)?
        .checked_mul(ncols.checked_next_multiple_of(PACK)?)
}

/// Linear element offset for logical `(row, col)` within the block-transposed backing buffer.
#[inline]
pub(super) fn linear_index<const GROUP: usize, const PACK: usize>(
    row: usize,
    col: usize,
    ncols: usize,
) -> usize {
    let pncols = padded_ncols::<PACK>(ncols);
    let block = row / GROUP;
    let row_in_block = row % GROUP;
    block * GROUP * pncols + (col / PACK) * GROUP * PACK + row_in_block * PACK + (col % PACK)
}

/// Offset from a logical row's base pointer (at `col == 0`) to column `col`.
#[inline]
fn col_offset<const GROUP: usize, const PACK: usize>(col: usize) -> usize {
    (col / PACK) * GROUP * PACK + (col % PACK)
}

/////////////////////
// BlockTransposed //
/////////////////////

/// Shared read-only operations over a block-transposed matrix.
///
/// See also: [`BlockTransposedMut`], [`Owned`], [`Ref`], [`Mut`].
///
/// # Safety
///
/// For any shared reference `matrix: &Self`, the following must hold for the entire lifetime
/// of that reference:
///
/// * Every call to `matrix.as_nonnull()` returns the same pointer.
/// * Every call to `matrix.layout()` returns the same layout.
/// * The pointer and layout describe the same valid initialized span throughout that
///   lifetime:
///
///   ```text
///   unsafe {
///       std::slice::from_raw_parts(
///           matrix.as_nonnull().as_ptr().cast_const(),
///           matrix.layout().storage_len(),
///       )
///   }
///   ```
///
///   In particular, `as_nonnull()` must be properly aligned for `Self::Element` (even when
///   `storage_len() == 0`), the span must lie within a single allocation when non-empty and
///   non-ZST, every element in the span (including padding slots) must be initialized, and
///   the memory must not be mutated for the duration of the borrow except through an
///   `UnsafeCell`.
pub unsafe trait BlockTransposed<const GROUP: usize, const PACK: usize = 1> {
    /// The type of the element stored in the matrix.
    type Element;

    /// Return the base pointer for the backing block-transposed storage.
    fn as_nonnull(&self) -> NonNull<Self::Element>;

    /// Return the validated [`Layout`] for this matrix.
    fn layout(&self) -> Layout<Self::Element, GROUP, PACK>;

    //----------//
    // Provided //
    //----------//

    /// Return the number of logical rows.
    #[inline]
    fn nrows(&self) -> usize {
        self.layout().nrows()
    }

    /// Return the number of logical columns (dimensionality).
    #[inline]
    fn ncols(&self) -> usize {
        self.layout().ncols()
    }

    /// Return the number of physical (padded) columns.
    #[inline]
    fn padded_ncols(&self) -> usize {
        self.layout().padded_ncols()
    }

    /// Return the total number of logical rows rounded up to the next multiple of `GROUP`.
    #[inline]
    fn padded_nrows(&self) -> usize {
        self.layout().padded_nrows()
    }

    /// Return the group size (`GROUP`).
    #[inline]
    fn group_size(&self) -> usize {
        GROUP
    }

    /// Return the packing factor (`PACK`).
    #[inline]
    fn pack_size(&self) -> usize {
        PACK
    }

    /// Return the number of completely full blocks.
    #[inline]
    fn full_blocks(&self) -> usize {
        self.layout().full_blocks()
    }

    /// Return the total number of blocks, including any partially-filled tail block.
    #[inline]
    fn num_blocks(&self) -> usize {
        self.layout().num_blocks()
    }

    /// Return the number of valid rows in the tail block, or `0` if all blocks are full.
    #[inline]
    fn remainder(&self) -> usize {
        self.layout().remainder()
    }

    /// Return a raw pointer to the start of the backing data.
    #[inline]
    fn as_ptr(&self) -> *const Self::Element {
        self.as_nonnull().as_ptr().cast_const()
    }

    /// Return the backing data as a shared slice (including all row and column padding).
    #[inline]
    fn as_slice(&self) -> &[Self::Element] {
        // SAFETY: The `BlockTransposed` invariant guarantees a properly aligned, initialized
        // span of `storage_len()` elements that remains immutable for this borrow.
        unsafe { std::slice::from_raw_parts(self.as_ptr(), self.layout().storage_len()) }
    }

    /// Return a pointer to the start of physical block `block`.
    ///
    /// For any valid `block`, `[ptr, ptr + GROUP * padded_ncols)` points to initialized
    /// memory (including padding for a remainder block).
    ///
    /// # Safety
    ///
    /// `block` must be strictly less than `self.num_blocks()`.
    #[inline]
    unsafe fn block_ptr_unchecked(&self, block: usize) -> *const Self::Element {
        let layout = self.layout();
        debug_assert!(block < layout.num_blocks());
        // SAFETY: Caller guarantees `block < num_blocks()`, so `block_offset(block)` lies
        // within (or one past when `block_stride() == 0`) the validated span.
        unsafe { self.as_ptr().add(layout.block_offset(block)) }
    }

    /// Return a row-major view over full physical block `block`.
    ///
    /// The returned view has `padded_ncols() / PACK` rows and `GROUP * PACK` columns.
    ///
    /// # Panics
    ///
    /// Panics if `block >= self.full_blocks()`.
    fn block(&self, block: usize) -> rowmajor::Ref<'_, Self::Element> {
        self.as_view().into_block(block)
    }

    /// Return a row-major view over the trailing partial block, or `None` if all blocks
    /// are full.
    fn remainder_block(&self) -> Option<rowmajor::Ref<'_, Self::Element>> {
        self.as_view().into_remainder_block()
    }

    /// Return a reference to the element at logical `(row, col)` without bounds checking.
    ///
    /// # Safety
    ///
    /// - `row < self.nrows()`
    /// - `col < self.ncols()`
    #[inline]
    unsafe fn element_unchecked(&self, row: usize, col: usize) -> &Self::Element {
        let layout = self.layout();
        debug_assert!(row < layout.nrows());
        debug_assert!(col < layout.ncols());
        let idx = linear_index::<GROUP, PACK>(row, col, layout.ncols());
        // SAFETY: Caller guarantees `row < nrows` and `col < ncols`, so `idx < storage_len()`.
        unsafe { &*self.as_ptr().add(idx) }
    }

    /// Return a reference to the element at logical `(row, col)`, or `None` if out of bounds.
    #[inline]
    fn get_element(&self, row: usize, col: usize) -> Option<&Self::Element> {
        if row >= self.nrows() || col >= self.ncols() {
            None
        } else {
            // SAFETY: Bounds checked above.
            Some(unsafe { self.element_unchecked(row, col) })
        }
    }

    /// Return a reference to the element at logical `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics if `row >= self.nrows()` or `col >= self.ncols()`.
    #[inline]
    fn element(&self, row: usize, col: usize) -> &Self::Element {
        assert!(
            row < self.nrows(),
            "row {row} out of bounds (nrows = {})",
            self.nrows()
        );
        assert!(
            col < self.ncols(),
            "col {col} out of bounds (ncols = {})",
            self.ncols()
        );
        // SAFETY: Bounds checked above.
        unsafe { self.element_unchecked(row, col) }
    }

    /// Return an immutable view of logical row `row` without bounds checking.
    ///
    /// # Safety
    ///
    /// `row` must be strictly less than `self.nrows()`.
    #[inline]
    unsafe fn row_unchecked(&self, row: usize) -> Row<'_, Self::Element, GROUP, PACK> {
        let layout = self.layout();
        debug_assert!(row < layout.nrows());

        let ncols = layout.ncols();
        let base = if ncols == 0 {
            self.as_nonnull()
        } else {
            let offset = linear_index::<GROUP, PACK>(row, 0, ncols);
            // SAFETY: `row < nrows` and `ncols > 0`, so `offset < storage_len()`.
            unsafe { self.as_nonnull().add(offset) }
        };

        // SAFETY: `base` points to `(row, 0)` (or is properly aligned and never dereferenced
        // when `ncols == 0`), and the shared borrow ties the lifetime to `self`.
        unsafe { Row::from_raw_parts(base, ncols) }
    }

    /// Return an immutable view of logical row `row`, or `None` if `row >= self.nrows()`.
    #[inline]
    fn get_row(&self, row: usize) -> Option<Row<'_, Self::Element, GROUP, PACK>> {
        if row < self.nrows() {
            // SAFETY: Bounds checked above.
            Some(unsafe { self.row_unchecked(row) })
        } else {
            None
        }
    }

    /// Return an immutable view of logical row `row`.
    ///
    /// # Panics
    ///
    /// Panics if `row >= self.nrows()`.
    #[inline]
    fn row(&self, row: usize) -> Row<'_, Self::Element, GROUP, PACK> {
        assert!(
            row < self.nrows(),
            "row {row} out of bounds (nrows = {})",
            self.nrows()
        );
        // SAFETY: Bounds checked above.
        unsafe { self.row_unchecked(row) }
    }

    /// Return an iterator over all logical rows in order.
    #[inline]
    fn rows(&self) -> iter::Rows<'_, Self::Element, GROUP, PACK> {
        iter::Rows::new(self.as_view())
    }

    /// Borrow as an immutable [`Ref`].
    #[inline]
    fn as_view(&self) -> Ref<'_, Self::Element, GROUP, PACK> {
        Ref {
            ptr: self.as_nonnull(),
            layout: self.layout(),
            _lifetime: PhantomData,
        }
    }

    /// Clone into an [`Owned`] 64-byte aligned matrix with identical layout and contents
    /// (including padding).
    fn to_block_transposed_owned(&self) -> Owned<Self::Element, GROUP, PACK>
    where
        Self::Element: Clone,
    {
        Owned::clone_from_slice(self.layout(), self.as_slice())
    }
}

////////////////////////
// BlockTransposedMut //
////////////////////////

/// Mutable operations over a block-transposed matrix.
///
/// See also: [`BlockTransposed`], [`Owned`], [`Mut`].
///
/// # Safety
///
/// In addition to the requirements of [`BlockTransposed`], for any mutable borrow
/// `matrix: &mut Self`, it must be valid to construct:
///
/// ```text
/// unsafe {
///     std::slice::from_raw_parts_mut(
///         matrix.as_nonnull_mut().as_ptr(),
///         matrix.layout().storage_len(),
///     )
/// }
/// ```
///
/// The returned pointer must have the same address as [`BlockTransposed::as_nonnull`] with
/// provenance permitting exclusive mutable access over the entire span for the duration of
/// the borrow.
pub unsafe trait BlockTransposedMut<const GROUP: usize, const PACK: usize = 1>:
    BlockTransposed<GROUP, PACK>
{
    /// Return a mutable base pointer for the backing storage.
    fn as_nonnull_mut(&mut self) -> NonNull<Self::Element>;

    //----------//
    // Provided //
    //----------//

    /// Return a raw mutable pointer to the start of the backing data.
    #[inline]
    fn as_mut_ptr(&mut self) -> *mut Self::Element {
        self.as_nonnull_mut().as_ptr()
    }

    /// Return the backing data as a mutable slice (including all padding).
    #[inline]
    fn as_mut_slice(&mut self) -> &mut [Self::Element] {
        let len = self.layout().storage_len();
        // SAFETY: The `BlockTransposedMut` invariant guarantees exclusive mutable access
        // over `len` initialized elements for this borrow.
        unsafe { std::slice::from_raw_parts_mut(self.as_mut_ptr(), len) }
    }

    /// Return a mutable row-major view over full physical block `block`.
    ///
    /// # Panics
    ///
    /// Panics if `block >= self.full_blocks()`.
    fn block_mut(&mut self, block: usize) -> rowmajor::Mut<'_, Self::Element> {
        let layout = self.layout();
        assert!(
            block < layout.full_blocks(),
            "block {block} out of bounds (full_blocks = {})",
            layout.full_blocks()
        );
        let range = layout.block_range(block);
        let data = &mut self.as_mut_slice()[range];
        rowmajor::Mut::try_from_data(data, layout.block_nrows(), GROUP * PACK)
            .expect("block slice matches validated block dimensions")
    }

    /// Return a mutable row-major view over the trailing partial block, or `None` if all
    /// blocks are full.
    fn remainder_block_mut(&mut self) -> Option<rowmajor::Mut<'_, Self::Element>> {
        let layout = self.layout();
        if layout.remainder() == 0 {
            None
        } else {
            let range = layout.block_range(layout.full_blocks());
            let data = &mut self.as_mut_slice()[range];
            Some(
                rowmajor::Mut::try_from_data(data, layout.block_nrows(), GROUP * PACK)
                    .expect("remainder block slice matches validated block dimensions"),
            )
        }
    }

    /// Return a mutable reference to logical `(row, col)` without bounds checking.
    ///
    /// # Safety
    ///
    /// - `row < self.nrows()`
    /// - `col < self.ncols()`
    #[inline]
    unsafe fn element_unchecked_mut(&mut self, row: usize, col: usize) -> &mut Self::Element {
        let layout = self.layout();
        debug_assert!(row < layout.nrows());
        debug_assert!(col < layout.ncols());
        let idx = linear_index::<GROUP, PACK>(row, col, layout.ncols());
        // SAFETY: Caller guarantees `row < nrows` and `col < ncols`, so `idx < storage_len()`.
        unsafe { &mut *self.as_mut_ptr().add(idx) }
    }

    /// Return a mutable reference to logical `(row, col)`, or `None` if out of bounds.
    #[inline]
    fn get_element_mut(&mut self, row: usize, col: usize) -> Option<&mut Self::Element> {
        if row >= self.nrows() || col >= self.ncols() {
            None
        } else {
            // SAFETY: Bounds checked above.
            Some(unsafe { self.element_unchecked_mut(row, col) })
        }
    }

    /// Return a mutable reference to logical `(row, col)`.
    ///
    /// # Panics
    ///
    /// Panics if `row >= self.nrows()` or `col >= self.ncols()`.
    #[inline]
    fn element_mut(&mut self, row: usize, col: usize) -> &mut Self::Element {
        assert!(
            row < self.nrows(),
            "row {row} out of bounds (nrows = {})",
            self.nrows()
        );
        assert!(
            col < self.ncols(),
            "col {col} out of bounds (ncols = {})",
            self.ncols()
        );
        // SAFETY: Bounds checked above.
        unsafe { self.element_unchecked_mut(row, col) }
    }

    /// Return a mutable view of logical row `row` without bounds checking.
    ///
    /// # Safety
    ///
    /// `row` must be strictly less than `self.nrows()`.
    #[inline]
    unsafe fn row_unchecked_mut(&mut self, row: usize) -> RowMut<'_, Self::Element, GROUP, PACK> {
        let layout = self.layout();
        debug_assert!(row < layout.nrows());

        let ncols = layout.ncols();
        let base = if ncols == 0 {
            self.as_nonnull_mut()
        } else {
            let offset = linear_index::<GROUP, PACK>(row, 0, ncols);
            // SAFETY: `row < nrows` and `ncols > 0`, so `offset < storage_len()`.
            unsafe { self.as_nonnull_mut().add(offset) }
        };

        // SAFETY: `base` points to `(row, 0)` (or is properly aligned and never dereferenced
        // when `ncols == 0`), and the exclusive borrow ties the lifetime to `self`.
        unsafe { RowMut::from_raw_parts(base, ncols) }
    }

    /// Return a mutable view of logical row `row`, or `None` if `row >= self.nrows()`.
    #[inline]
    fn get_row_mut(&mut self, row: usize) -> Option<RowMut<'_, Self::Element, GROUP, PACK>> {
        if row < self.nrows() {
            // SAFETY: Bounds checked above.
            Some(unsafe { self.row_unchecked_mut(row) })
        } else {
            None
        }
    }

    /// Return a mutable view of logical row `row`.
    ///
    /// # Panics
    ///
    /// Panics if `row >= self.nrows()`.
    #[inline]
    fn row_mut(&mut self, row: usize) -> RowMut<'_, Self::Element, GROUP, PACK> {
        assert!(
            row < self.nrows(),
            "row {row} out of bounds (nrows = {})",
            self.nrows()
        );
        // SAFETY: Bounds checked above.
        unsafe { self.row_unchecked_mut(row) }
    }

    /// Return an iterator over mutable views of all logical rows.
    ///
    /// Yielded [`RowMut`] handles reference strictly disjoint elements and may be mutated
    /// concurrently across threads.
    #[inline]
    fn rows_mut(&mut self) -> iter::RowsMut<'_, Self::Element, GROUP, PACK> {
        iter::RowsMut::new(self.as_view_mut())
    }

    /// Borrow as a mutable [`Mut`].
    #[inline]
    fn as_view_mut(&mut self) -> Mut<'_, Self::Element, GROUP, PACK> {
        let layout = self.layout();
        Mut {
            ptr: self.as_nonnull_mut(),
            layout,
            _lifetime: PhantomData,
        }
    }
}

////////////
// Layout //
////////////

/// A validated layout for a block-transposed matrix.
///
/// Construction guarantees:
///
/// * `GROUP > 0`, `PACK > 0`, and `GROUP % PACK == 0` (enforced at compile time).
/// * `padded_nrows * padded_ncols` does not overflow `usize::MAX`.
/// * The backing allocation layout aligned to [`ALIGNMENT`] (64 bytes) fits within
///   `isize::MAX` bytes.
pub struct Layout<T, const GROUP: usize, const PACK: usize = 1> {
    nrows: usize,
    ncols: usize,
    _type: PhantomData<fn() -> T>,
}

impl<T, const GROUP: usize, const PACK: usize> Layout<T, GROUP, PACK> {
    const _ASSERTIONS: () = {
        assert!(GROUP > 0, "group size GROUP must be positive");
        assert!(PACK > 0, "packing factor PACK must be positive");
        assert!(
            GROUP.is_multiple_of(PACK),
            "GROUP must be divisible by PACK"
        );
    };

    /// Validate dimensions and construct a new [`Layout`].
    ///
    /// # Errors
    ///
    /// Returns [`LayoutError`] if the padded element count overflows `usize::MAX` or the
    /// [`ALIGNMENT`]-aligned byte size exceeds `isize::MAX`.
    pub fn new(nrows: usize, ncols: usize) -> Result<Self, LayoutError> {
        let () = Self::_ASSERTIONS;
        let capacity =
            checked_compute_capacity::<GROUP, PACK>(nrows, ncols).ok_or(LayoutError {
                nrows,
                ncols,
                elsize: std::mem::size_of::<T>(),
                group: GROUP,
                pack: PACK,
                kind: LayoutErrorKind::ElementCountOverflow,
            })?;
        AllocLayout::array::<T>(capacity)
            .and_then(|layout| layout.align_to(ALIGNMENT))
            .map_err(|_| LayoutError {
                nrows,
                ncols,
                elsize: std::mem::size_of::<T>(),
                group: GROUP,
                pack: PACK,
                kind: LayoutErrorKind::ByteSizeOverflow,
            })?;
        Ok(Self {
            nrows,
            ncols,
            _type: PhantomData,
        })
    }

    /// Return the number of logical rows.
    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Return the number of logical columns.
    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Return the number of physical (padded) columns.
    #[inline]
    pub fn padded_ncols(&self) -> usize {
        padded_ncols::<PACK>(self.ncols)
    }

    /// Return the number of completely full blocks.
    #[inline]
    pub fn full_blocks(&self) -> usize {
        self.nrows / GROUP
    }

    /// Return the total number of blocks, including any partially-filled tail block.
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.nrows.div_ceil(GROUP)
    }

    /// Return the number of valid rows in the last block, or `0` if all blocks are full.
    #[inline]
    pub fn remainder(&self) -> usize {
        self.nrows % GROUP
    }

    /// Return the total number of logical rows rounded up to the next multiple of `GROUP`.
    #[inline]
    pub fn padded_nrows(&self) -> usize {
        self.num_blocks() * GROUP
    }

    /// Return the total number of `T` elements in the backing storage (including padding).
    #[inline]
    pub fn storage_len(&self) -> usize {
        compute_capacity::<GROUP, PACK>(self.nrows, self.ncols)
    }

    /// Return the number of elements in one physical block.
    #[inline]
    pub fn block_stride(&self) -> usize {
        GROUP * self.padded_ncols()
    }

    /// Return the linear element offset of the start of `block`.
    #[inline]
    pub fn block_offset(&self, block: usize) -> usize {
        block * self.block_stride()
    }

    /// Return the number of physical rows in one row-major block view (`padded_ncols / PACK`).
    #[inline]
    pub fn block_nrows(&self) -> usize {
        self.padded_ncols() / PACK
    }

    /// Return the number of physical columns in one row-major block view (`GROUP * PACK`).
    #[inline]
    pub const fn block_ncols() -> usize {
        GROUP * PACK
    }

    #[inline]
    fn block_range(&self, block: usize) -> std::ops::Range<usize> {
        let offset = self.block_offset(block);
        offset..offset + self.block_stride()
    }

    /// Return the validated [`std::alloc::Layout`] aligned to at least [`ALIGNMENT`].
    #[inline]
    pub(crate) fn alloc_layout(&self) -> AllocLayout {
        AllocLayout::array::<T>(self.storage_len())
            .and_then(|layout| layout.align_to(ALIGNMENT))
            .expect("layout validated during block_transposed::Layout::new")
    }
}

impl<T, const GROUP: usize, const PACK: usize> Clone for Layout<T, GROUP, PACK> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T, const GROUP: usize, const PACK: usize> Copy for Layout<T, GROUP, PACK> {}

impl<T, const GROUP: usize, const PACK: usize> std::fmt::Debug for Layout<T, GROUP, PACK> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Layout")
            .field("nrows", &self.nrows)
            .field("ncols", &self.ncols)
            .field("group", &GROUP)
            .field("pack", &PACK)
            .field("elsize", &std::mem::size_of::<T>())
            .finish()
    }
}

impl<T, const GROUP: usize, const PACK: usize> PartialEq for Layout<T, GROUP, PACK> {
    fn eq(&self, other: &Self) -> bool {
        self.nrows == other.nrows && self.ncols == other.ncols
    }
}

impl<T, const GROUP: usize, const PACK: usize> Eq for Layout<T, GROUP, PACK> {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LayoutErrorKind {
    ElementCountOverflow,
    ByteSizeOverflow,
}

/// Errors in the invariants guaranteed by [`Layout`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayoutError {
    nrows: usize,
    ncols: usize,
    elsize: usize,
    group: usize,
    pack: usize,
    kind: LayoutErrorKind,
}

impl LayoutError {
    /// Logical row count that failed validation.
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    /// Logical column count that failed validation.
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    /// Size in bytes of the element type.
    pub fn elsize(&self) -> usize {
        self.elsize
    }

    /// Group size (`GROUP`) of the rejected layout.
    pub fn group(&self) -> usize {
        self.group
    }

    /// Packing factor (`PACK`) of the rejected layout.
    pub fn pack(&self) -> usize {
        self.pack
    }
}

impl std::fmt::Display for LayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.kind {
            LayoutErrorKind::ElementCountOverflow => write!(
                f,
                "a block-transposed matrix of size {}x{} (group={}, pack={}) has a padded length exceeding `usize::MAX`",
                self.nrows, self.ncols, self.group, self.pack,
            ),
            LayoutErrorKind::ByteSizeOverflow => write!(
                f,
                "a block-transposed matrix of size {}x{} (group={}, pack={}) with element size {} exceeds `isize::MAX` bytes",
                self.nrows, self.ncols, self.group, self.pack, self.elsize,
            ),
        }
    }
}

impl std::error::Error for LayoutError {}

///////////
// Rows  //
///////////

/// An immutable view of a single logical row in a block-transposed matrix.
///
/// Logical rows are strided across physical columns, so this type provides indexed access
/// and iteration rather than a contiguous slice.
pub struct Row<'a, T, const GROUP: usize, const PACK: usize = 1> {
    base: NonNull<T>,
    ncols: usize,
    _lifetime: PhantomData<&'a [T]>,
}

// SAFETY: `Row<'_, T, ...>` has shared-reference (`&'a [T]`) semantics.
unsafe impl<T, const GROUP: usize, const PACK: usize> Send for Row<'_, T, GROUP, PACK> where T: Sync {}

// SAFETY: `Row<'_, T, ...>` exposes only shared access to `T`.
unsafe impl<T, const GROUP: usize, const PACK: usize> Sync for Row<'_, T, GROUP, PACK> where T: Sync {}

impl<T, const GROUP: usize, const PACK: usize> Clone for Row<'_, T, GROUP, PACK> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T, const GROUP: usize, const PACK: usize> Copy for Row<'_, T, GROUP, PACK> {}

impl<T, const GROUP: usize, const PACK: usize> std::fmt::Debug for Row<'_, T, GROUP, PACK> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Row")
            .field("base", &self.base)
            .field("ncols", &self.ncols)
            .finish()
    }
}

impl<'a, T, const GROUP: usize, const PACK: usize> Row<'a, T, GROUP, PACK> {
    /// # Safety
    ///
    /// - If `ncols > 0`, `base` must point to `(row, 0)` in a valid block-transposed matrix
    ///   with at least `ncols` logical columns that remains immutable for `'a`.
    /// - If `ncols == 0`, `base` must be properly aligned for `T` (it is never dereferenced).
    #[inline]
    pub(super) unsafe fn from_raw_parts(base: NonNull<T>, ncols: usize) -> Self {
        Self {
            base,
            ncols,
            _lifetime: PhantomData,
        }
    }

    /// Return the number of logical columns in this row.
    #[inline]
    pub fn len(&self) -> usize {
        self.ncols
    }

    /// Return whether this row has zero columns.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ncols == 0
    }

    /// Return a reference to the element at `col`, or `None` if `col >= self.len()`.
    #[inline]
    pub fn get(&self, col: usize) -> Option<&'a T> {
        if col < self.ncols {
            // SAFETY: `col < self.ncols`, so `base + col_offset(col)` points to an initialized
            // element valid for `'a`.
            Some(unsafe {
                &*self
                    .base
                    .as_ptr()
                    .cast_const()
                    .add(col_offset::<GROUP, PACK>(col))
            })
        } else {
            None
        }
    }

    /// Return an iterator over references to the elements of this row.
    #[inline]
    pub fn iter(&self) -> RowIter<'a, T, GROUP, PACK> {
        RowIter {
            base: self.base,
            col: 0,
            ncols: self.ncols,
            _lifetime: PhantomData,
        }
    }
}

impl<T, const GROUP: usize, const PACK: usize> std::ops::Index<usize> for Row<'_, T, GROUP, PACK> {
    type Output = T;

    #[inline]
    fn index(&self, col: usize) -> &Self::Output {
        self.get(col)
            .unwrap_or_else(|| panic!("column index {col} out of bounds (ncols = {})", self.ncols))
    }
}

impl<'a, T, const GROUP: usize, const PACK: usize> IntoIterator for Row<'a, T, GROUP, PACK> {
    type Item = &'a T;
    type IntoIter = RowIter<'a, T, GROUP, PACK>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, T, const GROUP: usize, const PACK: usize> IntoIterator for &Row<'a, T, GROUP, PACK> {
    type Item = &'a T;
    type IntoIter = RowIter<'a, T, GROUP, PACK>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Iterator over element references of a [`Row`].
pub struct RowIter<'a, T, const GROUP: usize, const PACK: usize = 1> {
    base: NonNull<T>,
    col: usize,
    ncols: usize,
    _lifetime: PhantomData<&'a [T]>,
}

// SAFETY: `RowIter<'_, T, ...>` yields shared references `&'a T`.
unsafe impl<T, const GROUP: usize, const PACK: usize> Send for RowIter<'_, T, GROUP, PACK> where
    T: Sync
{
}

// SAFETY: Shared access to `RowIter<'_, T, ...>` exposes only shared access to `T`.
unsafe impl<T, const GROUP: usize, const PACK: usize> Sync for RowIter<'_, T, GROUP, PACK> where
    T: Sync
{
}

impl<T, const GROUP: usize, const PACK: usize> Clone for RowIter<'_, T, GROUP, PACK> {
    fn clone(&self) -> Self {
        Self {
            base: self.base,
            col: self.col,
            ncols: self.ncols,
            _lifetime: PhantomData,
        }
    }
}

impl<T, const GROUP: usize, const PACK: usize> std::fmt::Debug for RowIter<'_, T, GROUP, PACK> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RowIter")
            .field("col", &self.col)
            .field("ncols", &self.ncols)
            .finish()
    }
}

impl<'a, T, const GROUP: usize, const PACK: usize> Iterator for RowIter<'a, T, GROUP, PACK> {
    type Item = &'a T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.col >= self.ncols {
            return None;
        }
        let col = self.col;
        self.col += 1;
        // SAFETY: `col < self.ncols`, so `base + col_offset(col)` points to an initialized
        // element valid for `'a`.
        Some(unsafe {
            &*self
                .base
                .as_ptr()
                .cast_const()
                .add(col_offset::<GROUP, PACK>(col))
        })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.ncols - self.col;
        (remaining, Some(remaining))
    }
}

impl<T, const GROUP: usize, const PACK: usize> ExactSizeIterator for RowIter<'_, T, GROUP, PACK> {}
impl<T, const GROUP: usize, const PACK: usize> std::iter::FusedIterator
    for RowIter<'_, T, GROUP, PACK>
{
}

/// A mutable view of a single logical row in a block-transposed matrix.
pub struct RowMut<'a, T, const GROUP: usize, const PACK: usize = 1> {
    base: NonNull<T>,
    ncols: usize,
    _lifetime: PhantomData<&'a mut T>,
}

// SAFETY: `RowMut<'_, T, ...>` has exclusive-reference (`&'a mut [T]`) semantics.
unsafe impl<T, const GROUP: usize, const PACK: usize> Send for RowMut<'_, T, GROUP, PACK> where
    T: Send
{
}

// SAFETY: Shared access to `RowMut<'_, T, ...>` exposes only shared access to `T`.
unsafe impl<T, const GROUP: usize, const PACK: usize> Sync for RowMut<'_, T, GROUP, PACK> where
    T: Sync
{
}

impl<T, const GROUP: usize, const PACK: usize> std::fmt::Debug for RowMut<'_, T, GROUP, PACK> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RowMut")
            .field("base", &self.base)
            .field("ncols", &self.ncols)
            .finish()
    }
}

impl<T, const GROUP: usize, const PACK: usize> RowMut<'_, T, GROUP, PACK> {
    /// # Safety
    ///
    /// - If `ncols > 0`, `base` must point to `(row, 0)` in a valid block-transposed matrix
    ///   with at least `ncols` logical columns, with exclusive mutable access to every
    ///   element `base + col_offset(col)` for `col < ncols` throughout `'a`.
    /// - If `ncols == 0`, `base` must be properly aligned for `T` (it is never dereferenced).
    #[inline]
    pub(super) unsafe fn from_raw_parts(base: NonNull<T>, ncols: usize) -> Self {
        Self {
            base,
            ncols,
            _lifetime: PhantomData,
        }
    }

    /// Return the number of logical columns in this row.
    #[inline]
    pub fn len(&self) -> usize {
        self.ncols
    }

    /// Return whether this row has zero columns.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.ncols == 0
    }

    /// Return a shared reference to the element at `col`, or `None` if `col >= self.len()`.
    #[inline]
    pub fn get(&self, col: usize) -> Option<&T> {
        if col < self.ncols {
            // SAFETY: `col < self.ncols`, so this element lies within this row's exclusive
            // span and is immutably borrowed for the duration of `&self`.
            Some(unsafe {
                &*self
                    .base
                    .as_ptr()
                    .cast_const()
                    .add(col_offset::<GROUP, PACK>(col))
            })
        } else {
            None
        }
    }

    /// Return a mutable reference to the element at `col`, or `None` if `col >= self.len()`.
    #[inline]
    pub fn get_mut(&mut self, col: usize) -> Option<&mut T> {
        if col < self.ncols {
            // SAFETY: `col < self.ncols`, so this element lies within this row's exclusive
            // span and is mutably borrowed for the duration of `&mut self`.
            Some(unsafe { &mut *self.base.as_ptr().add(col_offset::<GROUP, PACK>(col)) })
        } else {
            None
        }
    }

    /// Assign `value` to column `col`.
    ///
    /// # Panics
    ///
    /// Panics if `col >= self.len()`.
    #[inline]
    pub fn set(&mut self, col: usize, value: T) {
        assert!(
            col < self.ncols,
            "column index {col} out of bounds (ncols = {})",
            self.ncols
        );
        // SAFETY: `col < self.ncols` is checked above.
        unsafe { *self.base.as_ptr().add(col_offset::<GROUP, PACK>(col)) = value };
    }
}

impl<T, const GROUP: usize, const PACK: usize> std::ops::Index<usize>
    for RowMut<'_, T, GROUP, PACK>
{
    type Output = T;

    #[inline]
    fn index(&self, col: usize) -> &Self::Output {
        self.get(col)
            .unwrap_or_else(|| panic!("column index {col} out of bounds (ncols = {})", self.ncols))
    }
}

impl<T, const GROUP: usize, const PACK: usize> std::ops::IndexMut<usize>
    for RowMut<'_, T, GROUP, PACK>
{
    #[inline]
    fn index_mut(&mut self, col: usize) -> &mut Self::Output {
        let ncols = self.ncols;
        self.get_mut(col)
            .unwrap_or_else(|| panic!("column index {col} out of bounds (ncols = {ncols})"))
    }
}

////////////////////////
// Aligned allocation //
////////////////////////

/// Allocate uninitialized backing storage aligned to at least [`ALIGNMENT`] bytes.
fn alloc_uninit<T, const GROUP: usize, const PACK: usize>(
    layout: Layout<T, GROUP, PACK>,
) -> NonNull<T> {
    let alloc_layout = layout.alloc_layout();
    if alloc_layout.size() == 0 {
        // SAFETY: `alloc_layout.align()` is a power of two (non-zero) and at least
        // `max(align_of::<T>(), ALIGNMENT)`.
        let align = unsafe { NonZeroUsize::new_unchecked(alloc_layout.align()) };
        NonNull::without_provenance(align)
    } else {
        // SAFETY: `alloc_layout.size() > 0`.
        let raw = unsafe { std::alloc::alloc(alloc_layout) };
        match NonNull::new(raw.cast::<T>()) {
            Some(ptr) => ptr,
            None => std::alloc::handle_alloc_error(alloc_layout),
        }
    }
}

/// Deallocate memory previously returned by [`alloc_uninit`] for the same `layout`.
///
/// # Safety
///
/// - `ptr` must have been allocated by [`alloc_uninit`] with the exact same `layout`.
/// - All initialized elements must already have been dropped.
/// - Must be called at most once for a given allocation.
unsafe fn dealloc_raw<T, const GROUP: usize, const PACK: usize>(
    ptr: NonNull<T>,
    layout: Layout<T, GROUP, PACK>,
) {
    let alloc_layout = layout.alloc_layout();
    if alloc_layout.size() != 0 {
        // SAFETY: `ptr` was allocated via `std::alloc::alloc(alloc_layout)` with non-zero size.
        unsafe { std::alloc::dealloc(ptr.as_ptr().cast::<u8>(), alloc_layout) };
    }
}

/// Panic-safe initialization guard for [`Owned`] allocations.
struct InitGuard<T, const GROUP: usize, const PACK: usize> {
    ptr: NonNull<T>,
    layout: Layout<T, GROUP, PACK>,
    initialized: usize,
}

impl<T, const GROUP: usize, const PACK: usize> InitGuard<T, GROUP, PACK> {
    fn new(layout: Layout<T, GROUP, PACK>) -> Self {
        Self {
            ptr: alloc_uninit(layout),
            layout,
            initialized: 0,
        }
    }

    /// Return the backing allocation as an uninitialized slice of length `storage_len()`.
    #[inline]
    fn uninit_slice(&mut self) -> &mut [MaybeUninit<T>] {
        // SAFETY: `self.ptr` points to `storage_len()` properly aligned slots owned by `self`.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.ptr.as_ptr().cast::<MaybeUninit<T>>(),
                self.layout.storage_len(),
            )
        }
    }

    /// Transfer ownership of the fully initialized buffer into an [`Owned`].
    ///
    /// # Safety
    ///
    /// Every slot in `0..self.layout.storage_len()` must have been initialized.
    unsafe fn finish(self) -> Owned<T, GROUP, PACK> {
        let me = ManuallyDrop::new(self);
        Owned {
            ptr: me.ptr,
            layout: me.layout,
        }
    }
}

impl<T, const GROUP: usize, const PACK: usize> Drop for InitGuard<T, GROUP, PACK> {
    fn drop(&mut self) {
        if std::mem::needs_drop::<T>() {
            let slice = std::ptr::slice_from_raw_parts_mut(self.ptr.as_ptr(), self.initialized);
            // SAFETY: Elements `0..self.initialized` were initialized and are owned by `self`.
            unsafe { std::ptr::drop_in_place(slice) };
        }
        // SAFETY: `self.ptr` was allocated by `alloc_uninit(self.layout)`.
        unsafe { dealloc_raw(self.ptr, self.layout) };
    }
}

///////////
// Owned //
///////////

/// An owning block-transposed matrix backed by a 64-byte aligned allocation.
///
/// See the [module-level documentation](self) for layout and alignment details, and
/// [`Ref`] / [`Mut`] for borrowed views.
#[derive(Debug)]
pub struct Owned<T, const GROUP: usize, const PACK: usize = 1> {
    ptr: NonNull<T>,
    layout: Layout<T, GROUP, PACK>,
}

// SAFETY: `Owned<T, ...>` has unique ownership semantics analogous to `Box<[T]>`.
unsafe impl<T, const GROUP: usize, const PACK: usize> Send for Owned<T, GROUP, PACK> where T: Send {}

// SAFETY: Shared access to `Owned<T, ...>` exposes only shared access to `T`.
unsafe impl<T, const GROUP: usize, const PACK: usize> Sync for Owned<T, GROUP, PACK> where T: Sync {}

impl<T, const GROUP: usize, const PACK: usize> Owned<T, GROUP, PACK> {
    /// Group size (`GROUP`) as an associated constant.
    pub const GROUP: usize = GROUP;

    /// Packing factor (`PACK`) as an associated constant.
    pub const PACK: usize = PACK;

    /// Construct a default-initialized block-transposed matrix.
    ///
    /// # Errors
    ///
    /// Returns [`LayoutError`] if the padded dimensions exceed the allocation budget.
    pub fn try_new(nrows: usize, ncols: usize) -> Result<Self, LayoutError>
    where
        T: Default,
    {
        let layout = Layout::<T, GROUP, PACK>::new(nrows, ncols)?;
        let mut guard = InitGuard::new(layout);
        if std::mem::needs_drop::<T>() {
            let len = layout.storage_len();
            for i in 0..len {
                // SAFETY: `i < storage_len()`.
                unsafe { guard.ptr.add(i).write(T::default()) };
                guard.initialized += 1;
            }
        } else {
            for slot in guard.uninit_slice() {
                slot.write(T::default());
            }
        }
        // SAFETY: All `storage_len()` slots have been initialized.
        Ok(unsafe { guard.finish() })
    }

    /// Construct a block-transposed matrix with every slot (including padding) initialized
    /// to clones of `element`.
    ///
    /// # Errors
    ///
    /// Returns [`LayoutError`] if the padded dimensions exceed the allocation budget.
    pub fn try_from_element(nrows: usize, ncols: usize, element: T) -> Result<Self, LayoutError>
    where
        T: Clone,
    {
        let layout = Layout::<T, GROUP, PACK>::new(nrows, ncols)?;
        let mut guard = InitGuard::new(layout);
        if std::mem::needs_drop::<T>() {
            let len = layout.storage_len();
            for i in 0..len {
                // SAFETY: `i < storage_len()`.
                unsafe { guard.ptr.add(i).write(element.clone()) };
                guard.initialized += 1;
            }
        } else {
            for slot in guard.uninit_slice() {
                slot.write(element.clone());
            }
        }
        // SAFETY: All `storage_len()` slots have been initialized.
        Ok(unsafe { guard.finish() })
    }

    /// Construct a block-transposed matrix by packing elements from a [`Strided`] view.
    ///
    /// Writes proceed sequentially in physical (block-transposed) order into a freshly
    /// allocated 64-byte aligned buffer, filling row and column padding slots with
    /// `T::default()` in a single pass.
    ///
    /// # Errors
    ///
    /// Returns [`LayoutError`] if the padded dimensions exceed the allocation budget.
    pub fn try_from_strided(v: Strided<'_, T>) -> Result<Self, LayoutError>
    where
        T: Clone + Default,
    {
        let nrows = v.nrows();
        let ncols = v.ncols();
        let layout = Layout::<T, GROUP, PACK>::new(nrows, ncols)?;
        let num_blocks = layout.num_blocks();
        let num_col_groups = layout.block_nrows();

        let mut guard = InitGuard::new(layout);
        let mut dst = guard.ptr.as_ptr();
        for block in 0..num_blocks {
            let row_base = block * GROUP;
            for cg in 0..num_col_groups {
                let col_base = cg * PACK;
                for rib in 0..GROUP {
                    let row = row_base + rib;
                    if row < nrows {
                        // SAFETY: `row < nrows`.
                        let src_row = unsafe { v.row_unchecked(row) };
                        for p in 0..PACK {
                            let col = col_base + p;
                            let val = if col < ncols {
                                // SAFETY: `col < ncols` and `src_row` has `ncols` elements.
                                unsafe { src_row.get_unchecked(col) }.clone()
                            } else {
                                T::default()
                            };
                            // SAFETY: `dst` visits each of the `storage_len()` slots once.
                            unsafe {
                                dst.write(val);
                                dst = dst.add(1);
                            }
                            if std::mem::needs_drop::<T>() {
                                guard.initialized += 1;
                            }
                        }
                    } else {
                        for _ in 0..PACK {
                            // SAFETY: `dst` visits each of the `storage_len()` slots once.
                            unsafe {
                                dst.write(T::default());
                                dst = dst.add(1);
                            }
                            if std::mem::needs_drop::<T>() {
                                guard.initialized += 1;
                            }
                        }
                    }
                }
            }
        }

        // SAFETY: `num_blocks * num_col_groups * GROUP * PACK == layout.storage_len()`.
        Ok(unsafe { guard.finish() })
    }

    /// Construct a block-transposed matrix by packing elements from a [`rowmajor::Ref`].
    ///
    /// # Errors
    ///
    /// Returns [`LayoutError`] if the padded dimensions exceed the allocation budget.
    pub fn try_from_rowmajor(v: rowmajor::Ref<'_, T>) -> Result<Self, LayoutError>
    where
        T: Clone + Default,
    {
        Self::try_from_strided(v.into())
    }

    fn clone_from_slice(layout: Layout<T, GROUP, PACK>, src: &[T]) -> Self
    where
        T: Clone,
    {
        debug_assert_eq!(src.len(), layout.storage_len());
        let mut guard = InitGuard::new(layout);
        if std::mem::needs_drop::<T>() {
            for (i, item) in src.iter().enumerate() {
                // SAFETY: `src.len() == layout.storage_len()`.
                unsafe { guard.ptr.add(i).write(item.clone()) };
                guard.initialized += 1;
            }
        } else {
            for (slot, item) in std::iter::zip(guard.uninit_slice(), src) {
                slot.write(item.clone());
            }
        }
        // SAFETY: All `storage_len()` elements were initialized.
        unsafe { guard.finish() }
    }
}

impl<T, const GROUP: usize, const PACK: usize> Drop for Owned<T, GROUP, PACK> {
    fn drop(&mut self) {
        if std::mem::needs_drop::<T>() {
            let slice =
                std::ptr::slice_from_raw_parts_mut(self.ptr.as_ptr(), self.layout.storage_len());
            // SAFETY: `self` uniquely owns all `storage_len()` initialized elements.
            unsafe { std::ptr::drop_in_place(slice) };
        }
        // SAFETY: `self.ptr` came from `alloc_uninit(self.layout)`.
        unsafe { dealloc_raw(self.ptr, self.layout) };
    }
}

impl<T, const GROUP: usize, const PACK: usize> Clone for Owned<T, GROUP, PACK>
where
    T: Clone,
{
    fn clone(&self) -> Self {
        Self::clone_from_slice(self.layout, self.as_slice())
    }
}

// SAFETY: `Owned` keeps a stable pointer and layout to its initialized aligned allocation.
unsafe impl<T, const GROUP: usize, const PACK: usize> BlockTransposed<GROUP, PACK>
    for Owned<T, GROUP, PACK>
{
    type Element = T;

    #[inline]
    fn as_nonnull(&self) -> NonNull<T> {
        self.ptr
    }

    #[inline]
    fn layout(&self) -> Layout<T, GROUP, PACK> {
        self.layout
    }
}

// SAFETY: A mutable borrow of `Owned` has exclusive access to its allocation.
unsafe impl<T, const GROUP: usize, const PACK: usize> BlockTransposedMut<GROUP, PACK>
    for Owned<T, GROUP, PACK>
{
    #[inline]
    fn as_nonnull_mut(&mut self) -> NonNull<T> {
        self.ptr
    }
}

impl<'a, T, const GROUP: usize, const PACK: usize> Reborrow<'a> for Owned<T, GROUP, PACK> {
    type Target = Ref<'a, T, GROUP, PACK>;

    #[inline]
    fn reborrow(&'a self) -> Self::Target {
        BlockTransposed::as_view(self)
    }
}

impl<'a, T, const GROUP: usize, const PACK: usize> ReborrowMut<'a> for Owned<T, GROUP, PACK> {
    type Target = Mut<'a, T, GROUP, PACK>;

    #[inline]
    fn reborrow_mut(&'a mut self) -> Self::Target {
        BlockTransposedMut::as_view_mut(self)
    }
}

impl<T, const GROUP: usize, const PACK: usize> std::ops::Index<(usize, usize)>
    for Owned<T, GROUP, PACK>
{
    type Output = T;

    #[inline]
    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        self.element(row, col)
    }
}

impl<T, const GROUP: usize, const PACK: usize> std::ops::IndexMut<(usize, usize)>
    for Owned<T, GROUP, PACK>
{
    #[inline]
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut Self::Output {
        self.element_mut(row, col)
    }
}

/////////
// Ref //
/////////

/// An immutable borrowed view of a block-transposed matrix.
#[derive(Debug)]
pub struct Ref<'a, T, const GROUP: usize, const PACK: usize = 1> {
    ptr: NonNull<T>,
    layout: Layout<T, GROUP, PACK>,
    _lifetime: PhantomData<&'a [T]>,
}

// SAFETY: `Ref<'_, T, ...>` has the ownership semantics of `&[T]`.
unsafe impl<T, const GROUP: usize, const PACK: usize> Send for Ref<'_, T, GROUP, PACK> where T: Sync {}

// SAFETY: `Ref<'_, T, ...>` exposes only shared access to `T`.
unsafe impl<T, const GROUP: usize, const PACK: usize> Sync for Ref<'_, T, GROUP, PACK> where T: Sync {}

impl<'a, T, const GROUP: usize, const PACK: usize> Ref<'a, T, GROUP, PACK> {
    /// Group size (`GROUP`) as an associated constant.
    pub const GROUP: usize = GROUP;

    /// Packing factor (`PACK`) as an associated constant.
    pub const PACK: usize = PACK;

    /// Construct a shared block-transposed view over `data`.
    ///
    /// # Errors
    ///
    /// Returns [`TryFromError`] if [`Layout::new`] fails or `data.len()` does not equal
    /// `layout.storage_len()`.
    pub fn try_from_data(
        data: &'a [T],
        nrows: usize,
        ncols: usize,
    ) -> Result<Self, TryFromError<&'a [T]>> {
        let layout = match Layout::<T, GROUP, PACK>::new(nrows, ncols) {
            Ok(layout) => layout,
            Err(err) => return Err(TryFromError::layout(data, err)),
        };

        let len = data.len();
        if len == layout.storage_len() {
            Ok(Self {
                ptr: internal::slice_to_nonnull(data),
                layout,
                _lifetime: PhantomData,
            })
        } else {
            Err(TryFromError::mismatch(
                data,
                nrows,
                ncols,
                layout.storage_len(),
                len,
            ))
        }
    }

    /// Return the underlying backing slice with the view's lifetime `'a`.
    #[inline]
    pub fn into_slice(self) -> &'a [T] {
        // SAFETY: `Ref` represents a valid `&'a [T]` of length `self.layout.storage_len()`.
        unsafe { std::slice::from_raw_parts(self.as_ptr(), self.layout.storage_len()) }
    }

    /// Return a row-major view over full physical block `block` with lifetime `'a`.
    ///
    /// # Panics
    ///
    /// Panics if `block >= self.full_blocks()`.
    pub fn into_block(self, block: usize) -> rowmajor::Ref<'a, T> {
        let layout = self.layout;
        assert!(
            block < layout.full_blocks(),
            "block {block} out of bounds (full_blocks = {})",
            layout.full_blocks()
        );
        let range = layout.block_range(block);
        let data = &self.into_slice()[range];
        rowmajor::Ref::try_from_data(data, layout.block_nrows(), GROUP * PACK)
            .expect("block slice matches validated block dimensions")
    }

    /// Return a row-major view over the trailing partial block with lifetime `'a`, or
    /// `None` if all blocks are full.
    pub fn into_remainder_block(self) -> Option<rowmajor::Ref<'a, T>> {
        let layout = self.layout;
        if layout.remainder() == 0 {
            None
        } else {
            let range = layout.block_range(layout.full_blocks());
            let data = &self.into_slice()[range];
            Some(
                rowmajor::Ref::try_from_data(data, layout.block_nrows(), GROUP * PACK)
                    .expect("remainder block slice matches validated block dimensions"),
            )
        }
    }

    /// Return logical row `row` with lifetime `'a`, or `None` if `row >= self.nrows()`.
    #[inline]
    pub fn into_row(self, row: usize) -> Option<Row<'a, T, GROUP, PACK>> {
        if row >= self.layout.nrows() {
            return None;
        }
        let ncols = self.layout.ncols();
        let base = if ncols == 0 {
            self.ptr
        } else {
            let offset = linear_index::<GROUP, PACK>(row, 0, ncols);
            // SAFETY: `row < nrows` and `ncols > 0`, so `offset < storage_len()`.
            unsafe { self.ptr.add(offset) }
        };
        // SAFETY: `base` points to `(row, 0)` (or is aligned when `ncols == 0`) within
        // the `'a` borrow represented by `self`.
        Some(unsafe { Row::from_raw_parts(base, ncols) })
    }
}

impl<T, const GROUP: usize, const PACK: usize> Clone for Ref<'_, T, GROUP, PACK> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T, const GROUP: usize, const PACK: usize> Copy for Ref<'_, T, GROUP, PACK> {}

// SAFETY: `Ref` keeps a stable pointer and layout to the initialized slice it borrows.
unsafe impl<T, const GROUP: usize, const PACK: usize> BlockTransposed<GROUP, PACK>
    for Ref<'_, T, GROUP, PACK>
{
    type Element = T;

    #[inline]
    fn as_nonnull(&self) -> NonNull<T> {
        self.ptr
    }

    #[inline]
    fn layout(&self) -> Layout<T, GROUP, PACK> {
        self.layout
    }
}

impl<'a, T, const GROUP: usize, const PACK: usize> Reborrow<'a> for Ref<'_, T, GROUP, PACK> {
    type Target = Ref<'a, T, GROUP, PACK>;

    #[inline]
    fn reborrow(&'a self) -> Self::Target {
        BlockTransposed::as_view(self)
    }
}

impl<T, const GROUP: usize, const PACK: usize> std::ops::Index<(usize, usize)>
    for Ref<'_, T, GROUP, PACK>
{
    type Output = T;

    #[inline]
    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        self.element(row, col)
    }
}

/////////
// Mut //
/////////

/// A mutable borrowed view of a block-transposed matrix.
#[derive(Debug)]
pub struct Mut<'a, T, const GROUP: usize, const PACK: usize = 1> {
    ptr: NonNull<T>,
    layout: Layout<T, GROUP, PACK>,
    _lifetime: PhantomData<&'a mut [T]>,
}

// SAFETY: `Mut<'_, T, ...>` has the ownership semantics of `&mut [T]`.
unsafe impl<T, const GROUP: usize, const PACK: usize> Send for Mut<'_, T, GROUP, PACK> where T: Send {}

// SAFETY: Shared access to `Mut<'_, T, ...>` exposes only shared access to `T`.
unsafe impl<T, const GROUP: usize, const PACK: usize> Sync for Mut<'_, T, GROUP, PACK> where T: Sync {}

impl<'a, T, const GROUP: usize, const PACK: usize> Mut<'a, T, GROUP, PACK> {
    /// Group size (`GROUP`) as an associated constant.
    pub const GROUP: usize = GROUP;

    /// Packing factor (`PACK`) as an associated constant.
    pub const PACK: usize = PACK;

    /// Construct a mutable block-transposed view over `data`.
    ///
    /// # Errors
    ///
    /// Returns [`TryFromError`] if [`Layout::new`] fails or `data.len()` does not equal
    /// `layout.storage_len()`.
    pub fn try_from_data(
        data: &'a mut [T],
        nrows: usize,
        ncols: usize,
    ) -> Result<Self, TryFromError<&'a mut [T]>> {
        let layout = match Layout::<T, GROUP, PACK>::new(nrows, ncols) {
            Ok(layout) => layout,
            Err(err) => return Err(TryFromError::layout(data, err)),
        };

        let len = data.len();
        if len == layout.storage_len() {
            Ok(Self {
                ptr: internal::mut_slice_to_nonnull(data),
                layout,
                _lifetime: PhantomData,
            })
        } else {
            Err(TryFromError::mismatch(
                data,
                nrows,
                ncols,
                layout.storage_len(),
                len,
            ))
        }
    }

    /// Consume `self` and return the underlying backing slice with lifetime `'a`.
    #[inline]
    pub fn into_mut_slice(self) -> &'a mut [T] {
        // SAFETY: `Mut` owns exclusive access to `self.layout.storage_len()` initialized
        // elements for lifetime `'a`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.storage_len()) }
    }
}

// SAFETY: `Mut` keeps a stable pointer and layout to the initialized slice it borrows.
unsafe impl<T, const GROUP: usize, const PACK: usize> BlockTransposed<GROUP, PACK>
    for Mut<'_, T, GROUP, PACK>
{
    type Element = T;

    #[inline]
    fn as_nonnull(&self) -> NonNull<T> {
        self.ptr
    }

    #[inline]
    fn layout(&self) -> Layout<T, GROUP, PACK> {
        self.layout
    }
}

// SAFETY: A mutable borrow of `Mut` has exclusive access to its borrowed slice.
unsafe impl<T, const GROUP: usize, const PACK: usize> BlockTransposedMut<GROUP, PACK>
    for Mut<'_, T, GROUP, PACK>
{
    #[inline]
    fn as_nonnull_mut(&mut self) -> NonNull<T> {
        self.ptr
    }
}

impl<'a, T, const GROUP: usize, const PACK: usize> Reborrow<'a> for Mut<'_, T, GROUP, PACK> {
    type Target = Ref<'a, T, GROUP, PACK>;

    #[inline]
    fn reborrow(&'a self) -> Self::Target {
        BlockTransposed::as_view(self)
    }
}

impl<'a, T, const GROUP: usize, const PACK: usize> ReborrowMut<'a> for Mut<'_, T, GROUP, PACK> {
    type Target = Mut<'a, T, GROUP, PACK>;

    #[inline]
    fn reborrow_mut(&'a mut self) -> Self::Target {
        BlockTransposedMut::as_view_mut(self)
    }
}

impl<T, const GROUP: usize, const PACK: usize> std::ops::Index<(usize, usize)>
    for Mut<'_, T, GROUP, PACK>
{
    type Output = T;

    #[inline]
    fn index(&self, (row, col): (usize, usize)) -> &Self::Output {
        self.element(row, col)
    }
}

impl<T, const GROUP: usize, const PACK: usize> std::ops::IndexMut<(usize, usize)>
    for Mut<'_, T, GROUP, PACK>
{
    #[inline]
    fn index_mut(&mut self, (row, col): (usize, usize)) -> &mut Self::Output {
        self.element_mut(row, col)
    }
}

////////////
// Errors //
////////////

/// Errors from [`Ref::try_from_data`] and [`Mut::try_from_data`].
pub struct TryFromError<T> {
    data: T,
    inner: TryFromErrorInner,
}

impl<T> TryFromError<T> {
    /// Consume the error and return the base data.
    pub fn into_inner(self) -> T {
        self.data
    }

    /// Return a `'static` version of this error without the rejected input data.
    pub fn as_static(&self) -> TryFromErrorLight {
        TryFromErrorLight(self.inner)
    }

    fn layout(data: T, error: LayoutError) -> Self {
        Self {
            data,
            inner: TryFromErrorInner::Layout(error),
        }
    }

    fn mismatch(data: T, nrows: usize, ncols: usize, expected: usize, len: usize) -> Self {
        Self {
            data,
            inner: TryFromErrorInner::Mismatch {
                nrows,
                ncols,
                expected,
                len,
            },
        }
    }
}

impl<T> std::fmt::Debug for TryFromError<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TryFromError")
            .field("data", &"<hidden>")
            .field("inner", &self.inner)
            .finish()
    }
}

impl<T> std::fmt::Display for TryFromError<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.inner.fmt(f)
    }
}

impl<T> std::error::Error for TryFromError<T> {}

/// A guaranteed `'static` version of [`TryFromError`].
#[derive(Debug, Error)]
#[error(transparent)]
pub struct TryFromErrorLight(TryFromErrorInner);

#[derive(Debug, Error, Clone, Copy)]
enum TryFromErrorInner {
    #[error(transparent)]
    Layout(LayoutError),
    #[error(
        "tried to construct a {}x{} block-transposed matrix (expected {} elements) over a span of length {}",
        nrows,
        ncols,
        expected,
        len
    )]
    Mismatch {
        nrows: usize,
        ncols: usize,
        expected: usize,
        len: usize,
    },
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::{
        lazy_format,
        views::rowmajor::{Matrix, MatrixMut},
    };

    /// Compile-time covariance assertions matching `rowmajor::tests`.
    fn _ref_is_covariant<'a, 'b>(m: Ref<'a, f32, 8>) -> Ref<'b, f32, 8>
    where
        'a: 'b,
    {
        m
    }

    fn _ref_is_covariant_in_t<'a, 'b, 'm>(m: Ref<'m, &'a f32, 8>) -> Ref<'m, &'b f32, 8>
    where
        'a: 'b,
    {
        m
    }

    fn _owned_is_covariant_in_t<'a, 'b, 'm>(m: &'m Owned<&'a f32, 8>) -> &'m Owned<&'b f32, 8>
    where
        'a: 'b,
    {
        m
    }

    #[test]
    fn test_sizes() {
        let expected = 3 * std::mem::size_of::<usize>();
        assert_eq!(std::mem::size_of::<Owned<String, 16, 2>>(), expected);
        assert_eq!(
            std::mem::size_of::<Option<Owned<String, 16, 2>>>(),
            expected
        );

        assert_eq!(std::mem::size_of::<Ref<'_, String, 16, 2>>(), expected);
        assert_eq!(
            std::mem::size_of::<Option<Ref<'_, String, 16, 2>>>(),
            expected
        );

        assert_eq!(std::mem::size_of::<Mut<'_, String, 16, 2>>(), expected);
        assert_eq!(
            std::mem::size_of::<Option<Mut<'_, String, 16, 2>>>(),
            expected
        );
    }

    #[test]
    fn test_send_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}

        assert_send::<Owned<f32, 16>>();
        assert_sync::<Owned<f32, 16>>();
        assert_send::<Ref<'_, f32, 16>>();
        assert_sync::<Ref<'_, f32, 16>>();
        assert_send::<Mut<'_, f32, 16>>();
        assert_sync::<Mut<'_, f32, 16>>();

        assert_send::<Row<'_, f32, 16>>();
        assert_sync::<Row<'_, f32, 16>>();
        assert_send::<Row<'_, u8, 8, 2>>();
        assert_sync::<Row<'_, u8, 8, 2>>();

        assert_send::<RowIter<'_, f32, 16>>();
        assert_sync::<RowIter<'_, f32, 16>>();

        assert_send::<RowMut<'_, f32, 16>>();
        assert_sync::<RowMut<'_, f32, 16>>();
        assert_send::<RowMut<'_, i32, 4, 4>>();
        assert_sync::<RowMut<'_, i32, 4, 4>>();

        assert_send::<iter::Rows<'_, f32, 16>>();
        assert_sync::<iter::Rows<'_, f32, 16>>();
        assert_send::<iter::RowsMut<'_, f32, 16>>();
        assert_sync::<iter::RowsMut<'_, f32, 16>>();
    }

    fn gen_f32(i: usize) -> f32 {
        (i + 1) as f32
    }
    fn gen_i32(i: usize) -> i32 {
        (i + 1) as i32
    }
    fn gen_u8(i: usize) -> u8 {
        ((i % 255) + 1) as u8
    }
    fn gen_string(i: usize) -> String {
        format!("v{}", i + 1)
    }

    #[test]
    fn clone_has_independent_aligned_backing_allocation() {
        let mut data = rowmajor::Owned::from_element(5, 3, 0);
        data.as_mut_slice()
            .iter_mut()
            .enumerate()
            .for_each(|(i, value)| *value = (i + 1) as i32);
        let mut original = Owned::<i32, 4, 2>::try_from_rowmajor(data.as_view()).unwrap();
        let column_padding = linear_index::<4, 2>(0, 3, original.ncols());
        let row_padding = linear_index::<4, 2>(5, 0, original.ncols());
        let row_and_column_padding = linear_index::<4, 2>(5, 3, original.ncols());
        original.as_mut_slice()[column_padding] = -10;
        original.as_mut_slice()[row_padding] = -11;
        original.as_mut_slice()[row_and_column_padding] = -12;

        let mut cloned = original.clone();

        assert_eq!(cloned.as_slice(), original.as_slice());
        assert_eq!(cloned.as_slice()[column_padding], -10);
        assert_eq!(cloned.as_slice()[row_padding], -11);
        assert_eq!(cloned.as_slice()[row_and_column_padding], -12);
        assert_ne!(cloned.as_ptr(), original.as_ptr());
        assert_eq!(cloned.as_ptr().addr() % ALIGNMENT, 0);

        cloned.get_row_mut(0).unwrap()[0] = -1;
        assert_eq!(original[(0, 0)], 1);
        assert_eq!(cloned[(0, 0)], -1);

        let via_trait = original.as_view().to_block_transposed_owned();
        assert_eq!(via_trait.as_slice(), original.as_slice());
        assert_eq!(via_trait.as_ptr().addr() % ALIGNMENT, 0);
    }

    fn test_full_api<
        T: Clone + Default + PartialEq + std::fmt::Debug + 'static,
        const GROUP: usize,
        const PACK: usize,
    >(
        nrows: usize,
        ncols: usize,
        gen_element: fn(usize) -> T,
    ) {
        let context = lazy_format!(
            "T={}, GROUP={}, PACK={}, nrows={}, ncols={}",
            std::any::type_name::<T>(),
            GROUP,
            PACK,
            nrows,
            ncols,
        );

        let mut data = rowmajor::Owned::from_element(nrows, ncols, T::default());
        data.as_mut_slice()
            .iter_mut()
            .enumerate()
            .for_each(|(i, d)| *d = gen_element(i));

        let mut transpose =
            Owned::<T, GROUP, PACK>::try_from_strided(data.as_view().into()).unwrap();

        let expected_padded = ncols.next_multiple_of(PACK);
        let expected_remainder = nrows % GROUP;
        let storage_len = transpose.as_slice().len();

        // Owned queries
        assert_eq!(transpose.nrows(), nrows, "{context}");
        assert_eq!(transpose.ncols(), ncols, "{context}");
        assert_eq!(transpose.group_size(), GROUP, "{context}");
        assert_eq!(Owned::<T, GROUP, PACK>::GROUP, GROUP, "{context}");
        assert_eq!(transpose.pack_size(), PACK, "{context}");
        assert_eq!(Owned::<T, GROUP, PACK>::PACK, PACK, "{context}");
        assert_eq!(transpose.full_blocks(), nrows / GROUP, "{context}");
        assert_eq!(transpose.num_blocks(), nrows.div_ceil(GROUP), "{context}");
        assert_eq!(transpose.remainder(), expected_remainder, "{context}");
        assert_eq!(transpose.padded_ncols(), expected_padded, "{context}");
        assert_eq!(
            transpose.padded_nrows(),
            nrows.next_multiple_of(GROUP),
            "{context}"
        );

        // Element access
        for row in 0..nrows {
            for col in 0..ncols {
                assert_eq!(*data.element(row, col), transpose[(row, col)], "{context}");
                assert_eq!(
                    data.element(row, col),
                    transpose.element(row, col),
                    "{context}"
                );
                assert_eq!(
                    Some(data.element(row, col)),
                    transpose.get_element(row, col),
                    "{context}"
                );
            }
        }
        assert_eq!(transpose.get_element(nrows, 0), None, "{context}");
        assert_eq!(transpose.get_element(0, ncols), None, "{context}");

        // Row views & iterator
        let view = transpose.as_view();
        assert_eq!(view.rows().len(), nrows, "{context}");
        for (row, row_view) in view.rows().enumerate() {
            assert_eq!(row_view.len(), ncols, "{context}");
            assert_eq!(row_view.is_empty(), ncols == 0, "{context}");
            for col in 0..ncols {
                assert_eq!(*data.element(row, col), row_view[col], "{context}");
            }
            if ncols > 0 {
                assert_eq!(row_view.get(0), Some(data.element(row, 0)), "{context}");
            }
            assert_eq!(row_view.get(ncols), None, "{context}");

            let iter = row_view.iter();
            assert_eq!(iter.len(), ncols, "{context}");
            assert_eq!(iter.size_hint(), (ncols, Some(ncols)), "{context}");
            let collected: Vec<T> = row_view.iter().cloned().collect();
            assert_eq!(data.row(row), collected.as_slice(), "{context}");
        }
        assert!(view.get_row(nrows).is_none(), "{context}");

        // Reborrow / ReborrowMut
        {
            let rb: Ref<'_, T, GROUP, PACK> = transpose.reborrow();
            assert_eq!(rb.as_ptr(), transpose.as_ptr(), "{context}");
            let rb2: Ref<'_, T, GROUP, PACK> = rb.reborrow();
            assert_eq!(rb2.as_ptr(), transpose.as_ptr(), "{context}");
        }
        {
            let mut rbm: Mut<'_, T, GROUP, PACK> = transpose.reborrow_mut();
            let rb: Ref<'_, T, GROUP, PACK> = rbm.reborrow();
            assert_eq!(rb.as_ptr(), rbm.as_ptr(), "{context}");
            let rbm2: Mut<'_, T, GROUP, PACK> = rbm.reborrow_mut();
            assert_eq!(rbm2.as_ptr(), transpose.as_ptr(), "{context}");
        }

        // Physical block views + block_ptr_unchecked
        let expected_block_nrows = expected_padded / PACK;
        let expected_block_ncols = GROUP * PACK;
        for b in 0..transpose.full_blocks() {
            let block = transpose.block(b);
            assert_eq!(block.nrows(), expected_block_nrows, "{context}");
            assert_eq!(block.ncols(), expected_block_ncols, "{context}");
            // SAFETY: `b < full_blocks() <= num_blocks()`.
            let ptr = unsafe { transpose.block_ptr_unchecked(b) };
            assert_eq!(ptr, block.as_ptr(), "{context}");
            assert_eq!(transpose.as_view().block(b).as_slice(), block.as_slice());
            assert_eq!(
                transpose.as_view().into_block(b).as_slice(),
                block.as_slice()
            );
        }
        if expected_remainder != 0 {
            let rem = transpose.remainder_block().unwrap();
            assert_eq!(rem.nrows(), expected_block_nrows, "{context}");
            assert_eq!(rem.ncols(), expected_block_ncols, "{context}");
            // SAFETY: `full_blocks() < num_blocks()` when `remainder != 0`.
            let ptr = unsafe { transpose.block_ptr_unchecked(transpose.full_blocks()) };
            assert_eq!(ptr, rem.as_ptr(), "{context}");
            assert_eq!(
                transpose
                    .as_view()
                    .into_remainder_block()
                    .unwrap()
                    .as_slice(),
                rem.as_slice()
            );
        } else {
            assert!(transpose.remainder_block().is_none(), "{context}");
            assert!(
                transpose.as_view().into_remainder_block().is_none(),
                "{context}"
            );
        }

        // Mutable access
        if nrows > 0 && ncols > 0 {
            let sentinel = gen_element(usize::MAX / 2);
            let original = transpose[(0, 0)].clone();
            *transpose.element_mut(0, 0) = sentinel.clone();
            assert_eq!(transpose[(0, 0)], sentinel, "{context}");
            transpose.row_mut(0).set(0, original.clone());
            assert_eq!(transpose[(0, 0)], original, "{context}");
        }

        // Zero out via block_mut / remainder_block_mut
        for b in 0..transpose.full_blocks() {
            transpose.block_mut(b).as_mut_slice().fill(T::default());
        }
        if transpose.remainder() != 0 {
            transpose
                .remainder_block_mut()
                .unwrap()
                .as_mut_slice()
                .fill(T::default());
        }
        assert!(
            transpose.as_slice().iter().all(|v| *v == T::default()),
            "not fully zeroed -- {context}"
        );

        // Fresh construction + padding verification
        let transpose = Owned::<T, GROUP, PACK>::try_from_rowmajor(data.as_view()).unwrap();
        let raw = transpose.as_slice();
        assert_eq!(raw.len(), storage_len, "{context}");

        for row in 0..nrows {
            for col in ncols..expected_padded {
                let idx = linear_index::<GROUP, PACK>(row, col, ncols);
                assert_eq!(
                    raw[idx],
                    T::default(),
                    "col padding ({row},{col}) -- {context}"
                );
            }
        }
        for row in nrows..transpose.padded_nrows() {
            for col in 0..expected_padded {
                let idx = linear_index::<GROUP, PACK>(row, col, ncols);
                assert_eq!(
                    raw[idx],
                    T::default(),
                    "row padding ({row},{col}) -- {context}"
                );
            }
        }
    }

    #[test]
    fn test_api_pack1_group16() {
        let rows: Vec<usize> = if cfg!(miri) {
            vec![0, 1, 15, 16, 17, 33]
        } else {
            (0..64).collect()
        };
        let cols: Vec<usize> = if cfg!(miri) {
            vec![0, 1, 2]
        } else {
            (0..5).collect()
        };
        for &nrows in &rows {
            for &ncols in &cols {
                test_full_api::<f32, 16, 1>(nrows, ncols, gen_f32);
            }
        }
    }

    #[test]
    fn test_api_pack1_group8() {
        let rows: Vec<usize> = if cfg!(miri) {
            vec![0, 1, 7, 8, 9, 17]
        } else {
            (0..64).collect()
        };
        let cols: Vec<usize> = if cfg!(miri) {
            vec![0, 1, 2]
        } else {
            (0..5).collect()
        };
        for &nrows in &rows {
            for &ncols in &cols {
                test_full_api::<f32, 8, 1>(nrows, ncols, gen_f32);
            }
        }
    }

    #[test]
    fn test_api_pack2_and_pack4() {
        let rows: Vec<usize> = if cfg!(miri) {
            vec![0, 1, 3, 4, 5, 7, 8, 9]
        } else {
            (0..36).collect()
        };
        let cols: Vec<usize> = if cfg!(miri) {
            vec![0, 1, 2, 3, 4, 5]
        } else {
            (0..9).collect()
        };
        for &nrows in &rows {
            for &ncols in &cols {
                test_full_api::<f32, 4, 2>(nrows, ncols, gen_f32);
                test_full_api::<f32, 8, 2>(nrows, ncols, gen_f32);
                test_full_api::<f32, 4, 4>(nrows, ncols, gen_f32);
                test_full_api::<f32, 8, 4>(nrows, ncols, gen_f32);
            }
        }
    }

    #[test]
    fn test_api_non_f32_and_drop_and_zst() {
        test_full_api::<i32, 4, 1>(10, 7, gen_i32);
        test_full_api::<i32, 8, 2>(12, 5, gen_i32);
        test_full_api::<u8, 4, 2>(12, 5, gen_u8);
        test_full_api::<u8, 8, 1>(10, 7, gen_u8);
        test_full_api::<String, 4, 2>(5, 3, gen_string);
        test_full_api::<String, 4, 2>(4, 0, gen_string);
        test_full_api::<(), 4, 2>(5, 3, |_| ());
    }

    #[test]
    fn test_block_layout_pack1() {
        let rows: Vec<usize> = if cfg!(miri) {
            vec![0, 1, 7, 8, 9, 17]
        } else {
            (0..35).collect()
        };
        let cols: Vec<usize> = if cfg!(miri) {
            vec![0, 1, 2]
        } else {
            (0..5).collect()
        };
        for &nrows in &rows {
            for &ncols in &cols {
                let mut data = rowmajor::Owned::from_element(nrows, ncols, 0.0f32);
                data.as_mut_slice()
                    .iter_mut()
                    .enumerate()
                    .for_each(|(i, d)| *d = gen_f32(i));

                let transpose = Owned::<f32, 8, 1>::try_from_rowmajor(data.as_view()).unwrap();
                for b in 0..transpose.full_blocks() {
                    let block = transpose.block(b);
                    for i in 0..block.nrows() {
                        for j in 0..block.ncols() {
                            assert_eq!(*block.element(i, j), *data.element(8 * b + j, i));
                        }
                    }
                }
                if transpose.remainder() != 0 {
                    let fb = transpose.full_blocks();
                    let block = transpose.remainder_block().unwrap();
                    for i in 0..block.nrows() {
                        for j in 0..transpose.remainder() {
                            assert_eq!(*block.element(i, j), *data.element(8 * fb + j, i));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_try_from_data_and_into_views() {
        let mat = Owned::<f32, 4, 2>::try_from_element(5, 3, 1.5).unwrap();
        let raw = mat.as_slice();

        let r = Ref::<f32, 4, 2>::try_from_data(raw, 5, 3).unwrap();
        assert_eq!(r.nrows(), 5);
        assert_eq!(r.ncols(), 3);
        assert_eq!(r.into_slice().as_ptr(), raw.as_ptr());
        assert_eq!(r.into_block(0).as_slice(), &raw[..16]);
        assert_eq!(r.into_remainder_block().unwrap().as_slice(), &raw[16..]);
        assert_eq!(r.into_row(4).unwrap()[2], 1.5);
        assert!(r.into_row(5).is_none());

        let mut buf = raw.to_vec();
        {
            let mut m = Mut::<f32, 4, 2>::try_from_data(&mut buf, 5, 3).unwrap();
            m[(4, 2)] = 9.0;
            let slice = m.into_mut_slice();
            assert_eq!(slice.len(), raw.len());
            slice[0] = 7.0;
        }
        assert_eq!(buf[0], 7.0);

        // Wrong lengths return the input slice via `into_inner`.
        let mut short = vec![0.0f32; 2];
        let err = Ref::<f32, 4, 2>::try_from_data(&short, 5, 3).unwrap_err();
        assert!(err.as_static().to_string().contains("expected 32 elements"));
        assert_eq!(err.into_inner().len(), 2);

        let err = Mut::<f32, 4, 2>::try_from_data(&mut short, 5, 3).unwrap_err();
        assert!(err.to_string().contains("span of length 2"));
        assert_eq!(err.into_inner().len(), 2);

        // Overflowing layout rejects through `TryFromError`.
        let empty: &[f32] = &[];
        let err = Ref::<f32, 8>::try_from_data(empty, usize::MAX, 0).unwrap_err();
        assert!(err.to_string().contains("exceeding `usize::MAX`"));
    }

    #[test]
    fn test_from_strided_nonunit_stride() {
        const GROUP: usize = 4;
        const PACK: usize = 2;
        let nrows = 5;
        let ncols = 3;
        let cstride = 8;

        let mut flat = vec![0.0_f32; (nrows - 1) * cstride + ncols];
        for row in 0..nrows {
            for col in 0..ncols {
                flat[row * cstride + col] = (row * 100 + col + 1) as f32;
            }
        }

        let strided = Strided::try_from_data(&flat, nrows, ncols, cstride).unwrap();
        let transpose = Owned::<f32, GROUP, PACK>::try_from_strided(strided).unwrap();

        for row in 0..nrows {
            for col in 0..ncols {
                assert_eq!(transpose[(row, col)], (row * 100 + col + 1) as f32);
            }
        }

        let raw = transpose.as_slice();
        for row in 0..nrows {
            for col in ncols..ncols.next_multiple_of(PACK) {
                assert_eq!(raw[linear_index::<GROUP, PACK>(row, col, ncols)], 0.0);
            }
        }
    }

    #[test]
    fn fallible_packing_rejects_padded_extent_overflow() {
        let view = rowmajor::Ref::try_from_data(&[] as &[f32], usize::MAX, 0).unwrap();
        assert!(Owned::<f32, 8>::try_from_rowmajor(view).is_err());
        assert!(Owned::<f32, 8>::try_from_strided(view.into()).is_err());

        const GROUP: usize = 1 << (usize::BITS - 2);
        let one = rowmajor::Ref::row_vector(&[1.0f32]);
        assert!(Owned::<f32, GROUP>::try_from_rowmajor(one).is_err());

        // Byte count within `isize::MAX` that overflows once rounded to 64-byte alignment.
        let err = Layout::<u8, 1, 1>::new(1, isize::MAX as usize).unwrap_err();
        assert_eq!(err.nrows(), 1);
        assert_eq!(err.ncols(), isize::MAX as usize);
        assert_eq!(err.elsize(), 1);
        assert_eq!(err.group(), 1);
        assert_eq!(err.pack(), 1);
        assert!(err.to_string().contains("exceeds `isize::MAX` bytes"));
    }

    #[test]
    fn owned_allocations_are_64_byte_aligned() {
        for (nrows, ncols) in [(0, 0), (4, 0), (1, 1), (17, 13), (32, 128)] {
            let mat = Owned::<f32, 32>::try_new(nrows, ncols).unwrap();
            assert_eq!(mat.as_ptr().addr() % ALIGNMENT, 0);

            let cloned = mat.clone();
            assert_eq!(cloned.as_ptr().addr() % ALIGNMENT, 0);
        }

        let src = rowmajor::Owned::from_element(19, 13, 1.0f32);
        let packed = Owned::<f32, 16>::try_from_rowmajor(src.as_view()).unwrap();
        assert_eq!(packed.as_ptr().addr() % ALIGNMENT, 0);

        let bytes = Owned::<u8, 4>::try_new(3, 5).unwrap();
        assert_eq!(bytes.as_ptr().addr() % ALIGNMENT, 0);

        // Types with alignment stricter than 64 bytes preserve their own alignment.
        #[repr(align(128))]
        #[derive(Clone, Default)]
        struct OverAligned(u8);
        let over = Owned::<OverAligned, 4>::try_new(3, 2).unwrap();
        assert_eq!(over.as_ptr().addr() % 128, 0);
        assert_eq!(over[(0, 0)].0, 0);
    }

    #[test]
    fn panic_during_initialization_drops_only_initialized_elements() {
        static LIVE: AtomicUsize = AtomicUsize::new(0);
        static CLONES: AtomicUsize = AtomicUsize::new(0);

        struct Bomb;
        impl Clone for Bomb {
            fn clone(&self) -> Self {
                if CLONES.fetch_add(1, Ordering::Relaxed) == 5 {
                    panic!("boom");
                }
                LIVE.fetch_add(1, Ordering::Relaxed);
                Bomb
            }
        }
        impl Drop for Bomb {
            fn drop(&mut self) {
                LIVE.fetch_sub(1, Ordering::Relaxed);
            }
        }

        LIVE.store(1, Ordering::Relaxed);
        CLONES.store(0, Ordering::Relaxed);
        let result = std::panic::catch_unwind(|| {
            let template = Bomb;
            let _ = Owned::<Bomb, 4, 2>::try_from_element(5, 3, template);
        });
        assert!(result.is_err());
        // The 5 cloned elements and the template itself must all have been dropped cleanly.
        assert_eq!(LIVE.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn test_concurrent_row_mutation() {
        const GROUP: usize = 8;
        const PACK: usize = 2;

        // Under Miri, nrows == GROUP == 8 with 2 threads specifically exercises concurrent
        // mutation of disjoint rows inside the SAME physical block.
        let (nrows, ncols, num_threads) = if cfg!(miri) { (8, 4, 2) } else { (64, 16, 4) };

        let mut mat = Owned::<f32, GROUP, PACK>::try_new(nrows, ncols).unwrap();
        let mut rows: Box<[RowMut<'_, f32, GROUP, PACK>]> = mat.rows_mut().collect();
        let rows_per_thread = nrows / num_threads;

        std::thread::scope(|s| {
            let mut remaining = &mut rows[..];
            for thread_id in 0..num_threads {
                let chunk_len = if thread_id == num_threads - 1 {
                    remaining.len()
                } else {
                    rows_per_thread
                };
                let (chunk, rest) = remaining.split_at_mut(chunk_len);
                remaining = rest;
                let start_row = thread_id * rows_per_thread;

                s.spawn(move || {
                    for (offset, row_view) in chunk.iter_mut().enumerate() {
                        let row = start_row + offset;
                        for col in 0..ncols {
                            let value = (thread_id * 10000 + row * 100 + col) as f32;
                            row_view.set(col, value);
                        }
                    }
                });
            }
        });

        for row in 0..nrows {
            let thread_id = (row / rows_per_thread).min(num_threads - 1);
            for col in 0..ncols {
                let expected = (thread_id * 10000 + row * 100 + col) as f32;
                assert_eq!(mat[(row, col)], expected);
            }
        }
    }

    #[test]
    #[should_panic(expected = "column index 3 out of bounds")]
    fn test_row_index_oob() {
        let mat = Owned::<f32, 4>::try_new(4, 3).unwrap();
        let _ = mat.row(0)[3];
    }

    #[test]
    #[should_panic(expected = "column index 3 out of bounds")]
    fn test_row_mut_index_mut_oob() {
        let mut mat = Owned::<f32, 4>::try_new(4, 3).unwrap();
        mat.row_mut(0)[3] = 1.0;
    }

    #[test]
    #[should_panic(expected = "column index 3 out of bounds")]
    fn test_row_mut_set_oob() {
        let mut mat = Owned::<f32, 4>::try_new(4, 3).unwrap();
        mat.row_mut(0).set(3, 1.0);
    }

    #[test]
    #[should_panic(expected = "row 4 out of bounds")]
    fn test_element_row_oob() {
        let mat = Owned::<f32, 4>::try_new(4, 3).unwrap();
        let _ = mat.element(4, 0);
    }

    #[test]
    #[should_panic(expected = "col 3 out of bounds")]
    fn test_element_col_oob() {
        let mat = Owned::<f32, 4>::try_new(4, 3).unwrap();
        let _ = mat.element(0, 3);
    }

    #[test]
    #[should_panic(expected = "block 1 out of bounds")]
    fn test_block_oob() {
        let mat = Owned::<f32, 4>::try_new(4, 3).unwrap();
        let _ = mat.block(1);
    }

    #[test]
    #[should_panic(expected = "block 1 out of bounds")]
    fn test_block_mut_oob() {
        let mut mat = Owned::<f32, 4>::try_new(4, 3).unwrap();
        let _ = mat.block_mut(1);
    }
}
