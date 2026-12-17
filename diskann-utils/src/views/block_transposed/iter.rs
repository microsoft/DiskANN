/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{marker::PhantomData, ptr::NonNull};

use super::{linear_index, BlockTransposed, BlockTransposedMut, Mut, Ref, Row, RowMut};

//------//
// Rows //
//------//

/// An iterator over logical rows in a block-transposed matrix.
///
/// See [`BlockTransposed::rows`].
#[derive(Debug)]
pub struct Rows<'a, T, const GROUP: usize, const PACK: usize = 1> {
    ptr: NonNull<T>,
    row: usize,
    nrows: usize,
    ncols: usize,
    _lifetime: PhantomData<&'a [T]>,
}

impl<'a, T, const GROUP: usize, const PACK: usize> Rows<'a, T, GROUP, PACK> {
    pub(super) fn new(m: Ref<'a, T, GROUP, PACK>) -> Self {
        let layout = m.layout();
        Self {
            ptr: m.as_nonnull(),
            row: 0,
            nrows: layout.nrows(),
            ncols: layout.ncols(),
            _lifetime: PhantomData,
        }
    }
}

// SAFETY: `Rows<'_, T, ...>` holds a shared borrow over the matrix, so sending it requires
// `T: Sync`.
unsafe impl<T, const GROUP: usize, const PACK: usize> Send for Rows<'_, T, GROUP, PACK> where T: Sync
{}

// SAFETY: Shared access to `Rows<'_, T, ...>` exposes only shared access to `T`.
unsafe impl<T, const GROUP: usize, const PACK: usize> Sync for Rows<'_, T, GROUP, PACK> where T: Sync
{}

impl<'a, T, const GROUP: usize, const PACK: usize> Iterator for Rows<'a, T, GROUP, PACK> {
    type Item = Row<'a, T, GROUP, PACK>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.row >= self.nrows {
            return None;
        }
        let row = self.row;
        self.row += 1;

        let base = if self.ncols == 0 {
            self.ptr
        } else {
            let offset = linear_index::<GROUP, PACK>(row, 0, self.ncols);
            // SAFETY: `row < self.nrows` and `self.ncols > 0`, so `offset` is strictly
            // within the validated matrix span.
            unsafe { self.ptr.add(offset) }
        };

        // SAFETY: `base` points to `(row, 0)` (or is a valid dangling pointer when
        // `ncols == 0`) within the shared borrow of lifetime `'a`.
        Some(unsafe { Row::from_raw_parts(base, self.ncols) })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.nrows - self.row;
        (remaining, Some(remaining))
    }
}

impl<T, const GROUP: usize, const PACK: usize> ExactSizeIterator for Rows<'_, T, GROUP, PACK> {}
impl<T, const GROUP: usize, const PACK: usize> std::iter::FusedIterator
    for Rows<'_, T, GROUP, PACK>
{
}

//---------//
// RowsMut //
//---------//

/// An iterator over mutable logical rows in a block-transposed matrix.
///
/// Distinct logical rows occupy strictly disjoint element positions even within the same
/// physical block, so yielded [`RowMut`] handles may be mutated concurrently.
///
/// See [`BlockTransposedMut::rows_mut`].
#[derive(Debug)]
pub struct RowsMut<'a, T, const GROUP: usize, const PACK: usize = 1> {
    ptr: NonNull<T>,
    row: usize,
    nrows: usize,
    ncols: usize,
    _lifetime: PhantomData<&'a mut [T]>,
}

impl<'a, T, const GROUP: usize, const PACK: usize> RowsMut<'a, T, GROUP, PACK> {
    pub(super) fn new(mut m: Mut<'a, T, GROUP, PACK>) -> Self {
        let layout = m.layout();
        Self {
            ptr: m.as_nonnull_mut(),
            row: 0,
            nrows: layout.nrows(),
            ncols: layout.ncols(),
            _lifetime: PhantomData,
        }
    }
}

// SAFETY: `RowsMut<'_, T, ...>` holds an exclusive borrow over the matrix, so sending it
// requires `T: Send`.
unsafe impl<T, const GROUP: usize, const PACK: usize> Send for RowsMut<'_, T, GROUP, PACK> where
    T: Send
{
}

// SAFETY: Shared access to `RowsMut<'_, T, ...>` exposes only shared access to `T`.
unsafe impl<T, const GROUP: usize, const PACK: usize> Sync for RowsMut<'_, T, GROUP, PACK> where
    T: Sync
{
}

impl<'a, T, const GROUP: usize, const PACK: usize> Iterator for RowsMut<'a, T, GROUP, PACK> {
    type Item = RowMut<'a, T, GROUP, PACK>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.row >= self.nrows {
            return None;
        }
        let row = self.row;
        self.row += 1;

        let base = if self.ncols == 0 {
            self.ptr
        } else {
            let offset = linear_index::<GROUP, PACK>(row, 0, self.ncols);
            // SAFETY: `row < self.nrows` and `self.ncols > 0`, so `offset` is strictly
            // within the validated matrix span. Raw pointer arithmetic avoids creating
            // overlapping `&mut [T]` slices across rows in the same block.
            unsafe { self.ptr.add(offset) }
        };

        // SAFETY: `base` points to `(row, 0)` (or is a valid dangling pointer when
        // `ncols == 0`) with mutable provenance for lifetime `'a`. Each `row` in `0..nrows`
        // is yielded at most once, and distinct rows map to disjoint element offsets.
        Some(unsafe { RowMut::from_raw_parts(base, self.ncols) })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.nrows - self.row;
        (remaining, Some(remaining))
    }
}

impl<T, const GROUP: usize, const PACK: usize> ExactSizeIterator for RowsMut<'_, T, GROUP, PACK> {}
impl<T, const GROUP: usize, const PACK: usize> std::iter::FusedIterator
    for RowsMut<'_, T, GROUP, PACK>
{
}
