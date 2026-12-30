/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{marker::PhantomData, ptr::NonNull};

use super::{BlockTransposed, BlockTransposedMut, Layout, Mut, Ref, Row, RowMut};

//------//
// Rows //
//------//

/// An iterator over logical rows in a block-transposed matrix.
///
/// See [`BlockTransposed::rows`].
#[derive(Debug)]
pub struct Rows<'a, T, const GROUP: usize, const PACK: usize = 1> {
    view: Ref<'a, T, GROUP, PACK>,
    row: usize,
}

impl<'a, T, const GROUP: usize, const PACK: usize> Rows<'a, T, GROUP, PACK> {
    pub(super) fn new(view: Ref<'a, T, GROUP, PACK>) -> Self {
        Self { view, row: 0 }
    }
}

impl<'a, T, const GROUP: usize, const PACK: usize> Iterator for Rows<'a, T, GROUP, PACK> {
    type Item = Row<'a, T, GROUP, PACK>;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let row = self.view.into_row(self.row)?;
        self.row += 1;
        Some(row)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.view.nrows() - self.row;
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
    layout: Layout<T, GROUP, PACK>,
    _lifetime: PhantomData<&'a mut [T]>,
}

impl<'a, T, const GROUP: usize, const PACK: usize> RowsMut<'a, T, GROUP, PACK> {
    pub(super) fn new(mut m: Mut<'a, T, GROUP, PACK>) -> Self {
        let layout = m.layout();
        Self {
            ptr: m.as_nonnull_mut(),
            row: 0,
            layout,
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
        if self.row >= self.layout.nrows() {
            return None;
        }
        let row = self.row;
        self.row += 1;

        // SAFETY: The iterator owns the exclusive borrow and yields each in-bounds
        // row once. Within a band each row occupies its own PACK consecutive slots.
        // Derive from the original pointer, never an overlapping mutable slice.
        Some(unsafe { RowMut::from_matrix(self.ptr, self.layout, row) })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.layout.nrows() - self.row;
        (remaining, Some(remaining))
    }
}

impl<T, const GROUP: usize, const PACK: usize> ExactSizeIterator for RowsMut<'_, T, GROUP, PACK> {}
impl<T, const GROUP: usize, const PACK: usize> std::iter::FusedIterator
    for RowsMut<'_, T, GROUP, PACK>
{
}
