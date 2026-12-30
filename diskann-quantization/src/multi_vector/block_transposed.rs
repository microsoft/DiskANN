/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Compatibility wrappers for [`diskann_utils::views::block_transposed`].
//! For new code, use `block_transposed::Owned::try_from_rowmajor` instead of
//! `BlockTransposed::try_from_matrix_view`. Import the `BlockTransposed` and
//! `BlockTransposedMut` traits from `diskann_utils::views::block_transposed`.
//! Use `element` for indexed access and `row.iter().copied()` for by-value iteration.

use diskann_utils::{
    Reborrow,
    strided::Strided,
    views::{
        block_transposed::{self as packed, BlockTransposed as _, BlockTransposedMut as _},
        rowmajor,
    },
};

use super::Overflow;

pub use packed::RowMut;
pub type RowIter<'a, T, const GROUP: usize, const PACK: usize = 1> =
    std::iter::Copied<packed::RowIter<'a, T, GROUP, PACK>>;

#[derive(Debug, Clone, Copy)]
pub struct Row<'a, T, const GROUP: usize, const PACK: usize = 1>(packed::Row<'a, T, GROUP, PACK>);

impl<T: Copy, const GROUP: usize, const PACK: usize> Row<'_, T, GROUP, PACK> {
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn get(&self, col: usize) -> Option<&T> {
        self.0.get(col)
    }

    pub fn iter(&self) -> RowIter<'_, T, GROUP, PACK> {
        self.0.iter().copied()
    }
}

impl<T: Copy, const GROUP: usize, const PACK: usize> std::ops::Index<usize>
    for Row<'_, T, GROUP, PACK>
{
    type Output = T;

    fn index(&self, col: usize) -> &T {
        &self.0[col]
    }
}

#[derive(Debug, Clone)]
pub struct BlockTransposed<T: Copy, const GROUP: usize, const PACK: usize = 1>(
    packed::Owned<T, GROUP, PACK>,
);

#[derive(Debug, Clone, Copy)]
pub struct BlockTransposedRef<'a, T: Copy, const GROUP: usize, const PACK: usize = 1>(
    packed::Ref<'a, T, GROUP, PACK>,
);

pub struct BlockTransposedMut<'a, T: Copy, const GROUP: usize, const PACK: usize = 1>(
    packed::Mut<'a, T, GROUP, PACK>,
);

macro_rules! read_methods {
    ($lifetime:lifetime) => {
        pub fn nrows(&self) -> usize {
            self.0.nrows()
        }
        pub fn ncols(&self) -> usize {
            self.0.ncols()
        }
        pub fn padded_nrows(&self) -> usize {
            self.0.padded_nrows()
        }
        pub fn padded_ncols(&self) -> usize {
            self.0.padded_ncols()
        }
        pub const fn group_size(&self) -> usize {
            GROUP
        }
        pub const fn const_group_size() -> usize {
            GROUP
        }
        pub const fn pack_size(&self) -> usize {
            PACK
        }
        pub fn full_blocks(&self) -> usize {
            self.0.full_blocks()
        }
        pub fn num_blocks(&self) -> usize {
            self.0.num_blocks()
        }
        pub fn remainder(&self) -> usize {
            self.0.remainder()
        }
        pub fn as_ptr(&self) -> *const T {
            self.0.as_ptr()
        }
        /// # Safety
        /// `block` must be less than `self.num_blocks()`.
        pub unsafe fn block_ptr_unchecked(&self, block: usize) -> *const T {
            // SAFETY: The caller guarantees the block is in bounds.
            unsafe { self.0.block_ptr_unchecked(block) }
        }
        /// Returns a copy, panicking on an out-of-bounds logical index.
        pub fn get_element(&self, row: usize, col: usize) -> T {
            *self.0.element(row, col)
        }
        pub fn get_row(&self, row: usize) -> Option<Row<'_, T, GROUP, PACK>> {
            self.0.get_row(row).map(Row)
        }
        pub fn as_slice(&self) -> &$lifetime [T] {
            self.view().into_slice()
        }
        pub fn block(&self, block: usize) -> rowmajor::Ref<$lifetime, T> {
            self.view().into_block(block)
        }
        pub fn remainder_block(&self) -> Option<rowmajor::Ref<$lifetime, T>> {
            self.view().into_remainder_block()
        }
    };
}

macro_rules! mutable_methods {
    () => {
        read_methods!('_);

        fn view(&self) -> packed::Ref<'_, T, GROUP, PACK> {
            self.0.as_view()
        }
        pub fn as_view(&self) -> BlockTransposedRef<'_, T, GROUP, PACK> {
            BlockTransposedRef(self.view())
        }
        pub fn as_mut_slice(&mut self) -> &mut [T] {
            self.0.as_mut_slice()
        }
        pub fn block_mut(&mut self, block: usize) -> rowmajor::Mut<'_, T> {
            self.0.block_mut(block)
        }
        pub fn remainder_block_mut(&mut self) -> Option<rowmajor::Mut<'_, T>> {
            self.0.remainder_block_mut()
        }
        pub fn get_row_mut(&mut self, row: usize) -> Option<RowMut<'_, T, GROUP, PACK>> {
            self.0.get_row_mut(row)
        }
    };
}

impl<'a, T: Copy, const GROUP: usize, const PACK: usize> BlockTransposedRef<'a, T, GROUP, PACK> {
    read_methods!('a);

    pub(crate) fn view(&self) -> packed::Ref<'a, T, GROUP, PACK> {
        self.0
    }
}

impl<T: Copy, const GROUP: usize, const PACK: usize> BlockTransposedMut<'_, T, GROUP, PACK> {
    mutable_methods!();
}

impl<T: Copy, const GROUP: usize, const PACK: usize> BlockTransposed<T, GROUP, PACK> {
    mutable_methods!();

    pub fn as_view_mut(&mut self) -> BlockTransposedMut<'_, T, GROUP, PACK> {
        BlockTransposedMut(self.0.as_view_mut())
    }
}

impl<T: Copy + Default, const GROUP: usize, const PACK: usize> BlockTransposed<T, GROUP, PACK> {
    pub fn try_new(nrows: usize, ncols: usize) -> Result<Self, Overflow> {
        Ok(Self(packed::Owned::try_new(nrows, ncols)?))
    }

    pub fn try_from_strided(v: Strided<'_, T>) -> Result<Self, Overflow> {
        Ok(Self(packed::Owned::try_from_strided(v)?))
    }

    pub fn try_from_matrix_view(v: rowmajor::Ref<'_, T>) -> Result<Self, Overflow> {
        Ok(Self(packed::Owned::try_from_rowmajor(v)?))
    }
}

impl<'a, T: Copy, const GROUP: usize, const PACK: usize> Reborrow<'a>
    for BlockTransposed<T, GROUP, PACK>
{
    type Target = BlockTransposedRef<'a, T, GROUP, PACK>;

    fn reborrow(&'a self) -> Self::Target {
        self.as_view()
    }
}

impl<T: Copy, const GROUP: usize, const PACK: usize> std::ops::Index<(usize, usize)>
    for BlockTransposed<T, GROUP, PACK>
{
    type Output = T;

    fn index(&self, index: (usize, usize)) -> &T {
        &self.0[index]
    }
}
