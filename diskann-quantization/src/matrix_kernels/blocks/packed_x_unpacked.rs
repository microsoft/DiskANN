/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Cache blocking and traversal shared by packed-by-unpacked reductions.

use std::num::NonZeroUsize;

use super::{packed, unpacked};
use crate::matrix_kernels::{
    Cache, bounds,
    num::{Bytes, DimK, value_or_one},
};

/// Blocking parameters for packed-by-unpacked kernels.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Params {
    /// The approximate number of A panels that fit in L2.
    pub(in crate::matrix_kernels) a_panels_in_l2: NonZeroUsize,
    /// The approximate number of B rows that fit in L1.
    pub(in crate::matrix_kernels) b_cols_in_l1: NonZeroUsize,
}

impl Params {
    /// Select blocking based on cache size.
    ///
    /// # Panics
    ///
    /// Panics if panel sizes are zero, exceed `isize::MAX`, or blocking arithmetic overflows.
    #[expect(clippy::expect_used)]
    pub(in crate::matrix_kernels) fn new(
        cache: Cache,
        a_panel: Bytes,
        b_col: Bytes,
        nr: usize,
    ) -> Self {
        Self::try_new(cache, a_panel, b_col, nr).expect("invalid packed x unpacked working set")
    }

    /// Return `None` for zero panel sizes, oversized extents, or blocking overflow.
    pub(in crate::matrix_kernels) fn try_new(
        cache: Cache,
        a_panel: Bytes,
        b_col: Bytes,
        nr: usize,
    ) -> Option<Self> {
        let a_panel = NonZeroUsize::new(a_panel.value())?.get();
        let b_group = NonZeroUsize::new(nr.checked_mul(b_col.value())?)?.get();
        if a_panel > isize::MAX as usize || b_group > isize::MAX as usize {
            return None;
        }

        let a_panels_in_l2 = value_or_one(cache.l2().get() / a_panel);

        // Keep at least one B panel even when an A panel exhausts the L1 budget.
        let b_budget = cache.l1().get().saturating_sub(a_panel).max(1);
        let b_cols_in_l1 = value_or_one(nr.checked_mul(b_budget.div_ceil(b_group))?);

        Some(Self {
            a_panels_in_l2,
            b_cols_in_l1,
        })
    }
}

/// Global A-panel index, not an A-row offset.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::matrix_kernels) struct PanelIndex(usize);

impl PanelIndex {
    pub(in crate::matrix_kernels) fn value(self) -> usize {
        self.0
    }
}

/// Global row offset in B.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::matrix_kernels) struct RowIndex(usize);

impl RowIndex {
    pub(in crate::matrix_kernels) fn value(self) -> usize {
        self.0
    }
}

/// Visit cache subviews and A panels without binding a reduction output.
///
/// # Safety
///
/// Both views must have contraction dimension `k`.
#[inline(always)]
pub(in crate::matrix_kernels) unsafe fn visit_tiles<const MR: usize>(
    a: packed::View<'_, f32, MR>,
    b: unpacked::View<'_, f32>,
    params: Params,
    k: DimK,
    mut visit: impl FnMut(packed::Panel<'_, f32, MR>, unpacked::View<'_, f32>, PanelIndex, RowIndex),
) {
    bounds::check_eq!(a.k(), k, "contraction dimensions do not agree");
    bounds::check_eq!(b.k(), k, "contraction dimensions do not agree");

    // SAFETY: Subviews and panels retain the validated contraction dimension.
    unsafe {
        a.visit_sub_views(
            params.a_panels_in_l2,
            k,
            #[inline(always)]
            |a_view, a_base| {
                b.visit_sub_views(
                    params.b_cols_in_l1,
                    k,
                    #[inline(always)]
                    |b_view, b_base| {
                        a_view.visit_panels(
                            k,
                            #[inline(always)]
                            |a_panel, a_offset| {
                                visit(
                                    a_panel,
                                    b_view,
                                    PanelIndex(a_base + a_offset),
                                    RowIndex(b_base),
                                )
                            },
                        );
                    },
                );
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multi_vector::BlockTransposed;
    use diskann_utils::views::rowmajor::{self, Matrix};

    #[test]
    fn checked_params_preserve_blocking_and_reject_invalid_extents() {
        let cache = Cache::new(
            NonZeroUsize::new(64).unwrap(),
            NonZeroUsize::new(128).unwrap(),
        );
        for (a, a_panels, b_cols) in [(16, 8, 12), (64, 2, 6), (256, 1, 6)] {
            let params = Params::try_new(cache, Bytes::new(a), Bytes::new(4), 6).unwrap();
            assert_eq!(params.a_panels_in_l2.get(), a_panels);
            assert_eq!(params.b_cols_in_l1.get(), b_cols);
        }
        for (a, b, nr) in [
            (0, 4, 6),
            (16, 0, 6),
            (16, 4, 0),
            (usize::MAX, 4, 6),
            (16, usize::MAX, 6),
            (16, isize::MAX as usize, 2),
        ] {
            assert!(Params::try_new(cache, Bytes::new(a), Bytes::new(b), nr).is_none());
        }
        let cache = Cache::new(NonZeroUsize::MAX, NonZeroUsize::MIN);
        assert!(Params::try_new(cache, Bytes::new(1), Bytes::new(1), 4).is_none());
    }

    #[test]
    fn traversal_reports_global_panel_and_row_indices_across_cache_tails() {
        let a = BlockTransposed::<f32, 4>::try_new(17, 3).unwrap();
        let b = rowmajor::Owned::from_fn(7, 3, |pos| (pos.row * 3 + pos.col) as f32);
        let a_view = packed::View::from_block_transposed(a.as_view()).unwrap();
        let b_view = unpacked::View::from_matrix_view(b.as_view()).unwrap();
        let k = DimK::new(NonZeroUsize::new(3).unwrap());
        let mut visited = Vec::new();
        // SAFETY: Both views have contraction dimension 3.
        unsafe {
            visit_tiles(
                a_view,
                b_view,
                Params {
                    a_panels_in_l2: NonZeroUsize::new(2).unwrap(),
                    b_cols_in_l1: NonZeroUsize::new(3).unwrap(),
                },
                k,
                |panel, rows, panel_index, row_index| {
                    bounds::check_eq!(panel.k(), k);
                    let first = row_index.value();
                    let count = rows.extent().get();
                    assert_eq!(count, (7 - first).min(3));
                    // SAFETY: The visited B subview retains contraction dimension 3.
                    assert_eq!(
                        rows.as_std_slice(k),
                        &b.as_slice()[first * 3..(first + count) * 3]
                    );
                    visited.push((panel_index.value(), first));
                },
            );
        }
        let expected: Vec<_> = (0..5)
            .step_by(2)
            .flat_map(|base| {
                (0..7)
                    .step_by(3)
                    .flat_map(move |row| (base..(base + 2).min(5)).map(move |panel| (panel, row)))
            })
            .collect();
        assert_eq!(visited, expected);
    }
}
