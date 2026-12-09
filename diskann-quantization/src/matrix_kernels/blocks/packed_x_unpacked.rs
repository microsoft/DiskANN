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

#[derive(Debug, Clone, Copy)]
pub(in crate::matrix_kernels) struct Params {
    /// The approximate number of A panels that fit in L2.
    pub(in crate::matrix_kernels) a_panels_in_l2: NonZeroUsize,
    /// The approximate number of B rows that fit in L1.
    pub(in crate::matrix_kernels) b_cols_in_l1: NonZeroUsize,
}

impl Params {
    /// Compute cache-blocking parameters.
    ///
    /// `a_panels_in_l2` falls back to `1` when `a_panel` is zero. `b_cols_in_l1`
    /// falls back to `nr.max(1)` when `b_col` is zero or blocking arithmetic
    /// overflows.
    pub(in crate::matrix_kernels) fn new(
        cache: Cache,
        a_panel: Bytes,
        b_col: Bytes,
        nr: usize,
    ) -> Self {
        let nr = value_or_one(nr);
        let a_panel = a_panel.value();
        let a_panels_in_l2 = match NonZeroUsize::new(a_panel) {
            Some(a_panel) => value_or_one(cache.l2().get() / a_panel.get()),
            None => NonZeroUsize::MIN,
        };

        let b_cols_in_l1 = match b_col
            .value()
            .checked_mul(nr.get())
            .and_then(NonZeroUsize::new)
        {
            Some(b_group) => {
                // Keep at least one B panel even when an A panel exhausts the L1 budget.
                let b_budget = cache.l1().get().saturating_sub(a_panel).max(1);
                let groups = b_budget.div_ceil(b_group.get());
                nr.checked_mul(value_or_one(groups)).unwrap_or(nr)
            }
            None => nr,
        };

        Self {
            a_panels_in_l2,
            b_cols_in_l1,
        }
    }
}

/// Visit packed A panels with unpacked B subviews.
///
/// Traverses A subviews, then B subviews, then A panels.
/// Subview sizes are upper bounds; trailing subviews may be smaller.
/// Callback indices are global: an A panel index and a B band offset.
///
/// # Safety
///
/// Both views must have contraction dimension `k`.
#[inline(always)]
pub(in crate::matrix_kernels) unsafe fn visit_a_panels_with_b_subviews<const MR: usize>(
    a: packed::View<'_, f32, MR>,
    b: unpacked::View<'_, f32>,
    a_panels_per_subview: NonZeroUsize,
    b_bands_per_subview: NonZeroUsize,
    k: DimK,
    mut visit: impl FnMut(
        packed::Panel<'_, f32, MR>,
        unpacked::View<'_, f32>,
        packed::PanelIndex,
        unpacked::BandIndex,
    ),
) {
    bounds::check_eq!(a.k(), k, "contraction dimensions do not agree");
    bounds::check_eq!(b.k(), k, "contraction dimensions do not agree");

    // SAFETY: Subviews and panels retain the validated contraction dimension.
    unsafe {
        a.visit_sub_views(
            a_panels_per_subview,
            k,
            #[inline(always)]
            |a_view, a_base| {
                b.visit_sub_views(
                    b_bands_per_subview,
                    k,
                    #[inline(always)]
                    |b_view, b_base| {
                        a_view.visit_panels(
                            k,
                            #[inline(always)]
                            |a_panel, a_offset| visit(a_panel, b_view, a_base + a_offset, b_base),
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
    fn params_preserve_blocking_and_fallback_on_invalid_extents() {
        let cache = Cache::new(
            NonZeroUsize::new(64).unwrap(),
            NonZeroUsize::new(128).unwrap(),
        );
        for (a, a_panels, b_cols) in [(16, 8, 12), (64, 2, 6), (256, 1, 6)] {
            let params = Params::new(cache, Bytes::new(a), Bytes::new(4), 6);
            assert_eq!(params.a_panels_in_l2.get(), a_panels);
            assert_eq!(params.b_cols_in_l1.get(), b_cols);
        }
        for (a, b, nr, expected_a, expected_b) in [
            (0, 4, 6, 1, 18),
            (16, 0, 6, 8, 6),
            (16, 4, 0, 8, 12),
            (usize::MAX, 4, 6, 1, 6),
            (16, usize::MAX, 6, 8, 6),
            (16, isize::MAX as usize, 2, 8, 2),
        ] {
            let params = Params::new(cache, Bytes::new(a), Bytes::new(b), nr);
            assert_eq!(params.a_panels_in_l2.get(), expected_a);
            assert_eq!(params.b_cols_in_l1.get(), expected_b);
        }
        let cache = Cache::new(NonZeroUsize::MAX, NonZeroUsize::MIN);
        let params = Params::new(cache, Bytes::new(1), Bytes::new(1), 4);
        assert_eq!(params.a_panels_in_l2.get(), 1);
        assert_eq!(params.b_cols_in_l1.get(), 4);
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
            visit_a_panels_with_b_subviews(
                a_view,
                b_view,
                NonZeroUsize::new(2).unwrap(),
                NonZeroUsize::new(3).unwrap(),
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
