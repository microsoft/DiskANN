/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::num::NonZeroUsize;

use crate::matrix_kernels::{
    Cache,
    num::{Bytes, value_or_one},
};

pub(crate) mod packed;
pub(crate) mod unpacked;

/// Cache-blocking parameters shared by packed-by-unpacked kernels.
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
