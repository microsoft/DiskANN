/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::num::NonZeroUsize;

use diskann_utils::views::rowmajor::{self, Matrix};
use diskann_wide::{Architecture, arch::Target1};

use super::IntegerGemm;

/// Upper bound on the number of rows in one epilogue call. A reduction
/// can reserve this many running values without knowing the register layout.
pub const MAX_BLOCK_ROWS: usize = 8;

/// A checked matrix product with borrowed rows and prepared columns.
///
/// Use [`Gemm::from_codes`] for unsigned logical operands. [`Gemm::new`]
/// accepts prepacked mixed-sign bytes. Both use the same block traversal
/// and deliver complete products before any application-specific reduction.
#[derive(Debug, Clone, Copy)]
pub struct Gemm<'a, T = [i8; 4], L = super::gemm::Bytes<'a>> {
    pub(super) rows: rowmajor::Ref<'a, T>,
    pub(super) n: usize,
    pub(super) columns: L,
}

// Instantiate only heights supported by the layout. In particular,
// byte-product epilogues need not support seven or eight rows.
macro_rules! row_height {
    ($count:expr, |$height:ident| $body:block, $($r:literal),+) => {
        match $count {
            $($r => { const $height: usize = $r; $body })+
            _ => unreachable!("unsupported row block height"),
        }
    }
}
pub(crate) use row_height;

// Each layout selects the row count and its column kernel once per run.
pub trait Kernel<A: IntegerGemm, T>: Sized {
    type Acc: Copy;
    type Plan: Copy;

    fn plan(&self, arch: A, rows: rowmajor::Ref<'_, T>) -> (usize, Self::Plan);

    fn block(
        &self,
        arch: A,
        plan: Self::Plan,
        first: usize,
        rows: rowmajor::Ref<'_, T>,
        columns: usize,
        epilogue: &mut impl Epilogue<A, Self::Acc>,
    );
}

impl<'a, T, L> Gemm<'a, T, L> {
    pub(crate) fn bind(rows: rowmajor::Ref<'a, T>, n: usize, columns: L) -> Self {
        Self { rows, n, columns }
    }

    /// Visit each tile once in the caller's architecture scope. An empty
    /// output causes no calls. A zero contraction length yields zero dots.
    #[inline]
    pub fn run<A: IntegerGemm>(&self, arch: A, epilogue: &mut impl Epilogue<A, L::Acc>)
    where
        L: Kernel<A, T>,
    {
        arch.run1_inline(self, epilogue);
    }
}

// Keep the row loop inside the target-feature scope, including the last
// partial block. A padded row could win a maximum against negative scores.
impl<A, T, L, E> Target1<A, (), &mut E> for &Gemm<'_, T, L>
where
    A: IntegerGemm,
    L: Kernel<A, T>,
    E: Epilogue<A, L::Acc>,
{
    #[inline(always)]
    fn run(self, arch: A, epilogue: &mut E) {
        if self.rows.nrows() == 0 || self.n == 0 {
            return;
        }
        let (height, plan) = self.columns.plan(arch, self.rows);
        let Some(height) = NonZeroUsize::new(height) else {
            unreachable!("an integer kernel must visit at least one row");
        };
        assert!(height.get() <= MAX_BLOCK_ROWS);
        // Windows count logical rows even when K is zero.
        let mut first = 0;
        for rows in self.rows.window_iter(height) {
            self.columns
                .block(arch, plan, first, rows, self.n, epilogue);
            epilogue.finish_rows(arch, first, rows.nrows());
            first += rows.nrows();
        }
    }
}

/// Consume complete integer dot products before any store or reduction.
///
/// Each call covers `R` rows and `P` panels. Calls advance across columns
/// before moving to the next group of rows. The caller owns the output state.
pub trait Epilogue<A: IntegerGemm, V = <A as Architecture>::i32x16> {
    /// Consume the tile at the zero-based logical origin `(row, col)`.
    ///
    /// `products[r][p]` holds panel `p` of row `row + r`. All rows are valid.
    /// The public byte layout uses 16 lanes per panel. Lane `i` of panel `p`
    /// is valid if `16 * p + i < valid_cols`. Other layouts use their own
    /// panel width. Exclude padding so it cannot win a reduction.
    fn apply<const R: usize, const P: usize>(
        &mut self,
        arch: A,
        row: usize,
        col: usize,
        valid_cols: usize,
        products: [[V; P]; R],
    );

    /// Finish a reduction across columns and reset its per-row state.
    /// Called once after the last panel of the current row block.
    #[inline(always)]
    fn finish_rows(&mut self, _arch: A, _first: usize, _count: usize) {}
}
