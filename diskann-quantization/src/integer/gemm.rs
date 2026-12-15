/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_utils::views::rowmajor::{self, Matrix};
use diskann_wide::{SIMDVector, arch};
use thiserror::Error;

use super::{
    Epilogue, Gemm, IntegerGemm, Kernel, LANES, MAX_K, TILE_PANELS, TILE_ROWS, product_tile,
};

/// A shape, padding, or output error in a prepared integer product.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum GemmError {
    /// The contraction could exceed the accumulator range.
    #[error("K = {0} exceeds the maximum of {MAX_K}")]
    DimensionTooLarge(usize),
    /// An operand or result size is not representable.
    #[error("integer matrix size overflows usize")]
    ShapeOverflow,
    /// The rows must contain exactly one padded stride per logical row.
    #[error("expected {expected} row quads, got {actual}")]
    RowLength { expected: usize, actual: usize },
    /// Even the last panel must cover all sixteen columns.
    #[error("expected {expected} panel quads, got {actual}")]
    PanelLength { expected: usize, actual: usize },
    /// A nonzero row byte beyond K can affect a valid product.
    #[error("nonzero padding in row {0}")]
    RowPadding(usize),
    /// The dense output must contain exactly M times N elements.
    #[error("expected {expected} output elements, got {actual}")]
    OutputLength { expected: usize, actual: usize },
}

#[cfg(target_arch = "x86_64")]
mod avx2;

#[derive(Clone, Copy)]
pub struct Plan {
    panels: usize,
    #[cfg(target_arch = "x86_64")]
    delayed: Option<avx2::Delayed>,
}

impl Plan {
    const DEFAULT: Self = Self {
        panels: TILE_PANELS,
        #[cfg(target_arch = "x86_64")]
        delayed: None,
    };

    #[inline(always)]
    fn product<A: IntegerGemm, const R: usize, const P: usize>(
        self,
        arch: A,
        rows: &[[i8; 4]],
        panels: &[[u8; 64]],
        quads: usize,
    ) -> [[A::i32x16; P]; R] {
        #[cfg(target_arch = "x86_64")]
        if P == 1
            && R <= 4
            && let Some(delay) = self.delayed
        {
            return delay
                .tile::<R>(rows, panels, quads)
                .map(|v| [A::i32x16::from_array(arch, v.to_array()); P]);
        }
        product_tile::<A, R, P>(arch, rows, panels, quads)
    }
}

/// Physical mixed-sign operands supplied by the low-level constructor.
#[derive(Debug, Clone, Copy)]
pub struct Bytes<'a> {
    panels: &'a [[u8; 64]],
}

impl<'a> Gemm<'a> {
    /// Check the shape and padding of signed rows and unsigned panels.
    ///
    /// Use the layout of [`product_tile`] with `k.div_ceil(4)` quads per row
    /// and per panel. Supply exactly `m` rows and `n.div_ceil(16)` panels.
    /// The rows must have zeros after logical K. Thus the panel padding can
    /// have any value. Unused columns still need readable storage.
    ///
    /// # Errors
    ///
    /// Returns [`GemmError`] if K exceeds [`MAX_K`], a size overflows, a slice
    /// length differs from its padded extent, or a row has nonzero padding.
    pub fn new(
        m: usize,
        n: usize,
        k: usize,
        rows: &'a [[i8; 4]],
        panels: &'a [[u8; 64]],
    ) -> Result<Self, GemmError> {
        if k > MAX_K {
            return Err(GemmError::DimensionTooLarge(k));
        }
        let quads = k.div_ceil(4);
        let row_len = m.checked_mul(quads).ok_or(GemmError::ShapeOverflow)?;
        let panel_len = n
            .div_ceil(LANES)
            .checked_mul(quads)
            .ok_or(GemmError::ShapeOverflow)?;
        m.checked_mul(n).ok_or(GemmError::ShapeOverflow)?;
        if rows.len() != row_len {
            return Err(GemmError::RowLength {
                expected: row_len,
                actual: rows.len(),
            });
        }
        if panels.len() != panel_len {
            return Err(GemmError::PanelLength {
                expected: panel_len,
                actual: panels.len(),
            });
        }
        let tail = k % 4;
        if tail != 0 {
            for (r, row) in rows.chunks_exact(quads).enumerate() {
                if row[quads - 1][tail..].iter().any(|&x| x != 0) {
                    return Err(GemmError::RowPadding(r));
                }
            }
        }
        Ok(Self {
            rows: rowmajor::Ref::try_from_data(rows, m, quads)
                .map_err(|_| GemmError::ShapeOverflow)?,
            n,
            columns: Bytes { panels },
        })
    }

    /// Overwrite a dense row-major M × N matrix with exact dot products.
    ///
    /// # Errors
    ///
    /// Returns [`GemmError::OutputLength`] without writing if the size differs.
    pub fn write<A: IntegerGemm>(&self, arch: A, output: &mut [i32]) -> Result<(), GemmError> {
        let expected = self.rows.nrows() * self.n;
        if output.len() != expected {
            return Err(GemmError::OutputLength {
                expected,
                actual: output.len(),
            });
        }
        self.run(
            arch,
            &mut Store {
                width: self.n,
                output,
            },
        );
        Ok(())
    }
}

// The architecture token already proves which instructions can run.
// Only V3 needs a range proof before accumulating byte pairs in i16.
pub trait Schedule: diskann_wide::Architecture {
    #[inline(always)]
    fn schedule(self, _: rowmajor::Ref<'_, [i8; 4]>, _: &[[u8; 64]]) -> (usize, Plan) {
        (TILE_ROWS, Plan::DEFAULT)
    }
}

impl Schedule for arch::Scalar {}
#[cfg(target_arch = "aarch64")]
impl Schedule for arch::aarch64::Neon {}
#[cfg(target_arch = "x86_64")]
impl Schedule for arch::x86_64::V4 {}
#[cfg(target_arch = "x86_64")]
impl Schedule for arch::x86_64::V3 {
    #[inline(always)]
    fn schedule(self, rows: rowmajor::Ref<'_, [i8; 4]>, panels: &[[u8; 64]]) -> (usize, Plan) {
        let delayed = if rows.ncols() <= 1 {
            None
        } else {
            avx2::Delayed::plan(self, rows.as_slice(), panels)
        };
        (4, Plan { panels: 1, delayed })
    }
}

impl<A: IntegerGemm> Kernel<A, [i8; 4]> for Bytes<'_> {
    type Acc = A::i32x16;
    type Plan = Plan;

    #[inline(always)]
    fn plan(&self, arch: A, rows: rowmajor::Ref<'_, [i8; 4]>) -> (usize, Plan) {
        arch.schedule(rows, self.panels)
    }

    #[inline(always)]
    fn block(
        &self,
        arch: A,
        plan: Plan,
        first: usize,
        rows: rowmajor::Ref<'_, [i8; 4]>,
        end: usize,
        epilogue: &mut impl Epilogue<A>,
    ) {
        super::row_height!(
            rows.nrows(),
            |R| {
                for col in (0..end).step_by(plan.panels * LANES) {
                    let valid = (end - col).min(plan.panels * LANES);
                    let group = (first, col, valid);
                    match valid.div_ceil(LANES) {
                        1 => self.tile::<_, R, 1>(arch, plan, rows, group, epilogue),
                        2 => self.tile::<_, R, 2>(arch, plan, rows, group, epilogue),
                        3 => self.tile::<_, R, 3>(arch, plan, rows, group, epilogue),
                        _ => self.tile::<_, R, TILE_PANELS>(arch, plan, rows, group, epilogue),
                    }
                }
            },
            1,
            2,
            3,
            4,
            5,
            6
        );
    }
}

impl Bytes<'_> {
    #[cfg_attr(not(debug_assertions), inline(always))]
    fn tile<A: IntegerGemm, const R: usize, const P: usize>(
        &self,
        arch: A,
        plan: Plan,
        rows: rowmajor::Ref<'_, [i8; 4]>,
        (first, col, valid): (usize, usize, usize),
        epilogue: &mut impl Epilogue<A>,
    ) {
        let panels = &self.panels[col / LANES * rows.ncols()..];
        let products = plan.product::<A, R, P>(arch, rows.as_slice(), panels, rows.ncols());
        epilogue.apply(arch, first, col, valid, products);
    }
}

struct Store<'a> {
    width: usize,
    output: &'a mut [i32],
}

impl<A: IntegerGemm> Epilogue<A> for Store<'_> {
    #[inline(always)]
    fn apply<const R: usize, const P: usize>(
        &mut self,
        _: A,
        row: usize,
        col: usize,
        valid_cols: usize,
        products: [[A::i32x16; P]; R],
    ) {
        let dst = self.output[row * self.width..].chunks_exact_mut(self.width);
        for (dst, values) in dst.zip(products) {
            for (chunk, lanes) in dst[col..][..valid_cols].chunks_mut(LANES).zip(values) {
                chunk.copy_from_slice(&lanes.to_array()[..chunk.len()]);
            }
        }
    }
}
