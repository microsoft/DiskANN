/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::ops::Range;

use diskann_utils::views::rowmajor::{self, Matrix};
use diskann_wide::{
    Const, SIMDVector,
    arch::{self, Target},
};
use thiserror::Error;

use super::{
    Columns, Epilogue, Gemm, IntegerGemm, Kernel, LANES, MAX_K, Rows, TILE_PANELS, TILE_ROWS,
    packing, product_tile,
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
    /// Dense codes must occupy one, two, four or eight bits each.
    #[error("unsupported integer code width {0}; expected 1, 2, 4 or 8 bits")]
    UnsupportedBits(usize),
    /// The complete payload must fit within one record.
    #[error("code payload of {bytes} bytes at offset {offset} exceeds row stride {stride}")]
    CodeStride {
        offset: usize,
        bytes: usize,
        stride: usize,
    },
    /// The selected ID does not name an input row.
    #[error("code row {id} is outside a matrix with {rows} rows")]
    InvalidId { id: u32, rows: usize },
    /// The requested operand fits the address space but allocation failed.
    #[error("could not reserve storage for the integer operand")]
    AllocationFailed,
    /// Both operands must have the same logical dimension.
    #[error("row dimension {rows} differs from column dimension {columns}")]
    UnequalDimensions { rows: usize, columns: usize },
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
    signed_panels: bool,
}

/// Column storage for a logical unsigned product.
#[derive(Debug, Clone, Copy)]
pub struct Unsigned<'a> {
    panels: &'a [[u8; 64]],
    bias: Option<&'a [[u32; LANES]]>,
    pair_bound: usize,
    triangular: bool,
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
            columns: Bytes {
                panels,
                signed_panels: false,
            },
        })
    }

    /// Interpret panel bytes as signed values stored with a bias of 128.
    ///
    /// Pack each signed `x` as `(x as u8) ^ 0x80`. Both [`Self::run`] and
    /// [`Self::write`] remove the bias in i32 before the epilogue sees a tile.
    #[must_use]
    pub fn with_signed_panels(mut self) -> Self {
        self.columns.signed_panels = true;
        self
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
                triangular: false,
                output,
            },
        );
        Ok(())
    }
}

/// A product of two sets of logical unsigned codes. Each vector in the
/// right operand contributes a column. Products can exceed i32::MAX.
pub type CodeProduct<'a> = Gemm<'a, [i8; 4], Unsigned<'a>>;

impl<'a> CodeProduct<'a> {
    /// Bind reusable operands. Each side can have its own code width.
    /// The epilogue receives the unsigned dot, not a shifted partial sum.
    ///
    /// # Errors
    ///
    /// Returns an error if the dimensions differ or the output size overflows.
    pub fn from_codes(rows: &'a Rows, columns: &'a Columns) -> Result<Self, GemmError> {
        if rows.dim != columns.dim {
            return Err(GemmError::UnequalDimensions {
                rows: rows.dim,
                columns: columns.dim,
            });
        }
        rows.len
            .checked_mul(columns.len)
            .ok_or(GemmError::ShapeOverflow)?;
        Ok(Self {
            rows: rowmajor::Ref::try_from_data(&rows.codes, rows.len, rows.dim.div_ceil(4))
                .map_err(|_| GemmError::ShapeOverflow)?,
            n: columns.len,
            columns: Unsigned {
                panels: &columns.codes,
                bias: (rows.bits == 8).then_some(&columns.bias),
                // Packing enforces the whole code range. A shifted full
                // byte has magnitude at most 128, including -128.
                pair_bound: 2
                    * if rows.bits == 8 {
                        128
                    } else {
                        (1 << rows.bits) - 1
                    }
                    * ((1 << columns.bits) - 1),
                triangular: false,
            },
        })
    }

    /// Select the backend and write the logical dots in row-major order.
    /// With [`Self::lower_triangle`], leave the strict upper triangle intact.
    ///
    /// # Errors
    ///
    /// Returns [`GemmError::OutputLength`] without writing if the size differs.
    pub fn write_unsigned(&self, output: &mut [u32]) -> Result<(), GemmError> {
        let expected = self.rows.nrows() * self.n;
        if output.len() != expected {
            return Err(GemmError::OutputLength {
                expected,
                actual: output.len(),
            });
        }
        arch::dispatch_no_features(Write(self, output));
        Ok(())
    }

    /// Restrict the product to rows and output columns. The first column
    /// must start a 16-lane result group. Tile coordinates restart at zero.
    ///
    /// # Panics
    ///
    /// Panics on an invalid range or a partially selected first group.
    #[must_use]
    pub fn window(self, rows: Range<usize>, columns: Range<usize>) -> Self {
        assert!(rows.start <= rows.end && rows.end <= self.rows.nrows());
        assert!(columns.start <= columns.end && columns.end <= self.n);
        assert!(columns.start.is_multiple_of(LANES));
        let start = columns.start / LANES;
        let end = columns.end.div_ceil(LANES);
        let bias = self.columns.bias.map(|values| {
            if values.is_empty() {
                values
            } else {
                &values[start..end]
            }
        });
        Self {
            rows: rowmajor::Ref::try_from_data(
                &self.rows.into_slice()
                    [rows.start * self.rows.ncols()..rows.end * self.rows.ncols()],
                rows.len(),
                self.rows.ncols(),
            )
            .unwrap_or_else(|_| unreachable!("a submatrix cannot exceed its parent")),
            n: columns.len(),
            columns: Unsigned {
                panels: &self.columns.panels[start * self.rows.ncols()..end * self.rows.ncols()],
                bias,
                ..self.columns
            },
        }
    }

    /// Omit columns beyond the last diagonal entry in each row block.
    /// The epilogue must still exclude upper-triangle lanes within a tile.
    #[must_use]
    pub fn lower_triangle(mut self) -> Self {
        self.columns.triangular = true;
        self
    }
}

// The architecture token already proves which instructions can run.
// Only V3 needs a range proof before accumulating byte pairs in i16.
pub trait Schedule: diskann_wide::Architecture {
    #[inline(always)]
    fn schedule(
        self,
        _: rowmajor::Ref<'_, [i8; 4]>,
        _: &[[u8; 64]],
        _: Option<usize>,
    ) -> (usize, Plan) {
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
    fn schedule(
        self,
        rows: rowmajor::Ref<'_, [i8; 4]>,
        panels: &[[u8; 64]],
        bound: Option<usize>,
    ) -> (usize, Plan) {
        let delayed = match bound {
            _ if rows.ncols() <= 1 => None,
            Some(bound) => avx2::Delayed::bounded(self, bound),
            None => avx2::Delayed::plan(self, rows.as_slice(), panels),
        };
        (4, Plan { panels: 1, delayed })
    }
}

impl<A: IntegerGemm> Kernel<A, [i8; 4]> for Bytes<'_> {
    type Acc = A::i32x16;
    type Plan = Plan;

    #[inline(always)]
    fn plan(&self, arch: A, rows: rowmajor::Ref<'_, [i8; 4]>) -> (usize, Plan) {
        arch.schedule(rows, self.panels, None)
    }

    #[inline(always)]
    fn block(
        &self,
        arch: A,
        plan: Plan,
        first: usize,
        rows: rowmajor::Ref<'_, [i8; 4]>,
        columns: usize,
        epilogue: &mut impl Epilogue<A>,
    ) {
        self.multiply(arch, plan, first, rows, columns, epilogue);
    }
}

impl<A: IntegerGemm> Kernel<A, [i8; 4]> for Unsigned<'_> {
    type Acc = A::u32x16;
    type Plan = Plan;

    #[inline(always)]
    fn plan(&self, arch: A, rows: rowmajor::Ref<'_, [i8; 4]>) -> (usize, Plan) {
        arch.schedule(rows, self.panels, Some(self.pair_bound))
    }

    #[inline(always)]
    fn block(
        &self,
        arch: A,
        plan: Plan,
        first: usize,
        rows: rowmajor::Ref<'_, [i8; 4]>,
        columns: usize,
        epilogue: &mut impl Epilogue<A, A::u32x16>,
    ) {
        let end = if self.triangular {
            columns.min(first + rows.nrows())
        } else {
            columns
        };
        let mut output = Restore {
            columns: *self,
            stride: rows.ncols(),
            epilogue,
        };
        Bytes {
            panels: self.panels,
            signed_panels: false,
        }
        .multiply(arch, plan, first, rows, end, &mut output);
    }
}

impl Bytes<'_> {
    #[inline(always)]
    fn multiply<A: IntegerGemm>(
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
                // Biased columns add 128 times the row sum to every result lane.
                // At MAX_K both the raw and corrected products fit in i32.
                let bias: Option<[i32; R]> = self.signed_panels.then(|| {
                    std::array::from_fn(|r| {
                        let values = rows.row(r).as_flattened();
                        128 * values.iter().map(|&b| i32::from(b)).sum::<i32>()
                    })
                });
                for col in (0..end).step_by(plan.panels * LANES) {
                    let valid = (end - col).min(plan.panels * LANES);
                    let group = (first, col, valid);
                    match valid.div_ceil(LANES) {
                        1 => self.tile::<_, R, 1>(arch, plan, rows, group, bias, epilogue),
                        2 => self.tile::<_, R, 2>(arch, plan, rows, group, bias, epilogue),
                        3 => self.tile::<_, R, 3>(arch, plan, rows, group, bias, epilogue),
                        _ => {
                            self.tile::<_, R, TILE_PANELS>(arch, plan, rows, group, bias, epilogue)
                        }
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

    #[cfg_attr(not(debug_assertions), inline(always))]
    fn tile<A: IntegerGemm, const R: usize, const P: usize>(
        &self,
        arch: A,
        plan: Plan,
        rows: rowmajor::Ref<'_, [i8; 4]>,
        (first, col, valid): (usize, usize, usize),
        bias: Option<[i32; R]>,
        epilogue: &mut impl Epilogue<A>,
    ) {
        let panels = &self.panels[col / LANES * rows.ncols()..];
        let mut products = plan.product::<A, R, P>(arch, rows.as_slice(), panels, rows.ncols());
        if let Some(bias) = bias {
            for (values, offset) in products.iter_mut().zip(bias) {
                let offset = A::i32x16::splat(arch, offset);
                for value in values {
                    *value = *value - offset;
                }
            }
        }
        epilogue.apply(arch, first, col, valid, products);
    }
}

// Restore in integer space. At MAX_K the true product fits u32 but can
// exceed i32::MAX. Converting the two terms to f32 first loses low bits.
struct Restore<'a, E> {
    columns: Unsigned<'a>,
    stride: usize,
    epilogue: &'a mut E,
}

impl<A: IntegerGemm, E: Epilogue<A, A::u32x16>> Epilogue<A> for Restore<'_, E> {
    #[inline(always)]
    fn apply<const R: usize, const P: usize>(
        &mut self,
        arch: A,
        row: usize,
        col: usize,
        valid: usize,
        products: [[A::i32x16; P]; R],
    ) {
        let mut result = products.map(|values| {
            values.map(|x| A::u32x16::from_array(arch, x.to_array().map(|v| v as u32)))
        });
        if let Some(bias) = self.columns.bias {
            for p in 0..P {
                let index = col / LANES + p;
                // Only a full-byte left operand needs the correction.
                // Narrow right operands do not cache it during packing.
                let offset = if bias.is_empty() {
                    let start = index * self.stride;
                    mixed_bias(arch, &self.columns.panels[start..start + self.stride])
                } else {
                    bias[index]
                };
                for r in &mut result {
                    let lanes = r[p].to_array();
                    r[p] = A::u32x16::from_array(
                        arch,
                        std::array::from_fn(|i| lanes[i].wrapping_add(offset[i])),
                    );
                }
            }
        }
        self.epilogue.apply(arch, row, col, valid, result);
    }
}

// The mixed-width fallback reads the column again. Do not inline
// that K loop into every specialization of the output tile.
#[inline(never)]
fn mixed_bias<A: IntegerGemm>(arch: A, panel: &[[u8; 64]]) -> [u32; LANES] {
    arch.run_inline(|| packing::column_bias(arch, panel))
}

struct Store<'a, T> {
    width: usize,
    triangular: bool,
    output: &'a mut [T],
}

impl<A, V> Epilogue<A, V> for Store<'_, V::Scalar>
where
    A: IntegerGemm,
    V: SIMDVector<Arch = A, ConstLanes = Const<LANES>>,
{
    #[inline(always)]
    fn apply<const R: usize, const P: usize>(
        &mut self,
        _: A,
        row: usize,
        col: usize,
        valid_cols: usize,
        products: [[V; P]; R],
    ) {
        let dst = self.output[row * self.width..].chunks_exact_mut(self.width);
        for (r, (dst, values)) in dst.zip(products).enumerate() {
            let count = if self.triangular {
                valid_cols.min((row + r + 1).saturating_sub(col))
            } else {
                valid_cols
            };
            for (chunk, lanes) in dst[col..][..count].chunks_mut(LANES).zip(values) {
                chunk.copy_from_slice(&lanes.to_array()[..chunk.len()]);
            }
        }
    }
}

struct Write<'a, 'b>(&'a CodeProduct<'b>, &'a mut [u32]);

impl<A: IntegerGemm> Target<A, ()> for Write<'_, '_> {
    fn run(self, arch: A) {
        self.0.run(
            arch,
            &mut Store {
                width: self.0.n,
                triangular: self.0.columns.triangular,
                output: self.1,
            },
        );
    }
}
