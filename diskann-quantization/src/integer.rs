/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Exact integer matrix products with a caller-defined reduction.
//!
//! Gather logical vectors from a [`CodeMatrix`] into reusable [`Rows`] and
//! [`Columns`]. [`Gemm::from_codes`] multiplies the two selections without
//! exposing their physical layout. Its epilogue receives unsigned products.
//!
//! ```
//! use diskann_quantization::integer::{CodeMatrix, Columns, Gemm, Rows};
//! use diskann_utils::views::rowmajor;
//!
//! // Three vectors. Each byte holds two unsigned codes, low field first.
//! let input = rowmajor::Ref::column_vector(&[0x21, 0x43, 0x65]);
//! let data = CodeMatrix::new(input, 0, 2, 4)?;
//! let mut rows = Rows::default();
//! let mut columns = Columns::default();
//! rows.pack(data, &[0])?;
//! columns.pack(data, &[2, 1])?;
//! let mut output = [0; 2];
//! Gemm::from_codes(&rows, &columns)?.write_unsigned(&mut output)?;
//! assert_eq!(output, [17, 11]);
//! # Ok::<(), diskann_quantization::integer::GemmError>(())
//! ```
//!
//! # Prepacked byte operands
//!
//! [`Gemm::new`] multiplies signed rows by unsigned columns in groups of 16 (panels). A quad
//! holds four consecutive coordinates of the contraction dimension K. Store
//! all quads of a row together. In a panel, store one quad of each column
//! before the next quad. Each panel thus occupies `K.div_ceil(4)` 64-byte groups.
//!
//! Use [`Gemm::write`] for dense output or [`Gemm::run`] to consume SIMD tiles
//! with a caller-defined [`Epilogue`]. Use [`product_tile`] inside a specialized
//! traversal that already owns its architecture's target-feature scope.
//!
//! ```
//! use diskann_quantization::integer::Gemm;
//! use diskann_wide::arch::Scalar;
//!
//! // Two rows, two columns, K = 3. The fourth coordinate is padding.
//! let rows = [[1, -2, 3, 0], [0, 1, 0, 0]];
//! let mut panels = [[0_u8; 64]];
//! panels[0][..8].copy_from_slice(&[2, 3, 4, 0, 5, 6, 7, 0]);
//! let product: Gemm<'_> = Gemm::new(2, 2, 3, &rows, &panels)?;
//! let mut out = [0; 4];
//! product.write(Scalar::new(), &mut out)?;
//! assert_eq!(out, [8, 14, 3, 6]);
//! # Ok::<(), diskann_quantization::integer::GemmError>(())
//! ```

use crate::matrix_kernels::contraction;
use diskann_utils::views::rowmajor;

mod driver;
mod gemm;
mod packing;
#[doc(inline)]
pub use driver::{Epilogue, Gemm, MAX_BLOCK_ROWS};
pub(crate) use driver::{Kernel, row_height};
#[doc(inline)]
pub use gemm::{CodeProduct, GemmError};
#[doc(inline)]
pub use packing::{CodeMatrix, CodeMatrixBase, Columns, OwnedCodeMatrix, Rows};

#[cfg(test)]
mod codes_tests;
#[cfg(test)]
mod tests;

/// Maximum physical contraction length. Even `65_536 * 255 * 128` fits in i32.
pub const MAX_K: usize = 65_536;
const _: () = assert!(MAX_K as u64 * 255 * 128 <= i32::MAX as u64);
const _: () = assert!(MAX_K as u64 * 255 * 255 <= u32::MAX as u64);

// A full tile has 24 accumulators. V4 can keep four panels and one row
// broadcast live with them. The same sizes cover the smaller row and panel tails.
const TILE_ROWS: usize = 6;
const TILE_PANELS: usize = 4;
const LANES: usize = 16;

/// Architectures that support the full range of mixed-sign byte products.
///
/// A token from `diskann_wide` establishes the CPU features for the operation.
pub trait IntegerGemm: diskann_wide::Architecture + gemm::Schedule {}

impl<A: gemm::Schedule> IntegerGemm for A {}

/// Compute a tile of exact, unreduced i32 dot products.
///
/// `R` must be 1 through 6 and `P` must be 1 through 4 at compile time.
/// Result `[r][p]` holds 16 columns. Lane `l` sums the products of
/// `rows[r * quads + q][d]` and `panels[p * quads + q][4 * l + d]`
/// over all quads `q` and offsets `d` in `0..4`. Extra groups are ignored.
///
/// The full i8 and u8 ranges are valid. No bias or correction is applied.
/// All `4 * quads` coordinates participate. Zero-pad the last quad for a
/// shorter logical K. Zero quads give zero products. The caller must exclude
/// unused columns before ranking or reducing a partial panel.
///
/// # Panics
///
/// Panics if `quads > 16_384`, `rows.len() < R * quads`, or
/// `panels.len() < P * quads`.
#[inline(always)]
pub fn product_tile<A: IntegerGemm, const R: usize, const P: usize>(
    arch: A,
    rows: &[[i8; 4]],
    panels: &[[u8; 64]],
    quads: usize,
) -> [[A::i32x16; P]; R] {
    const {
        assert!(R > 0 && R <= TILE_ROWS, "a tile must have 1 through 6 rows");
        assert!(
            P > 0 && P <= TILE_PANELS,
            "a tile must have 1 through 4 panels"
        );
    }
    assert!(
        quads <= MAX_K / 4,
        "too many quads: {quads} (maximum 16384)"
    );
    assert!(
        rows.len() >= R * quads,
        "expected {R} rows of {quads} quads, got {} quads",
        rows.len()
    );
    assert!(
        panels.len() >= P * quads,
        "expected {P} panels of {quads} quads, got {} quads",
        panels.len()
    );
    let Ok(rows) = rowmajor::Ref::try_from_data(rows[..R * quads].as_flattened(), R, 4 * quads)
    else {
        unreachable!("the checked row prefix contains R complete rows");
    };
    let Ok(panels) = rowmajor::Ref::try_from_data(&panels[..P * quads], P, quads) else {
        unreachable!("the checked column prefix contains P complete panels");
    };
    contraction::byte_tile::<A, R, P>(arch, rows, panels)
}
