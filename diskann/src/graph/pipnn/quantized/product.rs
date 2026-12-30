/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! A row names one vector. Each output group scores 16 columns at once.
//! Keep each operand's corrections in the same order as its packed codes.
//! The order is significant even for symmetric metrics: reversing operands
//! can change the rounding of the recovered distance.

use std::ops::Range;

use diskann_quantization::integer::{self, CodeMatrix, Epilogue, Gemm, IntegerGemm};
use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};
use diskann_wide::SIMDVector;

use super::score::Compensation;
use crate::{
    ANNError, ANNResult,
    graph::pipnn::simd::{LANES, Simd},
};

pub(super) struct Rows<E: Compensation> {
    codes: integer::Rows,
    terms: Vec<E::Row>,
}

impl<E: Compensation> Rows<E> {
    pub(super) fn new() -> Self {
        Self {
            codes: integer::Rows::default(),
            terms: Vec::new(),
        }
    }

    pub(super) fn pack(
        &mut self,
        codes: CodeMatrix<'_>,
        scoring: &E,
        ids: &[u32],
    ) -> ANNResult<()> {
        self.codes.pack(codes, ids).map_err(ANNError::new)?;
        self.terms.clear();
        self.terms.try_reserve(ids.len()).map_err(ANNError::new)?;
        self.terms.extend(ids.iter().map(|&id| scoring.row(id)));
        Ok(())
    }
}

pub(super) struct Panels<E: Compensation> {
    codes: integer::Columns,
    terms: Vec<E::Panel>,
}

impl<E: Compensation> Panels<E> {
    pub(super) fn new() -> Self {
        Self {
            codes: integer::Columns::default(),
            terms: Vec::new(),
        }
    }

    pub(super) fn pack(
        &mut self,
        codes: CodeMatrix<'_>,
        scoring: &E,
        ids: &[u32],
    ) -> ANNResult<()> {
        self.codes.pack(codes, ids).map_err(ANNError::new)?;
        self.terms.clear();
        self.terms
            .try_reserve(ids.len().div_ceil(LANES))
            .map_err(ANNError::new)?;
        self.terms
            .extend(ids.chunks(LANES).map(|panel| scoring.panel(panel)));
        Ok(())
    }
}

/// The kernel ranks only compensated distances. A larger integer product
/// need not mean a closer neighbor when the two points have different scales.
struct Distances<'a, E: Compensation, F> {
    product: &'a Product<'a, E>,
    visit: F,
}

impl<A, E, F> Epilogue<A, A::u32x16> for Distances<'_, E, F>
where
    A: Simd + IntegerGemm,
    E: Compensation,
    F: FnMut(usize, usize, &[A::Vector]),
{
    #[inline(always)]
    fn apply<const R: usize, const P: usize>(
        &mut self,
        arch: A,
        row: usize,
        col: usize,
        _: usize,
        products: [[A::u32x16; P]; R],
    ) {
        self.product
            .compensate(arch, row, col, products, &mut self.visit);
    }
}

/// Gather the two operands together when both sets of IDs are local to a
/// leaf or a candidate list. A split instead shares leader rows across jobs.
pub(super) struct PairBuffers<E: Compensation> {
    rows: Rows<E>,
    panels: Panels<E>,
}

impl<E: Compensation> PairBuffers<E> {
    pub(super) fn new() -> Self {
        Self {
            rows: Rows::new(),
            panels: Panels::new(),
        }
    }

    pub(super) fn pack<'a>(
        &'a mut self,
        codes: CodeMatrix<'_>,
        scoring: &'a E,
        rows: &[u32],
        columns: &[u32],
    ) -> ANNResult<Product<'a, E>> {
        self.rows.pack(codes, scoring, rows)?;
        self.panels.pack(codes, scoring, columns)?;
        Product::new(scoring, &self.rows, &self.panels)
    }
}

/// A score window borrows the same rows and columns for the integer dots
/// and the corrections. Neither operand can be repacked while it is in use.
pub(super) struct Product<'a, E: Compensation> {
    pub(super) gemm: integer::CodeProduct<'a>,
    scoring: &'a E,
    rows: &'a [E::Row],
    panels: &'a [E::Panel],
}

impl<'a, E: Compensation> Product<'a, E> {
    pub(super) fn new(scoring: &'a E, rows: &'a Rows<E>, panels: &'a Panels<E>) -> ANNResult<Self> {
        Ok(Self {
            gemm: Gemm::from_codes(&rows.codes, &panels.codes).map_err(ANNError::new)?,
            scoring,
            rows: &rows.terms,
            panels: &panels.terms,
        })
    }

    pub(super) fn window(&self, rows: Range<usize>, columns: Range<usize>) -> Self {
        let panels = columns.start / LANES..columns.end.div_ceil(LANES);
        Self {
            gemm: self.gemm.window(rows.clone(), columns),
            rows: &self.rows[rows],
            panels: &self.panels[panels],
            scoring: self.scoring,
        }
    }

    pub(super) fn lower_triangle(&self) -> Self {
        Self {
            gemm: self.gemm.lower_triangle(),
            ..*self
        }
    }

    pub(super) fn panel_count(&self) -> usize {
        self.panels.len()
    }

    #[inline(always)]
    pub(super) fn compensate<A: Simd + IntegerGemm, const R: usize, const P: usize>(
        &self,
        arch: A,
        row: usize,
        col: usize,
        products: [[A::u32x16; P]; R],
        mut visit: impl FnMut(usize, usize, &[A::Vector]),
    ) {
        let rows = &self.rows[row..row + R];
        let first = col / LANES;
        // Each panel overwrites every score before the visit. Reuse one
        // array so the compiler need not clear it for each panel or move
        // the compensation to an out-of-line array constructor.
        let mut scores = [A::Vector::splat(arch, 0.0); R];
        for (p, terms) in self.panels[first..first + P].iter().enumerate() {
            let panel = self.scoring.load(arch, terms);
            for i in 0..R {
                scores[i] = self.scoring.score(arch, products[i][p], rows[i], panel);
            }
            // Keep one point per lane. Ranking and pair scoring discard the
            // tail when reading results, not in the tile loop.
            visit(row, first + p, &scores);
        }
    }

    pub(super) fn visit<A: Simd + IntegerGemm>(
        &self,
        arch: A,
        visit: impl FnMut(usize, usize, &[A::Vector]),
    ) {
        self.gemm.run(
            arch,
            &mut Distances {
                product: self,
                visit,
            },
        );
    }

    /// A large candidate set only needs one group of scores at a time.
    pub(super) fn lookup<A: Simd + IntegerGemm>(&self, arch: A, row: usize, col: usize) -> f32 {
        let start = col / LANES * LANES;
        let mut distance = f32::INFINITY;
        self.window(row..row + 1, start..col + 1)
            .visit(arch, |_, _, scores| {
                distance = scores[0].to_array()[col % LANES];
            });
        distance
    }

    /// Return the scored rows with a whole group of lanes at the right edge.
    /// Only the selected columns and triangle contain usable distances.
    pub(super) fn store<'b, A: Simd + IntegerGemm>(
        &self,
        arch: A,
        distances: &'b mut rowmajor::Resizable<f32>,
    ) -> ANNResult<rowmajor::Ref<'b, f32>> {
        let stride = self.panels.len();
        distances.resize(self.rows.len(), stride * LANES)?;
        let groups = distances.as_mut_slice().as_chunks_mut::<LANES>().0;
        // The rounded stride lets every score vector use one complete store.
        // A variable-length copy here spills the other live products.
        self.visit(arch, |row, panel, scores| {
            for (i, scores) in scores.iter().enumerate() {
                groups[(row + i) * stride + panel] = scores.to_array();
            }
        });
        Ok(distances.as_view())
    }
}
