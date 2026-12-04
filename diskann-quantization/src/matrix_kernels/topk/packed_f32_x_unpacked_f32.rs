/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Contiguous cutoffs permit SIMD rejection without reading strided candidate rows.

use std::num::NonZeroUsize;

use diskann_utils::{
    slice::insert_sorted,
    views::rowmajor::{self, Matrix, MatrixMut},
};
use diskann_vector::{Norm, norm::FastL2NormSquared};
use diskann_wide::{Architecture, LoHi, SIMDVector, SplitJoin, arch::Scalar};

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use diskann_wide::{SIMDMask, SIMDPartialOrd};

use crate::{
    matrix_kernels::{
        Cache,
        blocks::{
            packed,
            packed_x_unpacked::{Params, visit_a_panels_with_b_subviews},
            unpacked,
        },
        num::{Bytes, DimK},
        packed_f32_x_unpacked_f32::{ExtraWide, dot_tile},
    },
    multi_vector::{BlockTransposed, BlockTransposedRef, Candidate, Overflow},
};

/// Immutable matrix storage and squared row norms prepared from the same input.
/// Packed storage includes one norm for every physical row, with zero padding.
/// Zero-dimensional matrices need no norm storage and never enter a nonempty scan.
#[derive(Debug)]
pub(crate) struct WithNorms<M> {
    matrix: M,
    norms: Vec<f32>,
}

impl<'a> WithNorms<rowmajor::Ref<'a, f32>> {
    pub(crate) fn new(matrix: rowmajor::Ref<'a, f32>) -> Self {
        Self {
            matrix,
            norms: squared_norms(matrix, matrix.nrows()),
        }
    }

    pub(crate) fn matrix(&self) -> rowmajor::Ref<'a, f32> {
        self.matrix
    }

    pub(crate) fn norms(&self) -> &[f32] {
        &self.norms
    }
}

impl<const MR: usize> WithNorms<BlockTransposed<f32, MR>> {
    pub(crate) fn try_pack(matrix: rowmajor::Ref<'_, f32>) -> Result<Self, Overflow> {
        let packed = BlockTransposed::try_from_matrix_view(matrix)?;
        let norms = squared_norms(matrix, packed.padded_nrows());
        Ok(Self {
            matrix: packed,
            norms,
        })
    }
}

fn squared_norms(matrix: rowmajor::Ref<'_, f32>, padded_rows: usize) -> Vec<f32> {
    assert!(padded_rows >= matrix.nrows());
    if matrix.ncols() == 0 {
        return Vec::new();
    }
    let mut norms = Vec::with_capacity(padded_rows);
    norms.extend(matrix.rows().map(|r| FastL2NormSquared.evaluate(r)));
    norms.resize(padded_rows, 0.0);
    norms
}

#[derive(Clone, Copy, Debug)]
enum Scoring<N> {
    InnerProduct,
    L2(N),
}

impl<N> Scoring<N> {
    #[inline(always)]
    fn map<M>(self, f: impl FnOnce(N) -> M) -> Scoring<M> {
        match self {
            Self::InnerProduct => Scoring::InnerProduct,
            Self::L2(norms) => Scoring::L2(f(norms)),
        }
    }
}

impl<const MR: usize> Scoring<(&[f32; MR], f32)> {
    #[inline(always)]
    fn distances<A: TopKWide<MR>>(self, arch: A, dot: A::Wide) -> A::Wide {
        match self {
            Self::InnerProduct => A::mul_splat(dot, arch.splat(-1.0)),
            Self::L2((norms, b)) => {
                let a = arch.load_array(norms);
                A::sub(
                    A::add_splat(a, arch.splat(b)),
                    A::mul_splat(dot, arch.splat(2.0)),
                )
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Norms<'a, const MR: usize> {
    a: &'a [[f32; MR]],
    b: &'a [f32],
}

impl<const MR: usize> Scoring<Norms<'_, MR>> {
    fn params<const NR: usize>(self, cache: Cache, dim: usize, width: usize) -> Params {
        let norm = if matches!(self, Self::L2(_)) {
            size_of::<f32>()
        } else {
            0
        };
        let codes = dim.saturating_mul(size_of::<f32>());
        let row = codes
            .saturating_add(width.saturating_mul(size_of::<Candidate>()))
            .saturating_add(size_of::<f32>())
            .saturating_add(norm);
        Params::new(
            cache,
            Bytes::new(MR.saturating_mul(row)),
            Bytes::new(codes.saturating_add(norm)),
            NR,
        )
    }
}

#[derive(Debug)]
struct Ones(u64);

impl Ones {
    #[inline(always)]
    fn from_bits(bits: u64, valid: usize) -> Self {
        debug_assert!(valid <= u64::BITS as usize);
        let active = if valid == 0 {
            0
        } else {
            u64::MAX >> (u64::BITS as usize - valid)
        };
        Self(bits & active)
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.0 == 0
    }
}

impl Iterator for Ones {
    type Item = usize;

    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        if self.0 == 0 {
            None
        } else {
            let next = self.0.trailing_zeros() as usize;
            self.0 &= self.0 - 1;
            Some(next)
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
fn mask_bits<M>(mask: M) -> u64
where
    M: SIMDMask,
    u64: From<<M::BitMask as SIMDMask>::Underlying>,
{
    u64::from(mask.bitmask().to_underlying())
}

/// TopK-specific wide vector operations layered over shared [`ExtraWide`].
trait TopKWide<const ELEMENTS: usize>: ExtraWide<ELEMENTS> {
    fn add_splat(a: Self::Wide, b: Self::Splat) -> Self::Wide;
    fn mul_splat(a: Self::Wide, b: Self::Splat) -> Self::Wide;
    fn sub(lhs: Self::Wide, rhs: Self::Wide) -> Self::Wide;
    fn lt_mask(lhs: Self::Wide, rhs: Self::Wide) -> u64;
    fn to_array(value: Self::Wide) -> [f32; ELEMENTS];
}

impl TopKWide<8> for Scalar {
    #[inline(always)]
    fn add_splat(a: Self::Wide, b: Self::Splat) -> Self::Wide {
        core::array::from_fn(|i| a[i] + b)
    }

    #[inline(always)]
    fn mul_splat(a: Self::Wide, b: Self::Splat) -> Self::Wide {
        core::array::from_fn(|i| a[i] * b)
    }

    #[inline(always)]
    fn sub(lhs: Self::Wide, rhs: Self::Wide) -> Self::Wide {
        core::array::from_fn(|i| lhs[i] - rhs[i])
    }

    #[inline(always)]
    fn lt_mask(lhs: Self::Wide, rhs: Self::Wide) -> u64 {
        let mut mask = 0u8;
        for (g, (l, r)) in lhs.into_iter().zip(rhs).enumerate() {
            for (i, (a, b)) in l.to_array().into_iter().zip(r.to_array()).enumerate() {
                mask |= u8::from(a < b) << (g * 4 + i);
            }
        }
        u64::from(mask)
    }

    #[inline(always)]
    fn to_array(value: Self::Wide) -> [f32; 8] {
        SplitJoin::join(LoHi::new(value[0].to_array(), value[1].to_array()))
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_64 {
    use super::*;

    use diskann_wide::arch::x86_64::{V3, V4};

    impl TopKWide<16> for V3 {
        #[inline(always)]
        fn add_splat(a: Self::Wide, b: Self::Splat) -> Self::Wide {
            core::array::from_fn(|i| a[i] + b)
        }

        #[inline(always)]
        fn mul_splat(a: Self::Wide, b: Self::Splat) -> Self::Wide {
            core::array::from_fn(|i| a[i] * b)
        }

        #[inline(always)]
        fn sub(lhs: Self::Wide, rhs: Self::Wide) -> Self::Wide {
            core::array::from_fn(|i| lhs[i] - rhs[i])
        }

        #[inline(always)]
        fn lt_mask(lhs: Self::Wide, rhs: Self::Wide) -> u64 {
            mask_bits(lhs[0].lt_simd(rhs[0])) | (mask_bits(lhs[1].lt_simd(rhs[1])) << 8)
        }

        #[inline(always)]
        fn to_array(value: Self::Wide) -> [f32; 16] {
            SplitJoin::join(LoHi::new(value[0].to_array(), value[1].to_array()))
        }
    }

    impl TopKWide<32> for V4 {
        #[inline(always)]
        fn add_splat(a: Self::Wide, b: Self::Splat) -> Self::Wide {
            core::array::from_fn(|i| a[i] + b)
        }

        #[inline(always)]
        fn mul_splat(a: Self::Wide, b: Self::Splat) -> Self::Wide {
            core::array::from_fn(|i| a[i] * b)
        }

        #[inline(always)]
        fn sub(lhs: Self::Wide, rhs: Self::Wide) -> Self::Wide {
            core::array::from_fn(|i| lhs[i] - rhs[i])
        }

        #[inline(always)]
        fn lt_mask(lhs: Self::Wide, rhs: Self::Wide) -> u64 {
            mask_bits(lhs[0].lt_simd(rhs[0])) | (mask_bits(lhs[1].lt_simd(rhs[1])) << 16)
        }

        #[inline(always)]
        fn to_array(value: Self::Wide) -> [f32; 32] {
            SplitJoin::join(LoHi::new(value[0].to_array(), value[1].to_array()))
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod aarch64 {
    use super::*;

    use diskann_wide::arch::aarch64::Neon;

    impl TopKWide<8> for Neon {
        #[inline(always)]
        fn add_splat(a: Self::Wide, b: Self::Splat) -> Self::Wide {
            core::array::from_fn(|i| a[i] + b)
        }

        #[inline(always)]
        fn mul_splat(a: Self::Wide, b: Self::Splat) -> Self::Wide {
            core::array::from_fn(|i| a[i] * b)
        }

        #[inline(always)]
        fn sub(lhs: Self::Wide, rhs: Self::Wide) -> Self::Wide {
            core::array::from_fn(|i| lhs[i] - rhs[i])
        }

        #[inline(always)]
        fn lt_mask(lhs: Self::Wide, rhs: Self::Wide) -> u64 {
            mask_bits(lhs[0].lt_simd(rhs[0])) | (mask_bits(lhs[1].lt_simd(rhs[1])) << 4)
        }

        #[inline(always)]
        fn to_array(value: Self::Wide) -> [f32; 8] {
            SplitJoin::join(LoHi::new(value[0].to_array(), value[1].to_array()))
        }
    }
}

#[expect(
    private_bounds,
    reason = "callers need a backend bound, not the private SIMD interface"
)]
pub(crate) trait Kernel<const MR: usize>: TopKWide<MR> + Architecture {}

impl<A: TopKWide<MR> + Architecture, const MR: usize> Kernel<MR> for A {}

/// Panel-aligned candidate rows paired with their padded cutoffs.
struct SelectionPanels<'a, const MR: usize> {
    candidates: rowmajor::Mut<'a, Candidate>,
    cutoffs: Vec<[f32; MR]>,
}

impl<'a, const MR: usize> SelectionPanels<'a, MR> {
    fn new(mut candidates: rowmajor::Mut<'a, Candidate>, panels: usize) -> Self {
        const { assert!(MR > 0 && MR <= u64::BITS as usize) };
        assert_eq!(candidates.nrows().div_ceil(MR), panels);
        candidates.as_mut_slice().fill(Candidate::EMPTY);
        Self {
            candidates,
            cutoffs: vec![[f32::INFINITY; MR]; panels],
        }
    }

    #[inline(always)]
    #[expect(
        clippy::expect_used,
        reason = "panel index comes from the packed view that matches candidates.nrows()"
    )]
    fn panel_mut(&mut self, panel: packed::PanelIndex) -> SelectionGroup<'_, MR> {
        let index = panel.value();
        let first = index * MR;
        let end = (first + MR).min(self.candidates.nrows());
        SelectionGroup {
            candidates: self
                .candidates
                .subview_mut(first..end)
                .expect("panel rows in bounds"),
            cutoffs: &mut self.cutoffs[index],
        }
    }
}

/// Logical candidate rows (`<= MR`) paired with their static-length cutoffs.
/// Each logical cutoff equals its candidate row's last distance; padded cutoffs stay infinite.
struct SelectionGroup<'a, const MR: usize> {
    candidates: rowmajor::Mut<'a, Candidate>,
    cutoffs: &'a mut [f32; MR],
}

impl<'a, const MR: usize> SelectionGroup<'a, MR> {
    #[inline(always)]
    fn offer_distances<A: TopKWide<MR>>(&mut self, arch: A, distances: A::Wide, id: u32) {
        const { assert!(MR > 0 && MR <= u64::BITS as usize) };
        let valid = self.candidates.nrows();
        if valid == 0 {
            return;
        }
        let thresholds = arch.load_array(self.cutoffs);
        let mask = Ones::from_bits(A::lt_mask(distances, thresholds), valid);
        if mask.is_empty() {
            return;
        }
        let distances = A::to_array(distances);
        for lane in mask {
            self.insert(lane, Candidate::new(id, distances[lane]));
        }
    }

    #[inline]
    fn insert(&mut self, lane: usize, candidate: Candidate) {
        let row = self.candidates.row_mut(lane);
        insert_sorted(row, candidate, |a, b| a.distance < b.distance);
        if let Some(last) = row.last() {
            self.cutoffs[lane] = last.distance;
        }
    }
}

/// The output is a nonempty-width view of the logical rows in this A panel.
/// L2 norms cover this A panel and the remaining B subview; candidate IDs stay global.
struct Tile<'a, A, const MR: usize> {
    arch: A,
    a: packed::Panel<'a, f32, MR>,
    selection: SelectionGroup<'a, MR>,
    score: Scoring<(&'a [f32; MR], &'a [f32])>,
    first_b: usize,
    dim: DimK,
}

impl<A: Kernel<MR>, const MR: usize, const NR: usize> unpacked::PanelVisitor<f32, NR>
    for &mut Tile<'_, A, MR>
{
    #[inline(always)]
    #[expect(
        clippy::expect_used,
        reason = "B norms cover every remaining panel in the subview"
    )]
    fn visit(&mut self, b: unpacked::Panel<'_, f32, NR>, start: unpacked::BandIndex) {
        // SAFETY: compute derives both panels from matrices with the same checked dim.
        let dots = unsafe { dot_tile(self.arch, self.a, b, self.dim) };
        let first_b = self.first_b + start.value();
        let score = match &mut self.score {
            Scoring::InnerProduct => Scoring::InnerProduct,
            Scoring::L2((a_norms, b_remaining)) => {
                let (b_norms, remaining) = b_remaining
                    .split_first_chunk::<NR>()
                    .expect("B norms must cover the current panel");
                *b_remaining = remaining;
                Scoring::L2((*a_norms, b_norms))
            }
        };
        for (j, column) in dots.into_iter().enumerate() {
            let distances = score.map(|(a, b)| (a, b[j])).distances(self.arch, column);
            self.selection
                .offer_distances(self.arch, distances, (first_b + j) as u32);
        }
    }
}

/// Inner-product scan.
///
/// Both matrices must have positive row counts and a common positive column count.
/// `output` must have one row per A row and positive width; B may have at most
/// `u32::MAX` rows. `MR` and `NR` must be positive.
///
/// # Panics
///
/// Panics if these shape requirements are not met.
pub(crate) fn compute_ip<A: Kernel<MR>, const MR: usize, const NR: usize>(
    arch: A,
    a: BlockTransposedRef<'_, f32, MR>,
    b: rowmajor::Ref<'_, f32>,
    output: rowmajor::Mut<'_, Candidate>,
) {
    compute_with_scoring::<_, MR, NR>(arch, a, b, output, Scoring::InnerProduct);
}

/// Squared-L2 scan over matrices whose row norms and padding are bound at construction.
///
/// Has the same shape requirements and panics as [`compute_ip`].
pub(crate) fn compute_l2<A: Kernel<MR>, const MR: usize, const NR: usize>(
    arch: A,
    a: &WithNorms<BlockTransposed<f32, MR>>,
    b: &WithNorms<rowmajor::Ref<'_, f32>>,
    output: rowmajor::Mut<'_, Candidate>,
) {
    let (a_norms, remainder) = a.norms.as_chunks::<MR>();
    debug_assert!(remainder.is_empty());
    compute_with_scoring::<_, MR, NR>(
        arch,
        a.matrix.as_view(),
        b.matrix,
        output,
        Scoring::L2(Norms {
            a: a_norms,
            b: &b.norms,
        }),
    );
}

fn compute_with_scoring<A: Kernel<MR>, const MR: usize, const NR: usize>(
    arch: A,
    a: BlockTransposedRef<'_, f32, MR>,
    b: rowmajor::Ref<'_, f32>,
    output: rowmajor::Mut<'_, Candidate>,
    score: Scoring<Norms<'_, MR>>,
) {
    let params = score.params::<NR>(Cache::detect(), a.ncols(), output.ncols());
    compute::<_, MR, NR>(arch, a, b, output, score, params);
}

#[expect(
    clippy::expect_used,
    reason = "nonempty checked matrices and in-bounds panel ranges"
)]
fn compute<A: Kernel<MR>, const MR: usize, const NR: usize>(
    arch: A,
    a: BlockTransposedRef<'_, f32, MR>,
    b: rowmajor::Ref<'_, f32>,
    output: rowmajor::Mut<'_, Candidate>,
    score: Scoring<Norms<'_, MR>>,
    params: Params,
) {
    const { assert!(MR > 0 && NR != 0) };
    assert_eq!(a.ncols(), b.ncols());
    assert_eq!(a.nrows(), output.nrows());
    assert!(output.ncols() > 0);
    assert!(b.nrows() <= u32::MAX as usize);
    let dim = DimK::new(NonZeroUsize::new(a.ncols()).expect("nonempty dimension"));
    let mut selection = SelectionPanels::<MR>::new(output, a.num_blocks());
    let a = packed::View::from_block_transposed(a).expect("nonempty query");
    let b = unpacked::View::from_matrix_view(b).expect("nonempty documents");

    arch.run(
        #[inline(always)]
        || {
            // SAFETY: dim is the common contraction dimension of a and b. All visited
            // subviews (including the remainder) preserve it. Only logical rows reach selection.
            unsafe {
                visit_a_panels_with_b_subviews(
                    a,
                    b,
                    params.a_panels_in_l2,
                    params.b_cols_in_l1,
                    dim,
                    #[inline(always)]
                    |a, b, a_panel_index, b_row_offset| {
                        let first_b = b_row_offset.value();
                        let score = score.map(|norms| {
                            (
                                &norms.a[a_panel_index.value()],
                                &norms.b[first_b..first_b + b.extent().get()],
                            )
                        });
                        let mut tile = Tile {
                            arch,
                            a,
                            selection: selection.panel_mut(a_panel_index),
                            score,
                            first_b,
                            dim,
                        };
                        if let Some(tail) = b.visit_panels::<NR>(dim, &mut tile) {
                            tile.first_b += tail.start().value();
                            let complete =
                                tail.into_view().visit_panels::<1>(dim, &mut tile).is_none();
                            debug_assert!(complete);
                        }
                    },
                );
            }
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::multi_vector::BlockTransposed;
    use diskann_wide::arch::Scalar;

    #[test]
    fn selection_panels_keep_cutoffs_in_sync_and_ignore_padding() {
        let mut output = rowmajor::Owned::from_element(5, 2, Candidate::new(99, -10.0));
        let mut panels = SelectionPanels::<4>::new(output.as_view_mut(), 2);
        {
            let mut tail = panels.panel_mut(packed::PanelIndex::new(1));
            tail.insert(0, Candidate::new(1, 3.0));
            tail.insert(0, Candidate::new(2, 1.0));
            tail.insert(0, Candidate::new(3, 2.0));
            assert_eq!(
                tail.cutoffs,
                &[2.0, f32::INFINITY, f32::INFINITY, f32::INFINITY]
            );
            assert_eq!(
                tail.candidates.row(0),
                &[Candidate::new(2, 1.0), Candidate::new(3, 2.0)]
            );
        }
        assert!(
            panels
                .candidates
                .as_slice()
                .iter()
                .take(8)
                .all(|c| *c == Candidate::EMPTY)
        );
        {
            let mut first = panels.panel_mut(packed::PanelIndex::new(0));
            first.insert(1, Candidate::new(4, -1.0));
            assert_eq!(first.cutoffs[1], f32::INFINITY);
        }
        assert_eq!(panels.cutoffs[1][0], 2.0);
        assert!(panels.cutoffs[0].iter().all(|&x| x == f32::INFINITY));
    }

    #[test]
    fn l2_tile_uses_local_norms_and_global_ids() {
        let queries = rowmajor::Ref::row_vector(&[4.0f32]);
        let documents = rowmajor::Owned::from_fn(5, 1, |pos| [0.0f32, 2.0, 5.0, 7.0, 9.0][pos.row]);
        let packed = WithNorms::<BlockTransposed<f32, 8>>::try_pack(queries).unwrap();
        let candidates = WithNorms::new(documents.as_view());
        let a = packed::View::from_block_transposed(packed.matrix.as_view()).unwrap();
        let b = unpacked::View::from_matrix_view(documents.as_view()).unwrap();
        let dim = DimK::new(NonZeroUsize::new(1).unwrap());
        let mut output = rowmajor::Owned::from_element(1, 5, Candidate::EMPTY);
        let mut cutoffs = [f32::INFINITY; 8];
        let (a_norms, rem) = packed.norms.as_chunks::<8>();
        assert!(rem.is_empty());

        // SAFETY: Both views have contraction dimension 1.
        unsafe {
            a.visit_panels(dim, |a, _| {
                let mut tile = Tile {
                    arch: Scalar::new(),
                    a,
                    selection: SelectionGroup {
                        candidates: output.as_view_mut(),
                        cutoffs: &mut cutoffs,
                    },
                    score: Scoring::L2((&a_norms[0], candidates.norms())),
                    first_b: 11,
                    dim,
                };
                assert!(b.visit_panels::<1>(dim, &mut tile).is_none());
                assert!(matches!(tile.score, Scoring::L2((_, []))));
            });
        }

        assert_eq!(
            output.row(0),
            &[
                Candidate::new(13, 1.0),
                Candidate::new(12, 4.0),
                Candidate::new(14, 9.0),
                Candidate::new(11, 16.0),
                Candidate::new(15, 25.0),
            ]
        );
    }

    fn check_blocks<A: Kernel<MR>, const MR: usize, const NR: usize>(arch: A) {
        let rows = 2 * MR + 1;
        let dim = if cfg!(miri) { 2 } else { 17 };
        let count = 19;
        let q = rowmajor::Owned::from_fn(rows, dim, |pos| 18.0 + pos.row as f32 / 32.0);
        let d = rowmajor::Owned::from_fn(count, dim, |pos| pos.row as f32);
        let packed = WithNorms::<BlockTransposed<f32, MR>>::try_pack(q.as_view()).unwrap();
        let candidates = WithNorms::new(d.as_view());
        let (a_norms, rem) = packed.norms.as_chunks::<MR>();
        assert!(rem.is_empty());
        // Under the interpreter retain a partial A panel, B remainders and multiple B blocks.
        let (widths, blocks): (&[usize], &[usize]) = if cfg!(miri) {
            (&[3], &[7])
        } else {
            (&[1, 2, 3, 4, 8, 10, 21], &[1, 5, 6, 7])
        };
        for score in [
            Scoring::InnerProduct,
            Scoring::L2(Norms {
                a: a_norms,
                b: candidates.norms(),
            }),
        ] {
            for &width in widths {
                for &b_block in blocks {
                    let mut out = rowmajor::Owned::from_element(rows, width, Candidate::EMPTY);
                    compute::<_, MR, NR>(
                        arch,
                        packed.matrix.as_view(),
                        d.as_view(),
                        out.as_view_mut(),
                        score,
                        Params {
                            a_panels_in_l2: NonZeroUsize::new(1).unwrap(),
                            b_cols_in_l1: NonZeroUsize::new(b_block).unwrap(),
                        },
                    );
                    for (i, row) in out.rows().enumerate() {
                        let x = f64::from(q.row(i)[0]);
                        let mut expected: Vec<_> = (0..count)
                            .map(|j| {
                                let y = j as f64;
                                let dist = match score {
                                    Scoring::InnerProduct => -(dim as f64 * x * y),
                                    Scoring::L2(_) => dim as f64 * (x - y).powi(2),
                                };
                                Candidate::new(j as u32, dist as f32)
                            })
                            .collect();
                        expected.sort_by(|a, b| a.distance.total_cmp(&b.distance));
                        expected.resize(width, Candidate::EMPTY);
                        assert_eq!(row, expected);
                    }
                }
            }
        }
    }

    #[test]
    fn top_k_accumulates_across_cache_blocks_with_global_ids() {
        check_blocks::<_, 8, 2>(Scalar::new());
        // A non-production width exercises multi-column remainders independently of ISA.
        check_blocks::<_, 8, 4>(Scalar::new());
        #[cfg(target_arch = "x86_64")]
        {
            if let Some(arch) = diskann_wide::arch::x86_64::V3::new_checked() {
                check_blocks::<_, 16, 6>(arch);
            }
            if let Some(arch) = diskann_wide::arch::x86_64::V4::new_checked() {
                check_blocks::<_, 32, 6>(arch);
            }
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(arch) = diskann_wide::arch::aarch64::Neon::new_checked() {
            check_blocks::<_, 8, 6>(arch);
        }
    }

    #[test]
    fn l2_preparation_binds_norms_to_rows_and_pads_partial_panels() {
        let queries = rowmajor::Owned::from_fn(9, 2, |pos| (pos.row + pos.col) as f32);
        let packed = WithNorms::<BlockTransposed<f32, 8>>::try_pack(queries.as_view()).unwrap();
        let unpacked = WithNorms::new(queries.as_view());
        assert_eq!(packed.matrix.nrows(), queries.nrows());
        assert_eq!(packed.norms.len(), packed.matrix.padded_nrows());
        assert_eq!(&packed.norms[..9], unpacked.norms());
        assert!(packed.norms[9..].iter().all(|&x| x == 0.0));
        for (row, &norm) in queries.rows().zip(unpacked.norms()) {
            assert_eq!(norm, row.iter().map(|x| x * x).sum::<f32>());
        }
    }

    #[test]
    fn top_k_working_set_params_fall_back_on_overflow() {
        let cache = Cache::detect();
        let score: Scoring<Norms<'_, 1>> = Scoring::InnerProduct;
        let normal = Scoring::<Norms<'_, 32>>::InnerProduct.params::<6>(cache, 17, 10);
        assert!(normal.a_panels_in_l2.get() >= 1);
        assert!(normal.b_cols_in_l1.get() >= 6);
        for (dim, width) in [
            (usize::MAX, 1),
            (1, usize::MAX),
            (isize::MAX as usize / 4, 1),
        ] {
            let fallback = score.params::<1>(cache, dim, width);
            assert_eq!(fallback.a_panels_in_l2.get(), 1);
            assert_eq!(fallback.b_cols_in_l1.get(), 1);
        }
    }
}
