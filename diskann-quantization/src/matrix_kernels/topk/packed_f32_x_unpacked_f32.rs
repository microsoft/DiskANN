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
use diskann_wide::{Architecture, SIMDFloat, SIMDMask, arch::Scalar};

#[cfg(target_arch = "aarch64")]
use diskann_wide::arch::aarch64::Neon;
#[cfg(target_arch = "x86_64")]
use diskann_wide::arch::x86_64::{V3, V4};

diskann_wide::alias!(f32x4<A> = f32x4);
diskann_wide::alias!(f32x8<A> = f32x8);
diskann_wide::alias!(f32x16<A> = f32x16);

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

impl Scoring<(&[f32], f32)> {
    #[inline(always)]
    fn distances<V, const N: usize>(self, arch: V::Arch, dot: V) -> V
    where
        V: SIMDFloat<Scalar = f32, ConstLanes = diskann_wide::Const<N>>,
        diskann_wide::Const<N>: diskann_wide::SupportedLaneCount,
    {
        match self {
            Self::InnerProduct => V::splat(arch, -1.0) * dot,
            Self::L2((norms, b)) => {
                assert_eq!(norms.len(), N);
                // SAFETY: the checked norm slice covers all N lanes, including padding.
                let a = unsafe { V::load_simd(arch, norms.as_ptr()) };
                (a + V::splat(arch, b)) - V::splat(arch, 2.0) * dot
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Norms<'a> {
    a: &'a [f32],
    b: &'a [f32],
}

impl Scoring<Norms<'_>> {
    fn params<const MR: usize, const NR: usize>(
        self,
        cache: Cache,
        dim: usize,
        width: usize,
    ) -> Option<Params> {
        let norm = if matches!(self, Self::L2(_)) {
            size_of::<f32>()
        } else {
            0
        };
        let codes = dim.checked_mul(size_of::<f32>())?;
        let row = codes
            .checked_add(width.checked_mul(size_of::<Candidate>())?)?
            .checked_add(size_of::<f32>())?
            .checked_add(norm)?;
        Params::try_new(
            cache,
            Bytes::new(MR.checked_mul(row)?),
            Bytes::new(codes.checked_add(norm)?),
            NR,
        )
    }
}

#[expect(
    private_bounds,
    reason = "callers need a backend bound, not the private SIMD selection interface"
)]
pub(crate) trait Kernel<const MR: usize>: SelectionKernel<MR> {}

impl<A: SelectionKernel<MR>, const MR: usize> Kernel<MR> for A {}

trait SelectionKernel<const MR: usize>: ExtraWide<MR> + Architecture {
    fn offer(
        self,
        column: Self::Wide,
        rows: &mut SelectionRows<'_>,
        score: Scoring<(&[f32], f32)>,
        id: u32,
    );
}

/// Subviews retain a whole number of nonempty rows and padding only in cutoffs.
/// Each logical cutoff equals its candidate row's last distance; padded cutoffs stay infinite.
struct SelectionRows<'a> {
    candidates: &'a mut [Candidate],
    cutoffs: &'a mut [f32],
    width: NonZeroUsize,
    valid: usize,
}

impl<'a> SelectionRows<'a> {
    #[expect(
        clippy::expect_used,
        reason = "a nonempty TopK scan has positive width and a representable padded row count"
    )]
    fn new<const MR: usize>(
        mut output: rowmajor::Mut<'a, Candidate>,
        cutoffs: &'a mut [f32],
    ) -> Self {
        const { assert!(MR > 0) };
        let width = NonZeroUsize::new(output.ncols()).expect("nonempty TopK scan");
        let valid = output.nrows();
        let required = valid
            .checked_next_multiple_of(MR)
            .expect("padded row count overflow");
        assert!(
            cutoffs.len() >= required,
            "cutoffs must cover the padded A rows"
        );
        output.as_mut_slice().fill(Candidate::EMPTY);
        cutoffs.fill(f32::INFINITY);
        Self {
            candidates: output.into_mut_slice(),
            cutoffs,
            width,
            valid,
        }
    }

    #[inline(always)]
    fn sub_rows(&mut self, first: usize, padded_rows: usize) -> SelectionRows<'_> {
        let valid = (self.valid - first).min(padded_rows);
        let width = self.width.get();
        SelectionRows {
            candidates: &mut self.candidates[first * width..(first + valid) * width],
            cutoffs: &mut self.cutoffs[first..first + padded_rows],
            width: self.width,
            valid,
        }
    }

    #[inline(always)]
    fn offer_distances<V, const N: usize>(&mut self, arch: V::Arch, distances: V, id: u32)
    where
        V: SIMDFloat<Scalar = f32, ConstLanes = diskann_wide::Const<N>>,
        diskann_wide::Const<N>: diskann_wide::SupportedLaneCount,
        u64: From<<<V::Mask as SIMDMask>::BitMask as SIMDMask>::Underlying>,
    {
        const { assert!(N > 0 && N <= u64::BITS as usize) };
        assert_eq!(self.cutoffs.len(), N);
        // SAFETY: sub_rows provides exactly N initialized cutoffs, including padded lanes.
        let thresholds = unsafe { V::load_simd(arch, self.cutoffs.as_ptr()) };
        let mut mask = u64::from(distances.lt_simd(thresholds).bitmask().to_underlying())
            & (u64::MAX >> (u64::BITS as usize - self.valid));
        if mask == 0 {
            return;
        }
        let distances = distances.to_array();
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            self.insert(lane, Candidate::new(id, distances[lane]));
        }
    }

    #[inline(always)]
    fn insert(&mut self, lane: usize, candidate: Candidate) {
        let width = self.width.get();
        let row = &mut self.candidates[lane * width..(lane + 1) * width];
        self.cutoffs[lane] = insert_sorted(row, candidate, |a, b| a.distance < b.distance).distance;
    }
}

macro_rules! kernel {
    ($arch:ty, $mr:literal, $lanes:literal, $vector:ty) => {
        impl SelectionKernel<$mr> for $arch {
            #[inline(always)]
            fn offer(
                self,
                column: Self::Wide,
                rows: &mut SelectionRows<'_>,
                score: Scoring<(&[f32], f32)>,
                id: u32,
            ) {
                for (group, dot) in column.into_iter().enumerate() {
                    let first = group * $lanes;
                    if first >= rows.valid {
                        break;
                    }
                    let mut group_rows = rows.sub_rows(first, $lanes);
                    let score = score.map(|(a, b)| (&a[first..first + $lanes], b));
                    let distances = score.distances::<$vector, $lanes>(self, dot);
                    group_rows.offer_distances::<$vector, $lanes>(self, distances, id);
                }
            }
        }
    };
}

kernel!(Scalar, 8, 4, f32x4<Scalar>);
#[cfg(target_arch = "x86_64")]
kernel!(V3, 16, 8, f32x8<V3>);
#[cfg(target_arch = "x86_64")]
kernel!(V4, 32, 16, f32x16<V4>);
#[cfg(target_arch = "aarch64")]
kernel!(Neon, 8, 4, f32x4<Neon>);

/// The output is a nonempty-width view of the logical rows in this A panel.
/// L2 norms cover this A panel and the remaining B subview; candidate IDs stay global.
struct Tile<'a, A, const MR: usize> {
    arch: A,
    a: packed::Panel<'a, f32, MR>,
    selection: SelectionRows<'a>,
    score: Scoring<Norms<'a>>,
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
    fn visit(&mut self, b: unpacked::Panel<'_, f32, NR>, start: usize) {
        // SAFETY: compute derives both panels from matrices with the same checked dim.
        let dots = unsafe { dot_tile(self.arch, self.a, b, self.dim) };
        let first_b = self.first_b + start;
        let score = match &mut self.score {
            Scoring::InnerProduct => Scoring::InnerProduct,
            Scoring::L2(norms) => {
                let (b_norms, remaining) = norms
                    .b
                    .split_first_chunk::<NR>()
                    .expect("B norms must cover the current panel");
                norms.b = remaining;
                Scoring::L2((norms.a, b_norms))
            }
        };
        for (j, column) in dots.into_iter().enumerate() {
            self.arch.offer(
                column,
                &mut self.selection,
                score.map(|(a, b)| (a, b[j])),
                (first_b + j) as u32,
            );
        }
    }
}

/// Inner-product scan.
///
/// Both matrices must have positive row counts and a common positive column count.
/// `output` must have one row per A row and positive width; B may have at most
/// `u32::MAX` rows. `MR` and `NR` must be positive.
///
/// # Errors
///
/// Returns [`Overflow`] for unrepresentable working extents, leaving output unchanged.
///
/// # Panics
///
/// Panics if these shape requirements are not met.
pub(crate) fn compute_ip<A: Kernel<MR>, const MR: usize, const NR: usize>(
    arch: A,
    a: BlockTransposedRef<'_, f32, MR>,
    b: rowmajor::Ref<'_, f32>,
    output: rowmajor::Mut<'_, Candidate>,
) -> Result<(), Overflow> {
    compute_with_scoring::<_, MR, NR>(arch, a, b, output, Scoring::InnerProduct)
}

/// Squared-L2 scan over matrices whose row norms and padding are bound at construction.
///
/// Has the same shape requirements, errors and panics as [`compute_ip`].
pub(crate) fn compute_l2<A: Kernel<MR>, const MR: usize, const NR: usize>(
    arch: A,
    a: &WithNorms<BlockTransposed<f32, MR>>,
    b: &WithNorms<rowmajor::Ref<'_, f32>>,
    output: rowmajor::Mut<'_, Candidate>,
) -> Result<(), Overflow> {
    compute_with_scoring::<_, MR, NR>(
        arch,
        a.matrix.as_view(),
        b.matrix,
        output,
        Scoring::L2(Norms {
            a: &a.norms,
            b: &b.norms,
        }),
    )
}

fn compute_with_scoring<A: Kernel<MR>, const MR: usize, const NR: usize>(
    arch: A,
    a: BlockTransposedRef<'_, f32, MR>,
    b: rowmajor::Ref<'_, f32>,
    output: rowmajor::Mut<'_, Candidate>,
    score: Scoring<Norms<'_>>,
) -> Result<(), Overflow> {
    let width = output.ncols();
    let params = score
        .params::<MR, NR>(Cache::detect(), a.ncols(), width)
        .ok_or_else(|| Overflow::for_type::<Candidate>(MR, width))?;
    compute::<_, MR, NR>(arch, a, b, output, score, params);
    Ok(())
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
    score: Scoring<Norms<'_>>,
    params: Params,
) {
    const { assert!(NR != 0) };
    assert_eq!(a.ncols(), b.ncols());
    assert_eq!(a.nrows(), output.nrows());
    assert!(b.nrows() <= u32::MAX as usize);
    let dim = DimK::new(NonZeroUsize::new(a.ncols()).expect("nonempty dimension"));
    let mut cutoffs = vec![0.0; a.padded_nrows()];
    let mut selection = SelectionRows::new::<MR>(output, &mut cutoffs);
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
                        let first_a = a_panel_index.value() * MR;
                        let first_b = b_row_offset.value();
                        let score = score.map(|norms| Norms {
                            a: &norms.a[first_a..first_a + MR],
                            b: &norms.b[first_b..first_b + b.extent().get()],
                        });
                        let mut tile = Tile {
                            arch,
                            a,
                            selection: selection.sub_rows(first_a, MR),
                            score,
                            first_b,
                            dim,
                        };
                        if let Some(tail) = b.visit_panels::<NR>(dim, &mut tile) {
                            tile.first_b += tail.start();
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
    #[should_panic(expected = "cutoffs must cover the padded A rows")]
    fn selection_rows_rejects_unpadded_cutoffs() {
        let mut output = rowmajor::Owned::from_element(5, 2, Candidate::EMPTY);
        let mut cutoffs = [0.0; 5];
        SelectionRows::new::<8>(output.as_view_mut(), &mut cutoffs);
    }

    #[test]
    fn selection_subviews_keep_cutoffs_in_sync_and_ignore_padding() {
        let mut output = rowmajor::Owned::from_element(5, 2, Candidate::new(99, -10.0));
        let mut cutoffs = [0.0; 8];
        {
            let mut rows = SelectionRows::new::<4>(output.as_view_mut(), &mut cutoffs);
            {
                let mut tail = rows.sub_rows(4, 4);
                tail.insert(0, Candidate::new(1, 3.0));
                tail.insert(0, Candidate::new(2, 1.0));
                tail.insert(0, Candidate::new(3, 2.0));
                assert_eq!(
                    tail.cutoffs,
                    &[2.0, f32::INFINITY, f32::INFINITY, f32::INFINITY]
                );
                assert_eq!(
                    tail.candidates,
                    &[Candidate::new(2, 1.0), Candidate::new(3, 2.0)]
                );
            }
            assert!(rows.candidates[..8].iter().all(|c| *c == Candidate::EMPTY));
            let mut first = rows.sub_rows(0, 4);
            first.insert(1, Candidate::new(4, -1.0));
            assert_eq!(first.cutoffs[1], f32::INFINITY);
        }
        assert_eq!(cutoffs[4], 2.0);
        assert!(cutoffs[..4].iter().all(|&x| x == f32::INFINITY));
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

        // SAFETY: Both views have contraction dimension 1.
        unsafe {
            a.visit_panels(dim, |a, _| {
                let mut tile = Tile {
                    arch: Scalar::new(),
                    a,
                    selection: SelectionRows::new::<8>(output.as_view_mut(), &mut cutoffs),
                    score: Scoring::L2(Norms {
                        a: &packed.norms,
                        b: candidates.norms(),
                    }),
                    first_b: 11,
                    dim,
                };
                assert!(b.visit_panels::<1>(dim, &mut tile).is_none());
                assert!(matches!(tile.score, Scoring::L2(Norms { b: [], .. })));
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
        // Under the interpreter retain a partial A panel, B remainders and multiple B blocks.
        let (widths, blocks): (&[usize], &[usize]) = if cfg!(miri) {
            (&[3], &[7])
        } else {
            (&[1, 2, 3, 4, 8, 10, 21], &[1, 5, 6, 7])
        };
        for score in [
            Scoring::InnerProduct,
            Scoring::L2(Norms {
                a: &packed.norms,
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
    fn top_k_working_set_arithmetic_is_checked() {
        let cache = Cache::detect();
        let score = Scoring::InnerProduct;
        assert!(score.params::<32, 6>(cache, 17, 10).is_some());
        assert!(score.params::<1, 1>(cache, usize::MAX, 1).is_none());
        assert!(score.params::<1, 1>(cache, 1, usize::MAX).is_none());
        assert!(
            score
                .params::<1, 1>(cache, isize::MAX as usize / 4, 1)
                .is_none()
        );
    }
}
