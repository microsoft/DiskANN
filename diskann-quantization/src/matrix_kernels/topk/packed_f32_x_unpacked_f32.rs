/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Exhaustive TopK selection over a packed `A` candidate matrix (`block_transposed::Owned<f32, MR>`)
//! and an unpacked `B` query matrix (`rowmajor::Ref<f32>`), without materializing the score
//! matrix. For each query row `i` in `B`, output row `i` holds the `output.ncols()`
//! nearest candidates, closest first. IDs are row indices into `A`.
//! See [`TopKKernel::compute_top_k`](crate::multi_vector::TopKKernel::compute_top_k)
//! for the handling of ties, non-finite distances, and unfilled slots.
//!
//! Blocking mimics a GEMM-style traversal without contraction-dimension (`k`) blocking:
//!
//! * Partition `A` (candidates) into sub-views sized to roughly fit in L2 alongside optional
//!   candidate half-norms (`0.5 * ||a||²`).
//! * Partition `B` (queries) into sub-views sized to fit in L1 alongside one `A` panel and
//!   the active query output rows, initializing each output sub-view lazily on the first `A`
//!   sub-view.
//! * For each `(A panel, B sub-view)` pair, [`PanelKernel`] streams `NR`-wide `B` panels (and
//!   one narrower trailing panel) through a [`MicroKernel`] built on [`dot_tile`]. Each
//!   `MR`-lane vector holds `MR` candidate scores for one query: `-a·b` for inner product, or
//!   `0.5 * ||a||² - a·b` for squared L2 (using half-norms bound in [`WithNorms`]).
//! * Each query's current cutoff (`row.last().distance`) is broadcast across all `MR` lanes for
//!   SIMD rejection; only tiles with at least one beating lane enter the cold [`insert_tile`]
//!   path to update the hitting queries' sorted [`TopKCandidate`] rows.
//! * On the final `A` sub-view, squared L2 finalizes each L1-resident query row by computing
//!   `||b||²` once and transforming the `k` selected scores via `2 * s + ||b||²`.
//!
//! [`Driver`] validates matrix shapes and implements [`driver::Drive`] to execute the scan.

use std::num::NonZeroUsize;

use diskann_utils::{
    slice::insert_sorted,
    views::{
        block_transposed::{self, BlockTransposed},
        rowmajor::{self, Matrix, MatrixMut},
    },
};
use diskann_vector::{Norm, norm::FastL2NormSquared};
use diskann_wide::{Architecture, arch::Target};

use crate::{
    matrix_kernels::{
        Cache, blocking,
        blocks::{packed, unpacked},
        bounds, driver,
        microkernel::packed_x_unpacked::{TopKWide, dot_tile},
        num::{Bytes, DimK},
    },
    multi_vector::TopKCandidate,
};

/// Immutable matrix storage and half squared row norms (`0.5 * ||a||²`) prepared from the
/// same input. Packed storage includes one entry for every physical row, with zero padding.
#[derive(Debug)]
pub(crate) struct WithNorms<M> {
    matrix: M,
    half_norms: Vec<f32>,
}

impl WithNorms<rowmajor::Owned<f32>> {
    pub(crate) fn from_owned(matrix: rowmajor::Owned<f32>) -> Self {
        let half_norms = half_squared_norms(matrix.as_view(), matrix.nrows());
        Self { matrix, half_norms }
    }

    pub(crate) fn matrix(&self) -> rowmajor::Ref<'_, f32> {
        self.matrix.as_view()
    }

    pub(crate) fn half_norms(&self) -> &[f32] {
        &self.half_norms
    }
}

impl<const MR: usize> WithNorms<block_transposed::Owned<f32, MR>> {
    pub(crate) fn try_pack(
        matrix: rowmajor::Ref<'_, f32>,
    ) -> Result<Self, block_transposed::LayoutError> {
        let packed = block_transposed::Owned::try_from_rowmajor(matrix)?;
        let half_norms = half_squared_norms(matrix, packed.padded_nrows());
        Ok(Self {
            matrix: packed,
            half_norms,
        })
    }
}

fn half_squared_norms(matrix: rowmajor::Ref<'_, f32>, padded_rows: usize) -> Vec<f32> {
    assert!(padded_rows >= matrix.nrows());
    let mut norms = Vec::with_capacity(padded_rows);
    norms.extend(matrix.rows().map(|r| 0.5 * FastL2NormSquared.evaluate(r)));
    norms.resize(padded_rows, 0.0);
    norms
}

#[derive(Clone, Copy, Debug)]
enum Scoring<N> {
    InnerProduct,
    L2(N),
}

impl<const MR: usize> Scoring<&[[f32; MR]]> {
    fn params<const NR: usize>(
        self,
        cache: Cache,
        dim: usize,
        width: usize,
    ) -> blocking::PackedUnpacked {
        let norm = if matches!(self, Self::L2(_)) {
            size_of::<f32>()
        } else {
            0
        };
        let codes = dim.saturating_mul(size_of::<f32>());
        let a_row = codes.saturating_add(norm);
        let b_row = codes.saturating_add(width.saturating_mul(size_of::<TopKCandidate>()));
        blocking::PackedUnpacked::new(
            cache,
            Bytes::new(MR.saturating_mul(a_row)),
            Bytes::new(b_row),
            NR,
        )
    }
}

/// One packed A (candidate) panel together with its logical row range and optional L2 half-norms.
#[derive(Clone, Copy)]
struct CandidatePanel<'a, const MR: usize> {
    panel: packed::Panel<'a, f32, MR>,
    half_norms: Option<&'a [f32; MR]>,
    first: usize,
    active_mask: u64,
}

impl<'a, const MR: usize> CandidatePanel<'a, MR> {
    #[inline(always)]
    fn new(
        panel: packed::Panel<'a, f32, MR>,
        half_norms: Option<&'a [f32; MR]>,
        first: usize,
        valid: usize,
    ) -> Self {
        debug_assert!(valid > 0 && valid <= MR && MR <= u64::BITS as usize);
        let active_mask = u64::MAX >> (u64::BITS as usize - valid);
        Self {
            panel,
            half_norms,
            first,
            active_mask,
        }
    }
}

#[derive(Debug)]
struct Ones(u64);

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

#[inline(always)]
fn insert_masked<const MR: usize>(
    row: &mut [TopKCandidate],
    mask: Ones,
    distances: &[f32; MR],
    first_a: usize,
) {
    let Some(last_idx) = row.len().checked_sub(1) else {
        return;
    };
    let mut cutoff = row[last_idx].distance;
    for lane in mask {
        let distance = distances[lane];
        if distance < cutoff {
            insert_sorted(
                row,
                TopKCandidate::new((first_a + lane) as u32, distance),
                |a, b| a.distance < b.distance,
            );
            cutoff = row[last_idx].distance;
        }
    }
}

#[cold]
#[inline(never)]
fn insert_tile<const MR: usize>(
    mut output: rowmajor::Mut<'_, TopKCandidate>,
    masks: &[u64],
    distances: &[[f32; MR]],
    first_a: usize,
) {
    for (row, (&mask, dist)) in output.rows_mut().zip(masks.iter().zip(distances)) {
        if mask != 0 {
            insert_masked(row, Ones(mask), dist, first_a);
        }
    }
}

#[inline(always)]
fn offer_tile<A: TopKWide<MR>, const MR: usize, const NR: usize>(
    arch: A,
    mut output: rowmajor::Mut<'_, TopKCandidate>,
    distances: [A::Wide; NR],
    first_a: usize,
    active_mask: u64,
) {
    let mut any = 0u64;
    for (row, &dist) in output.rows().zip(&distances) {
        let cutoff = row.last().map_or(f32::INFINITY, |c| c.distance);
        any |= A::lt_splat_mask(dist, arch.splat(cutoff));
    }
    if (any & active_mask) != 0 {
        let mut masks = [0u64; NR];
        let mut table = [[0.0f32; MR]; NR];
        for ((row, &dist), (mask_dst, dist_dst)) in output
            .rows()
            .zip(&distances)
            .zip(masks.iter_mut().zip(&mut table))
        {
            let cutoff = row.last().map_or(f32::INFINITY, |c| c.distance);
            let bits = A::lt_splat_mask(dist, arch.splat(cutoff)) & active_mask;
            *mask_dst = bits;
            if bits != 0 {
                *dist_dst = A::to_array(dist);
            }
        }
        insert_tile(output.as_view_mut(), &masks, &table, first_a);
    }
}

//-------------//
// PanelKernel //
//-------------//

/// Selects candidates from one packed A (candidate) panel against one B (query) sub-view.
///
/// `output` covers the queries in `b`.
///
/// # Class Invariants
///
/// `a.panel.k()` and `b.k()` are equal to `k`.
struct PanelKernel<'a, A, const MR: usize, const NR: usize> {
    arch: A,
    a: CandidatePanel<'a, MR>,
    b: unpacked::View<'a, f32>,
    output: rowmajor::Mut<'a, TopKCandidate>,
    k: DimK,
}

impl<'a, A, const MR: usize, const NR: usize> PanelKernel<'a, A, MR, NR> {
    /// # Safety
    ///
    /// Bounds `a.panel.k()` and `b.k()` must both be equal to `k`.
    unsafe fn new(
        arch: A,
        a: CandidatePanel<'a, MR>,
        b: unpacked::View<'a, f32>,
        output: rowmajor::Mut<'a, TopKCandidate>,
        k: DimK,
    ) -> Self {
        bounds::check_eq!(a.panel.k(), k);
        bounds::check_eq!(b.k(), k);
        Self {
            arch,
            a,
            b,
            output,
            k,
        }
    }
}

// A `&mut PanelKernel` visitor (rather than a closure) is more reliably inlined, so the
// micro-kernel inherits the target features enabled by `Architecture::run`.
impl<A, const MR: usize, const NR: usize, const N: usize> unpacked::PanelVisitor<f32, N>
    for &mut PanelKernel<'_, A, MR, NR>
where
    A: TopKWide<MR> + Architecture,
{
    #[inline(always)]
    #[expect(
        clippy::expect_used,
        reason = "output rows cover every panel in the B sub-view"
    )]
    fn visit(&mut self, b: unpacked::Panel<'_, f32, N>, start: unpacked::BandIndex) {
        let rows = start.value()..start.value() + N;
        let output = self
            .output
            .subview_mut(rows)
            .expect("output rows cover the panel");
        // SAFETY: By class invariant, `self.a.panel.k()` and `b.k()` equal `self.k`.
        let mut micro = unsafe { MicroKernel::new(self.arch, self.a, b, output, self.k) };
        driver::MicroKernel::micro_kernel(&mut micro);
    }
}

macro_rules! panel_kernel {
    ($nr:literal, [$($tail:literal),* $(,)?]) => {
        impl<A, const MR: usize> driver::PanelKernel for PanelKernel<'_, A, MR, $nr>
        where
            A: TopKWide<MR> + Architecture,
        {
            #[inline(always)]
            fn panel_kernel(&mut self) {
                let b = self.b;
                let k = self.k;
                let mut visitor = self;
                // SAFETY: By class invariant, `b.k()` equals `k`.
                let tail = unsafe { b.visit_panels::<$nr>(k, &mut *visitor) };
                if let Some(tail) = tail {
                    $(
                        const { assert!($tail < $nr) };
                        if let Some(panel) = tail.try_as_panel::<$tail>() {
                            unpacked::PanelVisitor::visit(&mut visitor, panel, tail.start());
                            return;
                        }
                    )*
                    unreachable!("all remainders below NR are handled");
                }
            }
        }
    };
}

panel_kernel!(2, [1]);
panel_kernel!(4, [1, 2, 3]);
panel_kernel!(6, [1, 2, 3, 4, 5]);

//-------------//
// MicroKernel //
//-------------//

/// # Class Invariants
///
/// `a.panel.k()` and `b.k()` are equal to `k`; `output` has `NR` rows.
struct MicroKernel<'a, A, const MR: usize, const NR: usize> {
    arch: A,
    a: CandidatePanel<'a, MR>,
    b: unpacked::Panel<'a, f32, NR>,
    output: rowmajor::Mut<'a, TopKCandidate>,
    k: DimK,
}

impl<'a, A, const MR: usize, const NR: usize> MicroKernel<'a, A, MR, NR> {
    /// # Safety
    ///
    /// Bounds `a.panel.k()` and `b.k()` must both be equal to `k`.
    unsafe fn new(
        arch: A,
        a: CandidatePanel<'a, MR>,
        b: unpacked::Panel<'a, f32, NR>,
        output: rowmajor::Mut<'a, TopKCandidate>,
        k: DimK,
    ) -> Self {
        bounds::check_eq!(a.panel.k(), k);
        bounds::check_eq!(b.k(), k);
        debug_assert_eq!(output.nrows(), NR);
        Self {
            arch,
            a,
            b,
            output,
            k,
        }
    }
}

impl<A, const MR: usize, const NR: usize> driver::MicroKernel for MicroKernel<'_, A, MR, NR>
where
    A: TopKWide<MR> + Architecture,
{
    #[inline(always)]
    fn micro_kernel(&mut self) {
        const { assert!(MR > 0 && MR <= u64::BITS as usize) };
        // SAFETY: By class invariant, `self.a.panel.k()` and `self.b.k()` equal `self.k`.
        let dots = unsafe { dot_tile(self.arch, self.a.panel, self.b, self.k) };
        let arch = self.arch;
        let offset = match self.a.half_norms {
            None => arch.default(),
            Some(half_norms) => arch.load_array(half_norms),
        };
        let distances = dots.map(|dot| A::sub(offset, dot));
        offer_tile(
            arch,
            self.output.as_view_mut(),
            distances,
            self.a.first,
            self.a.active_mask,
        );
    }
}

/// Driver for packed-candidates by unpacked-queries TopK selection over inner-product or
/// squared-L2 distances.
///
/// Construct via [`Driver::new_ip`] or [`Driver::new_l2`], then execute with
/// [`driver::Drive::drive`].
pub(crate) struct Driver<'a, A, const MR: usize, const NR: usize> {
    arch: A,
    a: packed::View<'a, f32, MR>,
    a_nrows: usize,
    b: unpacked::View<'a, f32>,
    output: rowmajor::Mut<'a, TopKCandidate>,
    score: Scoring<&'a [[f32; MR]]>,
    dim: DimK,
    params: blocking::PackedUnpacked,
}

impl<'a, A, const MR: usize, const NR: usize> Driver<'a, A, MR, NR> {
    /// Prepare an inner-product TopK scan over packed candidates `a` and unpacked queries `b`.
    ///
    /// Both matrices must have positive row counts and a common positive column count.
    /// `output` must have one row per B (query) row and positive width; A (candidates) may
    /// have at most `u32::MAX` rows. `MR` and `NR` must be positive.
    ///
    /// # Panics
    ///
    /// Panics if these shape requirements are not met.
    pub(crate) fn new_ip(
        arch: A,
        a: block_transposed::Ref<'a, f32, MR>,
        b: rowmajor::Ref<'a, f32>,
        output: rowmajor::Mut<'a, TopKCandidate>,
    ) -> Self {
        let score = Scoring::InnerProduct;
        let params = score.params::<NR>(Cache::detect(), a.ncols(), output.ncols());
        Self::with_params(arch, a, b, output, score, params)
    }

    /// Prepare a squared-L2 TopK scan over packed candidates whose half row norms and padding
    /// are bound at construction, and unpacked queries `b`.
    ///
    /// Has the same shape requirements and panics as [`Driver::new_ip`].
    pub(crate) fn new_l2(
        arch: A,
        a: &'a WithNorms<block_transposed::Owned<f32, MR>>,
        b: rowmajor::Ref<'a, f32>,
        output: rowmajor::Mut<'a, TopKCandidate>,
    ) -> Self {
        let (a_norms, remainder) = a.half_norms.as_chunks::<MR>();
        debug_assert!(remainder.is_empty());
        let score = Scoring::L2(a_norms);
        let params = score.params::<NR>(Cache::detect(), a.matrix.ncols(), output.ncols());
        Self::with_params(arch, a.matrix.as_view(), b, output, score, params)
    }

    #[expect(
        clippy::expect_used,
        reason = "nonempty checked matrices and in-bounds panel ranges"
    )]
    fn with_params(
        arch: A,
        a: block_transposed::Ref<'a, f32, MR>,
        b: rowmajor::Ref<'a, f32>,
        output: rowmajor::Mut<'a, TopKCandidate>,
        score: Scoring<&'a [[f32; MR]]>,
        params: blocking::PackedUnpacked,
    ) -> Self {
        const { assert!(MR > 0 && NR != 0) };
        assert_eq!(a.ncols(), b.ncols());
        assert_eq!(b.nrows(), output.nrows());
        assert!(output.ncols() > 0);
        assert!(a.nrows() <= u32::MAX as usize);
        let a_nrows = a.nrows();
        let dim = DimK::new(NonZeroUsize::new(a.ncols()).expect("nonempty dimension"));
        let a = packed::View::from_block_transposed(a).expect("nonempty candidates");
        let b = unpacked::View::from_matrix_view(b).expect("nonempty queries");
        Self {
            arch,
            a,
            a_nrows,
            b,
            output,
            score,
            dim,
            params,
        }
    }
}

/// Enters `Architecture::run` once for the full scan via `#[inline(always)]` so every layer
/// inherits the target features of `A` without re-entering per panel.
struct DriveTarget<'b, 'a, A, const MR: usize, const NR: usize>(&'b mut Driver<'a, A, MR, NR>);

impl<A, const MR: usize, const NR: usize> Target<A, ()> for DriveTarget<'_, '_, A, MR, NR>
where
    A: TopKWide<MR> + Architecture,
    for<'a> PanelKernel<'a, A, MR, NR>: driver::PanelKernel,
{
    #[inline(always)]
    #[expect(
        clippy::expect_used,
        reason = "B subview row ranges stay within output.nrows()"
    )]
    fn run(self, arch: A) {
        let driver = self.0;
        let mut output = driver.output.as_view_mut();
        let a = driver.a;
        let a_nrows = driver.a_nrows;
        let b = driver.b;
        let score = driver.score;
        let dim = driver.dim;
        let params = driver.params;

        // SAFETY: `dim` is the common contraction dimension of `a` and `b`. All visited
        // subviews (including the remainder) preserve it. Only logical candidate rows
        // (`active_mask`) pass the bitmask into `insert_tile`.
        unsafe {
            a.visit_sub_views(
                params.a_panels_in_l2,
                dim,
                #[inline(always)]
                |a_view, a_base| {
                    let is_first_a = a_base.value() == 0;
                    let is_last_a = a_base.value() + a_view.blocks().get() == a.blocks().get();
                    b.visit_sub_views(
                        params.b_cols_in_l1,
                        dim,
                        #[inline(always)]
                        |b_view, b_base| {
                            let first_b = b_base.value();
                            let b_count = b_view.extent().get();
                            let mut out_subview = output
                                .subview_mut(first_b..first_b + b_count)
                                .expect("B subview rows in bounds");
                            if is_first_a {
                                out_subview.as_mut_slice().fill(TopKCandidate::EMPTY);
                            }
                            a_view.visit_panels(
                                dim,
                                #[inline(always)]
                                |a_panel, a_offset| {
                                    let a_panel_index = (a_base + a_offset).value();
                                    let first_a = a_panel_index * MR;
                                    let valid_a = (a_nrows - first_a).min(MR);
                                    let half_norms = match score {
                                        Scoring::InnerProduct => None,
                                        Scoring::L2(norms) => Some(&norms[a_panel_index]),
                                    };
                                    let candidate_panel =
                                        CandidatePanel::new(a_panel, half_norms, first_a, valid_a);
                                    let mut kernel = PanelKernel::<_, MR, NR>::new(
                                        arch,
                                        candidate_panel,
                                        b_view,
                                        out_subview.as_view_mut(),
                                        dim,
                                    );
                                    driver::PanelKernel::panel_kernel(&mut kernel);
                                },
                            );
                            if is_last_a && matches!(score, Scoring::L2(_)) {
                                let b_slice = b_view.as_std_slice(dim);
                                for (row, query) in out_subview
                                    .rows_mut()
                                    .zip(b_slice.chunks_exact(dim.value().get()))
                                {
                                    finalize_l2_row(row, query);
                                }
                            }
                        },
                    );
                },
            );
        }
    }
}

impl<A, const MR: usize, const NR: usize> driver::Drive for Driver<'_, A, MR, NR>
where
    A: TopKWide<MR> + Architecture,
    for<'a> PanelKernel<'a, A, MR, NR>: driver::PanelKernel,
{
    fn drive(&mut self) {
        self.arch.run(DriveTarget(self));
    }
}

fn finalize_l2_row(row: &mut [TopKCandidate], query: &[f32]) {
    let b_norm = FastL2NormSquared.evaluate(query);
    if !b_norm.is_finite() {
        row.fill(TopKCandidate::EMPTY);
        return;
    }
    for i in 0..row.len() {
        if !row[i].is_assigned() {
            break;
        }
        let distance = 2.0 * row[i].distance + b_norm;
        if distance.is_finite() {
            row[i].distance = distance;
        } else {
            // Scores are sorted ascending and `b_norm >= 0`, so every later slot overflows too.
            row[i..].fill(TopKCandidate::EMPTY);
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use diskann_wide::arch::Scalar;

    #[test]
    fn insert_masked_updates_cutoff_across_lanes_and_preserves_order() {
        let mut row = [TopKCandidate::EMPTY; 2];
        let mut distances = [100.0f32; 4];
        distances[0] = 3.0;
        distances[1] = 1.0;
        distances[2] = 4.0;
        distances[3] = 2.0;
        // All 4 lanes initially beat INFINITY, but cutoff tightens as earlier lanes insert.
        insert_masked(&mut row, Ones(0b1111), &distances, 10);
        assert_eq!(
            row,
            [TopKCandidate::new(11, 1.0), TopKCandidate::new(13, 2.0)]
        );

        // Candidate worse than tightened cutoff (2.0) is ignored.
        let mut worse = [5.0f32; 4];
        worse[2] = 1.5;
        insert_masked(&mut row, Ones(0b0111), &worse, 20);
        assert_eq!(
            row,
            [TopKCandidate::new(11, 1.0), TopKCandidate::new(22, 1.5)]
        );
    }

    fn check_blocks<A, const MR: usize, const NR: usize>(arch: A)
    where
        A: Copy,
        for<'a> Driver<'a, A, MR, NR>: driver::Drive,
    {
        // Under Miri keep one full A panel plus a tail, multiple B blocks, and B remainders.
        let n_candidates = if cfg!(miri) { MR + 1 } else { 3 * MR + 1 };
        let dim = if cfg!(miri) { 2 } else { 17 };
        let n_queries = if cfg!(miri) { NR + 3 } else { 19 };
        let c = rowmajor::Owned::from_fn(n_candidates, dim, |pos| pos.row as f32 / 2.0);
        // Make the tail candidate the exact L2 match for the first query.
        let q = rowmajor::Owned::from_fn(n_queries, dim, |pos| {
            if pos.row == 0 {
                c.row(n_candidates - 1)[0]
            } else {
                4.0 + pos.row as f32 / 8.0
            }
        });
        let packed_c =
            WithNorms::<block_transposed::Owned<f32, MR>>::try_pack(c.as_view()).unwrap();
        let (a_norms, rem) = packed_c.half_norms.as_chunks::<MR>();
        assert!(rem.is_empty());
        let miri_blocks = [NR + 1];
        let (widths, blocks): (&[usize], &[usize]) = if cfg!(miri) {
            (&[3], &miri_blocks)
        } else {
            (&[1, 2, 3, 4, 8, 10, 21], &[1, 5, 6, 7])
        };
        for score in [Scoring::InnerProduct, Scoring::L2(a_norms)] {
            // With two panels per block, the fourth panel has nonzero base and offset.
            let cases = widths
                .iter()
                .flat_map(|&width| blocks.iter().map(move |&b_block| (width, 1, b_block)))
                .chain([(3, 2, NR + 1)]);
            for (width, a_block, b_block) in cases {
                let mut out = rowmajor::Owned::from_element(
                    n_queries,
                    width,
                    TopKCandidate::new(99, -1000.0),
                );
                let mut driver = Driver::<_, MR, NR>::with_params(
                    arch,
                    packed_c.matrix.as_view(),
                    q.as_view(),
                    out.as_view_mut(),
                    score,
                    blocking::PackedUnpacked {
                        a_panels_in_l2: NonZeroUsize::new(a_block).unwrap(),
                        b_cols_in_l1: NonZeroUsize::new(b_block).unwrap(),
                    },
                );
                driver::Drive::drive(&mut driver);
                for (i, row) in out.rows().enumerate() {
                    let x = f64::from(q.row(i)[0]);
                    let mut expected: Vec<_> = (0..n_candidates)
                        .map(|j| {
                            let y = f64::from(c.row(j)[0]);
                            let dist = match score {
                                Scoring::InnerProduct => -(dim as f64 * x * y),
                                Scoring::L2(_) => dim as f64 * (x - y).powi(2),
                            };
                            TopKCandidate::new(j as u32, dist as f32)
                        })
                        .collect();
                    expected.sort_by(|a, b| a.distance.total_cmp(&b.distance));
                    expected.resize(width, TopKCandidate::EMPTY);
                    assert_eq!(
                        row, expected,
                        "query {i}, A block {a_block}, B block {b_block}"
                    );
                }
            }
        }
    }

    #[test]
    fn top_k_accumulates_across_cache_blocks_with_global_ids() {
        check_blocks::<_, 8, 2>(Scalar::new());
        // A non-production width exercises multi-column remainders independently of ISA.
        if !cfg!(miri) {
            check_blocks::<_, 8, 4>(Scalar::new());
        }
        #[cfg(target_arch = "x86_64")]
        {
            if let Some(arch) = diskann_wide::arch::x86_64::V3::new_checked() {
                check_blocks::<_, 16, 6>(arch);
            }
            if let Some(arch) = diskann_wide::arch::x86_64::V4::new_checked_miri() {
                check_blocks::<_, 32, 6>(arch);
            }
        }
        #[cfg(target_arch = "aarch64")]
        if let Some(arch) = diskann_wide::arch::aarch64::Neon::new_checked() {
            check_blocks::<_, 8, 6>(arch);
        }
    }

    #[test]
    fn top_k_working_set_params_fall_back_on_overflow() {
        let cache = Cache::detect();
        let score: Scoring<&[[f32; 1]]> = Scoring::InnerProduct;
        let normal = Scoring::<&[[f32; 32]]>::InnerProduct.params::<6>(cache, 17, 10);
        assert!(normal.a_panels_in_l2.get() >= 1);
        assert!(normal.b_cols_in_l1.get() >= 6);
        for dim in [usize::MAX, isize::MAX as usize / 4] {
            let fallback = score.params::<1>(cache, dim, 1);
            assert_eq!(fallback.a_panels_in_l2.get(), 1);
            assert_eq!(fallback.b_cols_in_l1.get(), 1);
        }
        let width_overflow = score.params::<1>(cache, 1, usize::MAX);
        assert!(width_overflow.a_panels_in_l2.get() >= 1);
        assert_eq!(width_overflow.b_cols_in_l1.get(), 1);
    }
}
