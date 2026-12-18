/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Exhaustive f32 TopK without materializing the query-by-document score matrix.
//!
//! Each call replaces the output. When queries and candidates come from the same
//! matrix, a query may return its own row as a nearest neighbor.

use diskann_utils::{
    slice::insert_sorted,
    views::{
        block_transposed::{self, BlockTransposed},
        rowmajor::{self, Matrix, MatrixMut},
    },
};
use diskann_vector::{
    Norm, PureDistanceFunction,
    distance::{InnerProduct, Metric},
    norm::FastL2NormSquared,
};
use diskann_wide::arch::Scalar;
#[cfg(target_arch = "aarch64")]
use diskann_wide::arch::aarch64::Neon;
#[cfg(target_arch = "x86_64")]
use diskann_wide::arch::x86_64::{V3, V4};
use thiserror::Error;

use super::isa::{MaxSimIsa, NotSupported, RuntimeArch};
use crate::matrix_kernels::{
    Drive,
    topk::packed_f32_x_unpacked_f32::{Driver, WithNorms},
};
use crate::multi_vector::Overflow;

/// One TopK result: a candidate-local row ID and its distance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TopKCandidate {
    pub local_idx: u32,
    pub distance: f32,
}

impl TopKCandidate {
    /// An unfilled slot. NaN and positive infinity never replace it.
    pub const EMPTY: Self = Self::new(u32::MAX, f32::INFINITY);

    pub const fn new(local_idx: u32, distance: f32) -> Self {
        Self {
            local_idx,
            distance,
        }
    }

    pub const fn is_assigned(self) -> bool {
        self.local_idx != u32::MAX
    }
}

impl Default for TopKCandidate {
    fn default() -> Self {
        Self::EMPTY
    }
}

#[derive(Clone, Copy, Debug)]
enum TopKMetric {
    InnerProduct,
    L2,
}

#[derive(Debug)]
enum Candidates<M> {
    InnerProduct(M),
    L2(WithNorms<M>),
}

impl<const MR: usize> Candidates<block_transposed::Owned<f32, MR>> {
    fn try_pack(metric: TopKMetric, candidates: rowmajor::Ref<'_, f32>) -> Result<Self, Overflow> {
        Ok(match metric {
            TopKMetric::InnerProduct => {
                Self::InnerProduct(block_transposed::Owned::try_from_rowmajor(candidates)?)
            }
            TopKMetric::L2 => Self::L2(WithNorms::try_pack(candidates)?),
        })
    }
}

impl Candidates<rowmajor::Owned<f32>> {
    fn from_ref(metric: TopKMetric, candidates: rowmajor::Ref<'_, f32>) -> Self {
        let owned = candidates.to_rowmajor_owned();
        match metric {
            TopKMetric::InnerProduct => Self::InnerProduct(owned),
            TopKMetric::L2 => Self::L2(WithNorms::from_owned(owned)),
        }
    }
}

#[derive(Debug)]
enum Prepared {
    Scalar(Scalar, Candidates<block_transposed::Owned<f32, 8>>),
    #[cfg(target_arch = "x86_64")]
    V3(V3, Candidates<block_transposed::Owned<f32, 16>>),
    #[cfg(target_arch = "x86_64")]
    V4(V4, Candidates<block_transposed::Owned<f32, 32>>),
    #[cfg(target_arch = "aarch64")]
    Neon(Neon, Candidates<block_transposed::Owned<f32, 8>>),
    Reference(Candidates<rowmajor::Owned<f32>>),
}

/// Failure to prepare candidates or select a TopK backend.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum BuildTopKError {
    #[error("TopK does not support metric {0:?}")]
    UnsupportedMetric(Metric),
    #[error(transparent)]
    NotSupported(#[from] NotSupported),
    #[error("candidate count {0} exceeds the u32 candidate ID range")]
    CandidateCount(usize),
    #[error(transparent)]
    Overflow(#[from] Overflow),
}

/// Failure to compute TopK.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum TopKError {
    #[error("query dimension {0} differs from candidate dimension {1}")]
    UnequalDim(usize, usize),
    #[error("output has {0} rows, expected {1}")]
    OutputRows(usize, usize),
}

/// Exhaustive f32 TopK over a prepared candidate matrix.
#[derive(Debug)]
pub struct TopKKernel {
    nrows: usize,
    ncols: usize,
    /// `None` when there are no candidates or no dimensions: nothing to score or pack.
    prepared: Option<Prepared>,
}

impl TopKKernel {
    /// Select the backend and prepare the candidate matrix once for reuse across query batches.
    ///
    /// Native backends pack the candidates into their ISA panel layout (`block_transposed::Owned`);
    /// squared L2 also precomputes half the squared norm of each candidate.
    ///
    /// # Errors
    ///
    /// Rejects unsupported metrics, unavailable explicit ISAs, more than `u32::MAX` candidate
    /// rows, or overflowing packed candidate extents.
    ///
    /// # Example
    ///
    /// ```
    /// use diskann_quantization::multi_vector::{TopKCandidate, MaxSimIsa, TopKKernel};
    /// use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};
    /// use diskann_vector::distance::Metric;
    ///
    /// let centroids = rowmajor::Ref::column_vector(&[10.0f32, 2.0, 3.0]);
    /// let query_batches = [
    ///     rowmajor::Ref::row_vector(&[2.0f32]),
    ///     rowmajor::Ref::row_vector(&[10.0f32]),
    /// ];
    ///
    /// let kernel = TopKKernel::new(MaxSimIsa::Auto, Metric::L2, centroids)?;
    /// let mut output = rowmajor::Owned::from_element(1, 2, TopKCandidate::EMPTY);
    /// for queries in query_batches {
    ///     kernel.compute_top_k(queries, output.as_view_mut())?;
    ///     # let nearest = output.row(0)[0];
    ///     # assert_eq!(nearest.distance, 0.0);
    ///     # assert_eq!(centroids.row(nearest.local_idx as usize), queries.row(0));
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(
        isa: MaxSimIsa,
        metric: Metric,
        candidates: rowmajor::Ref<'_, f32>,
    ) -> Result<Self, BuildTopKError> {
        if candidates.nrows() > u32::MAX as usize {
            return Err(BuildTopKError::CandidateCount(candidates.nrows()));
        }
        let metric = match metric {
            Metric::InnerProduct => TopKMetric::InnerProduct,
            Metric::L2 => TopKMetric::L2,
            _ => return Err(BuildTopKError::UnsupportedMetric(metric)),
        };
        let arch = RuntimeArch::resolve(isa)?;
        let prepared = if candidates.nrows() == 0 || candidates.ncols() == 0 {
            None
        } else {
            Some(match arch {
                RuntimeArch::Scalar(a) => {
                    Prepared::Scalar(a, Candidates::try_pack(metric, candidates)?)
                }
                #[cfg(target_arch = "x86_64")]
                RuntimeArch::V3(a) => Prepared::V3(a, Candidates::try_pack(metric, candidates)?),
                #[cfg(target_arch = "x86_64")]
                RuntimeArch::V4(a) => Prepared::V4(a, Candidates::try_pack(metric, candidates)?),
                #[cfg(target_arch = "aarch64")]
                RuntimeArch::Neon(a) => {
                    Prepared::Neon(a, Candidates::try_pack(metric, candidates)?)
                }
                RuntimeArch::Reference => {
                    Prepared::Reference(Candidates::from_ref(metric, candidates))
                }
            })
        };
        Ok(Self {
            nrows: candidates.nrows(),
            ncols: candidates.ncols(),
            prepared,
        })
    }

    /// Write the nearest candidate row IDs and distances for each query, nearest first.
    ///
    /// `k` is the output column count. NaN and positive-infinity distances are ignored,
    /// and slots without a candidate hold [`TopKCandidate::EMPTY`]. With zero-dimensional
    /// candidates every distance is `0.0`, so the first `min(k, nrows)` candidate IDs are
    /// returned.
    ///
    /// Ties at the cutoff may select any equal candidate; the chosen IDs may differ
    /// between ISAs.
    ///
    /// Squared L2 evaluates `||a||² + ||b||² - 2 a·b`. Finite-precision cancellation can
    /// affect neighbor ordering when vector norms greatly exceed their pairwise distance.
    ///
    /// Queries are read directly without repacking or per-call heap allocations.
    /// If the same matrix supplies both inputs, self-matches are not excluded.
    ///
    /// # Errors
    ///
    /// Returns an error for mismatched dimensions or output rows. Output remains
    /// unchanged on these errors.
    pub fn compute_top_k(
        &self,
        queries: rowmajor::Ref<'_, f32>,
        mut output: rowmajor::Mut<'_, TopKCandidate>,
    ) -> Result<(), TopKError> {
        if output.nrows() != queries.nrows() {
            return Err(TopKError::OutputRows(output.nrows(), queries.nrows()));
        }
        if queries.ncols() != self.ncols {
            return Err(TopKError::UnequalDim(queries.ncols(), self.ncols));
        }
        if output.nrows() == 0 || output.ncols() == 0 {
            return Ok(());
        }
        let Some(prepared) = &self.prepared else {
            // No candidates leaves every slot empty; zero dimensions make every distance zero,
            // so the first k candidate IDs are a valid answer.
            for row in output.rows_mut() {
                row.fill(TopKCandidate::EMPTY);
                for (id, slot) in row.iter_mut().take(self.nrows).enumerate() {
                    *slot = TopKCandidate::new(id as u32, 0.0);
                }
            }
            return Ok(());
        };
        match prepared {
            Prepared::Scalar(a, candidates) => native::<_, 8, 2>(*a, candidates, queries, output),
            #[cfg(target_arch = "x86_64")]
            Prepared::V3(a, candidates) => native::<_, 16, 6>(*a, candidates, queries, output),
            #[cfg(target_arch = "x86_64")]
            Prepared::V4(a, candidates) => native::<_, 32, 6>(*a, candidates, queries, output),
            #[cfg(target_arch = "aarch64")]
            Prepared::Neon(a, candidates) => native::<_, 8, 6>(*a, candidates, queries, output),
            Prepared::Reference(candidates) => reference(queries, candidates, output),
        }
        Ok(())
    }
}

fn native<A, const MR: usize, const NR: usize>(
    arch: A,
    candidates: &Candidates<block_transposed::Owned<f32, MR>>,
    queries: rowmajor::Ref<'_, f32>,
    output: rowmajor::Mut<'_, TopKCandidate>,
) where
    for<'a> Driver<'a, A, MR, NR>: Drive,
{
    match candidates {
        Candidates::InnerProduct(candidates) => {
            let mut driver =
                Driver::<_, MR, NR>::new_ip(arch, candidates.as_view(), queries, output);
            driver.drive();
        }
        Candidates::L2(candidates) => {
            let mut driver = Driver::<_, MR, NR>::new_l2(arch, candidates, queries, output);
            driver.drive();
        }
    }
}

fn reference(
    queries: rowmajor::Ref<'_, f32>,
    candidates: &Candidates<rowmajor::Owned<f32>>,
    output: rowmajor::Mut<'_, TopKCandidate>,
) {
    match candidates {
        Candidates::InnerProduct(candidates) => {
            reference_with(
                queries,
                candidates.as_view(),
                output,
                |_| (),
                |_, _, neg_dot| neg_dot,
            );
        }
        Candidates::L2(candidates) => {
            reference_with(
                queries,
                candidates.matrix(),
                output,
                |query| FastL2NormSquared.evaluate(query),
                |b_norm, id, neg_dot| 2.0 * (candidates.half_norms()[id] + neg_dot) + b_norm,
            );
        }
    }
}

fn reference_with<Q>(
    queries: rowmajor::Ref<'_, f32>,
    candidates: rowmajor::Ref<'_, f32>,
    mut output: rowmajor::Mut<'_, TopKCandidate>,
    prepare_query: impl Fn(&[f32]) -> Q,
    distance: impl Fn(&Q, usize, f32) -> f32,
) {
    for (query, nearest) in queries.rows().zip(output.rows_mut()) {
        nearest.fill(TopKCandidate::EMPTY);
        let q = prepare_query(query);
        let mut kth = f32::INFINITY;
        for (id, doc) in candidates.rows().enumerate() {
            let neg_dot: f32 = InnerProduct::evaluate(query, doc);
            let distance = distance(&q, id, neg_dot);
            if distance < kth {
                insert_sorted(nearest, TopKCandidate::new(id as u32, distance), |a, b| {
                    a.distance < b.distance
                });
                if let Some(last) = nearest.last() {
                    kth = last.distance;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn isas() -> impl Iterator<Item = MaxSimIsa> {
        MaxSimIsa::all()
            .into_iter()
            .filter(|isa| isa.is_available())
    }

    fn view(data: &[f32], rows: usize, dim: usize) -> rowmajor::Ref<'_, f32> {
        rowmajor::Ref::try_from_data(data, rows, dim).unwrap()
    }

    fn oracle(q: &[f32], d: &[f32], metric: Metric) -> f32 {
        let score = if metric == Metric::InnerProduct {
            -q.iter()
                .zip(d)
                .map(|(&x, &y)| f64::from(x) * f64::from(y))
                .sum::<f64>()
        } else {
            q.iter()
                .zip(d)
                .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
                .sum()
        };
        score as f32
    }

    fn check_grid(m: usize, n: usize, dim: usize, widths: &[usize]) {
        let q: Vec<_> = (0..m * dim)
            .map(|i| ((i * 7 % 23) as f32 - 11.0) / 8.0)
            .collect();
        let d: Vec<_> = (0..n * dim)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) / 8.0)
            .collect();
        for metric in [Metric::InnerProduct, Metric::L2] {
            let expected_scores: Vec<Vec<f32>> = (0..m)
                .map(|row_id| {
                    let query = &q[row_id * dim..(row_id + 1) * dim];
                    let mut scores: Vec<_> = (0..n)
                        .map(|id| oracle(query, &d[id * dim..(id + 1) * dim], metric))
                        .collect();
                    scores.sort_by(f32::total_cmp);
                    scores
                })
                .collect();
            for isa in isas() {
                let kernel = TopKKernel::new(isa, metric, view(&d, n, dim)).unwrap();
                for &width in widths {
                    let mut output =
                        rowmajor::Owned::from_element(m, width, TopKCandidate::new(42, -1000.0));
                    kernel
                        .compute_top_k(view(&q, m, dim), output.as_view_mut())
                        .unwrap();
                    for (row_id, row) in output.rows().enumerate() {
                        let query = &q[row_id * dim..(row_id + 1) * dim];
                        let scores = &expected_scores[row_id];
                        let filled = width.min(n);
                        for (rank, candidate) in row[..filled].iter().enumerate() {
                            let id = candidate.local_idx as usize;
                            assert!(id < n, "{isa:?}, m={m}, n={n}, d={dim}, k={width}");
                            assert!(
                                !row[..rank]
                                    .iter()
                                    .any(|c| c.local_idx == candidate.local_idx)
                            );
                            let expected = oracle(query, &d[id * dim..(id + 1) * dim], metric);
                            assert_eq!(candidate.distance, expected);
                            assert_eq!(
                                candidate.distance, scores[rank],
                                "{isa:?}, m={m}, n={n}, d={dim}, k={width}"
                            );
                        }
                        assert!(row[filled..].iter().all(|c| *c == TopKCandidate::EMPTY));
                    }
                }
            }
        }
    }

    #[test]
    fn top_k_matches_independent_sort_across_widths_and_panel_tails() {
        // Queries stream in panels of NR (2 or 6) and candidates are packed in panels of
        // MR (8, 16, or 32).
        let (ms, ns, widths): (&[usize], &[usize], &[usize]) = if cfg!(miri) {
            (&[0, 3], &[0, 9], &[0, 3, 10])
        } else {
            (
                &[0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 13],
                &[0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33],
                &[0, 1, 2, 3, 4, 7, 8, 10, 16],
            )
        };
        for &m in ms {
            for &n in ns {
                check_grid(m, n, 1, widths);
            }
        }
    }

    #[test]
    fn top_k_matches_independent_sort_across_dimensions() {
        let (dims, m, n, widths): (&[usize], usize, usize, &[usize]) = if cfg!(miri) {
            (&[0, 1, 5], 3, 9, &[3])
        } else {
            (
                &[0, 1, 7, 8, 15, 16, 17, 65, 128, 129, 384, 768],
                13,
                33,
                &[3, 10],
            )
        };
        for &dim in dims {
            check_grid(m, n, dim, widths);
        }
    }

    #[test]
    fn top_k_ignores_nan_and_positive_infinity_distances() {
        fn check(metric: Metric, data: &[f32], query: &[f32], expected: &[TopKCandidate]) {
            let dim = query.len();
            for isa in isas() {
                let kernel =
                    TopKKernel::new(isa, metric, view(data, data.len() / dim, dim)).unwrap();
                let mut output =
                    rowmajor::Owned::from_element(1, expected.len(), TopKCandidate::EMPTY);
                kernel
                    .compute_top_k(view(query, 1, dim), output.as_view_mut())
                    .unwrap();
                assert_eq!(output.get_row(0).unwrap(), expected, "{isa:?}, {metric:?}");
            }
        }

        let e = TopKCandidate::EMPTY;
        let nonfinite = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 4.0, 2.0];
        check(
            Metric::InnerProduct,
            &nonfinite,
            &[1.0],
            &[
                TopKCandidate::new(1, f32::NEG_INFINITY),
                TopKCandidate::new(3, -4.0),
                TopKCandidate::new(4, -2.0),
                e,
                e,
            ],
        );
        check(
            Metric::L2,
            &nonfinite,
            &[1.0],
            &[
                TopKCandidate::new(4, 1.0),
                TopKCandidate::new(3, 9.0),
                e,
                e,
                e,
            ],
        );

        // Finite inputs whose distances overflow.
        let overflow = [f32::MAX, f32::MAX, 1.0, 1.0];
        check(
            Metric::InnerProduct,
            &overflow,
            &[1.0, 1.0],
            &[
                TopKCandidate::new(0, f32::NEG_INFINITY),
                TopKCandidate::new(1, -2.0),
            ],
        );
        check(
            Metric::L2,
            &overflow,
            &[1.0, 1.0],
            &[TopKCandidate::new(1, 0.0), e],
        );
        // Query norm overflows to +inf even though candidate norms and dot products are finite.
        check(Metric::L2, &[0.0, 1.0, 1.0, 0.0], &[1e20, 0.0], &[e, e]);
        // Both norms and reduced score are finite, but final `2 * reduced + ||b||^2` overflows.
        check(
            Metric::L2,
            &[-1.5e19, 0.0, 1.5e19, 0.0],
            &[1.5e19, 0.0],
            &[TopKCandidate::new(1, 0.0), e],
        );
    }

    #[test]
    fn top_k_errors_leave_output_unchanged_even_on_fast_paths() {
        for isa in isas() {
            let kernel = TopKKernel::new(isa, Metric::L2, view(&[], 0, 1)).unwrap();
            let wrong_dim = view(&[2.0, 3.0], 1, 2);
            let good = view(&[2.0], 1, 1);
            let sentinel = TopKCandidate::new(7, 123.0);
            let mut output = rowmajor::Owned::from_element(1, 2, sentinel);
            assert!(matches!(
                kernel.compute_top_k(wrong_dim, output.as_view_mut()),
                Err(TopKError::UnequalDim(2, 1))
            ));
            assert_eq!(output.get_row(0).unwrap(), &[sentinel; 2]);
            let mut wrong_rows = rowmajor::Owned::from_element(2, 2, sentinel);
            assert!(matches!(
                kernel.compute_top_k(good, wrong_rows.as_view_mut()),
                Err(TopKError::OutputRows(2, 1))
            ));
            assert!(wrong_rows.rows().all(|row| row == [sentinel; 2]));
            let mut zero_width = rowmajor::Owned::from_element(1, 0, sentinel);
            assert!(
                kernel
                    .compute_top_k(wrong_dim, zero_width.as_view_mut())
                    .is_err()
            );
        }
    }

    #[test]
    fn top_k_packing_reports_the_original_dimensions() {
        const GROUP: usize = 1 << (usize::BITS - 2);
        let input = rowmajor::Ref::row_vector(&[1.0f32]);
        for metric in [TopKMetric::InnerProduct, TopKMetric::L2] {
            let err = Candidates::<block_transposed::Owned<f32, GROUP>>::try_pack(metric, input)
                .unwrap_err();
            assert!(
                matches!(BuildTopKError::from(err), BuildTopKError::Overflow(cause)
                if cause == Overflow::for_type::<f32>(1, 1))
            );
        }
    }

    #[test]
    fn top_k_rejects_unsupported_metrics_isas_and_candidate_extents() {
        for metric in [Metric::Cosine, Metric::CosineNormalized] {
            assert!(matches!(
                TopKKernel::new(MaxSimIsa::Scalar, metric, view(&[], 0, 0)),
                Err(BuildTopKError::UnsupportedMetric(..))
            ));
        }
        for isa in MaxSimIsa::all()
            .into_iter()
            .filter(|isa| !isa.is_available())
        {
            assert!(matches!(
                TopKKernel::new(isa, Metric::L2, view(&[], 0, 0)),
                Err(BuildTopKError::NotSupported(..))
            ));
        }
        if usize::BITS > 32 {
            let count = (u32::MAX as usize).checked_add(1).unwrap();
            assert!(matches!(
                TopKKernel::new(MaxSimIsa::Scalar, Metric::L2, view(&[], count, 0)),
                Err(BuildTopKError::CandidateCount(n)) if n == count
            ));
        }
    }

    #[test]
    fn top_k_empty_paths_do_not_require_padded_storage() {
        for isa in isas() {
            let kernel = TopKKernel::new(isa, Metric::L2, view(&[], u32::MAX as usize, 0)).unwrap();
            let mut output = rowmajor::Owned::from_element(usize::MAX, 0, TopKCandidate::EMPTY);
            kernel
                .compute_top_k(view(&[], usize::MAX, 0), output.as_view_mut())
                .unwrap();
        }
    }

    #[test]
    fn top_k_ordinary_floats_match_a_margin_separated_oracle() {
        let dim = if cfg!(miri) { 5 } else { 65 };
        let query: Vec<_> = (0..dim).map(|i| (i as f32 * 0.173).sin()).collect();
        let data: Vec<_> = (0..9)
            .flat_map(|id| query.iter().map(move |&x| x + id as f32 * 0.31))
            .collect();
        for isa in isas() {
            let kernel = TopKKernel::new(isa, Metric::L2, view(&data, 9, dim)).unwrap();
            let mut output = rowmajor::Owned::from_element(1, 3, TopKCandidate::EMPTY);
            kernel
                .compute_top_k(view(&query, 1, dim), output.as_view_mut())
                .unwrap();
            for (rank, candidate) in output.get_row(0).unwrap().iter().enumerate() {
                assert_eq!(candidate.local_idx, rank as u32);
                let expected = oracle(&query, &data[rank * dim..(rank + 1) * dim], Metric::L2);
                let tolerance = 64.0 * f32::EPSILON * dim as f32 * expected.abs().max(1.0);
                assert!((candidate.distance - expected).abs() <= tolerance);
            }
        }
    }
}
