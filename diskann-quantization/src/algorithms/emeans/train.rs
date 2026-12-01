/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use super::{
    EmeansConfig,
    config::{ResolvedParameters, scheduled_step_size},
    revival::{REVIVAL_CHECK_INTERVAL, REVIVAL_DISABLED_MAX_DIMENSION, revive_underused_clusters},
};
use crate::{
    algorithms::kmeans::{lloyds::distances_in_place, square_norm},
    cancel::Cancelation,
    multi_vector::BlockTransposed,
};
use diskann_utils::{
    strided::Strided,
    views::rowmajor::{self, Matrix, MatrixMut},
};
use rand::{Rng, seq::SliceRandom};
use thiserror::Error;

// Give each seed a small weight before its first assignment.
const INITIAL_CLUSTER_MASS: f64 = 1.0 / 65_536.0;

// If both squared norms are at most L, the squared distance is at most 4L.
// Leave headroom for rounding and cluster splits.
const MAX_SQUARED_NORM: f32 = f32::MAX / 8.0;
const CANCELLATION_POLL_ROWS: usize = 4096;

/// Failures specific to e-means training.
#[derive(Debug, Error)]
pub enum EmeansError {
    #[error("invalid e-means configuration: {0}")]
    InvalidConfig(&'static str),
    #[error(
        "e-means requires nonempty matrices with equal, nonzero dimensions and 1 <= k <= min(n, u32::MAX)"
    )]
    InvalidShape,
    #[error("e-means workspace or update count overflows its supported size")]
    SizeOverflow,
    #[error("e-means requires finite coordinates and squared row norms <= f32::MAX / 8")]
    NumericalRange,
    #[error("e-means training was canceled")]
    Canceled,
}

/// Assignments and resolved recipe for a completed run.
#[derive(Debug)]
pub struct EmeansResult {
    /// Labels in original input order, assigned while centers moved in the last epoch.
    /// They are not necessarily nearest-center labels for the final centers.
    pub assignments: Vec<u32>,
    /// Maximum rows per batch. The last batch in an epoch may be shorter.
    pub batch_size: usize,
    /// Step before cosine annealing.
    pub initial_step_size: f64,
    /// Number of completed mini-batch updates.
    pub updates: usize,
    /// Total number of cluster splits.
    pub revived_clusters: usize,
}

fn check_canceled(cancel: &(impl Cancelation + ?Sized)) -> Result<(), EmeansError> {
    if cancel.should_cancel() {
        Err(EmeansError::Canceled)
    } else {
        Ok(())
    }
}

fn checked_squared_norm(row: &[f32]) -> Result<f32, EmeansError> {
    let norm = square_norm(row);
    if !norm.is_finite() || norm > MAX_SQUARED_NORM {
        Err(EmeansError::NumericalRange)
    } else {
        Ok(norm)
    }
}

fn prepare_training(
    data: Strided<'_, f32>,
    centers: rowmajor::Ref<'_, f32>,
    config: &EmeansConfig,
    cancel: &(impl Cancelation + ?Sized),
) -> Result<(ResolvedParameters, Vec<f32>), EmeansError> {
    check_canceled(cancel)?;
    let (n, k, d) = (data.nrows(), centers.nrows(), data.ncols());
    if n == 0 || k == 0 || k > n || k > u32::MAX as usize || d == 0 || d != centers.ncols() {
        return Err(EmeansError::InvalidShape);
    }
    if centers.as_slice().len() > isize::MAX as usize / size_of::<f64>()
        || n > isize::MAX as usize / size_of::<usize>()
    {
        return Err(EmeansError::SizeOverflow);
    }
    let recipe = config.resolve_parameters(n, k, d)?;
    let mut norms = Vec::with_capacity(n);
    for (i, row) in data.rows().enumerate() {
        if i.is_multiple_of(CANCELLATION_POLL_ROWS) {
            check_canceled(cancel)?;
        }
        norms.push(checked_squared_norm(row)?);
    }
    Ok((recipe, norms))
}

/// Train from a uniform sample of distinct input rows, writing centers in place.
///
/// The row count of `centers` sets the number of clusters. For a warm start, use
/// [`emeans_from_centers`].
///
/// # Errors
/// Returns an error for invalid shapes or configuration, unsupported sizes or numeric
/// ranges, or cancellation. Errors can leave partially trained centers.
pub fn emeans<'a>(
    data: impl Into<Strided<'a, f32>>,
    centers: rowmajor::Mut<'_, f32>,
    config: &EmeansConfig,
    rng: &mut (impl Rng + ?Sized),
    cancel: &(impl Cancelation + ?Sized),
) -> Result<EmeansResult, EmeansError> {
    train(data.into(), centers, config, rng, cancel, true)
}

/// Refine caller-supplied centers, for warm starts or matched-initialization comparisons.
///
/// Final nonempty centers are means of the returned last-epoch online assignments.
/// Unassigned centers retain their last position. Evaluate nearest-center loss separately:
/// finalization does not perform an extra assignment pass.
///
/// # Errors
/// Same as [emeans], additionally checking the supplied centers' numeric range.
pub fn emeans_from_centers<'a>(
    data: impl Into<Strided<'a, f32>>,
    centers: rowmajor::Mut<'_, f32>,
    config: &EmeansConfig,
    rng: &mut (impl Rng + ?Sized),
    cancel: &(impl Cancelation + ?Sized),
) -> Result<EmeansResult, EmeansError> {
    train(data.into(), centers, config, rng, cancel, false)
}

fn initialize_centers(
    data: Strided<'_, f32>,
    mut centers: rowmajor::Mut<'_, f32>,
    rng: &mut (impl Rng + ?Sized),
) {
    let chosen = rand::seq::index::sample(rng, data.nrows(), centers.nrows());
    for (row, index) in centers.rows_mut().zip(chosen.iter()) {
        row.copy_from_slice(data.row(index));
    }
}

fn validate_centers(centers: rowmajor::Ref<'_, f32>) -> Result<(), EmeansError> {
    for center in centers.rows() {
        checked_squared_norm(center)?;
    }
    Ok(())
}

fn update_centroids(
    mut centers: rowmajor::Mut<'_, f32>,
    sums: rowmajor::Ref<'_, f64>,
    counts: &[usize],
    masses: &mut [f64],
    alpha: f64,
) {
    for (j, (center, sum)) in centers.rows_mut().zip(sums.rows()).enumerate() {
        let old_mass = (1.0 - alpha) * masses[j];
        let added_mass = alpha * counts[j] as f64;
        masses[j] = old_mass + added_mass;
        if counts[j] != 0 {
            let weight = added_mass / masses[j];
            for (value, &sum) in center.iter_mut().zip(sum) {
                let mean = sum / counts[j] as f64;
                *value = ((1.0 - weight) * f64::from(*value) + weight * mean) as f32;
            }
        }
    }
}

fn train(
    data: Strided<'_, f32>,
    mut centers: rowmajor::Mut<'_, f32>,
    config: &EmeansConfig,
    rng: &mut (impl Rng + ?Sized),
    cancel: &(impl Cancelation + ?Sized),
    sample_initial_centers: bool,
) -> Result<EmeansResult, EmeansError> {
    let (recipe, data_norms) = prepare_training(data, centers.as_view(), config, cancel)?;
    if sample_initial_centers {
        initialize_centers(data, centers.as_view_mut(), rng);
    } else {
        validate_centers(centers.as_view())?;
    }

    let (n, k, d) = (data.nrows(), centers.nrows(), data.ncols());
    let mut full_batch = AssignmentBatch::new(recipe.batch_size, d)?;
    let mut remainder_batch = AssignmentBatch::new(n % recipe.batch_size, d)?;
    let mut labels = vec![0; recipe.batch_size];
    let mut order: Vec<_> = (0..n).collect();
    let mut assignments = vec![0; n];
    let mut center_norms = vec![0.0; k];
    let mut masses = vec![INITIAL_CLUSTER_MASS; k];
    let mut counts = vec![0_usize; k];
    let mut sums = rowmajor::Owned::<f64>::from_element(k, d, 0.0);
    let mut last_epoch_counts = vec![0_usize; k];
    let mut last_epoch_sums = rowmajor::Owned::<f64>::from_element(k, d, 0.0);
    let mut step = 0;
    let mut revived_clusters = 0;
    for epoch in 0..config.epochs {
        check_canceled(cancel)?;
        order.shuffle(rng);
        let is_last_epoch = epoch == config.epochs - 1;
        for indices in order.chunks(recipe.batch_size) {
            check_canceled(cancel)?;
            for (norm, row) in center_norms.iter_mut().zip(centers.rows()) {
                *norm = checked_squared_norm(row)?;
            }
            let labels = &mut labels[..indices.len()];
            let batch = if indices.len() == recipe.batch_size {
                &mut full_batch
            } else {
                &mut remainder_batch
            };
            batch.assign(
                data,
                indices,
                &data_norms,
                centers.as_view(),
                &center_norms,
                labels,
            );
            counts.fill(0);
            sums.as_mut_slice().fill(0.0);
            for (&index, &label) in indices.iter().zip(labels.iter()) {
                let cluster = label as usize;
                // The SIMD kernel returns u32::MAX if no distance wins its minimum.
                *counts.get_mut(cluster).ok_or(EmeansError::NumericalRange)? += 1;
                for (sum, &value) in sums.row_mut(cluster).iter_mut().zip(data.row(index)) {
                    *sum += f64::from(value);
                }
                if is_last_epoch {
                    assignments[index] = label;
                }
            }
            if is_last_epoch {
                for (total, count) in last_epoch_counts.iter_mut().zip(&counts) {
                    *total += count;
                }
                for (total, sum) in last_epoch_sums
                    .as_mut_slice()
                    .iter_mut()
                    .zip(sums.as_slice())
                {
                    *total += sum;
                }
            }
            let alpha = scheduled_step_size(recipe.initial_step_size, step, recipe.total_updates);
            update_centroids(
                centers.as_view_mut(),
                sums.as_view(),
                &counts,
                &mut masses,
                alpha,
            );
            step += 1;
            if config.revive
                && d > REVIVAL_DISABLED_MAX_DIMENSION
                && step.is_multiple_of(REVIVAL_CHECK_INTERVAL)
            {
                revived_clusters +=
                    revive_underused_clusters(centers.as_view_mut(), &mut masses, rng);
            }
        }
    }
    check_canceled(cancel)?;
    for (j, (center, sum)) in centers.rows_mut().zip(last_epoch_sums.rows()).enumerate() {
        if last_epoch_counts[j] != 0 {
            for (value, &sum) in center.iter_mut().zip(sum) {
                *value = (sum / last_epoch_counts[j] as f64) as f32;
            }
        }
    }
    Ok(EmeansResult {
        assignments,
        batch_size: recipe.batch_size,
        initial_step_size: recipe.initial_step_size,
        updates: step,
        revived_clusters,
    })
}

// Required by lloyds::distances_in_place's transposed layout, not a tuning parameter.
const ASSIGNMENT_BLOCK_ROWS: usize = 16;

struct AssignmentBatch {
    transpose: BlockTransposed<f32, ASSIGNMENT_BLOCK_ROWS>,
    norms: Vec<f32>,
}

impl AssignmentBatch {
    fn new(n: usize, d: usize) -> Result<Self, EmeansError> {
        Ok(Self {
            transpose: BlockTransposed::try_new(n, d).map_err(|_| EmeansError::SizeOverflow)?,
            norms: vec![0.0; n],
        })
    }

    fn assign(
        &mut self,
        data: Strided<'_, f32>,
        indices: &[usize],
        norms: &[f32],
        centers: rowmajor::Ref<'_, f32>,
        center_norms: &[f32],
        labels: &mut [u32],
    ) {
        // Gather directly into reusable SIMD blocks; no shuffled n*d copy or B*k matrix.
        let d = data.ncols();
        for (block, rows) in self
            .transpose
            .as_mut_slice()
            .chunks_mut(ASSIGNMENT_BLOCK_ROWS * d)
            .zip(indices.chunks(ASSIGNMENT_BLOCK_ROWS))
        {
            for (lane, &index) in rows.iter().enumerate() {
                for (coordinate, &value) in data.row(index).iter().enumerate() {
                    block[ASSIGNMENT_BLOCK_ROWS * coordinate + lane] = value;
                }
            }
        }
        for (dst, &index) in self.norms.iter_mut().zip(indices) {
            *dst = norms[index];
        }
        // The kernel also computes an f32 residual; it is deliberately not reported because
        // it refers to moving centers and its reduction can overflow on very large datasets.
        distances_in_place(
            self.transpose.as_view(),
            &self.norms,
            centers,
            center_norms,
            labels,
        );
    }
}
