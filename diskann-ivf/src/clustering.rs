/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Centers, the k-means fitter that finds them for a list that splits, and the width error that
//! the index reports.

use std::num::NonZeroUsize;

use diskann_quantization::algorithms::kmeans::lloyds::{lloyds, LloydsError};
use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};
use diskann_vector::{norm::FastL2NormSquared, Norm};
use thiserror::Error;

/// One or more `f32` centers of equal width, in order.
#[derive(Debug, Clone, PartialEq)]
pub struct Centers {
    /// At least one row.
    values: rowmajor::Owned<f32>,
}

impl Centers {
    /// Construct a new [`Centers`] with one center per row of `values`, or return `None` if
    /// `values` has no rows.
    pub fn new(values: rowmajor::Owned<f32>) -> Option<Self> {
        (values.nrows() > 0).then_some(Self { values })
    }

    /// Return the number of coordinates in each center.
    pub fn dim(&self) -> usize {
        self.values.ncols()
    }

    /// Return the centers, in order.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &[f32]> + '_ {
        self.values.rows()
    }

    /// Return the centers as one matrix, with center `i` in row `i`.
    pub fn as_matrix(&self) -> rowmajor::Ref<'_, f32> {
        self.values.as_view()
    }
}

/// A row or center of the wrong width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("expected {expected} coordinates but found {actual}")]
pub struct DimensionMismatch {
    /// The required number of coordinates.
    pub expected: usize,
    /// The number of coordinates found.
    pub actual: usize,
}

impl DimensionMismatch {
    /// Return an error unless `actual == expected`.
    pub(crate) fn check(expected: usize, actual: usize) -> Result<(), Self> {
        if expected == actual {
            Ok(())
        } else {
            Err(Self { expected, actual })
        }
    }
}

/// Errors from [`KMeans::fit`].
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum KMeansError {
    #[error("seeding {k} centers needs at least {k} rows, but found {rows}")]
    TooFewRows { rows: usize, k: usize },
    #[error("distances to row {row} may not be finite")]
    NonFiniteDistance { row: usize },
    #[error("Lloyd's algorithm could not pack the rows")]
    Lloyds(#[from] LloydsError),
}

diskann::convert_error!(KMeansError);

/// k-means by Lloyd's algorithm, seeded with the first `k` rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KMeans {
    /// The number of centers to fit.
    k: NonZeroUsize,
    /// The number of rounds of Lloyd's algorithm to run.
    iterations: usize,
}

impl KMeans {
    /// Construct a new [`KMeans`] that fits `k` centers with `iterations` rounds of Lloyd's
    /// algorithm. With no iterations, [`Self::fit`] returns the first `k` rows.
    pub const fn new(k: NonZeroUsize, iterations: usize) -> Self {
        Self { k, iterations }
    }

    /// Return the number of centers to fit.
    pub const fn k(&self) -> NonZeroUsize {
        self.k
    }

    /// Fit `k` centers to `rows`.
    ///
    /// The first `k` rows seed the centers. A center that a round leaves without rows moves to
    /// the origin.
    ///
    /// # Errors
    ///
    /// Returns [`KMeansError::TooFewRows`] if `rows` has fewer than `k` rows.
    ///
    /// Returns the following only if there are iterations to run:
    ///
    /// * [`KMeansError::NonFiniteDistance`] if a row holds NaN or infinity, or is so large that
    ///   distances to it may overflow.
    /// * [`KMeansError::Lloyds`] if Lloyd's algorithm cannot pack the rows.
    pub fn fit(&self, rows: rowmajor::Ref<'_, f32>) -> Result<Centers, KMeansError> {
        let k = self.k.get();
        let mut values = rows
            .subview(0..k)
            .ok_or(KMeansError::TooFewRows {
                rows: rows.nrows(),
                k,
            })?
            .to_rowmajor_owned();
        if self.iterations == 0 {
            return Ok(Centers { values });
        }

        // Lloyd's algorithm panics on a distance that isn't finite. It computes
        // `|x|^2 + |c|^2 - 2<x, c>`, and no center is longer than the longest row, so no term or
        // partial sum exceeds 4 times the largest `|x|^2`. A factor of 8 leaves room for rounding.
        if let Some(row) = rows
            .rows()
            .position(|row| !(8.0 * FastL2NormSquared.evaluate(row)).is_finite())
        {
            return Err(KMeansError::NonFiniteDistance { row });
        }

        // Only the centers are kept: Lloyd's own assignments predate its last update.
        lloyds(rows, values.as_view_mut(), self.iterations)?;

        Ok(Centers { values })
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    fn kmeans(k: usize, iterations: usize) -> KMeans {
        KMeans::new(NonZeroUsize::new(k).unwrap(), iterations)
    }

    fn values(centers: &Centers) -> Vec<f32> {
        centers.rows().flatten().copied().collect()
    }

    #[test]
    fn zero_iterations_keep_the_first_rows() {
        let data = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let rows = rowmajor::Ref::try_from_data(data.as_slice(), 3, 2).unwrap();
        assert_eq!(
            values(&kmeans(2, 0).fit(rows).unwrap()),
            [1.0, 2.0, 3.0, 4.0]
        );

        let rows = rowmajor::Ref::<f32>::try_from_data(&[], 3, 0).unwrap();
        let centers = kmeans(2, 0).fit(rows).unwrap();
        assert_eq!((centers.rows().len(), centers.dim()), (2, 0));
    }

    #[test]
    fn iterations_move_seeds_to_cluster_means() {
        // Row `i` belongs to cluster `i % 3`, so the first three rows seed one center in each.
        // Each cluster's offsets sum to zero, so its mean is exact.
        let means = [[0.0f32, 0.0], [100.0, 0.0], [0.0, 100.0]];
        let offsets = [[1.0f32, 0.0], [-1.0, 0.0], [0.0, 2.0], [0.0, -2.0]];
        let data: Vec<f32> = offsets
            .iter()
            .flat_map(|o| means.iter().flat_map(move |m| [m[0] + o[0], m[1] + o[1]]))
            .collect();
        let rows = rowmajor::Ref::try_from_data(data.as_slice(), 12, 2).unwrap();
        for iterations in [1, 5] {
            let centers = kmeans(3, iterations).fit(rows).unwrap();
            assert_eq!(values(&centers), means.concat(), "iterations {iterations}");
        }
    }

    #[test]
    fn rows_without_finite_distances_are_rejected() {
        // The square of 1e20 overflows. Opposite rows overflow only in the distance between them.
        let limit = (f32::MAX / 2.0).sqrt();
        for (data, bad) in [
            ([0.0, 1.0, f32::NAN], 2),
            ([0.0, f32::INFINITY, 1.0], 1),
            ([1e20, 1e20, 0.0], 0),
            ([limit, -limit, 0.0], 0),
        ] {
            let rows = rowmajor::Ref::column_vector(&data);
            assert_matches!(
                kmeans(2, 1).fit(rows),
                Err(KMeansError::NonFiniteDistance { row }) if row == bad,
                "{data:?}"
            );
            assert!(kmeans(2, 0).fit(rows).is_ok(), "{data:?}");
        }

        // Rows as large as the check allows.
        let data = [1.0, -1.0, 0.5].map(|x| x * (f32::MAX / 8.5).sqrt());
        assert!(kmeans(2, 3)
            .fit(rowmajor::Ref::column_vector(&data))
            .is_ok());
    }

    #[test]
    fn too_few_rows_and_no_centers_are_rejected() {
        let rows = rowmajor::Ref::try_from_data([0.0f32, 1.0, 2.0].as_slice(), 3, 1).unwrap();
        assert_matches!(
            kmeans(4, 1).fit(rows),
            Err(KMeansError::TooFewRows { rows: 3, k: 4 })
        );
        let empty = rowmajor::Ref::<f32>::try_from_data(&[], 0, 1).unwrap();
        assert_matches!(
            kmeans(1, 1).fit(empty),
            Err(KMeansError::TooFewRows { rows: 0, k: 1 })
        );
        assert!(Centers::new(rowmajor::Owned::from_element(0, 2, 0.0)).is_none());
    }
}
