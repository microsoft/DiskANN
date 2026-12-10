/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Centers, and the k-means fitter that finds them for a list that splits.

use std::num::NonZeroUsize;

use diskann_quantization::algorithms::kmeans::lloyds::{lloyds, LloydsError};
use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};
use diskann_vector::{distance::SquaredL2, PureDistanceFunction};
use thiserror::Error;

/// One or more `f32` centers of equal width: the children fitted for a split, or the centroids
/// of the lists that points may move to. Row `i` is center `i`.
#[derive(Debug, Clone, PartialEq)]
pub struct Centers {
    /// At least one row.
    values: rowmajor::Owned<f32>,
}

impl Centers {
    /// `None` if `values` has no rows.
    pub fn new(values: rowmajor::Owned<f32>) -> Option<Self> {
        (values.nrows() > 0).then_some(Self { values })
    }

    /// Number of coordinates in each center.
    pub fn dim(&self) -> usize {
        self.values.ncols()
    }

    /// The centers, in order.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &[f32]> + '_ {
        self.values.rows()
    }

    /// The index of the center nearest `row` by squared L2. Of equally near centers, the first
    /// wins.
    pub fn nearest<T>(&self, row: &[T]) -> usize
    where
        SquaredL2: for<'a, 'b> PureDistanceFunction<&'a [f32], &'b [T], f32>,
    {
        self.rows()
            .enumerate()
            .fold((0, f32::INFINITY), |best, (i, center)| {
                let distance: f32 = SquaredL2::evaluate(center, row);
                if distance < best.1 {
                    (i, distance)
                } else {
                    best
                }
            })
            .0
    }
}

/// Errors from [`KMeans::fit`].
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum KMeansError {
    #[error("seeding {k} centers needs at least {k} rows, but found {rows}")]
    TooFewRows { rows: usize, k: usize },
    #[error("Lloyd's algorithm could not pack the rows")]
    Lloyds(#[from] LloydsError),
}

diskann::convert_error!(KMeansError);

/// k-means by Lloyd's algorithm, seeded with the first `k` rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KMeans {
    k: NonZeroUsize,
    iterations: usize,
}

impl KMeans {
    /// Fit `k` centers with `iterations` rounds of Lloyd's algorithm.
    pub const fn new(k: NonZeroUsize, iterations: usize) -> Self {
        Self { k, iterations }
    }

    /// The number of centers to fit.
    pub const fn k(&self) -> NonZeroUsize {
        self.k
    }

    /// Fit `k` centers to `rows`.
    ///
    /// The first `k` rows seed the centers. A center that a round leaves without rows moves to
    /// the origin.
    ///
    /// # Errors
    /// `rows` has fewer than `k` rows, or too many for Lloyd's algorithm to pack.
    pub fn fit(&self, rows: rowmajor::Ref<'_, f32>) -> Result<Centers, KMeansError> {
        let k = self.k.get();
        let mut values = rows
            .subview(0..k)
            .ok_or(KMeansError::TooFewRows {
                rows: rows.nrows(),
                k,
            })?
            .to_rowmajor_owned();

        // Only the centers are kept: Lloyd's own assignments predate its last update.
        lloyds(rows, values.as_view_mut(), self.iterations)?;

        Ok(Centers { values })
    }
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use rand::{rngs::StdRng, Rng, SeedableRng};

    use super::*;

    fn kmeans(k: usize, iterations: usize) -> KMeans {
        KMeans::new(NonZeroUsize::new(k).unwrap(), iterations)
    }

    fn values(centers: &Centers) -> Vec<f32> {
        centers.rows().flatten().copied().collect()
    }

    /// Small-integer coordinates make every distance exact and ties common.
    #[test]
    fn nearest_is_the_first_of_the_closest_centers() {
        let seed = 0x6a09_e667_f3bc_c908;
        let mut rng = StdRng::seed_from_u64(seed);
        let mut sample = |len: usize| -> Vec<f32> {
            (0..len)
                .map(|_| f32::from(rng.random_range(-3i8..=3)))
                .collect()
        };
        for dim in [0, 1, 4] {
            for count in [1, 2, 5] {
                let ctx = format!("seed {seed:#x}, dim {dim}, {count} centers");
                let data = sample(count * dim);
                let centers = rowmajor::Owned::try_from_data(data.into(), count, dim).unwrap();
                let centers = Centers::new(centers).unwrap();
                for _ in 0..20 {
                    let row = sample(dim);
                    let distances: Vec<f32> = centers
                        .rows()
                        .map(|center| {
                            std::iter::zip(center, &row)
                                .map(|(c, x)| (c - x).powi(2))
                                .sum()
                        })
                        .collect();
                    let min = distances.iter().copied().fold(f32::INFINITY, f32::min);
                    let expected = distances.iter().position(|&d| d == min).unwrap();
                    assert_eq!(
                        centers.nearest(&row),
                        expected,
                        "{ctx}: row {row:?}, distances {distances:?}"
                    );
                }
            }
        }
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
