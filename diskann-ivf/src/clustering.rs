/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! k-means clustering, which fits the children of a list that splits.

use std::num::NonZeroUsize;

use diskann_quantization::algorithms::kmeans::lloyds::{lloyds, LloydsError};
use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};
use diskann_vector::{distance::SquaredL2, PureDistanceFunction};
use thiserror::Error;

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

    /// Fit `k` centers to `rows`, and find each row's nearest center.
    ///
    /// The first `k` rows seed the centers. A center that a round leaves without rows moves to
    /// the origin.
    ///
    /// # Errors
    /// `rows` has fewer than `k` rows, or too many for Lloyd's algorithm to pack.
    pub fn fit(&self, rows: rowmajor::Ref<'_, f32>) -> Result<Clusters, KMeansError> {
        let k = self.k.get();
        let mut centers = rows
            .subview(0..k)
            .ok_or(KMeansError::TooFewRows {
                rows: rows.nrows(),
                k,
            })?
            .to_rowmajor_owned();

        // Lloyd's assignments predate its last update, so assign rows to the final centers.
        lloyds(rows, centers.as_view_mut(), self.iterations)?;

        let nearest = rows
            .rows()
            .map(|row| {
                centers
                    .rows()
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
            })
            .collect();

        Ok(Clusters { centers, nearest })
    }
}

/// The centers that [`KMeans`] fitted, and each row's nearest center.
#[derive(Debug)]
pub struct Clusters {
    centers: rowmajor::Owned<f32>,
    nearest: Vec<usize>,
}

impl Clusters {
    /// One center per cluster, as wide as the fitted rows.
    pub fn centers(&self) -> rowmajor::Ref<'_, f32> {
        self.centers.as_view()
    }

    /// The index of each row's nearest center, in row order. Of equally near centers, the first
    /// wins.
    pub fn nearest(&self) -> &[usize] {
        &self.nearest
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

    /// Check that `clusters` has `k` centers as wide as `rows`, and gives each row its nearest
    /// center, the first of equally near ones. Distances come from `fit`'s kernel: fitted centers
    /// aren't integers, so another summation order could order near ties differently.
    fn check(clusters: &Clusters, rows: rowmajor::Ref<'_, f32>, k: usize, ctx: &str) {
        let centers = clusters.centers();
        assert_eq!(
            (centers.nrows(), centers.ncols()),
            (k, rows.ncols()),
            "{ctx}"
        );
        assert_eq!(clusters.nearest().len(), rows.nrows(), "{ctx}");
        for (i, (row, &nearest)) in rows.rows().zip(clusters.nearest()).enumerate() {
            let distances: Vec<f32> = centers
                .rows()
                .map(|center| SquaredL2::evaluate(center, row))
                .collect();
            let min = distances.iter().copied().fold(f32::INFINITY, f32::min);
            let expected = distances.iter().position(|&d| d == min).unwrap();
            assert_eq!(nearest, expected, "{ctx}, row {i}: distances {distances:?}");
        }
    }

    /// Small-integer rows make equal seeds and ties common.
    #[test]
    fn rows_join_their_nearest_final_center() {
        let seed = 0x6a09_e667_f3bc_c908;
        let mut rng = StdRng::seed_from_u64(seed);
        for dim in [0, 1, 4] {
            for k in [1, 2, 3] {
                for iterations in [0, 1, 4] {
                    for nrows in [k, 40] {
                        let ctx = format!(
                            "seed {seed:#x}, dim {dim}, k {k}, iterations {iterations}, {nrows} rows"
                        );
                        let data: Vec<f32> = (0..nrows * dim)
                            .map(|_| f32::from(rng.random_range(-3i8..=3)))
                            .collect();
                        let rows =
                            rowmajor::Ref::try_from_data(data.as_slice(), nrows, dim).unwrap();
                        let clusters = kmeans(k, iterations)
                            .fit(rows)
                            .unwrap_or_else(|err| panic!("{ctx}: {err}"));
                        check(&clusters, rows, k, &ctx);
                        if iterations == 0 {
                            assert_eq!(
                                clusters.centers(),
                                rows.subview(0..k).unwrap(),
                                "{ctx}: the first rows seed the centers"
                            );
                        }
                    }
                }
            }
        }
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
        let expected: Vec<usize> = (0..12).map(|i| i % 3).collect();
        for iterations in [1, 5] {
            let clusters = kmeans(3, iterations).fit(rows).unwrap();
            let ctx = format!("iterations {iterations}");
            assert_eq!(clusters.centers().as_slice(), means.concat(), "{ctx}");
            assert_eq!(clusters.nearest(), expected, "{ctx}");
        }
    }

    #[test]
    fn too_few_rows_are_rejected() {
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
    }
}
