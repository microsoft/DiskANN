/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Mini-batch e-means for squared Euclidean clustering.
//!
//! Revival uses [v1-style donor splitting](https://arxiv.org/abs/2611.09501v1) from Bessa et al.
//! Donors are sampled in proportion to their mass. If a split degenerates, we can instead
//! seed the underused cluster from a batch row with a sufficiently large residual.
//!
//! Training runs sequentially with the caller's RNG and accumulates cluster statistics in `f64`.
//! Strided inputs such as PQ partitions are packed one batch at a time for SIMD assignment.
//!
//! # Example
//!
//! ```rust
//! use diskann_quantization::{
//!     algorithms::emeans::{EmeansConfig, emeans},
//!     cancel::DontCancel,
//!     random::{RngBuilder, StdRngBuilder},
//! };
//! use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let data = rowmajor::Owned::from_fn(100, 4, |rc| (rc.row % 2 + rc.col) as f32);
//! let mut centers = rowmajor::Owned::from_element(2, 4, 0.0);
//! let mut rng = StdRngBuilder::new(1234).build_rng(0_u64);
//! let result = emeans(
//!     data.as_view(),
//!     centers.as_view_mut(),
//!     &EmeansConfig::default(),
//!     &mut rng,
//!     &DontCancel,
//! )?;
//! assert_eq!(result.assignments.len(), 100);
//! # Ok(())
//! # }
//! ```

mod config;
mod revival;
mod train;

#[cfg(test)]
mod tests;

pub use config::{BatchSizePolicy, EmeansConfig};
pub use train::{EmeansError, EmeansResult, emeans, emeans_from_centers};

// Pseudocount for initial and reseeded centers. We retain 2^-16 (v1 uses 1e-10) to
// reproduce seeded fits. With alpha = 0.1 and one assigned row, the decayed prior
// contributes only 0.014% of the updated mass.
const INITIAL_CLUSTER_MASS: f64 = 1.0 / 65_536.0;

// Two rows with squared norms at most L have squared distance at most 4L.
// Use half the distance range to leave room for rounding.
const MAX_SQUARED_NORM: f32 = f32::MAX / 8.0;

fn checked_squared_norm(row: &[f32]) -> Result<f32, EmeansError> {
    let norm = super::kmeans::square_norm(row);
    if !norm.is_finite() || norm > MAX_SQUARED_NORM {
        Err(EmeansError::NumericalRange)
    } else {
        Ok(norm)
    }
}
