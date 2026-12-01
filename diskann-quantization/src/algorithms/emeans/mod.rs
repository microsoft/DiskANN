/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Mini-batch e-means for squared Euclidean clustering, following
//! [Bessa et al.](https://arxiv.org/abs/2611.09501).
//!
//! Training runs sequentially with the caller's RNG and accumulates cluster statistics in `f64`.
//! Strided inputs such as PQ partitions are packed one batch at a time for the
//! default SIMD kernel or a custom [`Assignment`] backend.
//!
//! # Example
//!
//! ```rust
//! use diskann_quantization::{
//!     algorithms::emeans::{AssignmentBackend, EmeansConfig, emeans},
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
//!     AssignmentBackend::SIMD,
//!     &mut rng,
//!     &DontCancel,
//! )?;
//! assert_eq!(result.assignments.len(), 100);
//! # Ok(())
//! # }
//! ```

mod assignment;
mod config;
mod error;
mod revival;
mod train;

#[cfg(test)]
mod tests;

pub use assignment::{Assignment, AssignmentBackend};
pub use config::{BatchSizePolicy, EmeansConfig};
pub use error::EmeansError;
pub use train::{EmeansResult, emeans, emeans_from_centers};
