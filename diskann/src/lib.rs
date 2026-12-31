/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Generic indexing algorithms.

pub mod error;
pub mod neighbor;
pub mod tracing;
pub mod utils;

pub mod id;
pub use id::{HasId, Id};

// Runtime
pub mod tokio;

// Internals
pub(crate) mod internal;

// Index Implementations
pub mod flat;
pub mod graph;
#[cfg(feature = "ivf")]
pub mod ivf;

// Top level exports.
pub use error::ann_error::{ANNError, ANNResult};

/// Returns the version of the DiskANN crate.
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod test;
