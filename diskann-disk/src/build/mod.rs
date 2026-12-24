/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Build-related modules for disk index construction and configuration.
//!
//! This module contains all the components needed for building disk indexes,
//! including builders and configuration parameters.

pub mod builder;
pub mod configuration;

mod graph_io;
pub(crate) mod vamana;

#[cfg(feature = "pipnn")]
pub mod pipnn;

#[cfg(test)]
mod tests;

// Re-export key types for convenience
pub use builder::DiskIndexBuilder;
pub use configuration::{QuantizationType, SphericalBits, parameters};
