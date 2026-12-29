/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Build-related modules for disk index construction and configuration.
//!
//! This module contains all the components needed for building disk indexes,
//! including builders and configuration parameters.

mod builder;
mod config;
mod graph_io;
#[cfg(feature = "pipnn")]
mod pipnn;
mod quantization;
pub(crate) mod vamana;

#[cfg(test)]
mod tests;

pub use builder::DiskIndexBuilder;
pub use config::{BuildConfig, DISK_SECTOR_LEN, InvalidMemBudget, MemoryBudget, VamanaBuildConfig};
pub use diskann_inmem::repr::FullPrecision;
#[cfg(feature = "pipnn")]
pub use pipnn::PipnnBuildElement;
pub use quantization::{Quantization, QuantizationTypeParseError, SphericalBits};
