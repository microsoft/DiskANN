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

// Re-export key types for convenience
pub use builder::DiskIndexBuilder;
#[cfg(feature = "pipnn")]
pub use builder::pipnn::PipnnBuildElement;
pub use configuration::{
    BuildConfig, DISK_SECTOR_LEN, InvalidMemBudget, MemoryBudget, Quantization, SphericalBits,
    VamanaBuildConfig, VamanaRepresentation, disk_index_build_parameter,
};
pub use diskann_inmem::repr::FullPrecision;
