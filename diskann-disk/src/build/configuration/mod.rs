/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */
const DEFAULT_DATA_COMPRESSION_CHUNK_VECTOR_COUNT: usize = 25_000;

mod build_config;
pub use build_config::{CommonBuildConfig, DiskIndexBuildConfig, VamanaBuildConfig};

pub mod parameters;
pub use parameters::{MemoryBudget, NumPQChunks};

pub mod quantization;
pub use quantization::{QuantizationType, SphericalBits};
