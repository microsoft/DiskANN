/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Shared disk-build inputs and algorithm-specific graph settings.

use std::num::NonZeroUsize;

use diskann::graph::config::Config;
use diskann_vector::distance::Metric;

use super::{DEFAULT_DATA_COMPRESSION_CHUNK_VECTOR_COUNT, MemoryBudget};

/// Build policies common to all graph construction algorithms.
///
/// Dataset shape is read from the input file.
#[derive(Clone, Copy, Debug)]
pub struct BuildConfig {
    /// Dataset metric.
    pub metric: Metric,
    /// Worker count; zero selects the system default.
    pub num_threads: usize,
    /// Search-time PQ code size in bytes, independent of the graph representation.
    pub search_pq_chunks: NonZeroUsize,
    /// Number of vectors compressed per batch.
    pub compression_chunk_vector_count: usize,
    /// Seed for search-PQ training, build-quantizer training, medoid sampling, and partitioning.
    pub seed: Option<u64>,
    /// Disk sector size in bytes.
    pub sector_size: usize,
}

impl BuildConfig {
    /// Configures common disk-build policies with default compression batching
    /// and unseeded sampling.
    pub fn new(
        metric: Metric,
        num_threads: usize,
        search_pq_chunks: NonZeroUsize,
        sector_size: usize,
    ) -> Self {
        Self {
            metric,
            num_threads,
            search_pq_chunks,
            compression_chunk_vector_count: DEFAULT_DATA_COMPRESSION_CHUNK_VECTOR_COUNT,
            seed: None,
            sector_size,
        }
    }

    /// Seeds sampling, quantizer training, and partitioning; PiPNN graph seeds stay independent.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Sets the number of vectors compressed per batch.
    pub fn with_data_compression_chunk_vector_count(mut self, count: usize) -> Self {
        self.compression_chunk_vector_count = count;
        self
    }
}

/// Vamana settings for one-shot and sharded disk builds.
#[derive(Clone, Debug)]
pub struct VamanaBuildConfig {
    /// Vamana search and pruning policy.
    pub graph: Config,
    /// Budget used to select one-shot or sharded construction.
    pub memory_budget: MemoryBudget,
    /// Vector-provider prefetch lookahead.
    pub prefetch_lookahead: Option<NonZeroUsize>,
}

impl VamanaBuildConfig {
    /// Configures Vamana disk build settings with no prefetch lookahead.
    pub fn new(graph: Config, memory_budget: MemoryBudget) -> Self {
        Self {
            graph,
            memory_budget,
            prefetch_lookahead: None,
        }
    }
}
