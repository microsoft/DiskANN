/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Sequential ("flat") search.
//!
//! This module is the streaming counterpart to the random-access
//! [`crate::graph::glue::SearchAccessor`] family. It is designed for backends whose natural access
//! pattern is a one-pass scan over their data -- for example append-only buffered stores or
//! on-disk shards streamed via I/O.
//!
//! # Architecture
//!
//! The search algorithm operates directly on an initialized visitor:
//!
//! | Graph (random access)                       | Flat (sequential)                          |  Shared?  |
//! | :------------------------------------       | :----------------------------------------- |:--------- |
//! | [`crate::graph::glue::SearchAccessor`]      | [`DistancesUnordered`]                     | No        |
//! | [`crate::graph::Search`]                    | [`knn_search`]                             | No        |
//! | [`crate::graph::glue::SearchPostProcess`]   | [`crate::graph::glue::SearchPostProcess`]  | Yes       |
//!
//! With the `binary-flat-search` feature, `binary_knn_search` scans precomputed sign
//! signatures and rescores a bounded shortlist using the visitor's original distance metric.
//! Query magnitude weights sign mismatches by default. Use `unweighted_binary_knn_search`
//! for ordinary Hamming distance. The caller supplies the nonzero rescoring factor.
#[cfg(feature = "binary-flat-search")]
mod binary;
#[cfg(feature = "binary-flat-search")]
pub use binary::{
    BinaryScan, BinarySearchStats, BinarySignatureEncoder, DenseSignatures, MinMax8Scan, SplitScan,
    binary_knn_search, unweighted_binary_knn_search, weighted_binary_knn_search,
};

pub mod index;
pub mod strategy;

pub use index::{SearchStats, knn_search};
pub use strategy::DistancesUnordered;

#[cfg(test)]
mod test;
