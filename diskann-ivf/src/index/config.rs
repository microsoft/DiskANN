/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! When lists split and merge.

use std::num::NonZeroUsize;

use thiserror::Error;

use crate::clustering::KMeans;

/// When lists split and merge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IvfConfig {
    split: SplitConfig,
    merge: MergeConfig,
}

/// When a list splits, and how its points are redistributed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitConfig {
    /// A list that an insert batch touches splits once it holds at least this many points.
    pub threshold: NonZeroUsize,
    /// Fits the children of a splitting list, one per center.
    pub kmeans: KMeans,
    /// The number of nearby lists that each new child exchanges points with. With `None`, points
    /// move only from the parent to its children.
    pub reassign_neighbors: Option<NonZeroUsize>,
}

/// When a list merges into its neighbors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MergeConfig {
    /// A list that a delete batch touches merges once it holds fewer than this many points; at 1,
    /// only emptied lists merge.
    pub threshold: NonZeroUsize,
    /// The number of nearest surviving lists that its points may move to.
    pub neighbors: NonZeroUsize,
}

/// Errors from [`IvfConfig::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ConfigError {
    #[error("a split needs at least 2 children, but k is {0}")]
    TooFewChildren(usize),
    #[error("the split threshold {threshold} is below the {k} children that a split fits")]
    ThresholdBelowChildren { threshold: usize, k: usize },
}

diskann::convert_error!(ConfigError);

impl IvfConfig {
    /// A configuration with the given split and merge policies.
    ///
    /// # Errors
    /// A split fits fewer than 2 children, or its threshold is below the number of children,
    /// so that a list could split before it has a row for each child.
    pub fn new(split: SplitConfig, merge: MergeConfig) -> Result<Self, ConfigError> {
        let k = split.kmeans.k();
        if k.get() < 2 {
            return Err(ConfigError::TooFewChildren(k.get()));
        }
        if split.threshold < k {
            return Err(ConfigError::ThresholdBelowChildren {
                threshold: split.threshold.get(),
                k: k.get(),
            });
        }

        Ok(Self { split, merge })
    }

    pub fn split(&self) -> &SplitConfig {
        &self.split
    }

    pub fn merge(&self) -> &MergeConfig {
        &self.merge
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_split_needs_two_children_and_a_row_for_each() {
        let split = |threshold, k| SplitConfig {
            threshold: NonZeroUsize::new(threshold).unwrap(),
            kmeans: KMeans::new(NonZeroUsize::new(k).unwrap(), 1),
            reassign_neighbors: Some(NonZeroUsize::MIN),
        };
        let merge = MergeConfig {
            threshold: NonZeroUsize::MIN,
            neighbors: NonZeroUsize::MIN,
        };
        let new = |split| IvfConfig::new(split, merge);

        assert_eq!(new(split(8, 1)), Err(ConfigError::TooFewChildren(1)));
        assert_eq!(
            new(split(2, 3)),
            Err(ConfigError::ThresholdBelowChildren { threshold: 2, k: 3 })
        );
        assert!(new(split(3, 3)).is_ok());
    }
}
