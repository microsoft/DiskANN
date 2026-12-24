/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! When lists split and merge.

use std::num::NonZeroUsize;

use thiserror::Error;

use crate::clustering::KMeans;

/// The split and merge policies of an [`IVFIndex`](crate::IVFIndex).
///
/// A split always fits at least two children, and the split threshold is at least the number of
/// children.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    /// When and how lists split.
    split: SplitConfig,
    /// When and how lists merge.
    merge: MergeConfig,
}

/// The split policy: when a list splits, and how its points are redistributed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitConfig {
    /// A list that an insert batch touches splits once it holds at least this many points.
    pub threshold: NonZeroUsize,
    /// Fits the children of a splitting list, one per center.
    pub kmeans: KMeans,
    /// The number of nearby lists that each new child exchanges points with, if any.
    pub reassign_neighbors: Option<NonZeroUsize>,
}

/// The merge policy: when a list merges into its neighbors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MergeConfig {
    /// A list that a delete batch touches merges once it holds fewer than this many points.
    pub threshold: NonZeroUsize,
    /// The number of nearest surviving lists that its points may move to.
    pub neighbors: NonZeroUsize,
}

/// Errors from [`Builder::build`] and [`Config::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ConfigError {
    #[error("{0} must be nonzero")]
    Zero(&'static str),
    #[error("a split needs at least 2 children, but k is {0}")]
    TooFewChildren(usize),
    #[error("the split threshold {threshold} is below the {k} children that a split fits")]
    ThresholdBelowChildren { threshold: usize, k: usize },
}

diskann::convert_error!(ConfigError);

/// A builder for [`Config`]. Every parameter is required, and [`Self::build`] checks them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Builder {
    /// See [`SplitConfig::threshold`].
    split_threshold: usize,
    /// See [`SplitConfig::kmeans`].
    kmeans: KMeans,
    /// See [`SplitConfig::reassign_neighbors`].
    reassign_neighbors: Option<usize>,
    /// See [`MergeConfig::threshold`].
    merge_threshold: usize,
    /// See [`MergeConfig::neighbors`].
    merge_neighbors: usize,
}

impl Builder {
    /// Construct a new [`Builder`]. See [`SplitConfig`] and [`MergeConfig`] for what each
    /// parameter means; `reassign_neighbors` is `None` to move points only from a split list to
    /// its children.
    pub fn new(
        split_threshold: usize,
        kmeans: KMeans,
        reassign_neighbors: Option<usize>,
        merge_threshold: usize,
        merge_neighbors: usize,
    ) -> Self {
        Self {
            split_threshold,
            kmeans,
            reassign_neighbors,
            merge_threshold,
            merge_neighbors,
        }
    }

    /// Check the parameters and build the [`Config`].
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::Zero`] if a count is zero, [`ConfigError::TooFewChildren`] if
    /// `kmeans` fits fewer than 2 centers, and [`ConfigError::ThresholdBelowChildren`] if
    /// `split_threshold` is below that number.
    pub fn build(self) -> Result<Config, ConfigError> {
        let nonzero = |name, value| NonZeroUsize::new(value).ok_or(ConfigError::Zero(name));

        let split = SplitConfig {
            threshold: nonzero("split_threshold", self.split_threshold)?,
            kmeans: self.kmeans,
            reassign_neighbors: self
                .reassign_neighbors
                .map(|neighbors| nonzero("reassign_neighbors", neighbors))
                .transpose()?,
        };

        let merge = MergeConfig {
            threshold: nonzero("merge_threshold", self.merge_threshold)?,
            neighbors: nonzero("merge_neighbors", self.merge_neighbors)?,
        };

        Config::new(split, merge)
    }
}

impl Config {
    /// Construct a new [`Config`] from its split and merge policies.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::TooFewChildren`] if `split.kmeans` fits fewer than 2 centers, and
    /// [`ConfigError::ThresholdBelowChildren`] if `split.threshold` is below that number.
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

    /// Return the split policy.
    pub fn split(&self) -> &SplitConfig {
        &self.split
    }

    /// Return the merge policy.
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
        let new = |split| Config::new(split, merge);

        assert_eq!(new(split(8, 1)), Err(ConfigError::TooFewChildren(1)));
        assert_eq!(
            new(split(2, 3)),
            Err(ConfigError::ThresholdBelowChildren { threshold: 2, k: 3 })
        );
        assert!(new(split(3, 3)).is_ok());
    }

    #[test]
    fn a_builder_names_a_zero_count_and_fills_every_field() {
        let kmeans = KMeans::new(NonZeroUsize::new(2).unwrap(), 1);
        let build = |split, reassign, merge, neighbors| {
            Builder::new(split, kmeans, reassign, merge, neighbors).build()
        };

        let zero = |name| Err(ConfigError::Zero(name));
        assert_eq!(build(0, None, 1, 1), zero("split_threshold"));
        assert_eq!(build(4, Some(0), 1, 1), zero("reassign_neighbors"));
        assert_eq!(build(4, None, 0, 1), zero("merge_threshold"));
        assert_eq!(build(4, None, 1, 0), zero("merge_neighbors"));

        let size = |n| NonZeroUsize::new(n).unwrap();
        let split = SplitConfig {
            threshold: size(4),
            kmeans,
            reassign_neighbors: Some(size(2)),
        };
        let merge = MergeConfig {
            threshold: size(3),
            neighbors: size(5),
        };
        assert_eq!(build(4, Some(2), 3, 5), Config::new(split, merge));
    }
}
