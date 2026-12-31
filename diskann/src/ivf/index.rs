/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Incremental IVF insertion, search, and build configuration.

use std::num::NonZeroUsize;

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Debug,
};

use diskann_quantization::Parallelism;
use diskann_utils::future::SendFuture;
use thiserror::Error;

use super::traits::SearchAccessor;
use crate::{
    ANNResult,
    graph::SearchOutputBuffer,
    neighbor::{NeighborPriorityQueue, NeighborPriorityQueueIdType},
};

use super::{
    region::{AsMatRef, Region},
    split::{KMeansSplit, Linked, Links, Reassign, Split, policies},
    traits::BuildAccessor,
};

////////////
// Config //
////////////

/// Number of nearby lists each child of a split considers during re-assignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReassignCount {
    /// Skip reassignment
    None,
    /// Link each child to `Count` nearest lists, other than its siblings.
    Count(NonZeroUsize),
}

/// Configuration for IVF build operations.
#[derive(Debug, Clone, Copy)]
pub struct Config {
    /// Dimension of the vectors and centroids that providers fill.
    dim: NonZeroUsize,
    /// Split a list when routing leaves it with more than this many members.
    split_threshold: NonZeroUsize,
    /// Number of children that replace each split list.
    split_k: NonZeroUsize,
    /// Number of nearby lists each child considers for re-assignment after a split.
    reassign_count: ReassignCount,
    /// Number of Lloyd iterations that fit the children of each split list.
    split_iterations: NonZeroUsize,
}

impl Config {
    /// Construct a validated build configuration.
    ///
    /// # Errors
    ///
    /// Fails if `split_k` is less than 2, or greater than `split_threshold` plus one.
    pub fn new(
        dim: NonZeroUsize,
        split_threshold: NonZeroUsize,
        split_k: NonZeroUsize,
        reassign_count: ReassignCount,
        split_iterations: NonZeroUsize,
    ) -> Result<Self, ConfigError> {
        let (k, threshold) = (split_k.get(), split_threshold.get());
        if k < 2 {
            return Err(ConfigError::TooFewChildren(k));
        }
        if k - 1 > threshold {
            return Err(ConfigError::TooManyChildren {
                split_k: k,
                split_threshold: threshold,
            });
        }

        Ok(Self {
            dim,
            split_threshold,
            split_k,
            reassign_count,
            split_iterations,
        })
    }

    pub fn dim(&self) -> NonZeroUsize {
        self.dim
    }

    pub fn split_threshold(&self) -> NonZeroUsize {
        self.split_threshold
    }

    pub fn split_k(&self) -> NonZeroUsize {
        self.split_k
    }

    pub fn reassign_count(&self) -> ReassignCount {
        self.reassign_count
    }

    pub fn split_iterations(&self) -> NonZeroUsize {
        self.split_iterations
    }
}

/// Error returned by [`Config::new`] for invalid split parameters.
#[derive(Debug, Error)]
pub enum ConfigError {
    /// [`Config::split_k`] is 1, so splitting would not shrink a list.
    #[error("split_k must be at least 2, got {0}")]
    TooFewChildren(usize),
    /// [`Config::split_k`] exceeds the smallest size of a split list.
    #[error("split_k ({}) must be at most split_threshold + 1 ({})", split_k, split_threshold + 1)]
    TooManyChildren {
        split_k: usize,
        split_threshold: usize,
    },
}

///////////
// Stats //
///////////

/// Work successfully published by one insertion.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct InsertStats {
    /// Number of points inserted.
    pub inserted: usize,
    /// Number of lists split.
    pub splits: usize,
}

/// Work performed and results appended by one search.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SearchStats {
    /// Total distance evaluations for list selection and scanning.
    pub cmps: usize,
    /// Query-to-centroid distance evaluations.
    pub centroid_cmps: usize,
    /// Lists scanned.
    pub lists_scanned: usize,
    /// Results appended to the output buffer.
    pub result_count: usize,
}

////////////
// Insert //
////////////

/// Insert a batch as one build operation.
///
/// After routing and inserting points, split each touched list with more than
/// [`Config::split_threshold`] members once, then reassign if
/// [`Config::reassign_count`] is [`ReassignCount::Count`].
///
/// Providers must keep build operations apart, for example by allowing one live
/// [`BuildAccessor`] at a time.
///
/// # Errors
///
/// Fails if the batch is empty, or if a provider call, split or reassignment fails.
/// Any failure abandons the operation; the accessor is dropped without being `finish`ed.
pub fn insert_batch<A, B>(
    config: &Config,
    mut accessor: A,
    points: B,
    parallelism: Parallelism,
) -> impl SendFuture<ANNResult<InsertStats>>
where
    A: for<'b> BuildAccessor<B, VectorsRef<'b>: AsMatRef<'b, f32>>,
    B: Send + Sync,
{
    let config = *config;

    async move {
        let mut parents = BTreeSet::new();

        let inserted = accessor
            .route(points, |list, size| {
                if size.get() > config.split_threshold().get() {
                    parents.insert(list);
                }
            })
            .await?;

        if !parents.is_empty() {
            let parents: Vec<_> = parents.iter().copied().collect();

            // Split: replace every parent with fitted children.
            let mut children = Vec::new();
            {
                let mut region = accessor.fill(parents.iter().copied()).await?;

                KMeansSplit::new(
                    config.split_k(),
                    config.split_iterations(),
                    config.dim(),
                    policies::NearestCentroid,
                    policies::FirstPoints,
                )
                .split(&mut region, &parents, parallelism, |parent, child| {
                    children.push((parent, child))
                })?;

                region.finish().await?;
            }

            // Reassign: each child potentially exchanges points with its nearest lists, other than
            // its siblings.
            if let ReassignCount::Count(n) = config.reassign_count() {
                // Each child's parent, to recognize siblings.
                let parent_of: BTreeMap<_, _> = children
                    .iter()
                    .map(|&(parent, child)| (child, parent))
                    .collect();

                let mut links = Links::new(children.iter().map(|&(_, child)| child));

                for (parent, child) in children {
                    accessor
                        .find(
                            child,
                            n,
                            // Skip the child itself and its siblings.
                            |id| parent_of.get(&id) != Some(&parent),
                            |id, _| {
                                links.link(child, id)?;
                                Ok(())
                            },
                        )
                        .await?;
                }

                let lists = links.lists().iter().copied();
                let mut region = accessor.fill(lists).await?;

                Linked::new(policies::NearestCentroid).reassign(
                    &mut region,
                    &links,
                    parallelism,
                )?;

                region.finish().await?;
            }
        };

        // Publish the routed points and the changes of both stages.
        accessor.finish().await?;

        Ok(InsertStats {
            inserted: inserted.get(),
            splits: parents.len(),
        })
    }
}

////////////
// Search //
////////////

/// Search the `nprobe` lists nearest the accessor's query, and append the best `k` members
/// found to `output`, nearest first. Return search work and appended-result counts.
///
/// # Errors
///
/// Fails if the scan fails, leaving `output` unchanged.
pub fn search<A, OB>(
    accessor: A,
    k: NonZeroUsize,
    nprobe: NonZeroUsize,
    output: &mut OB,
) -> impl SendFuture<ANNResult<SearchStats>>
where
    A: SearchAccessor,
    A::Id: NeighborPriorityQueueIdType,
    OB: SearchOutputBuffer<A::Id> + Send + ?Sized,
{
    async move {
        let mut queue = NeighborPriorityQueue::new(k.get());
        let stats = accessor.scan(nprobe, &mut queue).await?;

        Ok(SearchStats {
            cmps: stats.cmps,
            centroid_cmps: stats.centroid_cmps,
            lists_scanned: stats.lists_scanned,
            result_count: output.extend(queue.iter()),
        })
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::ONE;

    fn config(split_threshold: usize, split_k: usize) -> Result<Config, ConfigError> {
        Config::new(
            ONE,
            NonZeroUsize::new(split_threshold).unwrap(),
            NonZeroUsize::new(split_k).unwrap(),
            ReassignCount::None,
            ONE,
        )
    }

    #[test]
    fn new_validates_split_k() {
        // The first oversized list has split_threshold + 1 members, so k must fit it.
        for (split_threshold, split_k) in [(1, 2), (8, 2), (8, 9), (usize::MAX, usize::MAX)] {
            assert!(
                config(split_threshold, split_k).is_ok(),
                "split_k {split_k} should be valid with split_threshold {split_threshold}"
            );
        }

        for (split_threshold, split_k, expected) in [
            (8, 1, "split_k must be at least 2, got 1"),
            (1, 3, "split_k (3) must be at most split_threshold + 1 (2)"),
            (
                8,
                10,
                "split_k (10) must be at most split_threshold + 1 (9)",
            ),
        ] {
            let err = config(split_threshold, split_k).unwrap_err();
            assert_eq!(err.to_string(), expected);
        }
    }
}
