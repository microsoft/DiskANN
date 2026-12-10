/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! The IVF index: it routes points into lists, and keeps the lists near its split and merge
//! thresholds.
//!
//! Every maintenance round has the same shape. Plan each change from read-only views of the
//! router and the partition, in parallel if the caller asks, then commit the plans one at a time.
//! The router searches centroids, the partition and its store compute over stored rows, and
//! the index decides what changes and in which order.

mod config;
mod delete;
mod insert;

use std::collections::BTreeSet;

use diskann::{error::IntoANNResult, ANNResult};
use diskann_utils::views::rowmajor::{self, Matrix};
use thiserror::Error;

pub use config::{ConfigError, IvfConfig, MergeConfig, SplitConfig};

use crate::{
    centroids::{CentroidChange, CentroidRouter, FlatCentroids},
    partition::Partition,
    store::VectorStore,
    ListId, PointId,
};

/// Errors from [`IvfIndex::with_seeds`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum SeedError {
    #[error("the centroid router already holds lists")]
    RouterNotEmpty,
    #[error("an index needs at least one seed")]
    NoSeeds,
    #[error("seeds have {actual} coordinates but stored rows have {expected}")]
    Dimension { expected: usize, actual: usize },
}

diskann::convert_error!(SeedError);

/// An online IVF index: each point lives in the posting list of one centroid.
///
/// A centroid and its posting list are published together. Whenever a method returns,
/// including on error, a list is routable if and only if its posting list exists.
#[derive(Debug)]
pub struct IvfIndex<P, C = FlatCentroids> {
    partition: Partition<P>,
    centroids: C,
    config: IvfConfig,
}

/// A list whose members may move, and the lists they may move to. Each member moves to its
/// nearest destination; of equally near destinations, the earlier wins.
#[derive(Debug)]
struct Candidates {
    list: ListId,
    destinations: Vec<ListId>,
}

impl<P: VectorStore, C: CentroidRouter> IvfIndex<P, C> {
    /// An index with one empty list per row of `seeds`.
    ///
    /// # Errors
    /// `centroids` already holds lists, `seeds` is empty or not as wide as the store's rows, or
    /// a list cannot be opened.
    pub fn with_seeds(
        config: IvfConfig,
        store: P,
        centroids: C,
        seeds: rowmajor::Ref<'_, f32>,
    ) -> ANNResult<Self> {
        if centroids.iter_live().next().is_some() {
            return Err(SeedError::RouterNotEmpty.into());
        }
        if seeds.nrows() == 0 {
            return Err(SeedError::NoSeeds.into());
        }
        let expected = store.logical_dim().get();
        if seeds.ncols() != expected {
            return Err(SeedError::Dimension {
                expected,
                actual: seeds.ncols(),
            }
            .into());
        }

        let mut index = Self {
            partition: Partition::new(store),
            centroids,
            config,
        };
        for seed in seeds.rows() {
            index.open_pair(seed)?;
        }
        Ok(index)
    }

    pub fn partition(&self) -> &Partition<P> {
        &self.partition
    }

    pub fn centroids(&self) -> &C {
        &self.centroids
    }

    pub fn config(&self) -> &IvfConfig {
        &self.config
    }

    /// Open a list with centroid `center` in the router and the partition together.
    fn open_pair(&mut self, center: &[f32]) -> ANNResult<ListId> {
        let change = self.centroids.prepare_add(center).into_ann_result()?;
        let id = change.id();
        self.partition.create_list(id)?;
        change.publish();
        Ok(id)
    }

    /// Retire an empty list from the router and the partition together.
    fn retire_pair(&mut self, list: ListId) -> ANNResult<()> {
        let change = self.centroids.prepare_retire(list).into_ann_result()?;
        self.partition.retire_empty_list(list)?;
        change.publish();
        Ok(())
    }

    /// The distinct lists among `lists` whose size passes `select`, in `ListId` order.
    fn select_lists(&self, lists: &[ListId], select: impl Fn(usize) -> bool) -> Vec<ListId> {
        let selected: BTreeSet<ListId> = lists
            .iter()
            .copied()
            .filter(|&list| {
                self.partition
                    .members(list)
                    .is_some_and(|members| select(members.len()))
            })
            .collect();
        selected.into_iter().collect()
    }

    /// Pair each member of `candidates.list` with its nearest destination.
    fn plan_moves(&self, candidates: &Candidates) -> ANNResult<Vec<(PointId, ListId)>> {
        let centers = self
            .centroids
            .gather(&candidates.destinations)
            .into_ann_result()?;
        let groups = self.partition.group_by_nearest(candidates.list, &centers)?;

        Ok(candidates
            .destinations
            .iter()
            .zip(groups)
            .flat_map(|(&to, members)| members.into_iter().map(move |id| (id, to)))
            .collect())
    }
}
