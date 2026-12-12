/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! # Consolidation
//!
//! Consolidation is a graph clean-up procedure designed to patch up "holes" in the graph
//! created by deleted nodes.
//!
//! The consolidation algorithm for a node `v` is as follows:
//!
//! 1. Consider the list `U` of out-neighbors of `v` (all `u` for which there exists a
//!    directed edge `(v, u)`).
//! 2. Partition `U` into two buckets: the "live" bucket `L` containing the valid nodes in
//!    `U` and the "deleted" bucket `D` containing invalid or deleted nodes of `U`.
//! 3. If `D` is empty and `|L|` is at most [`Config::pruned_degree`], the algorithm is done.
//! 4. Otherwise, construct the candidate set `C` as
//!    ```math
//!     C = L union {c | c is valid and there exists an edge (d, c) for some d in D}
//!    ```
//!    Less formally, construct `C` as the undeleted neighbors of `v` and the undeleted
//!    neighbors of all deleted neighbors of `v`.
//! 5. If the size of the candidate set `|C|` is at least [`Config::pruned_degree`], prune
//!    `C` and assign the result as the new adjacency list of `v`. Otherwise, use `C` as the
//!    new adjacency list directly.
//!
//! The final candidate set `C` excludes `v` itself.
//!
//! ## Concurrency
//!
//! Many interactions should be considered when integrating this algorithm into a concurrent
//! environment:
//!
//! * Construction of the candidate list `C` is done incrementally using several calls to
//!   [`Access::neighbors`] and [`Access::partition_live`]. During this process, previously
//!   valid candidates can become invalid and thus invalid candidates can be part of the
//!   final consolidated adjacency list for `v`.
//!
//! * The prune algorithm is not instantaneous. Valid candidates can become invalid during
//!   prune and end up in the final adjacency list.
//!
//! * The node `v` could become invalid after the algorithm starts, rendering its data
//!   unretrievable and making pruning impossible. If pruning is attempted and the pruning
//!   view omits `v`, [`ConsolidateKind::FailedVectorRetrieval`] is returned without this
//!   invocation modifying the adjacency list.
//!
//! * Concurrent consolidations, inserts, or other mutations touching `v` can result in
//!   racing calls to [`NeighborAccessorMut::set_neighbors`].
//!
//! It is recommended that integrations protect against concurrent mutations of `v`'s
//! adjacency list and against invalidation of `v` until consolidation finishes.
//!
//! ## Relationship with Inplace Delete
//!
//! Both consolidation and [inplace delete](crate::graph::algorithms::inplace_delete) patch
//! around holes in the graph made during deletions. Consolidation works as a periodic
//! background task whereas inplace delete is designed as an eager algorithm run when
//! vectors are deleted with minimal background task needs.
//!
//! Integrations should prefer to use inplace delete, particularly when using "hard deletes"
//! (those for which data is inaccessible immediately when it is deleted but adjacency lists
//! remain readable).
//!
//! # References
//!
//! * <https://arxiv.org/abs/2105.09613>

use std::{borrow::BorrowMut, fmt::Debug};

use diskann_utils::future::SendFuture;
use hashbrown::HashSet;

use crate::{
    ANNResult, HasId,
    error::ErrorExt,
    graph::{
        AdjacencyList, Config,
        adjacencylist::Empty,
        algorithms,
        glue::{NeighborAccessorMut, PruneAccessor},
        internal::prune,
    },
    utils::{Bool, VectorId},
};

/// Run the consolidation algorithm on `id`.
///
/// The algorithm will use [`Access::neighbors`] to retrieve the adjacency list for `id`
/// as well as those for all deleted neighbors of `id`.
///
/// When pruning is needed, [`Access::PruneAccessor`] will be used to retrieve the data for
/// `id` and the candidates. [`NeighborAccessorMut::set_neighbors`] will be called at most
/// once on `id`.
///
/// This allocates a [`Workspace`] on each call. Use [`Workspace::run`] to reuse scratch
/// space allocation across multiple consolidations.
pub fn consolidate<A>(
    accessor: &mut A,
    config: &Config,
    id: A::Id,
) -> impl SendFuture<ANNResult<ConsolidateKind>>
where
    A: Access,
{
    async move { Workspace::new().run(accessor, config, id).await }
}

/// The final status of [`consolidate`] or [`Workspace::run`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConsolidateKind {
    /// Consolidation completed successfully, possibly without modifying the graph.
    Complete,

    /// Consolidation was called on a deleted or otherwise unavailable vector.
    ///
    /// This is returned when the initial call to [`Access::neighbors`] for the ID being
    /// consolidated returns `Ok(false.into())`.
    Deleted,

    /// The node was initially valid, but its data was unavailable in the pruning view.
    ///
    /// This can occur when the ID being consolidated is deleted concurrently with
    /// consolidation. This invocation does not modify the adjacency list in this case.
    FailedVectorRetrieval,
}

/// Extension point for [`consolidate`].
pub trait Access: HasId + Send {
    /// Accessor used for pruning and graph mutation.
    type PruneAccessor<'a>: PruneAccessor<Id = Self::Id>
    where
        Self: 'a;

    /// Return the [`PruneAccessor`]. This function may be called multiple times during
    /// a single consolidation.
    fn prune_accessor(&mut self) -> impl std::borrow::BorrowMut<Self::PruneAccessor<'_>> + Send;

    /// Return the neighbors for `id` in `neighbors`. Return `Ok(true.into())` if `id` is
    /// valid and its adjacency list was retrieved; otherwise, return `Ok(false.into())`.
    ///
    /// An error should only be returned for truly critical issues. Otherwise, return
    /// `Ok(false.into())` to indicate that `id` is invalid or that its adjacency list
    /// cannot be retrieved.
    ///
    /// When returning `Ok(false.into())`, `neighbors` should contain any retained adjacency
    /// list for the invalid `id`. Otherwise, it should be empty.
    fn neighbors(
        &mut self,
        id: Self::Id,
        neighbors: Empty<'_, Self::Id>,
    ) -> impl SendFuture<ANNResult<Bool>>;

    /// Partition `ids` into "live" and "deleted" buckets.
    ///
    /// Live IDs should be retained in `ids`. If `deleted.is_some()`, then any ID removed
    /// from `ids` should be put into `deleted`.
    fn partition_live(
        &mut self,
        ids: &mut AdjacencyList<Self::Id>,
        deleted: Option<Empty<'_, Self::Id>>,
    ) -> impl SendFuture<ANNResult<()>>;
}

/// Scratch space for [`consolidation`](self).
#[derive(Debug)]
pub struct Workspace<I> {
    live: AdjacencyList<I>,
    deleted: AdjacencyList<I>,
    neighborhood: HashSet<I>,
    prune: prune::Scratch<I>,
}

impl<I> Workspace<I> {
    /// Create a new workspace.
    pub fn new() -> Self {
        Self {
            live: AdjacencyList::new(),
            deleted: AdjacencyList::new(),
            neighborhood: HashSet::new(),
            prune: prune::Scratch::new(),
        }
    }

    /// Run the [`consolidation`](self) algorithm on `id`.
    ///
    /// This algorithm first attempts to retrieve the adjacency list for `id` using
    /// [`Access::neighbors`]. If it returns `Ok(false.into())`, [`ConsolidateKind::Deleted`]
    /// is returned.
    ///
    /// Otherwise, [`Access::neighbors`] will be used to retrieve the adjacency list for
    /// all invalid (according to [`Access::partition_live`]) neighbors of `id`. The final
    /// candidate list is formed from the valid nodes in the union of all neighbors
    /// retrieved, excluding `id` itself.
    ///
    /// If pruning is required, [`Access::PruneAccessor`] will be used to retrieve the data
    /// for `id` and the candidates. If the returned pruning view omits `id`, the result is
    /// [`ConsolidateKind::FailedVectorRetrieval`].
    ///
    /// Unless the algorithm exits early, the candidate list is pruned if needed and written
    /// to `id`'s adjacency list through [`NeighborAccessorMut::set_neighbors`].
    ///
    /// # Errors
    ///
    /// Propagates errors from adjacency retrieval, validity partitioning, pruning, and
    /// writeback.
    pub fn run<A>(
        &mut self,
        access: &mut A,
        config: &Config,
        id: A::Id,
    ) -> impl SendFuture<ANNResult<ConsolidateKind>>
    where
        I: VectorId,
        A: Access<Id = I>,
    {
        self.run_inner(access, config, id)
    }

    async fn run_inner<A>(
        &mut self,
        access: &mut A,
        config: &Config,
        id: A::Id,
    ) -> ANNResult<ConsolidateKind>
    where
        I: VectorId,
        A: Access<Id = I>,
    {
        // Try to retrieve the adjacency list for `id`.
        if !access.neighbors(id, self.live.as_empty()).await?.get() {
            return Ok(ConsolidateKind::Deleted);
        }

        // Reset scratch.
        self.deleted.clear();
        self.neighborhood.clear();

        // Partition the adjacency list.
        access
            .partition_live(&mut self.live, Some(self.deleted.as_empty()))
            .await?;

        // If all neighbors are valid and we're within `pruned_degree`, there's nothing
        // to be done.
        if self.deleted.is_empty() && self.live.len() <= config.pruned_degree().get() {
            return Ok(ConsolidateKind::Complete);
        }

        // Build the two-hop neighborhood.
        self.neighborhood.extend(self.live.iter().copied());

        for &deleted in self.deleted.iter() {
            // Retrieve all neighbors of invalid entries.
            let _ = access.neighbors(deleted, self.live.as_empty()).await?;

            self.neighborhood.extend(self.live.iter().copied());
        }

        // Remove self-loop if it snuck in.
        self.neighborhood.remove(&id);
        self.live
            .replace_from_iter_unique(self.neighborhood.iter().copied());

        // Partition all candidates in a single call to `partition_live`. Doing this as late
        // as possible can help keep the resulting partition as up-to-date as possible.
        access.partition_live(&mut self.live, None).await?;

        let mut prune_accessor = access.prune_accessor();
        let update: &[I] = {
            // FIXME: Use of `pruned_degree` is probably incorrect but copied over from an
            // earlier version of this algorithm. Kept for consistency.
            if self.live.len() < config.pruned_degree().get() {
                &self.live
            } else {
                // Force saturation is mainly used for the retry insert logic.
                //
                // No need to force during consolidation.
                let options = prune::Options {
                    force_saturate: false,
                };

                if algorithms::insert::robust_prune_list(
                    prune_accessor.borrow_mut(),
                    id,
                    &self.live,
                    &mut self.prune,
                    options,
                    config,
                )
                .await
                .allow_transient("vector retrieval is allowed to fail during consolidate")?
                .is_none()
                {
                    return Ok(ConsolidateKind::FailedVectorRetrieval);
                }

                &self.prune.neighbors
            }
        };

        prune_accessor
            .borrow_mut()
            .neighbors()
            .borrow_mut()
            .set_neighbors(id, update)
            .await?;

        Ok(ConsolidateKind::Complete)
    }
}

impl<I> Default for Workspace<I> {
    fn default() -> Self {
        Self::new()
    }
}
