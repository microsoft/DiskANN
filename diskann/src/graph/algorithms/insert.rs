/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! # Insertion
//!
//! At a high level, a data point `v` is inserted into the graph by computing a set of
//! neighbors `U` for `v` and attempting to add directed edges:
//!
//! * `v => u` for all `u in U` (forward edges)
//! * `u => v` for up to [`max_backedges`](Config::max_backedges) nodes `u in U`
//!   (backward edges, which may be removed by pruning)
//!
//! These edges support reaching `v` from its neighbors and navigating from `v` to them.
//! The algorithm does not guarantee graph reachability.
//!
//! The candidate set `U` is determined by first running a typical graph search with `v` as
//! the query (see [`Knn`](crate::graph::search::Knn)). The initial candidate pool `C` is
//! taken from all nodes expanded during this search as opposed to taking just the best
//! results since a larger candidate pool generally results in higher quality graphs. The
//! candidate pool is then provided to the robust prune algorithm to obtain the final set `U`.
//!
//! During the backedge phase, whenever the modified adjacency list for a node `u` in `U`
//! exceeds the configured maximum degree, it too is provided to the robust prune algorithm
//! to bring it back down to a target degree.
//!
//! ## Use
//!
//! User extension is provided via [`Access`] for configuring search and prune. One-off
//! insertions can be done via [`insert`]. Alternatively, a [`Workspace`] can be created and
//! used across multiple calls to [`Workspace::run`] to amortize workspace allocation.
//!
//! ## Parameters
//!
//! Factors influencing the quality of search:
//!
//! * [`l_build`](Config::l_build): The size of the priority queue used as the stopping
//!   criterion for the search phase. Higher values result in higher quality candidates at
//!   the cost of extra search time.
//!
//! * [`pruned_degree`](Config::pruned_degree): The target adjacency list size after pruning.
//!
//! * [`max_degree`](Config::max_degree): The threshold at which a prune is triggered. Having
//!   this be larger than `pruned_degree` is recommended since it provides some buffer room
//!   for adjacency list lengths to grow during the back edge phase before triggering a prune.
//!
//!   Setting this equal to `pruned_degree` triggers pruning whenever a new back edge
//!   makes the adjacency list exceed that degree, increasing build time.
//!
//!   Standard values include [`crate::graph::config::MaxDegree::default_slack`].
//!
//! * [`max_occlusion_size`](Config::max_occlusion_size): The maximum number of candidates
//!   provided to prune. Since the search phase of candidate generation uses all expanded
//!   nodes, a smaller occlusion size can improve performance but may degrade quality.
//!
//! * [`prune_kind`](Config::prune_kind): The type of pruning rule that gets applied.
//!   This is closely tied to the distance metric used to compare similarity of the underlying
//!   neighbors. Using the wrong kind can be disastrous for recall. See:
//!   [`crate::graph::config::PruneKind`].
//!
//! * [`alpha`](Config::alpha): The ratio used to prune candidates. The default value of
//!   1.2 is usually sufficient.
//!
//! * [`max_backedges`](Config::max_backedges): An upper bound on the number of candidates
//!   in `U` that backward edges will be attempted for. Lowering this bound results in
//!   fewer backward-edge attempts and thus fewer opportunities for pruning. This may reduce
//!   build time but may come with a reduction in graph quality.
//!
//! ## Concurrency
//!
//! The algorithms in this module mutate the graph through separate interactions with
//! [`NeighborAccessorMut`]. Particularly during the backedge phase, other concurrent inserts
//! may attempt to modify the same adjacency lists.
//!
//! It's recommended that callers maintain the following behavior:
//!
//! * While inserting a vector `v`, it should be protected against redundant insertion or
//!   deletion until the insert algorithm completes.
//!
//! * Prunes during the back edge phase are currently not performed in a mutually exclusive
//!   way. That is, the adjacency list retrieval for `u` and its corresponding set with the
//!   pruned list happen in two separate calls.
//!
//!   This is considered a bug in the [`NeighborAccessorMut`] API and will be fixed in the
//!   future.
//!
//! * DiskANN currently does not gracefully handle cases where the adjacency list for a node
//!   `u` becomes unavailable during insertion (say due to deletion). This will be fixed in
//!   the future.
//!
//! ## Error Handling
//!
//! Because the default behavior spreads the mutation of the graph across multiple calls,
//! an error can leave the graph partially modified. This is generally tolerable in small
//! quantities. The adjacency list for `v` is set first, followed by the back-edges. If
//! failure occurs during a back-edge operation, the forward adjacency write for `v` has
//! already succeeded.
//!
//! Implementations that need stronger guarantees can implement [`NeighborAccessorMut`] in
//! a way that mutations do not eagerly modify the graph. After insertion, the resulting
//! delta list may potentially be applied transactionally. DiskANN does not currently provide
//! tooling to help with this.
//!
//! # References
//!
//! * <https://arxiv.org/abs/2105.09613>
//! * <https://papers.nips.cc/paper_files/paper/2019/file/09853c7fb1d3f8ee67a61b6bf4a7f8e6-Paper.pdf>

use std::{borrow::BorrowMut, fmt::Debug, num::NonZeroUsize};

use diskann_utils::{
    Reborrow,
    future::{AssertSend, SendFuture},
};
use diskann_vector::DistanceFunction;
use hashbrown::HashSet;

use crate::{
    ANNResult, HasId,
    error::ErrorExt,
    graph::{
        AdjacencyList, Config, algorithms,
        glue::{NeighborAccessor, NeighborAccessorMut, PruneAccessor, SearchAccessor},
        internal::prune,
        search::{
            record,
            scratch::{self, PriorityQueueConfiguration, SearchScratch},
        },
        workingset::View,
    },
    internal,
    neighbor::Neighbor,
    tracked_trace,
    utils::{IntoUsize, VectorId},
};

/// Insert a vector into the index with the given `id`.
///
/// The search accessor must use the value for `id` as its query, and the item must already
/// be retrievable through the prune accessor.
///
/// This allocates a new [`Workspace`] on each call. Use [`Workspace::run`] to reuse scratch
/// space allocation across multiple inserts.
pub fn insert<A>(accessor: &mut A, config: &Config, id: A::Id) -> impl SendFuture<ANNResult<()>>
where
    A: Access,
{
    async move { Workspace::new().run(accessor, config, id).await }
}

/// Extension point for [`insert`] with two configuration points:
///
/// * [`SearchAccessor`]: Accessor for the graph exploration phase of insertion.
/// * [`PruneAccessor`]: Accessor for initial candidate pruning and back-edge pruning.
///
/// Both accessors must operate on the same graph. The search accessor's query must
/// represent the item being inserted, which must be retrievable through the prune accessor.
///
/// Insertion may make many calls to [`Self::search_accessor`] and [`Self::prune_accessor`].
/// Implementations should be relatively efficient by either returning a mutable reference
/// to the requested accessor or by making the relevant accessors cheap to construct.
pub trait Access: HasId + Send {
    /// Accessor used for the graph exploration phase.
    type SearchAccessor<'a>: SearchAccessor<Id = Self::Id>
    where
        Self: 'a;

    /// Accessor used for all pruning and graph mutation.
    type PruneAccessor<'a>: PruneAccessor<Id = Self::Id>
    where
        Self: 'a;

    /// Return the [`SearchAccessor`]. This function may be called multiple times during
    /// a single insertion.
    fn search_accessor(&mut self) -> impl std::borrow::BorrowMut<Self::SearchAccessor<'_>> + Send;

    /// Return the [`PruneAccessor`]. This function may be called multiple times during
    /// a single insertion.
    fn prune_accessor(&mut self) -> impl std::borrow::BorrowMut<Self::PruneAccessor<'_>> + Send;
}

/// Scratch space for [`insertion`](self).
#[derive(Debug)]
pub struct Workspace<I>
where
    I: VectorId,
{
    search: SearchScratch<I>,
    prune: prune::Scratch<I>,
    additional: Vec<I>,
}

impl<I> Workspace<I>
where
    I: VectorId,
{
    /// Create a new workspace.
    pub fn new() -> Self {
        Self {
            search: SearchScratch::new(PriorityQueueConfiguration::Fixed(0), None),
            prune: prune::Scratch::new(),
            additional: Vec::new(),
        }
    }

    /// Run the [`insertion`](self) algorithm on the item referenced by `id`.
    ///
    /// The accessor requirements are the same as for [`insert`].
    pub fn run<A>(
        &mut self,
        accessor: &mut A,
        config: &Config,
        id: A::Id,
    ) -> impl SendFuture<ANNResult<()>>
    where
        A: Access<Id = I>,
    {
        self.run_inner(accessor, config, id)
    }

    async fn run_inner<A>(&mut self, accessor: &mut A, config: &Config, id: A::Id) -> ANNResult<()>
    where
        A: Access<Id = I>,
    {
        self.find_insert_candidates(accessor, id, config, std::iter::empty())
            .await?;

        let new_neighbors = std::mem::take(self.candidates());

        tracked_trace!(
            "Inserting out edges for vector_id: {} new_out_neighbors: {:?}",
            id,
            new_neighbors,
        );

        let mut prune = accessor.prune_accessor();

        // insert out edges
        prune
            .borrow_mut()
            .neighbors()
            .borrow_mut()
            .set_neighbors(id, &new_neighbors)
            .await?;

        // Number of back edges this insert is allowed to add
        let num_back_edges = config.max_backedges().get();

        // add edges from `new_neighbors` to `id` and prune if necessary
        for source in new_neighbors.iter().take(num_back_edges) {
            add_edge_and_prune(
                prune.borrow_mut(),
                std::slice::from_ref(&id),
                *source,
                self.prune(),
                None,
                config,
            )
            .await?;
        }
        Ok(())
    }

    #[doc(hidden)]
    pub async fn prune_node<A>(&mut self, accessor: &mut A, config: &Config, id: I) -> ANNResult<()>
    where
        A: PruneAccessor<Id = I>,
    {
        let mut neighbors = AdjacencyList::new();
        accessor
            .neighbors()
            .borrow_mut()
            .get_neighbors(id, neighbors.as_empty())
            .await?;

        if neighbors.len() <= config.pruned_degree().get() {
            return Ok(());
        }

        let options = prune::Options {
            force_saturate: false,
        };

        robust_prune_list(accessor, id, &neighbors, &mut self.prune, options, config)
            .await
            .escalate("targeted prune does not support transient errors")?;

        accessor
            .neighbors()
            .borrow_mut()
            .set_neighbors(id, self.candidates())
            .await?;

        Ok(())
    }

    /// Return the candidates discovered during search.
    ///
    /// This is only valid after a successful run of [`Self::find_insert_candidates`].
    pub(crate) fn candidates(&mut self) -> &mut AdjacencyList<I> {
        &mut self.prune.neighbors
    }

    /// Return the prune scratch in an undefined state.
    ///
    /// The returned [`prune::Scratch`] should **only** be used for unrelated pruning operations.
    pub(crate) fn prune(&mut self) -> &mut prune::Scratch<I> {
        &mut self.prune
    }

    /// Perform graph search and pruning using `accessor` to generate the outgoing neighbors `U`
    /// for `id`.
    ///
    /// # Scratch Usage
    ///
    /// * [`Self::prune`] - **Clobbered** - **Output** available in [`Self::candidates`].
    /// * [`Self::search`] - **Clobbered**.
    /// * [`Self::additional`] - **Clobbered** (storage for the result of `extras`).
    pub(crate) async fn find_insert_candidates<A, Itr>(
        &mut self,
        accessor: &mut A,
        id: I,
        config: &Config,
        extras: Itr,
    ) -> ANNResult<()>
    where
        A: Access<Id = I>,
        Itr: IntoIterator<Item = I>,
    {
        // Materialize the extras iterator into `additional` and then drop into the inner
        // method. This avoids some unnecessary monomorphizations for the main work function.
        self.additional.clear();
        self.additional.extend(extras);
        self.find_insert_candidates_inner(accessor, id, config)
            .await
    }

    /// # Scratch
    ///
    /// * [`Self::additional`] - **Input** for candidates to consider in addition to those
    ///   discovered during search. Additional candidates are prioritized for retrieval.
    /// * [`Self::search`] - **Clobbered**.
    /// * [`Self::prune`] - **Clobbered** - **Output** available in [`prune::Scratch::neighbors`].
    ///
    /// # FIXME
    ///
    /// Get rid of the insert retry loop. No one uses it.
    async fn find_insert_candidates_inner<A>(
        &mut self,
        accessor: &mut A,
        id: I,
        config: &Config,
    ) -> ANNResult<()>
    where
        A: Access<Id = I>,
    {
        let insert_retry = config.experimental_insert_retry();
        let num_insert_attempts = insert_retry.map_or(1, |v| v.max_retries().get());

        // This will be overwritten in the first iteration of search.
        let mut l_build = 0;

        for attempt in 0..num_insert_attempts {
            // Search Phase
            {
                let mut searcher = accessor.search_accessor();

                // Decide whether or not we've sized our scratch data structures.
                //
                // This requires access to the `SearchAccessor`, so we wait until the first attempt
                // to avoid calling `Access::search_accessor` unnecessarily.
                if attempt == 0 {
                    let num_start_ids = searcher.borrow_mut().num_starting_points().await?;

                    self.search.clear();
                    self.search.resize(config.l_build().get() + num_start_ids);
                    self.search
                        .visited
                        .reserve(scratch::estimate_node_visited_set_size(
                            config.max_degree().get(),
                            config.l_build().get(),
                        ));
                    l_build = self.search.best.search_l();

                    self.prune
                        .pool
                        .reserve(algorithms::estimate_visited_set_capacity(
                            config,
                            Some(l_build),
                        ));
                }

                algorithms::search(
                    searcher.borrow_mut(),
                    NonZeroUsize::MIN,
                    &mut self.search,
                    &mut record::VisitedRef::new_cleared(&mut self.prune.pool),
                )
                .await?;
            }

            let options = prune::Options {
                force_saturate: insert_retry.is_some_and(|v| v.should_saturate(attempt)),
            };

            // Search candidates are pushed directly into `self.prune.pool`, so `self.prune`
            // can be passed directly.
            //
            // Pruned results are available in `self.prune.neighbors`.
            robust_prune_with(
                accessor.prune_accessor().borrow_mut(),
                id,
                &self.additional,
                &mut self.prune,
                options,
                config,
            )
            .await
            .escalate("self element must be retrievable during insert algorithms")?;

            let should_retry =
                insert_retry.is_some_and(|v| v.should_retry(attempt, self.prune.neighbors.len()));
            if !should_retry {
                break;
            }

            l_build *= 2;
            self.search.resize(l_build);
            self.search.clear();
        }

        Ok(())
    }
}

impl<I> Default for Workspace<I>
where
    I: VectorId,
{
    fn default() -> Self {
        Self::new()
    }
}

/// Retain only valid candidates in `list`.
pub(crate) trait RetainCandidates<I>: Send + Sync {
    /// Retain only valid candidates in `list`. Return `true` if any item was removed.
    fn retain_candidates(&self, list: &mut AdjacencyList<I>) -> bool;
}

/// Implementation of [`RetainCandidates`] that excludes a borrowed item or set of items.
pub(crate) struct Exclude<'a, I>(&'a I);

impl<'a, I> Exclude<'a, I> {
    pub(crate) fn new(exclusion: &'a I) -> Self {
        Self(exclusion)
    }
}

impl<I> RetainCandidates<I> for Exclude<'_, HashSet<I>>
where
    I: std::hash::Hash + Eq + Send + Sync,
{
    fn retain_candidates(&self, list: &mut AdjacencyList<I>) -> bool {
        let len = list.len();
        list.retain(|i| !self.0.contains(i));
        list.len() != len
    }
}

impl<I> RetainCandidates<I> for Exclude<'_, I>
where
    I: PartialEq + Send + Sync,
{
    fn retain_candidates(&self, list: &mut AdjacencyList<I>) -> bool {
        let len = list.len();
        list.retain(|i| i != self.0);
        list.len() != len
    }
}

/// Add unique edges from `source` to each entry in `targets`. If the result exceeds
/// [`Config::max_degree`], prune the union of the existing out-edges of `source` and
/// `targets` to at most [`Config::pruned_degree`].
///
/// If `retain` is provided, it will be used to additionally filter candidates from the
/// union of edges. This is used in deletion algorithms to avoid creating edges to
/// nodes that will be deleted.
///
/// # Concurrency Issues
///
/// The current neighbors of `source` are retrieved via [`NeighborAccessor::get_neighbors`]
/// with mutation facilitated by [`NeighborAccessorMut::set_neighbors`] or
/// [`NeighborAccessorMut::append_vector`] depending on whether or not pruning is needed.
///
/// The time difference between these accesses introduces a race in which the adjacency
/// list of `source` can change between retrieval and mutation.
///
/// This is planned to be addressed in the future.
pub(crate) fn add_edge_and_prune<A>(
    accessor: &mut A,
    targets: &[A::Id],
    source: A::Id,
    scratch: &mut prune::Scratch<A::Id>,
    retain: Option<&dyn RetainCandidates<A::Id>>,
    config: &Config,
) -> impl SendFuture<ANNResult<()>>
where
    A: PruneAccessor,
{
    async move {
        // FIXME: Amortize this allocation.
        let mut adj_list = AdjacencyList::with_capacity(config.max_degree().get());
        accessor
            .neighbors()
            .borrow_mut()
            .get_neighbors(source, adj_list.as_empty())
            .await?;

        let num_new_edges = adj_list.extend_from_slice(targets);
        let did_remove = if let Some(retain) = retain {
            retain.retain_candidates(&mut adj_list)
        } else {
            false
        };

        if num_new_edges == 0 && !did_remove {
            tracked_trace!(
                "Skipping edge insertion from {} to {:?} all edges already exist",
                source,
                targets,
            );
            return Ok(());
        }

        if adj_list.len() <= config.max_degree().get() {
            // No pruning is needed; we can just append.
            tracked_trace!("Appending back-edge from {} to {:?}.", source, targets,);
            if did_remove {
                accessor
                    .neighbors()
                    .borrow_mut()
                    .set_neighbors(source, &adj_list)
                    .await?;
            } else if let Some(edges) = adj_list.last(num_new_edges) {
                accessor
                    .neighbors()
                    .borrow_mut()
                    .append_vector(source, edges)
                    .await?;
            }
        } else {
            // During back-edge insertion, we are working with a limited number
            // of candidates and trying to keep the best of said candidates.
            //
            // No need to enable saturation.
            let options = prune::Options {
                force_saturate: false,
            };

            // Skip the final `set` if `robust_prune_list` fails with a transient error.
            if robust_prune_list(accessor, source, &adj_list, scratch, options, config)
                .await
                .allow_transient("vector may already be unavailable in hard-delete providers")?
                .is_some()
            {
                tracked_trace!(
                    "Setting new AdjList for vector_id {} to {:?}.",
                    source,
                    scratch.neighbors
                );

                accessor
                    .neighbors()
                    .borrow_mut()
                    .set_neighbors(source, &scratch.neighbors)
                    .await?;
            }
        }

        Ok(())
    }
}

//-------//
// Prune //
//-------//

/// Run the pruning algorithm on [`prune::Context::pool`] and write the pruned
/// list into [`prune::Context::neighbors`].
///
/// # Errors
///
/// Forwards errors from [`PruneAccessor::fill`].
pub(super) fn robust_prune<A>(
    accessor: &mut A,
    location: A::Id,
    mut context: prune::Context<'_, A::Id>,
    options: prune::Options,
    config: &Config,
) -> impl SendFuture<ANNResult<()>>
where
    A: PruneAccessor,
{
    async move {
        // Early exit.
        if context.pool.is_empty() {
            context.neighbors.clear();
            return Ok(());
        }

        let (view, computer) = accessor
            .fill(context.pool.iter().map(|n| *n.id()))
            .send()
            .await?;

        occlude_list::<A::View<'_>, A::Id, _, _>(
            &computer,
            &mut context,
            view,
            |id| id == location,
            options,
            config,
        );

        Ok(())
    }
}

/// A specialization of [`robust_prune`] that prunes the IDs in an [`AdjacencyList`].
///
/// The resulting candidate list will be placed into `scratch`'s
/// [`prune::Scratch::neighbors`] field.
///
/// All other fields of `scratch` are clobbered.
///
/// For a nonempty `list`, this first retrieves `location` and all IDs in `list` via
/// [`PruneAccessor::fill`] and then computing distances to populate the candidate pool.
///
/// # Errors
///
/// Forwards errors from [`PruneAccessor::fill`]. If `list` is nonempty and `location` was
/// not made available during [`PruneAccessor::fill`],
/// [`prune::ListError::FailedVectorRetrieval`] is returned to delegate escalation to the caller.
pub(super) fn robust_prune_list<A>(
    accessor: &mut A,
    location: A::Id,
    list: &AdjacencyList<A::Id>,
    scratch: &mut prune::Scratch<A::Id>,
    options: prune::Options,
    config: &Config,
) -> impl SendFuture<Result<(), prune::ListError<A::Id>>>
where
    A: PruneAccessor,
{
    async move {
        // Early exit.
        if list.is_empty() {
            scratch.neighbors.clear();
            return Ok(());
        }

        // Fetch into the working set, including the source location.
        let (view, computer) = accessor
            .fill(internal::chain(
                std::iter::once(location),
                list.iter().copied(),
            ))
            .send()
            .await?;

        scratch.pool.clear();
        scratch.pool.reserve(list.len());

        // Look up the source vector from the working set and compute distances.
        {
            let vector = match view.get(location) {
                Some(v) => v,
                None => return Err(prune::ListError::failed_retrieval(location)),
            };

            for id in list.iter().filter(|&&i| i != location) {
                if let Some(other) = view.get(*id) {
                    scratch.pool.push(Neighbor::new(
                        *id,
                        computer.evaluate_similarity(vector.reborrow(), other.reborrow()),
                    ));
                }
            }
        }

        // Note: Turbofish needed to help inference.
        occlude_list::<A::View<'_>, A::Id, _, _>(
            &computer,
            &mut scratch.as_context(config.max_occlusion_size().get()),
            view,
            |id| id == location,
            options,
            config,
        );

        Ok(())
    }
}

/// A specialization of [`robust_prune`] that prunes using recorded search candidates and
/// optional extra candidates.
///
/// The resulting candidate list will be placed into `scratch`'s
/// [`prune::Scratch::neighbors`] field.
///
/// All other fields of `scratch` are clobbered.
///
/// If `extras` is empty, this delegates to [`robust_prune`] using `scratch.pool`.
///
/// Otherwise, this requests a view through [`PruneAccessor::fill`], yielding `id` first,
/// then `extras`, then the candidates in `scratch.pool`. The entire retrieval sequence,
/// including `id`, is capped at [`Config::max_occlusion_size`].
///
/// Distances from `id` to each available extra are computed and pushed into `scratch.pool`
/// before pruning. This allows batch neighbors to participate alongside search results.
/// The combined pool is sorted by distance and truncated to [`Config::max_occlusion_size`]
/// before pruning; retrieval priority does not give extras priority in that ordering.
///
/// # Errors
///
/// Forwards errors from [`PruneAccessor::fill`]. If `extras` is nonempty and `id` cannot
/// be retrieved, [`prune::ListError::FailedVectorRetrieval`] is returned.
///
/// # FIXME
///
/// This method is awkward since it manually uses [`PruneAccessor::fill`] to populate extra
/// distances. Moving this functionality into a prune trait would put it under caller
/// control for efficiency, clarify the intent, and avoid fetching `id`.
pub(super) fn robust_prune_with<A>(
    accessor: &mut A,
    id: A::Id,
    extras: &[A::Id],
    scratch: &mut prune::Scratch<A::Id>,
    options: prune::Options,
    config: &Config,
) -> impl SendFuture<Result<(), prune::ListError<A::Id>>>
where
    A: PruneAccessor,
{
    async move {
        if extras.is_empty() {
            robust_prune(
                accessor,
                id,
                scratch.as_context(config.max_occlusion_size().get()),
                options,
                config,
            )
            .await?;

            return Ok(());
        }

        // FIXME: We should really sort `scratch.pool`. This is kept to be behavior
        // preserving with an earlier version of the code during a large refactor.
        let (view, computer) = accessor
            .fill(
                internal::chain(
                    std::iter::once(id),
                    internal::chain(extras.iter().copied(), scratch.pool.iter().map(|n| *n.id())),
                )
                .take(config.max_occlusion_size().get()),
            )
            .await?;

        {
            let this_vector = view
                .get(id)
                .ok_or_else(|| prune::ListError::failed_retrieval(id))?;

            for &extra in extras.iter() {
                if let Some(element) = view.get(extra) {
                    scratch.pool.push(Neighbor::new(
                        extra,
                        computer.evaluate_similarity(this_vector.reborrow(), element.reborrow()),
                    ))
                }
            }
        }

        occlude_list::<A::View<'_>, A::Id, _, _>(
            &computer,
            &mut scratch.as_context(config.max_occlusion_size().get()),
            view,
            |i| i == id,
            options,
            config,
        );

        Ok(())
    }
}

/// Private implementation of the DiskANN pruning algorithm.
///
/// Run the pruning algorithm using [`prune::Context::pool`] as the list of candidates.
/// The `computer` will be used to perform distance computations, pulling elements
/// from `map`. The closure `exclude` can be used to filter out unwanted ids from
/// the candidate list.
///
/// # Output
///
/// After returning, the pruned neighbors can be found in [`prune::Context::neighbors`].
///
/// ## Clobbers
///
/// Clobbers the following scratch fields:
///
/// * [`prune::Context::states`]
/// * [`prune::Context::neighbors`] - This is used for the output.
///
/// ## Note
///
/// The API for this function is a little awkward in an effort to minimize
/// allocations. Non-trivial inputs, scratch space, and output all reside within
/// [`prune::Context`].
///
/// # Options
///
/// This algorithm saturates the adjacency list if configured in the global
/// configuration or if forced via [`prune::Options`].
pub(super) fn occlude_list<M, I, C, F>(
    computer: &C,
    context: &mut prune::Context<'_, I>,
    map: M,
    exclude: F,
    options: prune::Options,
    config: &Config,
) where
    M: View<I>,
    I: VectorId,
    C: for<'a, 'b> DistanceFunction<M::ElementRef<'a>, M::ElementRef<'b>, f32>,
    F: Fn(I) -> bool,
{
    assert!(
        context.pool.len() <= u16::MAX.into_usize(),
        "this has an upper bound set by `diskann::graph::Config` and should not exceed `u16::MAX`"
    );

    let prune::Context {
        pool,
        states,
        neighbors,
    } = context;

    if pool.is_empty() {
        neighbors.clear();
        return;
    }

    let alpha = config.alpha();
    let degree = config.pruned_degree().get();

    states.clear();
    states.resize(pool.len(), prune::State::default());

    // To avoid many hash lookups, we pull out just the candidates we're going to prune
    // into an auxiliary vector which can be accessed linearly.
    //
    // Iteration preserves the pool's nearest-first order. Pruning stores results
    // by cache position and resolves each position to its ID afterward.
    let mut storage = Vec::with_capacity(pool.len());
    let cache = pool.map_in(
        &mut storage,
        |id| if exclude(*id) { None } else { map.get(*id) },
    );

    let found = prune::robust_prune(
        cache,
        states,
        degree,
        alpha,
        config.prune_kind(),
        |neighbor: &M::Element<'_>, result: &M::Element<'_>| {
            computer.evaluate_similarity((*neighbor).reborrow(), result.reborrow())
        },
    );

    let mut guard = neighbors.resize(found);
    std::iter::zip(guard.iter_mut(), states.iter()).for_each(|(d, s)| {
        *d = *pool[s.neighbor.into_usize()].id();
    });
    guard.finish(found);

    debug_assert!(neighbors.len() <= degree, "max degree bound violated");

    // Post processing saturation if enabled.
    if options.force_saturate || (config.saturate_after_prune() && alpha > 1.0f32) {
        for neighbor in context.pool.iter() {
            if neighbors.len() >= degree {
                break;
            }

            if !exclude(*neighbor.id()) {
                // `AdjacencyList` filters out duplicates. No need to explicitly
                // check.
                neighbors.push(*neighbor.id());
            }
        }
    }
}
