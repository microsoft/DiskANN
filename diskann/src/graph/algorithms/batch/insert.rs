/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! # Batch Insert
//!
//! One issue that can occur in [standard insert](crate::graph::algorithms::insert) is
//! contention over adjacency lists during back edge insertion. Two unrelated inserts `a`
//! and `b` may attempt to add a back edge to the same node `v`. If the first one (say `a`)
//! triggers a prune, it can either block `b`'s edge addition or lead to `b` running
//! an independent racing prune, wasting work.
//!
//! Batch insertion avoids competing updates within a batch by coordinating work across
//! multiple inserts. Independent insertions or batches can still race with these updates.
//! It operates in two main phases: forward edge generation/application and back edge
//! application.
//!
//! ## Forward Edge Generation/Application
//!
//! For a batch of insertion IDs `B`, forward edge calculation simply involves running the
//! discovery phase of insert for each entry in `B`. Instead of eagerly applying the computed
//! forward edges to the graph, they are buffered in [`ForwardLists`]. This phase can be
//! parallelized across all IDs in `B` with the results [combined](ForwardLists::extend).
//!
//! [`Workspace::find_forward_edges`] can be called in a loop to generate one forward list
//! per item on a worker thread. Callers collect the returned lists into [`ForwardLists`].
//!
//! ### Intra-Batch Candidates
//!
//! Candidate discovery via graph search can only find candidates that are already reachable
//! in the graph. When items are just inserted, they are unreachable, preventing forward edges
//! from being formed within a batch.
//!
//! [Intra-batch candidates](crate::graph::Config::intra_batch_candidates) allow a limited
//! number of items within the batch to be used as candidates for forward edges.
//!
//! Currently, this works by taking a positional window around the current entry in the batch.
//! For example, suppose the batch has 6 IDs with a setting of three intra-batch candidates.
//! When inserting the ID at position 3 of the batch, the IDs at positions 1, 2, and 4 will
//! be used as additional candidates.
//! ```text
//!               Current Position
//!                      |
//! +-------------------------------------+
//! |    0    1    2     3     4     5    |
//! +-------------------------------------+
//!           |    |           |
//!           +----+-----------+
//!  Additional candidates with intra-batch candidates.
//! ```
//! This sliding window wraps around the edges of the batch.
//!
//! When the batch size is very high or the inserted data has high self similarity, it is
//! recommended to set this to a moderate value such as 32 to encourage edges within a
//! batch. However, setting this too high can slow down ingestion for high batch sizes.
//!
//! ### Bootstrap
//!
//! The first few batches inserted into an empty graph run into a particular challenge: not
//! enough items are discoverable during graph traversal to make the graph "self sustaining".
//! This particularly occurs for the first batch. Consider the following:
//!
//! * An empty graph with a maximum degree of 32 with no intra-batch candidates.
//! * Insertion of a batch `B` of size 128.
//! * Each generated forward list for an element in `B` contains a single edge to the start
//!   point.
//! * During back edge application, the start point can only form edges to at most 32 of the
//!   128 inserted items. As a result, at least 96 elements in the batch become disconnected.
//!
//! This problem gets worse the larger the batch.
//!
//! We attempt to deal with this problem through a bootstrap phase. When the number of
//! distinct back-edge sources is found to be particularly small, bootstrap will recompute
//! forward edges by considering all items in the batch. In the above example, we will detect
//! that only the start point has pending back edges. The forward lists will be recalculated
//! with all other batch items as candidates. This helps increase the inter-connectivity of
//! items within the batch and helps bootstrap overall graph connectivity.
//!
//! [`Candidates::check`] may be used to run our bootstrap check heuristics. If bootstrap
//! is needed, [`Workspace::bootstrap`] should be used on all items in the batch.
//!
//! ### Application
//!
//! Once the forward edges have been computed, they should be applied to the graph using
//! [`set_neighbors`](crate::graph::glue::NeighborAccessorMut::set_neighbors).
//!
//! ## Back Edges Application
//!
//! The edges in [`ForwardLists`] can be inverted and grouped into [`BackLists`]. Each
//! [`BackList`] can then be applied using [`Workspace::apply_back_edges`].
//! ```
//! use diskann::graph::{
//!     AdjacencyList,
//!     algorithms::batch::insert::{ForwardList, ForwardLists, BackLists}
//! };
//!
//! // Collect forward lists.
//! let f1: ForwardLists<u32> = [
//!     ForwardList::new(10, AdjacencyList::from_iter_untrusted([1, 2, 3])),
//!     ForwardList::new(5, AdjacencyList::from_iter_untrusted([1, 2, 3])),
//! ].into_iter().collect();
//!
//! let f2: ForwardLists<u32> = [
//!     ForwardList::new(10, AdjacencyList::from_iter_untrusted([1, 2, 3, 4])),
//!     ForwardList::new(7, AdjacencyList::from_iter_untrusted([1, 2])),
//! ].into_iter().collect();
//!
//! // Invert the forward edges into back edges.
//! let mut back: BackLists<_> = f1.iter().collect();
//! back.extend(f2.iter());
//!
//! let mut all: Vec<_> = back.skip_bootstrap().collect();
//! all.sort_by_key(|list| *list.source());
//!
//! assert_eq!(all.len(), 4, "there are four unique destinations in the forward edges");
//! assert_eq!(all[0].source(), &1);
//! assert_eq!(all[0].destinations(), &[10, 5, 7], "redundant edges removed");
//!
//! assert_eq!(all[2].source(), &3);
//! assert_eq!(all[2].destinations(), &[10, 5]);
//!
//! assert_eq!(all[3].source(), &4);
//! assert_eq!(all[3].destinations(), &[10]);
//! ```
//!
//! ## Parameters
//!
//! * [`Config::intra_batch_candidates`]: The number of intra-batch candidates to use.
//!
//! * [`Config::max_minibatch_par`]: The number of tasks to spawn for parallel processing.
//!   This is currently only applicable when using the "standard" implementation described
//!   below.
//!
//! # Standard Implementation
//!
//! A simplified built-in integration of batch insert compatible with tokio is provided via
//! [`standard`] and the [`Standard`] trait.
//!
//! # Determinism
//!
//! Batch insert can be used to increase the determinism of multi-threaded graph builds.
//! However, this implementation is not fully deterministic due to internal use of unstable
//! sorting methods.
//!
//! # References
//!
//! * <https://arxiv.org/abs/2502.13826>

use std::{borrow::BorrowMut, fmt::Debug, sync::Arc};

use diskann_utils::future::{AsyncFriendly, SendFuture};
use hashbrown::HashMap;
use tokio::sync::{mpsc, oneshot};

use crate::{
    ANNError, ANNResult, HasId,
    error::ErrorExt,
    graph::{
        AdjacencyList, Config, algorithms,
        glue::PruneAccessor,
        internal::{BackedgeBuffer, prune},
    },
    utils::{
        VectorId,
        balancer::{Balancer, BatchItem},
    },
};

//--------------//
// ForwardLists //
//--------------//

/// A list of forward edges from one source to a collection of destinations.
#[derive(Debug)]
pub struct ForwardList<I> {
    source: I,
    destinations: AdjacencyList<I>,
}

impl<I> ForwardList<I> {
    /// Create a new [`ForwardList`].
    pub fn new(source: I, destinations: AdjacencyList<I>) -> Self {
        Self {
            source,
            destinations,
        }
    }

    /// Return the source for this list.
    pub fn source(&self) -> &I {
        &self.source
    }

    /// Return all destinations for this list.
    pub fn destinations(&self) -> &[I] {
        &self.destinations
    }

    /// Decompose `self` into its source and destinations.
    pub fn into_inner(self) -> (I, AdjacencyList<I>) {
        (self.source, self.destinations)
    }
}

/// A collection of [`ForwardList`]s.
#[derive(Debug)]
pub struct ForwardLists<I> {
    lists: Vec<ForwardList<I>>,
}

impl<I> ForwardLists<I> {
    /// Construct a new empty collection of forward lists.
    pub fn new() -> Self {
        Self { lists: Vec::new() }
    }

    /// Add `list` to `self`.
    ///
    /// Multiple lists may have the same source.
    pub fn push(&mut self, list: ForwardList<I>) {
        self.lists.push(list)
    }

    /// Return the current number of lists.
    pub fn len(&self) -> usize {
        self.lists.len()
    }

    /// Return `true` only if `self.len() == 0`.
    pub fn is_empty(&self) -> bool {
        self.lists.is_empty()
    }

    /// Return an iterator over all lists.
    pub fn iter(&self) -> ForwardListIter<'_, I> {
        ForwardListIter {
            iter: self.lists.iter(),
        }
    }

    fn into_inner(self) -> Vec<ForwardList<I>> {
        self.lists
    }
}

impl<I> Default for ForwardLists<I> {
    fn default() -> Self {
        Self::new()
    }
}

impl<I> FromIterator<ForwardList<I>> for ForwardLists<I> {
    fn from_iter<Itr>(iter: Itr) -> Self
    where
        Itr: IntoIterator<Item = ForwardList<I>>,
    {
        Self {
            lists: Vec::from_iter(iter),
        }
    }
}

impl<I> Extend<ForwardList<I>> for ForwardLists<I> {
    fn extend<Itr>(&mut self, iter: Itr)
    where
        Itr: IntoIterator<Item = ForwardList<I>>,
    {
        self.lists.extend(iter)
    }
}

impl<I> IntoIterator for ForwardLists<I> {
    type IntoIter = ForwardListIntoIter<I>;
    type Item = ForwardList<I>;

    fn into_iter(self) -> Self::IntoIter {
        ForwardListIntoIter {
            iter: self.lists.into_iter(),
        }
    }
}

/// An iterator over [`ForwardList`]s.
///
/// This is created by the `into_iter` method on [`ForwardLists`] (provided by the
/// [`IntoIterator`] trait).
#[derive(Debug)]
pub struct ForwardListIntoIter<I> {
    iter: std::vec::IntoIter<ForwardList<I>>,
}

impl<I> Iterator for ForwardListIntoIter<I> {
    type Item = ForwardList<I>;

    fn next(&mut self) -> Option<ForwardList<I>> {
        self.iter.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

impl<I> ExactSizeIterator for ForwardListIntoIter<I> {}

/// An iterator over [`ForwardList`]s.
///
/// This is created by [`ForwardLists::iter`].
#[derive(Debug)]
pub struct ForwardListIter<'a, I> {
    iter: std::slice::Iter<'a, ForwardList<I>>,
}

impl<'a, I> Iterator for ForwardListIter<'a, I> {
    type Item = &'a ForwardList<I>;

    fn next(&mut self) -> Option<&'a ForwardList<I>> {
        self.iter.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

impl<I> ExactSizeIterator for ForwardListIter<'_, I> {}

//-----------//
// BackLists //
//-----------//

/// A collection of back-edge lists, grouped by source.
#[derive(Debug)]
pub struct BackLists<I> {
    lists: HashMap<I, BackedgeBuffer<I>>,
}

impl<I> BackLists<I> {
    /// Construct a new empty [`BackLists`].
    pub fn new() -> Self {
        Self {
            lists: HashMap::new(),
        }
    }

    /// Return the current number of lists.
    pub fn len(&self) -> usize {
        self.lists.len()
    }

    /// Return `true` only if `self.len() == 0`.
    pub fn is_empty(&self) -> bool {
        self.lists.is_empty()
    }

    /// Skip the [bootstrap check](Candidates::check) and immediately construct a [`BackListIter`].
    ///
    /// Use [`Candidates::check`] to check if bootstrap is needed.
    pub fn skip_bootstrap(self) -> BackListIter<I> {
        BackListIter::new(self.lists.into_iter())
    }
}

impl<I> BackLists<I>
where
    I: VectorId,
{
    /// Efficiently merge the lists in `self` with those in `other`.
    pub fn merge(&mut self, other: Self) {
        self.extend(other.skip_bootstrap())
    }
}

impl<I> Default for BackLists<I> {
    fn default() -> Self {
        Self::new()
    }
}

/// Invert forward edges and group the resulting back edges by source.
impl<'a, I> Extend<&'a ForwardList<I>> for BackLists<I>
where
    I: VectorId,
{
    fn extend<Itr>(&mut self, iter: Itr)
    where
        Itr: IntoIterator<Item = &'a ForwardList<I>>,
    {
        for ForwardList {
            source,
            destinations,
        } in iter
        {
            for destination in destinations.iter() {
                self.lists
                    .entry(*destination)
                    .and_modify(|b| {
                        b.push(*source);
                    })
                    .or_insert_with(|| BackedgeBuffer::new(*source));
            }
        }
    }
}

impl<'a, I> FromIterator<&'a ForwardList<I>> for BackLists<I>
where
    I: VectorId,
{
    fn from_iter<Itr>(iter: Itr) -> Self
    where
        Itr: IntoIterator<Item = &'a ForwardList<I>>,
    {
        let mut lists = Self::new();
        lists.extend(iter);
        lists
    }
}

impl<I> Extend<BackList<I>> for BackLists<I>
where
    I: VectorId,
{
    fn extend<Itr>(&mut self, iter: Itr)
    where
        Itr: IntoIterator<Item = BackList<I>>,
    {
        for BackList {
            source,
            destinations,
        } in iter
        {
            self.lists
                .entry(source)
                .and_modify(|b| {
                    for d in destinations.iter() {
                        b.push(*d);
                    }
                })
                .or_insert_with(|| destinations);
        }
    }
}

impl<I> FromIterator<BackList<I>> for BackLists<I>
where
    I: VectorId,
{
    fn from_iter<Itr>(iter: Itr) -> Self
    where
        Itr: IntoIterator<Item = BackList<I>>,
    {
        let mut lists = Self::new();
        lists.extend(iter);
        lists
    }
}

/// An iterator over [`BackList`]s.
///
/// All [`BackList`]s yielded from this iterator are guaranteed to have unique
/// [`BackList::source`] entries (modulo buggy implementations of [`Eq`]/[`std::hash::Hash`]).
///
/// See: [`Candidates::Ready`], [`BackLists::skip_bootstrap`].
#[derive(Debug)]
pub struct BackListIter<I> {
    iter: hashbrown::hash_map::IntoIter<I, BackedgeBuffer<I>>,
}

impl<I> BackListIter<I> {
    fn new(iter: hashbrown::hash_map::IntoIter<I, BackedgeBuffer<I>>) -> Self {
        Self { iter }
    }
}

impl<I> Iterator for BackListIter<I> {
    type Item = BackList<I>;

    fn next(&mut self) -> Option<BackList<I>> {
        let (source, destinations) = self.iter.next()?;
        Some(BackList::new(source, destinations))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

impl<I> ExactSizeIterator for BackListIter<I> {}

/// A list of back edges from one source to a collection of destinations.
#[derive(Debug)]
pub struct BackList<I> {
    source: I,
    destinations: BackedgeBuffer<I>,
}

impl<I> BackList<I> {
    fn new(source: I, destinations: BackedgeBuffer<I>) -> Self {
        Self {
            source,
            destinations,
        }
    }

    /// Return the source node for the list.
    pub fn source(&self) -> &I {
        &self.source
    }

    /// Return all destination nodes for the list.
    pub fn destinations(&self) -> &[I] {
        &self.destinations
    }
}

//-----------//
// Workspace //
//-----------//

/// Workspace for batch insert.
#[derive(Debug)]
pub struct Workspace<I>
where
    I: VectorId,
{
    find: algorithms::insert::Workspace<I>,
    buf: AdjacencyList<I>,
}

impl<I> Workspace<I>
where
    I: VectorId,
{
    /// Construct a new empty workspace.
    pub fn new() -> Self {
        Self {
            find: algorithms::insert::Workspace::new(),
            buf: AdjacencyList::new(),
        }
    }

    /// Discover the forward list for `batch.current()`.
    ///
    /// This runs graph search to generate candidates and prunes the resulting candidate list.
    ///
    /// No update to the graph is made.
    pub fn find_forward_edges<A>(
        &mut self,
        accessor: &mut A,
        config: &Config,
        batch: BatchItem<'_, I>,
    ) -> impl SendFuture<ANNResult<ForwardList<I>>>
    where
        A: algorithms::insert::Access<Id = I>,
    {
        async move {
            // Add other vector id pairs in the mini batch to the candidate pool.
            let intra_batch_candidates = config.intra_batch_candidates().get(batch.len());
            let id = *batch.current();

            self.find
                .find_insert_candidates(
                    accessor,
                    id,
                    config,
                    batch.around(intra_batch_candidates).copied(),
                )
                .await?;

            Ok(ForwardList::new(id, self.find.candidates().clone()))
        }
    }

    /// Run the [bootstrap](crate::graph::algorithms::batch::insert#bootstrap) procedure
    /// for `batch.current()`.
    ///
    /// This adds all other items in `batch` to `batch.current()`'s forward list and re-prunes.
    /// Saturation is forced during pruning, regardless of [`Config::saturate_after_prune`].
    ///
    /// No update to the graph is made.
    pub async fn bootstrap<A>(
        &mut self,
        accessor: &mut A,
        config: &Config,
        batch: BatchItem<'_, ForwardList<I>>,
    ) -> ANNResult<ForwardList<I>>
    where
        A: PruneAccessor<Id = I>,
    {
        self.prepare_bootstrap_candidates(batch);

        // During bootstrap, we want the graph to be as dense as possible to aid
        // in early navigation.
        //
        // Enabling saturation helps achieve that.
        let options = prune::Options {
            force_saturate: true,
        };

        let id = batch.current().source;
        algorithms::insert::robust_prune_list(
            accessor,
            id,
            &self.buf,
            self.find.prune(),
            options,
            config,
        )
        .await
        .escalate("retrieving inserted vector must succeed")?;

        Ok(ForwardList::new(id, self.find.candidates().clone()))
    }

    /// Combine the current forward list's destinations with all other source IDs in `batch`,
    /// storing the candidates in [`Self::buf`].
    fn prepare_bootstrap_candidates(&mut self, batch: BatchItem<'_, ForwardList<I>>) {
        let current = batch.current();
        self.buf
            .replace_from_iter_untrusted(current.destinations.iter().copied().chain(
                batch.all().iter().filter_map(|i| {
                    // Avoid self loops.
                    if i.source == current.source {
                        None
                    } else {
                        Some(i.source)
                    }
                }),
            ));
    }

    /// Apply the back edge update to the graph.
    ///
    /// This adds `back_edges`' destinations to the source's adjacency list, pruning as
    /// necessary.
    ///
    /// Updates the adjacency list for `back_edges.source()`.
    pub async fn apply_back_edges<A>(
        &mut self,
        accessor: &mut A,
        config: &Config,
        back_edges: &BackList<I>,
    ) -> ANNResult<()>
    where
        A: PruneAccessor<Id = I>,
    {
        let BackList {
            source,
            destinations,
        } = back_edges;

        // Even though `BackList` maintains the same uniqueness property, the replacement
        // algorithm will sort the results, which can improve determinism.
        self.buf
            .replace_from_iter_untrusted(destinations.iter().copied());

        algorithms::insert::add_edge_and_prune(
            accessor,
            &self.buf,
            *source,
            self.find.prune(),
            None,
            config,
        )
        .await?;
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

/// Prepare candidates for forward and back edge application.
#[derive(Debug)]
pub enum Candidates<I> {
    /// Candidate lists are ready.
    Ready {
        forward: ForwardLists<I>,
        backward: BackListIter<I>,
    },

    /// Bootstrap is needed.
    BootstrapNeeded { forward: ForwardLists<I> },
}

impl<I> Candidates<I> {
    /// Check whether [bootstrap](crate::graph::algorithms::batch::insert#bootstrap)
    /// is recommended to improve graph connectivity.
    ///
    /// This is indicated by returning [`Self::BootstrapNeeded`].
    ///
    /// If [`Self::Ready`] is returned, bootstrap is not needed according to this heuristic.
    pub fn check(config: &Config, forward: ForwardLists<I>, backward: BackLists<I>) -> Self {
        // Request bootstrap when:
        //
        // * The number of actual intra-batch candidates is smaller than the batch size.
        //
        //   If it is equal to the batch size, we've already considered all batch candidates
        //   and bootstrap won't do anything more.
        //
        // * The number of distinct back-edge sources is at most eight times the batch size.
        //
        // We use `forward.len()` as an approximation of the batch size. It isn't perfect
        // because `ForwardLists` does not guarantee uniqueness, but it's good enough.
        let batch_size = forward.len();
        let resolved_candidates = config.intra_batch_candidates().get(batch_size).max(1);
        if resolved_candidates < batch_size && backward.len().div_ceil(8) <= batch_size {
            Self::BootstrapNeeded { forward }
        } else {
            Self::Ready {
                forward,
                backward: backward.skip_bootstrap(),
            }
        }
    }
}

//----------//
// Provided //
//----------//

/// The extension point for [`standard`].
///
/// When used in that context, the `id` provided to [`Self::insert_accessor`] will be from
/// the batch. Since multiple threads may be used, each [`Standard`] may only receive a
/// subset of the ids within a batch.
pub trait Standard: std::fmt::Debug + HasId + Send + Sync + 'static {
    /// The accessor for search/prune steps used to compute [`ForwardLists`].
    ///
    /// No attempts at graph modification will be made through this accessor.
    type InsertAccessor<'a>: algorithms::insert::Access<Id = Self::Id>;

    /// The prune accessor for forward list application and back-edge application.
    type PruneAccessor<'a>: PruneAccessor<Id = Self::Id>;

    /// Create the insert accessor.
    fn insert_accessor(
        &mut self,
        id: Self::Id,
    ) -> ANNResult<impl std::borrow::BorrowMut<Self::InsertAccessor<'_>> + Send>;

    /// Create the prune accessor.
    fn prune_accessor(
        &mut self,
    ) -> ANNResult<impl std::borrow::BorrowMut<Self::PruneAccessor<'_>> + Send>;
}

/// Run the built-in implementation of batch insert using tokio for multi-threading.
///
/// This will spawn [`Config::max_minibatch_par`] tasks, each with its own [`Standard`],
/// and use these tasks for all phases of the batch insert.
///
/// # Batch IDs
///
/// Batch IDs will be deduplicated internally using an unspecified method to ensure that
/// forward edge updates are disjoint. This can result in IDs being processed in an order
/// different to that in which they are provided.
///
/// # Error Handling
///
/// Any error occurring during the process results in an overall error. Errors from all
/// workers are aggregated.
///
/// If an error occurs, the current phase is allowed to finish but future phases are skipped
/// and all workers are joined. Errors discovered during this waiting process (for example,
/// a panicking task) will also be reported as an error.
///
/// Errors reported at any stage may leave the graph in a partially mutated state.
///
/// The worker completion guarantees are only valid if the future returned by this method is
/// polled to completion.
pub async fn standard<S>(
    spawn: &impl crate::tokio::Spawn,
    config: &Config,
    batch: impl IntoIterator<Item = S::Id>,
    make: impl FnMut() -> S,
) -> ANNResult<()>
where
    S: Standard,
{
    // The idea behind this implementation is to spawn workers and use the `Command` enum
    // to send stage requests to these workers and await the responses.

    let ntasks = config.max_minibatch_par();

    let batch: Arc<[_]> = {
        let mut batch: Vec<_> = batch.into_iter().collect();
        batch.sort_unstable();
        batch.dedup();
        batch.into()
    };

    // Spawn all worker tasks.
    let mut tasks = Vec::<tokio::task::JoinHandle<()>>::with_capacity(ntasks.get());
    let mut commands = Vec::<mpsc::Sender<Command<S::Id>>>::with_capacity(ntasks.get());
    let mut forward_responses = Vec::with_capacity(ntasks.get());

    let balancer = Arc::new(Balancer::new(batch));
    std::iter::repeat_with(make)
        .take(ntasks.get())
        .for_each(|standard| {
            let config_clone = config.clone();
            let balancer_clone = balancer.clone();

            let (forward_sender, forward_receiver) = oneshot::channel();
            let (command_sender, command_receiver) = mpsc::channel(1);

            let h = spawn.spawn(worker(
                standard,
                config_clone,
                command_receiver,
                balancer_clone,
                forward_sender,
            ));

            tasks.push(h);
            forward_responses.push(forward_receiver);
            commands.push(command_sender);
        });

    run_batch_insert(tasks, commands, forward_responses, config).await
}

/// This is the actual orchestration implementation. It is only generic over the ID type `I`
/// to only monomorphize once regardless of the type of the [`Standard`] or the construction
/// closure.
///
/// This is split into an inner happy path and outer error builder. Decomposing the
/// implementation this way allows the happy path to use standard "?" for error propagation.
async fn run_batch_insert<I>(
    tasks: Vec<tokio::task::JoinHandle<()>>,
    commands: Vec<mpsc::Sender<Command<I>>>,
    forward_responses: Vec<oneshot::Receiver<ANNResult<ForwardLists<I>>>>,
    config: &Config,
) -> ANNResult<()>
where
    I: VectorId,
{
    let result = run_batch_happy(commands, forward_responses, config).await;
    Ok(crate::tokio::BatchError::join_all(result, tasks).await?)
}

async fn run_batch_happy<I>(
    commands: Vec<mpsc::Sender<Command<I>>>,
    forward_responses: Vec<oneshot::Receiver<ANNResult<ForwardLists<I>>>>,
    config: &Config,
) -> ANNResult<()>
where
    I: VectorId,
{
    use futures_util::{StreamExt, stream::FuturesUnordered};

    // Aggregate all forward and back edges.
    //
    // A `FuturesUnordered` is used to process results potentially out of order. The
    // control task eagerly merges edges to try to get a bit more concurrency.
    let mut forward = ForwardLists::new();
    let mut backward = BackLists::new();

    let mut errors = Vec::new();

    {
        let mut pending: FuturesUnordered<_> = forward_responses.into_iter().collect();
        while let Some(response) = pending.next().await {
            match response {
                Ok(response) => match response {
                    Ok(edges) => {
                        backward.extend(edges.iter());
                        forward.extend(edges);
                    }
                    Err(err) => errors.push(err),
                },
                Err(err) => errors.push(ANNError::new(err)),
            }
        }
    }

    let mut errors = crate::tokio::AggregateError::check(errors)?;

    // Perform bootstrap if needed.
    let (forward, backward) = match Candidates::check(config, forward, backward) {
        Candidates::Ready { forward, backward } => (forward, backward),
        Candidates::BootstrapNeeded { forward } => {
            let mut recomputed_forward = ForwardLists::new();
            let mut recomputed_backward = BackLists::new();

            let balancer = Arc::new(Balancer::new(forward.into_inner()));
            let mut pending: FuturesUnordered<_> = commands
                .iter()
                .map(|command| Command::bootstrap(command, &balancer))
                .collect();

            while let Some(response) = pending.next().await {
                match response {
                    Ok(edges) => {
                        recomputed_backward.extend(edges.iter());
                        recomputed_forward.extend(edges);
                    }
                    Err(err) => errors.push(err),
                }
            }

            (recomputed_forward, recomputed_backward.skip_bootstrap())
        }
    };

    let mut errors = crate::tokio::AggregateError::check(errors)?;

    // Apply forward edges.
    {
        let balancer = Arc::new(Balancer::new(forward.into_inner()));
        let mut pending: FuturesUnordered<_> = commands
            .iter()
            .map(|command| Command::apply_forward(command, &balancer))
            .collect();

        while let Some(response) = pending.next().await {
            if let Err(err) = response {
                errors.push(err);
            }
        }
    }

    let mut errors = crate::tokio::AggregateError::check(errors)?;

    // Apply back edges.
    {
        let balancer = Arc::new(Balancer::new(backward.collect::<Vec<_>>()));
        let mut pending: FuturesUnordered<_> = commands
            .iter()
            .map(|command| Command::apply_backward(command, &balancer))
            .collect();

        while let Some(response) = pending.next().await {
            if let Err(err) = response {
                errors.push(err);
            }
        }
    }

    crate::tokio::AggregateError::check(errors)?;
    Ok(())
}

type ArcBalancer<I> = Balancer<I, Arc<[I]>>;
type VecBalancer<I> = Balancer<I, Vec<I>>;

#[derive(Debug)]
enum Command<I> {
    Bootstrap {
        balancer: Arc<VecBalancer<ForwardList<I>>>,
        response: oneshot::Sender<ANNResult<ForwardLists<I>>>,
    },
    ApplyForward {
        balancer: Arc<VecBalancer<ForwardList<I>>>,
        response: oneshot::Sender<ANNResult<()>>,
    },
    ApplyBackward {
        balancer: Arc<VecBalancer<BackList<I>>>,
        response: oneshot::Sender<ANNResult<()>>,
    },
}

impl<I> Command<I>
where
    I: AsyncFriendly,
{
    async fn bootstrap(
        command: &mpsc::Sender<Self>,
        balancer: &Arc<VecBalancer<ForwardList<I>>>,
    ) -> ANNResult<ForwardLists<I>> {
        let (response, receiver) = oneshot::channel();
        let balancer = balancer.clone();
        command
            .send(Self::Bootstrap { balancer, response })
            .await
            .map_err(ANNError::new)?;
        receiver.await.map_err(ANNError::new)?
    }

    async fn apply_forward(
        command: &mpsc::Sender<Self>,
        balancer: &Arc<VecBalancer<ForwardList<I>>>,
    ) -> ANNResult<()> {
        let (response, receiver) = oneshot::channel();
        let balancer = balancer.clone();
        command
            .send(Self::ApplyForward { balancer, response })
            .await
            .map_err(ANNError::new)?;
        receiver.await.map_err(ANNError::new)?
    }

    async fn apply_backward(
        command: &mpsc::Sender<Self>,
        balancer: &Arc<VecBalancer<BackList<I>>>,
    ) -> ANNResult<()> {
        let (response, receiver) = oneshot::channel();
        let balancer = balancer.clone();
        command
            .send(Self::ApplyBackward { balancer, response })
            .await
            .map_err(ANNError::new)?;
        receiver.await.map_err(ANNError::new)?
    }
}

async fn worker<S>(
    mut worker: S,
    config: Config,
    mut command: mpsc::Receiver<Command<S::Id>>,
    forward_balancer: Arc<ArcBalancer<S::Id>>,
    forward_response: oneshot::Sender<ANNResult<ForwardLists<S::Id>>>,
) where
    S: Standard,
{
    // Shared workspace used for all operations.
    let mut workspace = Workspace::new();

    // Immediately on start up, begin computing forward edges.
    let result = compute_forward(&mut worker, &mut workspace, &forward_balancer, &config).await;

    if forward_response.send(result).is_err() {
        // Gracefully exit.
        return;
    }

    // Enter command loop.
    while let Some(command) = command.recv().await {
        match command {
            Command::Bootstrap { balancer, response } => {
                let result = bootstrap(&mut worker, &mut workspace, &balancer, &config).await;
                if response.send(result).is_err() {
                    // Gracefully exit.
                    return;
                }
            }
            Command::ApplyForward { balancer, response } => {
                let result = apply_forward(&mut worker, &balancer).await;

                if response.send(result).is_err() {
                    // Gracefully exit.
                    return;
                }
            }
            Command::ApplyBackward { balancer, response } => {
                let result = apply_backward(&mut worker, &mut workspace, &balancer, &config).await;

                if response.send(result).is_err() {
                    // Gracefully exit.
                    return;
                }
            }
        }
    }
}

async fn compute_forward<S>(
    standard: &mut S,
    workspace: &mut Workspace<S::Id>,
    balancer: &ArcBalancer<S::Id>,
    config: &Config,
) -> ANNResult<ForwardLists<S::Id>>
where
    S: Standard,
{
    let mut edges = ForwardLists::new();
    while let Some(batch) = balancer.next() {
        let mut accessor = standard.insert_accessor(*batch.current())?;
        edges.push(
            workspace
                .find_forward_edges(accessor.borrow_mut(), config, batch)
                .await?,
        );
    }
    Ok(edges)
}

async fn bootstrap<S>(
    standard: &mut S,
    workspace: &mut Workspace<S::Id>,
    balancer: &VecBalancer<ForwardList<S::Id>>,
    config: &Config,
) -> ANNResult<ForwardLists<S::Id>>
where
    S: Standard,
{
    let mut edges = ForwardLists::new();
    let mut accessor = standard.prune_accessor()?;
    while let Some(batch) = balancer.next() {
        edges.push(
            workspace
                .bootstrap(accessor.borrow_mut(), config, batch)
                .await?,
        );
    }
    Ok(edges)
}

async fn apply_forward<S>(
    standard: &mut S,
    balancer: &VecBalancer<ForwardList<S::Id>>,
) -> ANNResult<()>
where
    S: Standard,
{
    use crate::graph::glue::NeighborAccessorMut;

    let mut accessor = standard.prune_accessor()?;
    while let Some(edge) = balancer.next() {
        let edge = edge.current();
        accessor
            .borrow_mut()
            .neighbors()
            .borrow_mut()
            .set_neighbors(*edge.source(), edge.destinations())
            .await?;
    }
    Ok(())
}

async fn apply_backward<S>(
    standard: &mut S,
    workspace: &mut Workspace<S::Id>,
    balancer: &VecBalancer<BackList<S::Id>>,
    config: &Config,
) -> ANNResult<()>
where
    S: Standard,
{
    let mut accessor = standard.prune_accessor()?;
    while let Some(edge) = balancer.next() {
        workspace
            .apply_back_edges(accessor.borrow_mut(), config, edge.current())
            .await?;
    }
    Ok(())
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    fn forward<I>(source: u32, destinations: I) -> ForwardList<u32>
    where
        I: IntoIterator<Item = u32>,
    {
        ForwardList::new(source, AdjacencyList::from_iter_untrusted(destinations))
    }

    fn back_lists<I>(lists: I) -> Vec<(u32, Vec<u32>)>
    where
        I: IntoIterator<Item = BackList<u32>>,
    {
        let mut lists: Vec<_> = lists
            .into_iter()
            .map(|list| {
                let mut destinations = list.destinations().to_vec();
                destinations.sort_unstable();
                (*list.source(), destinations)
            })
            .collect();
        lists.sort_unstable_by_key(|(source, _)| *source);
        lists
    }

    #[test]
    fn test_forward_lists() {
        let mut lists: ForwardLists<_> = [forward(10, [1, 2])].into_iter().collect();
        lists.push(forward(20, []));
        lists.extend([forward(10, [3]), forward(30, [4, 5])]);

        let expected = vec![
            (10, vec![1, 2]),
            (20, vec![]),
            (10, vec![3]),
            (30, vec![4, 5]),
        ];
        let borrowed: Vec<_> = lists
            .iter()
            .map(|list| (*list.source(), list.destinations().to_vec()))
            .collect();
        assert_eq!(borrowed, expected);

        let owned: Vec<_> = lists
            .into_iter()
            .map(|list| {
                let (source, destinations) = list.into_inner();
                (source, destinations.to_vec())
            })
            .collect();
        assert_eq!(owned, expected);
    }

    #[test]
    fn test_back_lists_from_forward() {
        let forward = [
            forward(99, []),
            forward(10, [1, 2]),
            forward(20, [2, 3]),
            forward(10, [2, 3]),
        ];

        let mut backward: BackLists<_> = forward[..1].iter().collect();
        assert!(backward.is_empty());

        backward.extend(forward[1..3].iter());
        backward.extend(forward[3..].iter());
        assert_eq!(backward.len(), 3);
        assert_eq!(
            back_lists(backward.skip_bootstrap()),
            vec![(1, vec![10]), (2, vec![10, 20]), (3, vec![10, 20])],
        );
    }

    #[test]
    fn test_back_lists_merge() {
        let mut lists: BackLists<_> = [
            BackList::new(1, [10, 20, 30].into_iter().collect()),
            BackList::new(1, [20, 40].into_iter().collect()),
        ]
        .into_iter()
        .collect();

        lists.extend([
            BackList::new(1, [40, 50, 60].into_iter().collect()),
            BackList::new(2, [10].into_iter().collect()),
        ]);

        let other: BackLists<_> = [
            BackList::new(1, [60, 70].into_iter().collect()),
            BackList::new(3, [20].into_iter().collect()),
        ]
        .into_iter()
        .collect();

        lists.merge(other);
        lists.merge(BackLists::new());

        assert_eq!(lists.len(), 3);
        assert_eq!(
            back_lists(lists.skip_bootstrap()),
            vec![
                (1, vec![10, 20, 30, 40, 50, 60, 70]),
                (2, vec![10]),
                (3, vec![20]),
            ],
        );
    }
}
