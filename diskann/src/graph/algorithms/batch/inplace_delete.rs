/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! # Batch Inplace Delete
//!
//! Like [batch insert](crate::graph::algorithms::batch::insert), batch inplace delete
//! provides a way to coordinate graph updates for multiple [inplace deletes](inplace_delete).
//! It operates in two main phases: graph update calculation and graph update application.
//!
//! ## Graph Update Calculation
//!
//! For a batch of deletion IDs `B`, graph update calculation involves computing the graph
//! update for each `id` using one of the inplace delete discovery modes and aggregating
//! those updates.
//!
//! Updates for a single entry in the batch can be obtained from one of the following methods:
//!
//! * [`Workspace::find_one_hop`]: Discovery via [`OneHop`].
//! * [`Workspace::find_two_hop_and_one_hop`]: Discovery via [`TwoHopAndOneHop`].
//! * [`Workspace::find_visited_and_top_k`]: Discovery via [`VisitedAndTopK`].
//!
//! These get aggregated into [`Updates`] which tracks all updates for the batch. When
//! parallelized, each thread can maintain its own local [`Updates`] and merge all to
//! calculate the final resolved update.
//!
//! During this phase, no updates to the graph are made.
//!
//! ## Graph Update Application
//!
//! When all updates for the batch have been resolved, they can be applied using
//! [`Workspace::apply_edge`].
//!
//! To parallelize, a [`Balancer`] can be used like:
//! ```
//! use diskann::{
//!     utils::balancer::Balancer,
//!     graph::algorithms::batch::inplace_delete::Updates
//! };
//!
//! let updates = Updates::<u32>::new();
//! // Aggregate graph updates into `updates`.
//! let balancer = Balancer::new(updates.into_iter().collect::<Vec<_>>());
//! ```
//!
//! When [`Updates`] is used to aggregate all changes, parallelizing over the resulting
//! [`AppendIter`] or [`AppendIntoIter`] will generate disjoint updates.
//!
//! # Standard Implementation
//!
//! A simplified built-in integration of batch inplace delete compatible with tokio is provided via
//! [`standard`] and the [`Standard`] trait.
//!
//! # References
//!
//! * <https://arxiv.org/abs/2502.13826>

use std::{borrow::BorrowMut, fmt::Debug, sync::Arc};

use diskann_utils::future::{AsyncFriendly, SendFuture};
use hashbrown::{HashMap, HashSet};
use tokio::sync::{mpsc, oneshot};

use crate::{
    ANNError, ANNResult, HasId,
    graph::{
        Config, algorithms,
        algorithms::inplace_delete::{self, OneHop, TwoHopAndOneHop, VisitedAndTopK},
        glue::{NeighborAccessorMut, PruneAccessor},
        internal::BackedgeBuffer,
    },
    utils::{VectorId, balancer::Balancer},
};

//---------//
// Updates //
//---------//

/// A collection of [`Append`]s that groups updates by source ID and ensures unique destinations.
///
/// Updates get accumulated through one of the discovery methods [`Workspace::find_one_hop`],
/// [`Workspace::find_two_hop_and_one_hop`], or [`Workspace::find_visited_and_top_k`].
#[derive(Debug)]
pub struct Updates<I> {
    appends: HashMap<I, BackedgeBuffer<I>>,
}

impl<I> Updates<I> {
    /// Construct a new, empty [`Updates`].
    pub fn new() -> Self {
        Self {
            appends: HashMap::new(),
        }
    }

    /// Return the number of source nodes that have [`Append`]s.
    pub fn len(&self) -> usize {
        self.appends.len()
    }

    /// Return `true` only if `self.len() == 0`.
    pub fn is_empty(&self) -> bool {
        self.appends.is_empty()
    }

    /// Return an iterator over all [`AppendRef`]s.
    pub fn iter(&self) -> AppendIter<'_, I> {
        AppendIter::new(self.appends.iter())
    }
}

impl<I> Default for Updates<I> {
    fn default() -> Self {
        Self::new()
    }
}

impl<I> IntoIterator for Updates<I> {
    type IntoIter = AppendIntoIter<I>;
    type Item = Append<I>;

    fn into_iter(self) -> AppendIntoIter<I> {
        AppendIntoIter::new(self.appends.into_iter())
    }
}

impl<I> FromIterator<Append<I>> for Updates<I>
where
    I: VectorId,
{
    fn from_iter<Itr>(iter: Itr) -> Self
    where
        Itr: IntoIterator<Item = Append<I>>,
    {
        let mut me = Self::new();
        me.extend(iter);
        me
    }
}

impl<I> Extend<Append<I>> for Updates<I>
where
    I: VectorId,
{
    fn extend<Itr>(&mut self, iter: Itr)
    where
        Itr: IntoIterator<Item = Append<I>>,
    {
        for Append {
            source,
            destinations,
        } in iter.into_iter()
        {
            self.appends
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

impl<'a, I> FromIterator<AppendRef<'a, I>> for Updates<I>
where
    I: VectorId,
{
    fn from_iter<Itr>(iter: Itr) -> Self
    where
        Itr: IntoIterator<Item = AppendRef<'a, I>>,
    {
        let mut me = Self::new();
        me.extend(iter);
        me
    }
}

impl<'a, I> Extend<AppendRef<'a, I>> for Updates<I>
where
    I: VectorId,
{
    fn extend<Itr>(&mut self, iter: Itr)
    where
        Itr: IntoIterator<Item = AppendRef<'a, I>>,
    {
        for AppendRef {
            source,
            destinations,
        } in iter.into_iter()
        {
            self.appends
                .entry(*source)
                .and_modify(|b| {
                    for d in destinations.iter() {
                        b.push(*d);
                    }
                })
                .or_insert_with(|| destinations.clone());
        }
    }
}

/// An iterator over [`Append`]s.
///
/// This is created by the `into_iter` method on [`Updates`] (provided by the [`IntoIterator`]
/// trait).
#[derive(Debug)]
pub struct AppendIntoIter<I> {
    iter: hashbrown::hash_map::IntoIter<I, BackedgeBuffer<I>>,
}

impl<I> AppendIntoIter<I> {
    fn new(iter: hashbrown::hash_map::IntoIter<I, BackedgeBuffer<I>>) -> Self {
        Self { iter }
    }
}

impl<I> Iterator for AppendIntoIter<I> {
    type Item = Append<I>;

    fn next(&mut self) -> Option<Append<I>> {
        let (source, destinations) = self.iter.next()?;
        Some(Append::new(source, destinations))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

impl<I> ExactSizeIterator for AppendIntoIter<I> {}

/// An iterator over [`AppendRef`]s.
///
/// This is created by [`Updates::iter`].
#[derive(Debug)]
pub struct AppendIter<'a, I> {
    iter: hashbrown::hash_map::Iter<'a, I, BackedgeBuffer<I>>,
}

impl<'a, I> AppendIter<'a, I> {
    fn new(iter: hashbrown::hash_map::Iter<'a, I, BackedgeBuffer<I>>) -> Self {
        Self { iter }
    }
}

impl<'a, I> Iterator for AppendIter<'a, I> {
    type Item = AppendRef<'a, I>;

    fn next(&mut self) -> Option<AppendRef<'a, I>> {
        let (source, destinations) = self.iter.next()?;
        Some(AppendRef::new(source, destinations))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

impl<I> ExactSizeIterator for AppendIter<'_, I> {}

//--------//
// Append //
//--------//

/// An inplace update consisting of a single source node and a collection of destination
/// nodes to append to the source's adjacency list.
#[derive(Debug)]
pub struct Append<I> {
    source: I,
    destinations: BackedgeBuffer<I>,
}

impl<I> Append<I> {
    fn new(source: I, destinations: BackedgeBuffer<I>) -> Self {
        Self {
            source,
            destinations,
        }
    }

    /// Return the source node for the append.
    ///
    /// This node's adjacency list will be modified if the append is applied.
    pub fn source(&self) -> &I {
        &self.source
    }

    /// Return the destination nodes that will be applied to [`Self::source`].
    pub fn destinations(&self) -> &[I] {
        &self.destinations
    }
}

/// An inplace update consisting of a single source node and a collection of destination
/// nodes to append to the source's adjacency list.
#[derive(Debug)]
pub struct AppendRef<'a, I> {
    source: &'a I,
    destinations: &'a BackedgeBuffer<I>,
}

impl<'a, I> AppendRef<'a, I> {
    fn new(source: &'a I, destinations: &'a BackedgeBuffer<I>) -> Self {
        Self {
            source,
            destinations,
        }
    }

    /// Return the source node for the append.
    ///
    /// This node's adjacency list will be modified if the append is applied.
    pub fn source(&self) -> &I {
        self.source
    }

    /// Return the destination nodes that will be applied to [`Self::source`].
    pub fn destinations(&self) -> &[I] {
        self.destinations
    }
}

impl<'a, I> From<&'a Append<I>> for AppendRef<'a, I> {
    fn from(append: &'a Append<I>) -> Self {
        let Append {
            source,
            destinations,
        } = append;
        Self::new(source, destinations)
    }
}

//-----------//
// Workspace //
//-----------//

/// The workspace used for batch inplace delete.
///
/// Note that no additional access trait is needed for batch inplace delete. The existing
/// [`inplace_delete::Access`] and [`inplace_delete::TopKAccess`] are sufficient.
#[derive(Debug)]
pub struct Workspace<I>
where
    I: VectorId,
{
    scratch: inplace_delete::Workspace<I>,
}

impl<I> Workspace<I>
where
    I: VectorId,
{
    /// Create a new workspace.
    pub fn new() -> Self {
        Self {
            scratch: inplace_delete::Workspace::new(),
        }
    }

    /// Compute a graph update to patch around `id` using [`OneHop`].
    ///
    /// No changes to the graph are made.
    pub fn find_one_hop<A>(
        &mut self,
        accessor: &mut A,
        one_hop: &OneHop,
        id: I,
    ) -> impl SendFuture<ANNResult<AppendIter<'_, I>>>
    where
        A: inplace_delete::Access<Id = I>,
    {
        async move {
            one_hop.discover(accessor, id, &mut self.scratch).await?;
            Ok(AppendIter::new(self.scratch.delta().iter()))
        }
    }

    /// Compute a graph update to patch around `id` using [`TwoHopAndOneHop`].
    ///
    /// No changes to the graph are made.
    pub fn find_two_hop_and_one_hop<A>(
        &mut self,
        accessor: &mut A,
        two_hop: &TwoHopAndOneHop,
        id: I,
    ) -> impl SendFuture<ANNResult<AppendIter<'_, I>>>
    where
        A: inplace_delete::Access<Id = I>,
    {
        async move {
            two_hop.discover(accessor, id, &mut self.scratch).await?;
            Ok(AppendIter::new(self.scratch.delta().iter()))
        }
    }

    /// Compute a graph update to patch around `id` using [`VisitedAndTopK`].
    ///
    /// No changes to the graph are made.
    pub fn find_visited_and_top_k<A>(
        &mut self,
        accessor: &mut A,
        visited_and_top_k: &VisitedAndTopK,
        config: &Config,
        id: I,
    ) -> impl SendFuture<ANNResult<AppendIter<'_, I>>>
    where
        A: inplace_delete::TopKAccess<Id = I>,
    {
        async move {
            visited_and_top_k
                .discover(accessor, id, config, &mut self.scratch)
                .await?;
            Ok(AppendIter::new(self.scratch.delta().iter()))
        }
    }

    /// Apply `update` to the graph by appending the destinations to the source node.
    ///
    /// If the resulting adjacency list length exceeds [`Config::max_degree`], prune the
    /// adjacency list.
    ///
    /// This is meant to be called as part of a batch operation deleting a set of IDs.
    /// Argument `deleted` should contain all IDs in the batch and is used to prevent forming
    /// new edges to these nodes. Triggered prunes are the main beneficiary
    /// here as the `deleted` set is used to clean out existing edges to the deleted nodes.
    pub async fn apply_edge<A>(
        &mut self,
        accessor: &mut A,
        config: &Config,
        update: AppendRef<'_, I>,
        deleted: &HashSet<I>,
    ) -> ANNResult<()>
    where
        A: PruneAccessor<Id = I>,
    {
        let AppendRef {
            source,
            destinations,
        } = update;

        algorithms::insert::add_edge_and_prune(
            accessor,
            destinations,
            *source,
            self.scratch.prune(),
            Some(&algorithms::insert::Exclude::new(deleted)),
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

//---------//
// BuiltIn //
//---------//

/// The extension point for [`standard`].
///
/// Since candidate discovery between [`VisitedAndTopK`] and [`OneHop`]/[`TwoHopAndOneHop`]
/// is asymmetric with respect to its needs, this trait uses a method `discover` rather than
/// using an accessor associated type.
///
/// Implementations can delegate to one of [`Workspace::find_one_hop`],
/// [`Workspace::find_two_hop_and_one_hop`], and [`Workspace::find_visited_and_top_k`].
///
/// Since multiple threads may be used, each [`Standard`] may only receive a subset of the
/// ids within a batch in their `discover` method.
pub trait Standard: std::fmt::Debug + HasId + Send + Sync + 'static {
    /// The prune accessor for update application.
    type PruneAccessor<'a>: PruneAccessor<Id = Self::Id>;

    /// Run an inplace-delete discovery algorithm on `id` and return an iterator over the
    /// list of appends.
    fn discover<'a>(
        &'a mut self,
        config: &Config,
        id: Self::Id,
        workspace: &'a mut Workspace<Self::Id>,
    ) -> impl SendFuture<ANNResult<AppendIter<'a, Self::Id>>>;

    /// Create the prune accessor.
    fn prune_accessor(
        &mut self,
    ) -> ANNResult<impl std::borrow::BorrowMut<Self::PruneAccessor<'_>> + Send>;
}

/// Run the built-in implementation of batch inplace delete using tokio for multi-threading.
///
/// This will spawn [`Config::max_minibatch_par`] tasks, each with its own [`Standard`],
/// and use these tasks for all phases of the batch inplace delete.
///
/// After all updates are applied, the adjacency lists for all ids in the batch will be
/// cleared.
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
pub async fn standard<S, F>(
    spawn: &impl crate::tokio::Spawn,
    config: &Config,
    batch: Arc<[S::Id]>,
    make: F,
) -> ANNResult<()>
where
    F: FnMut() -> S,
    S: Standard,
{
    let ntasks = config.max_minibatch_par();

    // Spawn all worker tasks.
    let mut tasks = Vec::<tokio::task::JoinHandle<()>>::with_capacity(ntasks.get());
    let mut commands = Vec::<mpsc::Sender<Command<S::Id>>>::with_capacity(ntasks.get());
    let mut discover_responses = Vec::with_capacity(ntasks.get());

    let deleted: Arc<HashSet<_>> = Arc::new(batch.iter().copied().collect());
    let balancer = Arc::new(Balancer::new(batch.clone()));

    std::iter::repeat_with(make)
        .take(ntasks.get())
        .for_each(|standard| {
            let deleted_clone = deleted.clone();
            let config_clone = config.clone();
            let balancer_clone = balancer.clone();

            let (discover_sender, discover_receiver) = oneshot::channel();
            let (command_sender, command_receiver) = mpsc::channel(1);

            let h = spawn.spawn(worker(
                standard,
                deleted_clone,
                config_clone,
                command_receiver,
                balancer_clone,
                discover_sender,
            ));

            tasks.push(h);
            discover_responses.push(discover_receiver);
            commands.push(command_sender)
        });

    run_batch_inplace_delete(tasks, commands, discover_responses, batch).await
}

async fn run_batch_inplace_delete<I>(
    tasks: Vec<tokio::task::JoinHandle<()>>,
    commands: Vec<mpsc::Sender<Command<I>>>,
    discover_responses: Vec<oneshot::Receiver<ANNResult<Updates<I>>>>,
    ids: Arc<[I]>,
) -> ANNResult<()>
where
    I: VectorId,
{
    let result = run_batch_happy(commands, discover_responses, ids).await;
    Ok(crate::tokio::BatchError::join_all(result, tasks).await?)
}

async fn run_batch_happy<I>(
    commands: Vec<mpsc::Sender<Command<I>>>,
    discover_responses: Vec<oneshot::Receiver<ANNResult<Updates<I>>>>,
    ids: Arc<[I]>,
) -> ANNResult<()>
where
    I: VectorId,
{
    use futures_util::{StreamExt, stream::FuturesUnordered};

    // Aggregate all updates as they become available.
    let mut updates = Updates::new();
    let mut errors = Vec::new();
    {
        let mut pending: FuturesUnordered<_> = discover_responses.into_iter().collect();
        while let Some(response) = pending.next().await {
            match response {
                Ok(response) => match response {
                    Ok(appends) => updates.extend(appends),
                    Err(err) => errors.push(err),
                },
                Err(err) => errors.push(ANNError::new(err)),
            }
        }
    }

    let mut errors = crate::tokio::AggregateError::check(errors)?;

    // Run all updates.
    {
        let balancer = Arc::new(Balancer::new(updates.into_iter().collect()));
        let mut pending: FuturesUnordered<_> = commands
            .iter()
            .map(|command| Command::apply_edge(command, &balancer))
            .collect();

        while let Some(response) = pending.next().await {
            if let Err(err) = response {
                errors.push(err);
            }
        }
    }

    let mut errors = crate::tokio::AggregateError::check(errors)?;

    // Drop adjacency lists.
    {
        let balancer = Arc::new(Balancer::new(ids));
        let mut pending: FuturesUnordered<_> = commands
            .iter()
            .map(|command| Command::clear(command, &balancer))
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
    ApplyAppend {
        balancer: Arc<VecBalancer<Append<I>>>,
        response: oneshot::Sender<ANNResult<()>>,
    },
    Clear {
        balancer: Arc<ArcBalancer<I>>,
        response: oneshot::Sender<ANNResult<()>>,
    },
}

impl<I> Command<I>
where
    I: AsyncFriendly,
{
    async fn apply_edge(
        command: &mpsc::Sender<Self>,
        balancer: &Arc<VecBalancer<Append<I>>>,
    ) -> ANNResult<()> {
        let (response, receiver) = oneshot::channel();
        let balancer = balancer.clone();
        command
            .send(Self::ApplyAppend { balancer, response })
            .await
            .map_err(ANNError::new)?;
        receiver.await.map_err(ANNError::new)?
    }

    async fn clear(command: &mpsc::Sender<Self>, balancer: &Arc<ArcBalancer<I>>) -> ANNResult<()> {
        let (response, receiver) = oneshot::channel();
        let balancer = balancer.clone();
        command
            .send(Self::Clear { balancer, response })
            .await
            .map_err(ANNError::new)?;
        receiver.await.map_err(ANNError::new)?
    }
}

async fn worker<S>(
    mut worker: S,
    deleted: Arc<HashSet<S::Id>>,
    config: Config,
    mut command: mpsc::Receiver<Command<S::Id>>,
    discover_balancer: Arc<ArcBalancer<S::Id>>,
    discover_response: oneshot::Sender<ANNResult<Updates<S::Id>>>,
) where
    S: Standard,
{
    let mut workspace = Workspace::new();

    // Immediately on start up, begin discovering updates.
    let result = discover_updates(&mut worker, &mut workspace, &discover_balancer, &config).await;

    if discover_response.send(result).is_err() {
        // Gracefully exit.
        return;
    }

    // Enter command loop.
    while let Some(command) = command.recv().await {
        match command {
            Command::ApplyAppend { balancer, response } => {
                let result =
                    apply_updates(&mut worker, &mut workspace, &balancer, &deleted, &config).await;
                if response.send(result).is_err() {
                    // Gracefully exit.
                    return;
                }
            }
            Command::Clear { balancer, response } => {
                let result = clear_edges(&mut worker, &balancer).await;

                if response.send(result).is_err() {
                    // Gracefully exit.
                    return;
                }
            }
        }
    }
}

async fn discover_updates<S>(
    standard: &mut S,
    workspace: &mut Workspace<S::Id>,
    balancer: &ArcBalancer<S::Id>,
    config: &Config,
) -> ANNResult<Updates<S::Id>>
where
    S: Standard,
{
    let mut updates = Updates::new();
    while let Some(batch) = balancer.next() {
        let appends = standard
            .discover(config, *batch.current(), workspace)
            .await?;
        updates.extend(appends);
    }
    Ok(updates)
}

async fn apply_updates<S>(
    standard: &mut S,
    workspace: &mut Workspace<S::Id>,
    balancer: &VecBalancer<Append<S::Id>>,
    deleted: &HashSet<S::Id>,
    config: &Config,
) -> ANNResult<()>
where
    S: Standard,
{
    let mut accessor = standard.prune_accessor()?;
    while let Some(edge) = balancer.next() {
        workspace
            .apply_edge(
                accessor.borrow_mut(),
                config,
                edge.current().into(),
                deleted,
            )
            .await?;
    }
    Ok(())
}

async fn clear_edges<S>(standard: &mut S, balancer: &ArcBalancer<S::Id>) -> ANNResult<()>
where
    S: Standard,
{
    let mut accessor = standard.prune_accessor()?;
    let mut neighbors = accessor.borrow_mut().neighbors();

    while let Some(id) = balancer.next() {
        neighbors.borrow_mut().clear(*id.current()).await?;
    }
    Ok(())
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    fn append<I>(source: u32, destinations: I) -> Append<u32>
    where
        I: IntoIterator<Item = u32>,
    {
        Append::new(source, destinations.into_iter().collect())
    }

    fn sorted_updates(updates: &Updates<u32>) -> Vec<(u32, Vec<u32>)> {
        let mut appends: Vec<_> = updates
            .iter()
            .map(|append| {
                let mut destinations = append.destinations().to_vec();
                destinations.sort_unstable();
                (*append.source(), destinations)
            })
            .collect();
        appends.sort_unstable_by_key(|(source, _)| *source);
        appends
    }

    #[test]
    fn test_updates_from_owned_appends() {
        let mut updates: Updates<_> = [append(1, [10, 20, 30]), append(1, [20, 40]), append(2, [])]
            .into_iter()
            .collect();

        updates.extend([
            append(1, [40, 50, 60]),
            append(3, [70]),
            append(3, [70, 80]),
        ]);

        assert_eq!(updates.len(), 3);
        assert_eq!(
            sorted_updates(&updates),
            vec![
                (1, vec![10, 20, 30, 40, 50, 60]),
                (2, vec![]),
                (3, vec![70, 80]),
            ],
        );
    }

    #[test]
    fn test_updates_from_borrowed_appends() {
        let appends = [append(1, [10, 20]), append(1, [20, 30]), append(2, [])];
        let mut updates: Updates<_> = appends.iter().map(AppendRef::from).collect();
        let other: Updates<_> = [
            append(1, [30, 40, 50, 60]),
            append(2, [70]),
            append(3, [80]),
        ]
        .into_iter()
        .collect();
        let original = sorted_updates(&other);

        updates.extend(other.iter());
        updates.extend(other.iter());

        assert_eq!(updates.len(), 3);
        assert_eq!(
            sorted_updates(&updates),
            vec![
                (1, vec![10, 20, 30, 40, 50, 60]),
                (2, vec![70]),
                (3, vec![80]),
            ],
        );
        assert_eq!(sorted_updates(&other), original);
    }

    #[test]
    fn test_append_iterators() {
        let mut updates = Updates::<u32>::new();
        assert!(updates.is_empty());
        assert_eq!(updates.iter().next().map(|append| *append.source()), None);

        updates.extend([append(1, [10, 20]), append(2, []), append(3, [30])]);
        let expected = sorted_updates(&updates);

        let mut borrowed = updates.iter();
        assert_eq!(borrowed.len(), 3);
        assert_eq!(borrowed.size_hint(), (3, Some(3)));
        borrowed.next().unwrap();
        assert_eq!(borrowed.len(), 2);
        assert_eq!(borrowed.size_hint(), (2, Some(2)));
        assert_eq!(borrowed.count(), 2);

        let mut owned = updates.into_iter();
        assert_eq!(owned.len(), 3);
        assert_eq!(owned.size_hint(), (3, Some(3)));
        let first = owned.next().unwrap();
        assert_eq!(owned.len(), 2);
        assert_eq!(owned.size_hint(), (2, Some(2)));

        let mut actual = vec![first];
        actual.extend(owned.by_ref());
        assert_eq!(owned.len(), 0);
        assert_eq!(owned.size_hint(), (0, Some(0)));
        assert!(owned.next().is_none());
        let mut actual: Vec<_> = actual
            .into_iter()
            .map(|append| (*append.source(), append.destinations().to_vec()))
            .collect();
        for (_, destinations) in &mut actual {
            destinations.sort_unstable();
        }
        actual.sort_unstable_by_key(|(source, _)| *source);
        assert_eq!(actual, expected);
    }
}
