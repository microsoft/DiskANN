/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! # The In-Memory Index
//!
//! The in-memory index for DiskANN.
//!
//! ## Quick-Start
//!
//! ```
//! use diskann_vector::distance::Metric;
//! use diskann_utils::views::rowmajor::{self, Owned};
//! use diskann_inmem::{
//!     Index,
//!     repr::full,
//!     num::{Capacity, MaxDegree}
//! };
//!
//! // Configuration for the graph index.
//! let graph_config = diskann::graph::config::Builder::new(
//!     28,
//!     diskann::graph::config::MaxDegree::new(32),
//!     100,
//!     (Metric::L2).into()
//! ).build().unwrap();
//!
//! // Configuration for the data store.
//! //
//! // This contains a single start point at the origin.
//! let repr_config = full::Config::new(
//!     Capacity::new(30),
//!     MaxDegree::new(graph_config.max_degree().get()),
//!     Metric::L2,
//!     Owned::row_vector([0.0, 0.0].into()),
//! ).unwrap();
//!
//! // Create the index with strings as the keys.
//! let index = Index::<_, String>::new(repr_config, graph_config).unwrap();
//!
//! // Insert four points into the graph.
//! //
//! // To do this, we need to acquire write privileges to the index.
//! // This acquires an epoch guard to protect against data races during the insertion
//! // algorithm. Keeping the `write` across multiple inserts avoids the need to constantly
//! // acquire such guards.
//! let write = index.write().unwrap();
//! write.insert(&[1.0, 1.0], String::from("foo")).unwrap();
//! write.insert(&[2.0, 2.0], String::from("bar")).unwrap();
//! write.insert(&[3.0, 3.0], String::from("baz")).unwrap();
//! write.insert(&[4.0, 4.0], String::from("cat")).unwrap();
//!
//! // The index can then be queried for its nearest neighbors.
//! //
//! // Like writing, search requires acquiring an epoch guard to protect against data races.
//! let knn = diskann::graph::search::Knn::new_default(10).unwrap();
//! let read = index.read().unwrap();
//! let mut output = Vec::new();
//!
//! read.search(&[2.25, 2.25], knn, &mut output).unwrap();
//! assert_eq!(output.len(), 4);
//! assert_eq!(output[0].id(), "bar", "the nearest neighbor");
//! assert_eq!(output[1].id(), "baz", "the second nearest");
//! assert_eq!(output[2].id(), "foo", "and so on");
//! assert_eq!(output[3].id(), "cat");
//!
//! // Filtered search is supported as a predicate over the external "ids".
//! //
//! // Here, we filter out the ids that start with the letter `b`.
//! let mut filtered = read.filtered(&[2.25, 2.25], |id| !id.starts_with('b')).unwrap();
//!
//! let search = diskann::graph::search::filtered::InlineFilterSearch::new(knn, None);
//! output.clear();
//! filtered.inline_filtered(search, &mut output).unwrap();
//!
//! // Only two items satisfy the predicate.
//! assert_eq!(output.len(), 2);
//! assert_eq!(output[0].id(), "foo");
//! assert_eq!(output[1].id(), "cat");
//!
//! // We can delete items too.
//! write.delete(&String::from("bar")).unwrap();
//!
//! output.clear();
//! read.search(&[2.25, 2.25], knn, &mut output).unwrap();
//!
//! assert_eq!(output.len(), 3);
//! assert_eq!(output[0].id(), "baz", "now the nearest neighbor");
//! assert_eq!(output[1].id(), "foo");
//! assert_eq!(output[2].id(), "cat");
//! ```
//!
//! ## Representation
//!
//! [`Index`] is parameterized by a [`repr::Representation`] and its associated traits for
//! search and insertion. These traits are public **marker** traits with private
//! implementation supertraits.
//!
//! ## Concepts
//!
//! The in-memory index uses epoch-based reclamation to manage the lifecycle of memory slots.
//! Index operations are read heavy workloads. Ideally, reads should be performed without any
//! writes to memory (e.g., acquiring a lock). A simple way to achieve this is to guard each
//! data slot with a flag that says whether or not its associated data is readable or not.
//! However, a naive application of this protocol has a race: a thread can check this flag
//! and then get suspended. In the interim, the data being protected by this flag could be
//! deleted. When the thread resumes, it is unaware of this deletion and accesses invalid
//! memory.
//!
//! Epoch based reclamation prevents this by separating when data is retired from when the
//! memory is reclaimed, with the latter only occurring when it is guaranteed that no thread
//! is trying to access the retired data. For all index operations, workers acquire a scoped
//! "epoch guard" establishing this protection. The functions [`Index::read`] and
//! [`Index::write`] are examples of such functions.
//!
//! A consequence of this decision is that holding onto any epoch guard limits the memory
//! that can be reclaimed. Epoch advancement (and thus memory reclamation) can be attempted
//! with [`Index::try_reclaim`], and is attempted in a limited way during [`Write::insert`].
//! As long as there is a consistent churn of [`Read`] and [`Write`] creation and destruction
//! interspersed with attempts at [`Index::try_reclaim`], deletes should be reclaimable.
//!
//! Users are encouraged to only hold [`Read`], [`Write`], or any scoped structures derived
//! from them for as short a time as possible to ensure memory can be reclaimed.
//!
//! ## Work In Progress Items
//!
//! DiskANN architectural refactors have recently changed the layout of this crate and
//! the changes are still in flux and being fixed:
//!
//! * Insertions and deletions are not properly protected against concurrent operations on the
//!   same external ID. There is a straight-forward path to fixing this and it should be
//!   addressed shortly.
//!
//! * The nature of index operation configuration (e.g. [`diskann::graph::Config`]) is in
//!   flux, including how it is used to build an [`Index`].

use std::{mem::ManuallyDrop, num::NonZeroUsize};

use dashmap::{DashMap, mapref::entry::Entry};
use diskann::{
    ANNError, ANNResult,
    error::ErrorContext,
    graph::{SearchOutputBuffer, glue},
    neighbor::Neighbor,
};
use diskann_utils::future::{poll_synchronous, ready};

#[cfg(feature = "diskann-builtins")]
use diskann_utils::views::rowmajor;

use crate::{
    bitvector::BitVector,
    counters::{Counters, LocalCounters},
    epoch,
    num::{Capacity, IdLimit, MaxDegree},
    repr,
    store::ids,
};

//------------//
// Submodules //
//------------//

pub(crate) mod accessors;
mod algorithms;

#[doc(hidden)]
pub mod buildonly;

#[cfg(feature = "diskann-builtins")]
mod builtins;

#[cfg(test)]
mod test;

///////////
// Index //
///////////

/// Aggregate trait for the external ID type of [`Index`].
pub trait Id: Send + Sync + std::hash::Hash + Eq + std::fmt::Debug + Clone + 'static {}

impl<T> Id for T where T: Send + Sync + std::hash::Hash + std::fmt::Debug + Eq + Clone + 'static {}

/// The in-memory index.
///
/// Generic parameter `R` is one of the [`repr::Representation`] implementations. This is
/// used as a marker trait for generic code and is not intended for direct use for code
/// outside of this crate.
///
/// Generic parameter `M` is the ID type for data within the index. This is the ID that gets
/// returned from searches and accompanies data during insertion.
#[derive(Debug)]
pub struct Index<R, M>
where
    M: Id,
{
    // Data representation and storage
    representation: R,

    // External to internal ID translation.
    to_internal: DashMap<M, u32>,

    // Internal to external ID translation.
    to_external: ids::Ids<M>,

    // The graph configuration.
    graph: diskann::graph::Config,

    // `Counters` is only non-trivial under the `integration-test` feature flag. Otherwise,
    // all counter related operations are no-ops.
    counters: Counters,
}

impl<R, M> Index<R, M>
where
    R: repr::Representation, // FIXME: Remove structural bounds
    M: Id,                   // FIXME: Remove structural bounds
{
    /// Construct a new [`Index`] from the two configs.
    pub fn new<C>(config: C, graph: diskann::graph::Config) -> ANNResult<Self>
    where
        C: repr::RepresentationConfig<Representation = R>,
    {
        let options = repr::Options {
            ids: Some(ids::Config::new::<M>()),
        };

        // TODO: Reconcile graph and representation configuration, including degree limits.
        let representation = <_ as repr::RepresentationConfig>::build(config, options)?;

        // Get the epoch protected ID map.
        let to_external = <_ as repr::private::Representation>::try_ids::<M>(&representation)
            .context("INTERNAL ERROR: misconfigured representation")?;

        Ok(Self {
            representation,
            to_internal: DashMap::new(),
            to_external,
            graph,
            counters: Counters::new(),
        })
    }

    /// Return a scoped version of `self` with read capabilities.
    ///
    /// The resulting [`Read`] can be used for multiple read operations (e.g. search) without
    /// re-acquiring any epoch guards. However, it will permit at most one epoch advancement
    /// while alive, so should be held for as short a duration as possible, or during periods
    /// where the index is not under heavy mutation.
    pub fn read(&self) -> ANNResult<Read<'_, R, M>> {
        let guard = repr::private::Representation::read_guard(&self.representation)?;
        Ok(Read { index: self, guard })
    }

    /// Return a scoped version of `self` with write capabilities.
    ///
    /// The resulting [`Write`] can be used for multiple write operations (e.g. insert) without
    /// re-acquiring any epoch guards. However, it will permit at most one epoch advancement
    /// while alive, so should be held for as short a duration as possible, or during periods
    /// where the index is not under deletion.
    pub fn write(&self) -> ANNResult<Write<'_, R, M>> {
        let guard = repr::private::Representation::write_guard(&self.representation)?;
        Ok(Write { index: self, guard })
    }

    /// Advance the epoch - returning the number of reclaimed IDs, if any.
    ///
    /// Returns `None` if the epoch could not be advanced. This should be called with some
    /// regularity on a non-critical thread.
    pub fn try_reclaim(&self) -> Option<usize> {
        repr::private::Representation::reclaim(&self.representation)
    }

    /// Attempt a more aggressive epoch advancement.
    ///
    /// If no [`Read`], [`Write`], structs derived from them, or any struct prevents epoch
    /// advancement are active before and during this call, all currently retired items
    /// will be reclaimed.
    pub fn try_reclaim_all(&self) -> Option<usize> {
        let mut total = None;
        for _ in 0..epoch::Registry::RECLAIM_DEPTH {
            match self.try_reclaim() {
                Some(reclaimed) => {
                    let total: &mut usize = total.get_or_insert_default();
                    *total = (*total).saturating_add(reclaimed);
                }
                None => break,
            }
        }
        total
    }

    /// Return the [`Capacity`] of the index.
    pub fn capacity(&self) -> Capacity {
        self.representation.capacity()
    }

    /// Return the maximum number of neighbors that can be stored in the provider's graph.
    pub fn max_degree(&self) -> MaxDegree {
        self.representation.max_degree()
    }

    fn id_limit(&self) -> IdLimit {
        self.representation.id_limit()
    }

    fn delete(&self, guard: &epoch::WriteGuard<'_>, id: &M) -> ANNResult<u32> {
        // This guarantees that we have a valid mapping, but defers the actual deletion until
        // we know it's also safe to retire the internal slot.
        //
        // This ensures both either succeed or are aborted.
        let entry = match self.to_internal.entry(id.clone()) {
            Entry::Occupied(occupied) if *occupied.get() == IdLimit::SENTINEL.value() => {
                return Err(ANNError::message("ID is busy"));
            }
            Entry::Occupied(occupied) => occupied,
            Entry::Vacant(_) => return Err(ANNError::message("id already deleted")),
        };

        // The internal ID.
        let internal = *entry.get();

        // An early return here will cause `entry` to be dropped, which will *not* cause
        // the delete to commit.
        repr::private::Representation::retire(&self.representation, guard, internal)?;

        // Successfully retired the internal slot. We can safely release the ID mapping.
        entry.remove();
        Ok(internal)
    }

    //------------------//
    // diskann-builtins //
    //------------------//

    /// This is meant as a test of the built-in implementation in `diskann` in a non-trivial
    /// context. It should not be used outside of that context.
    ///
    /// This is *not* a production interface.
    #[doc(hidden)]
    #[cfg(feature = "diskann-builtins")]
    pub fn batch_insert_builtin<'a, T>(
        self: &'a std::sync::Arc<Self>,
        data: rowmajor::Owned<T>,
        ids: &'a [M],
        handle: &'a tokio::runtime::Handle,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ANNResult<()>> + Send + 'a>>
    where
        R: for<'q> repr::Insert<Vector<'q> = &'q [T]>,
        T: std::fmt::Debug + Send + Sync + 'static,
    {
        use diskann_utils::views::rowmajor::Matrix;

        Box::pin(async move {
            // Acquire a write guard and hold onto it for the duration of the batch insert.
            let write = self.write()?;

            let data = std::sync::Arc::new(data);
            let inserts: Vec<_> = std::iter::zip(data.rows(), ids.iter())
                .map(|(v, id)| write.set(v, id.clone()))
                .collect::<ANNResult<_>>()?;

            let ids: Vec<_> = inserts.iter().map(|i| i.slot()).collect();

            let batch_insert = builtins::BatchInsert::new(self.clone(), data.clone(), &ids)?;
            diskann::graph::algorithms::batch::insert::standard(handle, &self.graph, ids, || {
                batch_insert.clone()
            })
            .await?;

            inserts.into_iter().for_each(|insert| insert.publish());

            Ok(())
        })
    }
}

impl<R, M> Index<R, M>
where
    M: Id,
{
    /// Return a snapshot of the current event counters.
    #[cfg(feature = "integration-test")]
    pub fn counters(&self) -> crate::integration::counters::CounterSnapshot {
        self.counters.snapshot()
    }

    /// A local set of counters that update the provider-wide counters in bulk.
    fn local_counters(&self) -> LocalCounters<'_> {
        self.counters.local()
    }
}

/// A read-only view over [`Index`].
///
/// Constructed from [`Index::read`].
///
/// # Note
///
/// Holding a [`Read`] will prevent deleted items from being reclaimed and thus should be
/// held for as short a duration as possible.
#[derive(Debug)]
pub struct Read<'a, R, M>
where
    M: Id,
{
    index: &'a Index<R, M>,
    guard: epoch::ReadGuard<'a>,
}

impl<R, M> Read<'_, R, M>
where
    M: Id,
{
    // FIXME: Remove unnecessary lifetime bounds

    /// Perform a K-nearest neighbors search over the index, storing the result in `output`.
    ///
    /// The number of results depends both on `output` and `knn`.
    pub fn search<'a, O>(
        &'a self,
        query: R::Query<'a>,
        knn: diskann::graph::search::Knn,
        output: &mut O,
    ) -> ANNResult<diskann::graph::algorithms::SearchStats>
    where
        R: repr::Search,
        O: SearchOutputBuffer<M> + Send + ?Sized,
    {
        let translator = self.index.to_external.reader(self.guard.share());

        let mut accessor = repr::private::Search::search_accessor(
            &self.index.representation,
            query,
            self.guard.share(),
            self.index.local_counters(),
        )?;

        let fut = <_ as diskann::graph::search::Search<u32>>::search(
            knn,
            &mut accessor,
            &translator,
            output,
        );

        poll_synchronous(fut)
    }

    /// Construct a [`Filtered`] with `query` and a pre-processed `predicate`.
    ///
    /// The returned [`Filtered`] can be used for multiple filtered searches with the same
    /// `query`/`predicate` pair.
    ///
    /// # Note
    ///
    /// While the [`Filtered`] is held, it prevents id reclamation of its parent [`Index`].
    /// It should only be held as long as necessary, or in situations where it is known the
    /// parent [`Index`] is not undergoing rapid inserts and deletes.
    ///
    /// In addition, items inserted into the [`Index`] after the [`Filtered`] is
    /// constructed will not be returned from searches.
    pub fn filtered<'x, F>(
        &'x self,
        query: R::Query<'x>,
        predicate: F,
    ) -> ANNResult<Filtered<'x, M>>
    where
        R: repr::Search,
        F: FnMut(&M) -> bool,
    {
        let translator = self.index.to_external.reader(self.guard.share());

        // FIXME: Make this infallible?
        let search = repr::private::Search::search_accessor(
            &self.index.representation,
            query,
            self.guard.share(),
            self.index.local_counters(),
        )?;

        let filter = self.evaluate(&translator, predicate);
        Ok(Filtered {
            accessor: accessors::Filtered::new(search, filter),
            translator,
        })
    }

    /// Evaluate the `predicate` on all current external-ids.
    ///
    /// Return a [`BitVector`] of length [`Index::id_limit`] with entries set to 1 if and
    /// only if the associated external-id satisfies `predicate`.
    fn evaluate<F>(&self, ids: &ids::Reader<'_, M>, mut predicate: F) -> BitVector
    where
        R: repr::Representation,
        F: FnMut(&M) -> bool,
    {
        let mut bitvec = BitVector::new(self.index.id_limit());
        for internal in 0..self.index.id_limit().value() {
            if let Some(external) = ids.read(internal)
                && predicate(external)
            {
                bitvec.set_true(internal);
            }
        }

        bitvec
    }
}

//----------------//
// Id translation //
//----------------//

impl<M> glue::SearchPostProcess<accessors::Search<'_>, M> for &ids::Reader<'_, M>
where
    M: Id,
{
    type Error = ANNError;

    fn post_process<I, B>(
        &self,
        accessor: &mut accessors::Search<'_>,
        candidates: I,
        output: &mut B,
    ) -> impl std::future::Future<Output = ANNResult<usize>> + Send
    where
        I: Iterator<Item = Neighbor<u32>> + Send,
        B: SearchOutputBuffer<M> + Send + ?Sized,
    {
        ready(|| accessor.post_process_as(self, candidates, output))
    }
}

impl<M> glue::SearchPostProcess<accessors::Filtered<'_>, M> for &ids::Reader<'_, M>
where
    M: Id,
{
    type Error = ANNError;

    fn post_process<I, B>(
        &self,
        accessor: &mut accessors::Filtered<'_>,
        candidates: I,
        output: &mut B,
    ) -> impl std::future::Future<Output = ANNResult<usize>> + Send
    where
        I: Iterator<Item = Neighbor<u32>> + Send,
        B: SearchOutputBuffer<M> + Send + ?Sized,
    {
        ready(|| accessor.search().post_process_as(self, candidates, output))
    }
}

//----------//
// Filtered //
//----------//

/// A scoped view of an [`Index`] with a pre-evaluated query and filter predicate.
///
/// See: [`Read::filtered`].
#[derive(Debug)]
pub struct Filtered<'a, M>
where
    M: Id,
{
    accessor: accessors::Filtered<'a>,
    translator: ids::Reader<'a, M>,
}

impl<M> Filtered<'_, M>
where
    M: Id,
{
    /// Run [`diskann::graph::search::filtered::InlineFilterSearch`] and store the results
    /// in `output`.
    pub fn inline_filtered<O>(
        &mut self,
        params: diskann::graph::search::filtered::InlineFilterSearch,
        output: &mut O,
    ) -> ANNResult<diskann::graph::algorithms::SearchStats>
    where
        O: diskann::graph::SearchOutputBuffer<M> + Send,
    {
        let fut = <_ as diskann::graph::search::FilteredSearch<u32>>::filtered_search(
            params,
            &mut self.accessor,
            &self.translator,
            output,
        );

        poll_synchronous(fut)
    }

    /// Run [`diskann::graph::search::filtered::MultihopFilterSearch`] and store the results
    /// in `output`.
    pub fn multihop_filtered<O>(
        &mut self,
        params: diskann::graph::search::filtered::MultihopFilterSearch,
        output: &mut O,
    ) -> ANNResult<diskann::graph::algorithms::SearchStats>
    where
        O: diskann::graph::SearchOutputBuffer<M> + Send,
    {
        let fut = <_ as diskann::graph::search::FilteredSearch<u32>>::filtered_search(
            params,
            &mut self.accessor,
            &self.translator,
            output,
        );

        poll_synchronous(fut)
    }
}

///////////
// Write //
///////////

/// A writable view over [`Index`].
///
/// Constructed from [`Index::write`].
///
/// # Note
///
/// Holding a [`Write`] will prevent deleted items from being reclaimed and thus should be
/// held for as short a duration as possible.
#[derive(Debug)]
pub struct Write<'a, R, M>
where
    M: Id,
{
    index: &'a Index<R, M>,
    guard: epoch::WriteGuard<'a>,
}

impl<'a, R, M> Write<'a, R, M>
where
    M: Id,
{
    /// Establish an external-to-internal ID mapping for `id`, write `vector` into the
    /// representation, and return an [`Insert`] capable of (partially) rolling back.
    ///
    /// Returns an error if:
    ///
    /// * `id` already exists in the index.
    /// * [`repr::private::Insert::set`] returns an error.
    ///
    /// If an error is returned, no mapping is established.
    ///
    /// The interior of this function and the returned [`Insert`] protect `id` against a
    /// concurrent insert and [`Index::delete`].
    ///
    /// If [`Insert`] is dropped without calling [`Insert::publish`], the external-to-internal
    /// ID will be rolled back and the internal slot retired.
    ///
    /// Finally, `id` will not be returned from search until [`Insert::publish`].
    fn set<'q, T>(&'q self, vector: T, id: M) -> ANNResult<Insert<'q, R::Protected, M>>
    where
        R: repr::private::Insert<'q, T>,
    {
        // Determine whether or not this external ID already exists.
        //
        // If it does, we want to reserve it in the translation layer. We do this by writing
        // the sentinal `IdLimit` value.
        //
        // We do not want to hold onto the `DashMap` entry because that will keep the bucket
        // locked during slot acquisition, compression, and all other steps.
        //
        // This also protects the external to internal mapping during `set`.
        //
        // If `set` fails, this will roll back the ID mapping.
        let reserved = Reserved::new(&self.index.to_internal, id.clone())?;

        let protected = repr::private::Insert::set(
            &self.index.representation,
            &self.guard,
            vector,
            id.clone(),
        )?;

        // Set external to internal mapping.
        reserved.update(<_ as repr::Protected>::id(&protected));

        // Protect for the duration of insert.
        let insert = Insert {
            protected,
            reserved,
        };

        // This is a rather expensive update.
        //
        // However, counters are only active with the `integration-test` feature, which
        // is not expected to be enabled for general use.
        self.index.local_counters().set_vector(1);

        Ok(insert)
    }

    /// Insert `vector` into the index and associate it with `id`.
    ///
    /// Returns an error if `id` already exists or `vector` cannot be stored.
    ///
    /// # Pending Items
    ///
    /// Currently, there is no protection against concurrent deletion and reinsertion for
    /// the same `id`. This will be addressed in the near future.
    pub fn insert<'q>(&'q self, vector: R::Vector<'q>, id: M) -> ANNResult<()>
    where
        R: repr::Insert,
    {
        // TODO: It would be great to fuse setting with creation of the search accessor.
        //
        // For some quantization schemes, it could avoid compressing the vector twice.
        let insert = self.set(vector, id)?;
        let mut access = self.insert_access(vector)?;
        let fut = diskann::graph::algorithms::insert::insert(
            &mut access,
            &self.index.graph,
            insert.slot(),
        );

        poll_synchronous(fut)?;
        insert.publish();
        Ok(())
    }

    /// Delete the `id` from the index and fix-up the graph around it.
    ///
    /// Returns an error if `id` does not exist in the index.
    ///
    /// # Pending Items
    ///
    /// Currently, there is no protection against concurrent reinsertion for the same `id`.
    /// This will be addressed in the near future.
    ///
    /// Additionally, the algorithm is hard coded to use
    /// [`diskann::graph::algorithms::inplace_delete::TwoHopAndOneHop`].
    pub fn delete(&self, id: &M) -> ANNResult<()>
    where
        R: repr::Insert,
    {
        use diskann::graph::algorithms::inplace_delete;

        const THREE: NonZeroUsize = NonZeroUsize::new(3).unwrap();

        let id = self.index.delete(&self.guard, id)?;
        let mut access = algorithms::InplaceDelete::new(self.prune_accessor());
        let mut workspace = inplace_delete::Workspace::new();
        let kind = inplace_delete::TwoHopAndOneHop {
            replacements: THREE,
        };

        let fut = workspace.two_hop_and_one_hop(&mut access, &kind, &self.index.graph, id);
        poll_synchronous(fut)
    }

    /// Construct an [`algorithms::Insert`] with `vector`.
    ///
    /// This function does *not* modify any persistent data.
    fn insert_access<'q>(&self, vector: R::Vector<'q>) -> ANNResult<algorithms::Insert<'q>>
    where
        R: repr::Insert,
        'a: 'q,
    {
        let (search, prune) = repr::private::Insert::insert_accessors(
            &self.index.representation,
            vector,
            &self.guard,
            self.index.local_counters(),
        )?;

        Ok(algorithms::Insert::new(search, prune))
    }

    /// Construct an [`accessors::Prune`].
    fn prune_accessor(&self) -> accessors::Prune<'a>
    where
        R: repr::Insert,
    {
        repr::private::Insert::prune_accessor(
            &self.index.representation,
            &self.guard,
            self.index.local_counters(),
        )
    }
}

//----------//
// Reserved //
//----------//

/// A reserved external ID in a [`DashMap`].
///
/// When dropped without calling [`Self::dismiss`], the ID mapping is undone.
struct Reserved<'a, M>
where
    M: Id,
{
    ids: &'a DashMap<M, u32>,
    id: ManuallyDrop<M>,
}

impl<'a, M> Reserved<'a, M>
where
    M: Id,
{
    /// Create a new [`Reserved`] for `id`.
    ///
    /// This is successful if `id` is not already present in `ids` and when successful,
    /// reserves `id` by temporarily assigning [`IdLimit::SENTINEL`] as the internal ID.
    ///
    /// Returns an error if `id` is already present in `ids`.
    ///
    /// FIXME: Return and propagate a concretely typed error.
    #[track_caller]
    fn new(ids: &'a DashMap<M, u32>, id: M) -> ANNResult<Self> {
        match ids.entry(id.clone()) {
            Entry::Occupied(_) => Err(ANNError::message("external ID already exists")),
            Entry::Vacant(vacant) => {
                vacant.insert(IdLimit::SENTINEL.value());
                Ok(Self {
                    ids,
                    id: ManuallyDrop::new(id),
                })
            }
        }
    }

    /// Update the mapped internal ID to `internal`.
    ///
    /// This should only be called once, but is not enforced in the type system.
    #[expect(
        clippy::panic,
        reason = "code in this module must respect ID reservation"
    )]
    fn update(&self, internal: u32) {
        match self.ids.get_mut(&self.id) {
            Some(mut ref_mut) => *ref_mut.value_mut() = internal,
            None => panic!("sentinel ID value was not respected"),
        }
    }

    /// Dismiss the guard, effectively committing the existing internal ID.
    fn dismiss(self) {
        // Suppress our `Drop` (which would undo the mapping) but still drop `id`.
        let mut me = ManuallyDrop::new(self);

        // Drop the ID to prevent a memory leak.
        if std::mem::needs_drop::<M>() {
            // SAFETY: We've taken ownership of `self`.
            unsafe { ManuallyDrop::drop(&mut me.id) }
        }
    }
}

impl<M> Drop for Reserved<'_, M>
where
    M: Id,
{
    fn drop(&mut self) {
        self.ids.remove(&self.id);

        // SAFETY: We're in `Drop`.
        unsafe { ManuallyDrop::drop(&mut self.id) };
    }
}

//--------//
// Insert //
//--------//

/// This struct protects an insert operation with rollback capabilities.
///
/// When dropped outside of [`Self::publish`], the following actions will be taken:
///
/// * The [`repr::Protected`]'s `Drop` will fire, retiring the slot.
/// * The external to internal ID mapping established for this operation will be undone.
#[must_use = "insert must be finished"]
struct Insert<'a, T, M>
where
    T: repr::Protected,
    M: Id,
{
    protected: T,
    reserved: Reserved<'a, M>,
}

impl<'a, T, M> Insert<'a, T, M>
where
    T: repr::Protected,
    M: Id,
{
    /// Return the ID of the internal slot associated with this insert.
    fn slot(&self) -> u32 {
        self.protected.id()
    }

    /// Consume `self`, call [`repr::Protected::publish`], and commit the external to internal
    /// ID translation.
    fn publish(self) {
        let Self {
            protected,
            reserved,
        } = self;

        protected.publish();
        reserved.dismiss();
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use diskann::{
        graph::{
            search::{
                Knn,
                filtered::{InlineFilterSearch, MultihopFilterSearch},
            },
            test::synthetic::Grid,
        },
        neighbor::Neighbor,
    };
    use diskann_utils::{
        assert_contains,
        views::rowmajor::{self, Matrix},
    };
    use diskann_vector::distance::Metric;

    use crate::num::Capacity;

    #[derive(Clone, PartialEq, Eq, Hash, Debug)]
    struct ArcId {
        id: Arc<usize>,
    }

    impl ArcId {
        fn new(id: usize) -> Self {
            Self { id: Arc::new(id) }
        }

        fn value(&self) -> usize {
            *self.id
        }
    }

    fn inspect(neighbor: &Neighbor<ArcId>) -> (usize, f32) {
        (neighbor.id().value(), *neighbor.distance())
    }

    /// The true tests live in the integration tests for this repo.
    ///
    /// The smoke test here uses a 2D grid of points to verify that our provider
    /// implementations are more-or-less correct.
    ///
    /// Note that since `Index` separates internal and external IDs, we multiply the
    /// coordinates of each element in the grid by 10 and add 1 to verify that the ID
    /// translation is behaving properly.
    ///
    /// For clarity, the expected structure of the grid is as follows:
    ///
    ///                       <unknown>
    ///   41 91 141 191 241
    ///   31 81 131 181 231
    ///   21 71 121 171 221
    ///   11 61 111 161 211
    ///    1 51 101 151 201
    ///
    /// The IDs used are `ArcId` to model an ID that requires non-trivial `Drop` logic and
    /// allows us to inspect the number of live clones.
    #[test]
    fn smoke() {
        let grid = Grid::Two;
        let size = 5;
        let data = grid.data(size);
        let start = grid.start_point(size);
        let degree = 6;

        let config = repr::full::Config::new(
            Capacity::new(grid.num_points(size)),
            MaxDegree::new(degree),
            Metric::L2,
            rowmajor::Owned::row_vector(start.into()),
        )
        .unwrap();

        let graph = diskann::graph::config::Builder::new(
            2 * (grid.dim() as usize),
            diskann::graph::config::MaxDegree::new(degree),
            10,
            (Metric::L2).into(),
        )
        .build()
        .unwrap();

        let index = Index::<_, ArcId>::new(config, graph).unwrap();
        assert_eq!(index.max_degree(), MaxDegree::new(degree));
        assert_eq!(index.capacity(), Capacity::new(grid.num_points(size)));

        {
            let write = index.write().unwrap();
            for (i, data) in data.rows().enumerate() {
                write.insert(data, ArcId::new(10 * i + 1)).unwrap();
            }
        }

        // Searches should return something reasonable.
        let knn = Knn::new(10, None).unwrap();
        let mut neighbors = Vec::<Neighbor<ArcId>>::new();
        index
            .read()
            .unwrap()
            .search(&[0.0, 0.0], knn, &mut neighbors)
            .unwrap();

        assert_eq!(inspect(&neighbors[0]), (1, 0.0));
        assert_eq!(inspect(&neighbors[1]), (11, 1.0)); // this can be swapped with 2
        assert_eq!(inspect(&neighbors[2]), (51, 1.0));
        assert_eq!(inspect(&neighbors[3]), (61, 2.0));

        // Filtered searches work.
        //
        // What we do here is create a `Scoped` then a `Filtered`.
        //
        // We then hold onto these to ensure that algorithms like inplace delete can still
        // run but that IDs cannot be reclaimed until both to away.
        //
        // The filter excludes IDs where the 10s digit is odd.
        let read = index.read().unwrap();
        let mut filtered = read
            .filtered(&[0.0, 0.0], |i| (i.value() / 10).is_multiple_of(2))
            .unwrap();

        {
            let mut neighbors = Vec::<Neighbor<ArcId>>::new();
            let ifs = InlineFilterSearch::new(knn, None);
            filtered
                .inline_filtered(ifs.clone(), &mut neighbors)
                .unwrap();

            // We should not observe entries with odd 10s digits.
            assert_eq!(inspect(&neighbors[0]), (1, 0.0));
            assert_eq!(inspect(&neighbors[1]), (61, 2.0));
            assert_eq!(inspect(&neighbors[2]), (21, 4.0)); // This can be swapped with 3
            assert_eq!(inspect(&neighbors[3]), (101, 4.0));

            // This is a bit sneaky.
            //
            // We mimic the case where a rerank style post-processing routine clears the
            // internal buffer and leaves it that way.
            //
            // The `expand_beam` should handle this case properly.
            filtered.accessor.search().mimic_destructive_post_process();

            // Try again, this time with mulit-hop filter.
            neighbors.clear();
            let mfs =
                MultihopFilterSearch::new(knn, NonZeroUsize::new(index.max_degree().value() / 2));
            filtered.multihop_filtered(mfs, &mut neighbors).unwrap();

            // We should not observe entries with odd 10s digits.
            assert_eq!(inspect(&neighbors[0]), (1, 0.0));
            assert_eq!(inspect(&neighbors[1]), (61, 2.0));
            assert_eq!(inspect(&neighbors[2]), (21, 4.0)); // This can be swapped with 3
            assert_eq!(inspect(&neighbors[3]), (101, 4.0));
        }

        // If we run inplace delete on point 61, it longer be present.
        index.write().unwrap().delete(&ArcId::new(61)).unwrap();

        // We can't delete the same thing twice.
        assert!(index.write().unwrap().delete(&ArcId::new(61)).is_err());

        // Rerun search - the point 61 should now be gone.
        let mut neighbors = Vec::<Neighbor<ArcId>>::new();
        read.search(&[0.0, 0.0], knn, &mut neighbors).unwrap();

        assert_eq!(inspect(&neighbors[0]), (1, 0.0));
        assert_eq!(inspect(&neighbors[1]), (11, 1.0)); // this can be swapped with 2
        assert_eq!(inspect(&neighbors[2]), (51, 1.0));
        assert_eq!(inspect(&neighbors[3]), (101, 4.0)); // we can also accept "21"

        // This insert fails because even though there is an empty slot, it cannot be
        // reclaimed until the `scoped` is dropped.
        //
        // After this check, we free up these resources.
        assert_contains!(
            index
                .write()
                .unwrap()
                .insert(&[10.0, 10.0], ArcId::new(10001))
                .unwrap_err()
                .to_string(),
            "could not allocate a new slot",
        );

        // When attempting to insert an ID that already exists, that error should take precedence.
        // This tests that we perform an ID check before attempting to acquire an internal slot.
        assert_contains!(
            index
                .write()
                .unwrap()
                .insert(&[10.0, 10.0], ArcId::new(1))
                .unwrap_err()
                .to_string(),
            "external ID already exists",
        );

        assert!(index.try_reclaim().is_none());
        drop(filtered);
        drop(read);

        // Need to advance one epoch before the next implicit epoch advancement will succeed.
        assert_eq!(index.try_reclaim(), Some(0));
        let write = index.write().unwrap();

        // We can't insert an existing ID.
        assert_contains!(
            write
                .insert(&[10.0, 10.0], ArcId::new(1))
                .unwrap_err()
                .to_string(),
            "external ID already exists",
        );

        // If we insert a new ID but the query vector is too long - make sure we leave the
        // provider untouched.
        assert_contains!(
            write
                .insert(&[10.0, 10.0, 10.0], ArcId::new(2))
                .unwrap_err()
                .to_string(),
            "expected slice of length 2",
        );

        // Check that we can reinsert the same point with a different ID and have it be
        // returned from search.
        write.insert(&[1.0, 1.0], ArcId::new(62)).unwrap();

        // We can't insert an ID - but this time it's because we don't have any more internal
        // slots.
        assert!(write.insert(&[0.0, 0.0], ArcId::new(62)).is_err());
        let read = index.read().unwrap();

        // Rerun search - the point 62 should be present.
        let mut neighbors = Vec::<Neighbor<ArcId>>::new();
        read.search(&[0.0, 0.0], knn, &mut neighbors).unwrap();

        assert_eq!(inspect(&neighbors[0]), (1, 0.0));

        // These two can be swapped. Accept either ordering.
        if neighbors[1].id().value() == 11 {
            assert_eq!(inspect(&neighbors[1]), (11, 1.0));
            assert_eq!(inspect(&neighbors[2]), (51, 1.0));
        } else {
            assert_eq!(inspect(&neighbors[1]), (51, 1.0));
            assert_eq!(inspect(&neighbors[2]), (11, 1.0));
        }

        assert_eq!(inspect(&neighbors[3]), (62, 2.0));

        // Finally - test that we can create a crazy predicate for filtering that deletes
        // all the external IDs as they are evaluated.
        let _ = read.filtered(&[0.0, 0.0], |i| {
            write.delete(i).unwrap();
            true
        });
    }

    // Here, we test the following:
    //
    // * If an Id is inserted, deleted, and reinserted with a different value without an
    //   epoch reclamation, the new value is returned.
    //
    // * Duplicate inserts are rejected.
    #[test]
    fn id_handling() {
        let grid = Grid::Two;
        let size = 2;
        let start = grid.start_point(size);
        let degree = 6;

        let config = repr::full::Config::new(
            Capacity::new(grid.num_points(size)),
            MaxDegree::new(degree),
            Metric::L2,
            rowmajor::Owned::row_vector(start.into()),
        )
        .unwrap();

        let graph = diskann::graph::config::Builder::new(
            2 * (grid.dim() as usize),
            diskann::graph::config::MaxDegree::new(degree),
            10,
            (Metric::L2).into(),
        )
        .build()
        .unwrap();

        let index = Index::<_, ArcId>::new(config, graph).unwrap();
        assert_eq!(index.max_degree(), MaxDegree::new(degree));
        assert_eq!(index.capacity(), Capacity::new(grid.num_points(size)));

        // Insert ID 0 with data [0, 0]
        let write = index.write().unwrap();
        write.insert(&[0.0, 0.0], ArcId::new(0)).unwrap();
        write.delete(&ArcId::new(0)).unwrap();

        // No neighbors should be returned.
        {
            let knn = Knn::new(10, None).unwrap();
            let mut neighbors = Vec::<Neighbor<ArcId>>::new();
            index
                .read()
                .unwrap()
                .search(&[0.0, 0.0], knn, &mut neighbors)
                .unwrap();

            assert!(neighbors.is_empty());
        }

        // Reinsert ID with data [1, 1]
        write.insert(&[1.0, 1.0], ArcId::new(0)).unwrap();

        {
            let knn = Knn::new(10, None).unwrap();
            let mut neighbors = Vec::<Neighbor<ArcId>>::new();
            index
                .read()
                .unwrap()
                .search(&[0.0, 0.0], knn, &mut neighbors)
                .unwrap();

            assert_eq!(neighbors.len(), 1);
            assert_eq!(inspect(&neighbors[0]), (0, 2.0));
        }
    }
}
