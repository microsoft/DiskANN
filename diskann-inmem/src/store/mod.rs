/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Concurrency configuration.

mod internal_docs {
    //! A concurrent in-memory data store for driving [`slots::Slots`].
    //!
    //! This supports concurrent data access, deletes, and inserts through a safe interface.
    //!
    //! ## Reading
    //!
    //! A [`Store`] provides no direct way of reading data. Instead, the [`slots::Slots`] is
    //! responsible for exposing an appropriate reader (e.g., [`packed::Packed::reader`])
    //! in accordance with its lifecycle implementation. [`Store::read_guard`] provides an
    //! [`epoch::ReadGuard`] from the store, which can then be forwarded to a slots reader.
    //!
    //! ## Writing
    //!
    //! [`Store::acquire`] is used to find and claim an unused internal [`Exclusive`]. A
    //! [`Exclusive`] provides write access to its corresponding [`Exclusive::data`].
    //!
    //! Data is made available in one of two ways:
    //!
    //! * [`Exclusive::freeze`]: Mark the data as an internal "frozen" point. In this stage,
    //!   data is readable.
    //! * [`Exclusive::protect`]: Commit the data and mark it readable, but keep the slot
    //!   owned by the caller as a [`Protected`]. [`Protected::publish`] finishes
    //!   publication. Dropping a [`Protected`] instead retires the slot.
    //!
    //! If an [`Exclusive`] is dropped, its corresponding slot is returned to the [`Store`]
    //! without publishing its contents.
    //!
    //! The index of the slot chosen may be obtained via [`Protected::slot`].
    //!
    //! All writing operations require an [`epoch::WriteGuard`] from this store.
    //!
    //! ## Deleting
    //!
    //! Data is deleted via [`Store::retire`]. This immediately marks the corresponding slot
    //! as unavailable for future readers. However, the retired slot will not be reused until
    //! the [`Store`] can guarantee that no readers that could be using the data are active.
    //!
    //! Slot acquisition opportunistically reclaims retired slots. However, because the
    //! caller's own [`epoch::WriteGuard`] pins the epoch, acquisition can advance the epoch
    //! at most once. Fully reclaiming retired slots requires calling [`Store::try_drain`]
    //! repeatedly while no guards are held.
    //!
    //! ## Neighbor Access
    //!
    //! The [`Store`] also contains a [`Neighbors`] instance to store adjacency lists. Since
    //! neighbors are generally accessed less frequently than data with a higher volume of
    //! write traffic, fine-grained locks are used for this data structure.
    //!
    //! # Details
    //!
    //! This uses an implementation of the epoch-based reclamation (EBR) provided by
    //! [`Registry`]. Slots follow the lifecycle process defined in the [module docs](slots).
    //!
    //! The EBR scheme allows readers to safely access data while only generating read traffic
    //! to the CPU caches. The cost is that there is a delay between when slots are retired
    //! and when they can be reused, with a long lived reader blocking this reclamation. As
    //! such, users of this data structure should ensure that readers are reasonably short
    //! lived.

    #[expect(
        unused_imports,
        reason = "this keeps cross-references nicer for internal docs"
    )]
    use super::*;
}

use std::{
    mem::ManuallyDrop,
    num::{NonZeroU32, NonZeroUsize},
    sync::atomic::Ordering,
};

use diskann::{ANNError, utils::IntoUsize};
use thiserror::Error;

use crate::{
    buffer::BufferError,
    epoch::{self, Registry},
    freelist::{self, Freelist},
    neighbors::{Neighbors, NeighborsError},
    num::{IdLimit, MaxDegree},
    tag::{self, AtomicTag, Tag},
};

// Unconditional
pub(crate) mod cons;
pub(crate) mod ids;
pub(crate) mod optional;
pub(crate) mod packed;
pub(crate) mod slots;

// Quantization
#[cfg(any(feature = "quantization", feature = "integration-test"))]
pub(super) mod intrusive;

#[cfg(any(test, feature = "quantization", feature = "integration-test"))]
pub(crate) mod simple;

// Integration Test
#[cfg(any(test, feature = "integration-test"))]
pub(crate) mod checked;

/// To make extra sure that [`slots::Slots`] life-cycle arguments are not callable outside
/// of this module (i.e., elsewhere in this crate), this [`Lifecycle`] marker type is used
/// that is only constructible in this module.
#[derive(Debug)]
pub(crate) struct Lifecycle(());

impl Lifecycle {
    /// Construct a new [`Lifecycle`].
    ///
    /// DO NOT MAKE THIS `pub(anything)`. It helps prevent accidentally interacting with
    /// slots when all uses should be managed in this file instead.
    const fn new() -> Self {
        Self(())
    }
}

/// Configuration for the concurrent store.
#[derive(Debug, Clone)]
pub struct Config {
    /// The number of epoch guard slots.
    ///
    /// Increasing this number will increase the number of threads that can work concurrently
    /// on the index at the cost of longer scan times for epoch advancement.
    epoch_guard_slots: NonZeroUsize,

    /// The capacity of the fast free list.
    freelist_recycle_capacity: NonZeroU32,
}

impl Config {
    /// Create a new [`Config`] with default concurrency parameters.
    pub fn new() -> Self {
        const DEFAULT_FREELIST_RECYCLE_CAPACITY: NonZeroU32 = NonZeroU32::new(1024).unwrap();
        Self {
            epoch_guard_slots: Registry::default_guard_slots(),
            freelist_recycle_capacity: DEFAULT_FREELIST_RECYCLE_CAPACITY,
        }
    }

    /// Overwrite the number of epoch guard slots.
    ///
    /// Increasing this number will increase the number of threads that can work concurrently
    /// on the index at the cost of longer scan times for epoch advancement.
    pub fn epoch_guard_slots(&mut self, epoch_guard_slots: NonZeroUsize) -> &mut Self {
        self.epoch_guard_slots = epoch_guard_slots;
        self
    }

    /// Overwrite the capacity of the freelist recycle queue.
    ///
    /// Increasing the capacity of the queue will allow more recycled IDs to be retrieved
    /// without triggering a scan, but will cost more memory.
    pub fn freelist_recycle_capacity(
        &mut self,
        freelist_recycle_capacity: NonZeroU32,
    ) -> &mut Self {
        self.freelist_recycle_capacity = freelist_recycle_capacity;
        self
    }

    /// An exhaustive constructor initializing every element.
    ///
    /// This is exposed under "integration-test" since it will change to reflect the state
    /// of the underlying data structure, potentially causing more churn for users if it were
    /// unconditionally exposed.
    #[cfg(any(test, feature = "integration-test"))]
    #[doc(hidden)]
    pub fn __exhaustive(
        epoch_guard_slots: NonZeroUsize,
        freelist_recycle_capacity: NonZeroU32,
    ) -> Self {
        Self {
            epoch_guard_slots,
            freelist_recycle_capacity,
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Self::new()
    }
}

/// Layout parameters for [`Store`] and the corresponding [`slots::Slots`].
#[derive(Debug, Clone)]
pub(crate) struct Layout {
    /// The number of slots to create space for.
    id_limit: IdLimit,

    /// The maximum number of neighbors in each adjacency list.
    max_degree: MaxDegree,
}

impl Layout {
    /// Create a new [`Layout`] capable of holding `id_limit` points.
    ///
    /// All adjacency lists will have a maximum capacity of `max_degree`.
    pub(crate) fn new(id_limit: IdLimit, max_degree: MaxDegree) -> Self {
        Self {
            id_limit,
            max_degree,
        }
    }

    /// Return the [`IdLimit`] of `self`.
    pub(crate) fn id_limit(&self) -> IdLimit {
        self.id_limit
    }
}

/// A concurrent data and graph store.
#[derive(Debug)]
pub(crate) struct Store<T> {
    // The [`slots::Slots`] managed by this [`Store`].
    slots: T,

    // The authoritative source of truth for the state of each slot.
    tags: tag::Authoritative,

    // Acceleration of finding free slot IDs.
    freelist: Freelist,

    // EBR registry.
    registry: Registry,

    // Graph.
    neighbors: Neighbors,
}

// TODO: This is a guess and probably needs tuning.
//
// This is the number of times we attempt to:
//
// 1. Retrieve an free slot-id from the fast free-list.
// 2. Failing that, attempt to acquire a free slot-id from a linear scan.
// 3. Failing that, attempt to advance the epoch.
// 4. Go back to 1.
const SCAN_ADVANCE_RETRY_LIMIT: usize = 20;

// TODO: This is a guess and probably needs tuning.
//
// Id scans are cooperative. Threads process disjoing buckets and once an ID is found, will
// continue to scan the rest of their bucket and add any additional free IDs to the freelist.
//
// This parameter controls how many buckets get scanned without an ID found before a scanning
// thread looks back again at the freelist with the hope another thread may have found a
// free ID in another bucket.
const CHECK_FREELIST_EVERY: usize = 4;

impl<T> Store<T>
where
    T: slots::Slots,
{
    /// Create a new [`Store`].
    pub(crate) fn new<C>(layout: Layout, config: Config, slots: C) -> Result<Self, StoreError>
    where
        C: slots::SlotsConfig<Slots = T>,
    {
        let Layout {
            id_limit,
            max_degree,
        } = layout;

        let Config {
            epoch_guard_slots,
            freelist_recycle_capacity,
        } = config;

        let max_degree: u32 = max_degree
            .value()
            .try_into()
            .map_err(|_| StoreError::too_many_neighbors(max_degree))?;

        let registry = Registry::with_capacity(epoch_guard_slots);
        let tags = tag::Authoritative::new(id_limit);

        // SAFETY: `registry.handle()` and `tags` belong to store containing the returned `slots`.
        let slots = unsafe { slots::SlotsConfig::build(slots, registry.handle(), &tags) }
            .map_err(StoreError::slots)?;

        let slots_id_limit = slots.id_limit();
        if slots_id_limit != id_limit {
            return Err(StoreError::invalid_construction(slots_id_limit, id_limit));
        }

        let me = Self {
            slots,
            tags,
            freelist: Freelist::new(id_limit, freelist_recycle_capacity),
            registry,
            neighbors: Neighbors::new(id_limit, max_degree)?,
        };

        Ok(me)
    }

    /// Return the [`slots::Slots`] for this store.
    pub(crate) fn slots(&self) -> &T {
        &self.slots
    }

    /// Return the [`IdLimit`] for this store.
    pub(crate) fn id_limit(&self) -> IdLimit {
        // The numeric cast is safe: We verify during construction that `self.tags.len()` fits
        // in a `u32`.
        IdLimit::new(self.tags.len() as u32)
    }

    /// Return the [`Neighbors`] for this store.
    pub(crate) fn neighbors(&self) -> &Neighbors {
        &self.neighbors
    }

    /// Return the [`Neighbors`] for this store.
    pub(crate) fn neighbors_mut(&mut self) -> &mut Neighbors {
        &mut self.neighbors
    }

    /// Attempt to reclaim retired slots.
    ///
    /// If successful, returns the number of slots reclaimed.
    pub(crate) fn try_drain(&self) -> Option<usize> {
        let drain = self.registry.try_advance()?;
        let items = drain.len();
        for i in drain {
            #[expect(clippy::panic, reason = "this is an unrecoverable program bug")]
            let Some(tag) = self.tags.get(i.into_usize()) else {
                panic!(
                    "received an invalid ID ({}) while reclaiming slots - max allowed is {}",
                    i,
                    self.neighbors.entries(),
                );
            };

            // Transition this slot to `Owned`.
            //
            // If reclamation fails with a panic, code that uses `ReadOnly` needs to know
            // to not drop the associated slot since we don't know if reclamation succeeded
            // or not.
            let previous = tag.swap(Tag::OWNED, Ordering::AcqRel);
            assert_eq!(previous, Tag::RETIRING, "CONCURRENCY VIOLATION");

            // We release the slot before the main tag. The other direction would
            // prematurely advertise availability.
            //
            // SAFETY: IDs only get added to the `epoch::Registry` upon retiring, and are
            // not released until the registry confirms that all guards active when the id
            // was retired have been dropped.
            //
            // Therefore, this slot has no accessors and is ready to be reclaimed.
            unsafe { slots::Slots::reclaim(self.slots(), i, Lifecycle::new()) };

            // Use `Release` ordering to ensure that the store to the mirror cannot get moved
            // after the store to the authoritative list.
            tag.store(Tag::AVAILABLE, Ordering::Release);

            self.freelist.push(i);
        }
        Some(items)
    }

    /// Acquire a read guard from this store's registry.
    ///
    /// # Errors
    ///
    /// Returns [`epoch::Unavailable`] if no guard slot is available or workers are excluded.
    pub(crate) fn read_guard(&self) -> Result<epoch::ReadGuard<'_>, epoch::Unavailable> {
        self.registry.read_guard()
    }

    /// Acquire a write guard from this store's registry.
    ///
    /// # Errors
    ///
    /// Returns [`epoch::Unavailable`] if no guard slot is available or writers are excluded.
    pub(crate) fn write_guard(&self) -> Result<epoch::WriteGuard<'_>, epoch::Unavailable> {
        self.registry.write_guard()
    }

    /// Pass this store's slots and a newly acquired read guard to `f`, returning its result.
    ///
    /// This can be used by [`slots::Slots`] readers to establish a verifiable chain of
    /// custody for an [`epoch::ReadGuard`] over the slots.
    #[cfg(any(test, feature = "integration-test"))]
    pub(crate) fn with_read_guard<'a, F, R>(&'a self, f: F) -> Result<R, epoch::Unavailable>
    where
        F: FnOnce(&'a T, epoch::ReadGuard<'a>) -> R,
    {
        let guard = self.read_guard()?;
        Ok(f(self.slots(), guard))
    }

    /// Attempt to exclude all workers from the [`Store`], potentially blocking as it waits
    /// for current workers to finish.
    #[expect(unused, reason = "this will be used for serialization")]
    pub(crate) fn try_exclude_workers(&self) -> Option<epoch::WorkerExclusionGuard<'_>> {
        self.registry.try_exclude_workers()
    }

    /// Attempt to exclude all workers from the [`Store`], potentially blocking as it waits
    /// for current workers to finish.
    #[expect(unused, reason = "this will be used for serialization")]
    pub(crate) fn try_exclude_writers(&self) -> Option<epoch::WriterExclusionGuard<'_>> {
        self.registry.try_exclude_writers()
    }

    /// Attempt to acquire a new [`Exclusive`] for writing.
    ///
    /// This method first consults the freelist and falls back to scanning the tags list
    /// if no ID is available from the fast path.
    pub(crate) fn acquire<'a>(
        &'a self,
        guard: &'a epoch::WriteGuard<'a>,
    ) -> Option<Exclusive<'a, T>> {
        self.registry.assert_guard_belongs(guard.read_guard());

        for _ in 0..SCAN_ADVANCE_RETRY_LIMIT {
            match self.freelist.pop() {
                freelist::Id::Found(id) => {
                    if let Some(slot) = self.slot(guard, id) {
                        return Some(slot);
                    }
                }
                freelist::Id::Scan => match self.scan_acquire(guard) {
                    Some(slot) => return Some(slot),
                    None => {
                        self.try_drain();
                    }
                },
            }
        }
        None
    }

    /// Attempt to retire slot `i`. If successful, this slot will be placed in an internal
    /// retirement queue for reclamation once we can prove no readers are active that could
    /// have observed this transition.
    ///
    /// Returns `Ok(())` if the slot was successfully retired.
    ///
    /// # Errors
    ///
    /// Returns an error in any of the following conditions:
    ///
    /// * The slot index `i` is out-of-bounds.
    /// * The slot is not in a state that can be retired (e.g., it is already retired or
    ///   is owned by a different thread).
    /// * An attempt to acquire the slot after these checks races with another thread and
    ///   the race was lost.
    ///
    /// # Panics
    ///
    /// Panics if `guard` was not obtained from [`Self::write_guard`].
    pub(crate) fn retire(
        &self,
        guard: &epoch::WriteGuard<'_>,
        i: usize,
    ) -> Result<(), RetireError> {
        self.registry.assert_guard_belongs(guard.read_guard());

        let tag = self.tags.get(i).ok_or(RetireError::OutOfBounds)?;
        let current = tag.load(Ordering::Relaxed);

        // We can only perform a deletion if the generation is not in a reserved state.
        if current != Tag::PUBLISHED {
            return Err(RetireError::SlotIsReserved { tag: current });
        }

        // Even if we make this change, we can't access any data until we wait for the
        // epoch to be bumped. As such, relaxed semantics are fine.
        match tag.compare_exchange(
            Tag::PUBLISHED,
            Tag::RETIRING,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => {
                // Set the metadata in the mirror as well.
                //
                // SAFETY: The above compare-exchange ensures that we transitioned the
                // authoritative state from "published" to "retired" and prevents other
                // threads from attempting the same transition.
                unsafe { slots::Slots::retire(self.slots(), i as u32, Lifecycle::new()) };
                self.registry.enqueue_retired(guard, i as u32);
                Ok(())
            }
            Err(actual) if actual.is_reserved() || actual == Tag::PROTECTED => {
                Err(RetireError::SlotIsReserved { tag: actual })
            }
            Err(_) => Err(RetireError::CouldNotClaimSlot),
        }
    }

    /// A somewhat crude algorithm for cooperatively performing slot scanning.
    ///
    /// This uses [`Freelist::scan`] to acquire a disjoint chunk of the ID space for scanning,
    /// spreading out the search across multiple threads.
    ///
    /// If we successfully acquire a slot, we continue for the rest of the bucket returned
    /// by [`Freelist::scan`] and add any available slots to the freelist (allowing other
    /// threads to find them).
    ///
    /// Periodically, the freelist is checked to see if another thread has found an available
    /// slot for us.
    fn scan_acquire<'a>(&'a self, guard: &'a epoch::WriteGuard<'a>) -> Option<Exclusive<'a, T>> {
        self.registry.assert_guard_belongs(guard.read_guard());

        // This is potentially quite slow, so scan approximately `1 / SCAN_ADVANCE_RETRY_LIMIT`
        // of the writable range. The outer retry loop provides broader coverage.
        let mut remaining = self
            .id_limit()
            .value()
            .into_usize()
            .div_ceil(SCAN_ADVANCE_RETRY_LIMIT);
        let mut chunks_since_freelist_check = 0;
        let mut acquired = None;

        while remaining != 0 {
            let chunk = self.freelist.scan();
            remaining = remaining.saturating_sub(chunk.len());

            for slot in chunk {
                #[expect(
                    clippy::expect_used,
                    reason = "this is a serious bug with the freelist"
                )]
                let tag = self
                    .tags
                    .get(slot.into_usize())
                    .expect("freelist scan should not give out invalid IDs");

                // If this slot is available and we haven't claimed a slot yet, try to
                // claim it. Otherwise, continue with the scan to partially repopulate the
                // freelist for other threads.
                if tag.load(Ordering::Relaxed) == Tag::AVAILABLE {
                    if acquired.is_none() {
                        // SAFETY: We're guaranteed that `tag` belongs to `slot`.
                        acquired = unsafe { self.try_acquire(guard, tag, slot) };
                    } else {
                        self.freelist.push(slot);
                    }
                }
            }

            if acquired.is_some() {
                return acquired;
            }

            chunks_since_freelist_check += 1;
            if chunks_since_freelist_check == CHECK_FREELIST_EVERY {
                if let Some(id) = self.freelist.pop_recycled()
                    && let Some(slot) = self.slot(guard, id)
                {
                    return Some(slot);
                }
                chunks_since_freelist_check = 0;
            }
        }
        None
    }

    /// Attempt to directly acquire a [`Exclusive`] to id `i`.
    ///
    /// Returns `None` if `i` is not within [`Self::id_limit`] or if the slot is not currently
    /// acquirable.
    pub(crate) fn slot<'a>(
        &'a self,
        guard: &'a epoch::WriteGuard<'a>,
        i: u32,
    ) -> Option<Exclusive<'a, T>> {
        self.registry.assert_guard_belongs(guard.read_guard());

        let tag = &self.tags.get(i.into_usize())?;

        // SAFETY: We've guaranteed that `tag` belongs to `slot`.
        unsafe { self.try_acquire(guard, tag, i) }
    }

    /// Try to acquire `slot` with the associated `tag`.
    ///
    /// # Safety
    ///
    /// Caller asserts that `tag` was obtained from `self.tags[slot]`. This is meant as
    /// a performance optimization where `tag` is first queried for potential availability.
    ///
    /// Additionally, `guard` must belong to `self`'s [`epoch::Registry`].
    unsafe fn try_acquire<'a>(
        &'a self,
        guard: &'a epoch::WriteGuard<'a>,
        tag: &'a AtomicTag,
        slot: u32,
    ) -> Option<Exclusive<'a, T>> {
        if tag.load(Ordering::Relaxed) != Tag::AVAILABLE {
            return None;
        }

        match tag.compare_exchange(
            Tag::AVAILABLE,
            Tag::OWNED,
            Ordering::Acquire,
            Ordering::Relaxed,
        ) {
            Ok(_) => {
                // SAFETY: The above compare-exchange ensures that this slot was previously
                // "available" and prevents other threads from trying to acquire this slot.
                // The acquire ordering synchronizes with the release transition to
                // "available", making slot reclamation or abort work visible before
                // `Slots::acquire`.
                //
                // The `Exclusive` data structure ensures that exactly one of the terminal methods
                // for `slot::Exclusive` is called.
                //
                // Additionally, when staged, the terminal methods of `slots::Staged` are called
                // or we leak the slot.
                let data = unsafe { slots::Slots::acquire(self.slots(), slot, Lifecycle::new()) };

                Some(Exclusive {
                    data: slots::TxExclusive::new(data),
                    owned: Owned {
                        store: self,
                        slot,
                        guard,
                    },
                })
            }
            Err(_) => None,
        }
    }

    /// Return whether or not it is probably okay to read from the slot `i`.
    ///
    /// This check is approximate and non-synchronizing. A full check requires the
    /// slot's specific reader.
    ///
    /// Returns `None` if `i` is not within [`Self::id_limit`].
    #[cfg(test)]
    pub(crate) fn can_read_approximate(&self, i: usize) -> Option<bool> {
        self.tags
            .get(i)
            .map(|tag| tag.load(Ordering::Relaxed).can_read())
    }

    /// Return the authoritative tag state for slot `i`.
    ///
    /// # Panics
    ///
    /// Panics if `i` is out-of-bounds.
    #[cfg(test)]
    pub(crate) fn tag_for(&self, i: u32) -> Tag {
        self.tags[i.into_usize()].load(Ordering::Acquire)
    }

    /// Advance the epoch [`epoch::Registry::RECLAIM_DEPTH`] times, reclaiming every slot
    /// retired before this call. Returns the total number of slots reclaimed.
    ///
    /// # Panics
    ///
    /// Panics if the epoch cannot be advanced, which means a guard is still held.
    #[cfg(test)]
    #[track_caller]
    pub(crate) fn drain_all(&self) -> usize {
        (0..epoch::Registry::RECLAIM_DEPTH)
            .map(|i| {
                let drained = self.try_drain();
                assert!(
                    drained.is_some(),
                    "epoch could not advance on attempt {i}: is a guard still held?"
                );
                drained.unwrap_or(0)
            })
            .sum()
    }
}

/// Errors occurring during [`Store::new`].
#[derive(Debug, Error)]
#[error(transparent)]
pub(crate) struct StoreError(StoreErrorInner);

impl StoreError {
    fn too_many_neighbors(neighbors: MaxDegree) -> Self {
        Self(StoreErrorInner::TooManyNeighbors {
            neighbors: neighbors.value(),
        })
    }

    #[track_caller]
    fn slots<E>(err: E) -> Self
    where
        E: std::error::Error + Send + Sync + 'static,
    {
        Self(StoreErrorInner::SlotsError(ANNError::new(err)))
    }

    fn invalid_construction(got: IdLimit, expected: IdLimit) -> Self {
        Self(StoreErrorInner::InvalidConstruction { got, expected })
    }
}

impl From<BufferError> for StoreError {
    fn from(err: BufferError) -> Self {
        Self(err.into())
    }
}

impl From<NeighborsError> for StoreError {
    fn from(err: NeighborsError) -> Self {
        Self(err.into())
    }
}

diskann::convert_error!(StoreError);

#[derive(Debug, Error)]
enum StoreErrorInner {
    #[error("number of neighbors ({}) may not exceed `u32::MAX`", neighbors)]
    TooManyNeighbors { neighbors: usize },
    #[error(transparent)]
    BufferError(#[from] BufferError),
    #[error(transparent)]
    NeighborsError(#[from] NeighborsError),
    #[error("error creating slots")]
    SlotsError(ANNError),
    #[error("requested {} but the slots returned {}", expected, got)]
    InvalidConstruction { got: IdLimit, expected: IdLimit },
}

/// Error conditions for [`Store::retire`].
#[derive(Debug, Error)]
pub(crate) enum RetireError {
    /// Slot index was out-of-bounds.
    #[error("index out of bounds")]
    OutOfBounds,
    /// The slot cannot be retired because it is in a reserved state.
    #[error("slot is reserved: {}", tag)]
    SlotIsReserved { tag: Tag },
    /// Another thread won the retirement race.
    #[error("could not claim slot")]
    CouldNotClaimSlot,
}

diskann::convert_error!(RetireError);

//-----------//
// Exclusive //
//-----------//

/// Protect an [`AtomicTag`], marking it as [`Tag::AVAILABLE`] when dropped.
#[derive(Debug)]
struct Owned<'a, T>
where
    T: slots::Slots,
{
    store: &'a Store<T>,
    slot: u32,
    guard: &'a epoch::WriteGuard<'a>,
}

impl<'a, T> Owned<'a, T>
where
    T: slots::Slots,
{
    /// Dismiss the [`Owned`] without updating the state of the protected tag.
    #[must_use]
    fn dismiss(self) -> (&'a Store<T>, u32, &'a epoch::WriteGuard<'a>) {
        let Self { store, slot, guard } = self;
        let _ = ManuallyDrop::new(self);
        (store, slot, guard)
    }

    /// Return the internal slot ID protected by `self`.
    #[cfg(test)]
    fn slot(&self) -> u32 {
        self.slot
    }
}

impl<T> Drop for Owned<'_, T>
where
    T: slots::Slots,
{
    fn drop(&mut self) {
        self.store.tags[self.slot.into_usize()].store(Tag::AVAILABLE, Ordering::Release);
    }
}

/// A writable buffer into the data managed by a [`Store`], obtained from [`Store::acquire`].
///
/// This is the only safe way to interact with a [`slots::Exclusive`] since this ensures that
/// one of the terminal methods is called. Dropping a [`Exclusive`] without calling
/// [`Exclusive::protect`] or [`Exclusive::freeze`] automatically invokes
/// [`slots::Exclusive::abort`].
///
/// # Safety
///
/// The `owned` field **must** be located after `data` to ensure that `data` gets dropped
/// first. This will effectively abort any pending operations *before* the tag gets reset.
#[derive(Debug)]
pub(crate) struct Exclusive<'a, T>
where
    T: slots::Slots,
{
    data: slots::TxExclusive<T::Exclusive<'a>>,
    owned: Owned<'a, T>,
}

impl<'a, T> Exclusive<'a, T>
where
    T: slots::Slots,
{
    /// View the raw inner slot.
    ///
    /// FIXME: The returned [`slots::Exclusive`] (including any sub-handles for composite
    /// slots) must not be moved out of, swapped, or replaced with the handle of another
    /// slot, whether from this store or another one. Doing so can publish uninitialized
    /// IDs, which is undefined behavior. No code in this crate does this today; it will be
    /// enforced by the type system in the near future.
    pub(crate) fn data(&mut self) -> &mut T::Exclusive<'a> {
        &mut self.data
    }

    /// Stage and commit this slot as "published".
    ///
    /// All steps to the "published" state are taken *except* the authoritative tag is set
    /// to [`Tag::PROTECTED`].
    ///
    /// This effectively makes data readable except for in collections that explicitly require
    /// [`Tag::PUBLISHED`] like [`ids::Ids`].
    ///
    /// Returns a [`Protected`] that must be [`published`](Protected::publish) to perform
    /// the final tag transition to [`Tag::PUBLISHED`]. Dropping the [`Protected`] will
    /// instead retire this slot.
    pub(crate) fn protect(self) -> Protected<'a, T> {
        let Self { data, owned } = self;

        // Keep the `tag` guard alive for the first stage of the commit.
        //
        // At this point, it's still safe to roll back.
        let staged = data.publish(Lifecycle::new());

        // Disarm the `tag` guard for the next stage. If this stage fails, the transaction
        // could be partially completed and we don't know where it failed.
        //
        // The best we can do is leak the slot.
        let (store, slot, guard) = owned.dismiss();

        // Finish the commit.
        staged.commit(Lifecycle::new());

        // At this stage, the transaction is complete and we can mark the slot as readable.
        store.tags[slot.into_usize()].store(Tag::PROTECTED, Ordering::Release);

        Protected { store, slot, guard }
    }

    /// Stage and commit this slot as "frozen".
    ///
    /// If staging panics, the slot is returned to the parent [`Store`]. If committing
    /// panics, the slot is leaked and remains "owned".
    pub(crate) fn freeze(self) {
        let Self { data, owned } = self;

        // Keep the `tag` guard alive for the first stage of the commit.
        //
        // At this point, it's still safe to roll back.
        let staged = data.freeze(Lifecycle::new());

        // Disarm the `tag` guard for the next stage. If this stage fails, the transaction
        // could be partially completed and we don't know where it failed.
        //
        // The best we can do is leak the slot.
        let (store, slot, _guard) = owned.dismiss();

        // Finish the commit.
        staged.commit(Lifecycle::new());

        // At this stage, the transaction is complete and we can mark the slot as readable.
        store.tags[slot.into_usize()].store(Tag::FROZEN, Ordering::Release);
    }

    // Test //

    /// Return the slot associated with this write.
    #[cfg(test)]
    pub(crate) fn slot(&self) -> u32 {
        self.owned.slot()
    }
}

//-----------//
// Protected //
//-----------//

/// Protect a slot in a readable state, created by [`Exclusive::protect`].
///
/// Slot data in this state is generally readable, but the tag stays at [`Tag::PROTECTED`].
/// If dropped outside of [`Self::publish`], the slot will be retired without ever writing
/// [`Tag::PUBLISHED`] to the authoritative store.
///
/// # Panics
///
/// Dropping panics if the slot is no longer [`Tag::PROTECTED`], which indicates a
/// concurrency violation. If this happens while already unwinding, the process aborts.
#[derive(Debug)]
#[must_use]
pub(crate) struct Protected<'a, T>
where
    T: slots::Slots,
{
    store: &'a Store<T>,
    slot: u32,
    guard: &'a epoch::WriteGuard<'a>,
}

impl<'a, T> Protected<'a, T>
where
    T: slots::Slots,
{
    /// Return the internal slot ID protected by `self`.
    pub(crate) fn slot(&self) -> u32 {
        self.slot
    }

    /// Consume `self` and mark the authoritative tag store as [`Tag::PUBLISHED`].
    pub(crate) fn publish(self) -> u32 {
        let me = ManuallyDrop::new(self);
        me.store.tags[me.slot.into_usize()].store(Tag::PUBLISHED, Ordering::Release);
        me.slot
    }
}

impl<T> Drop for Protected<'_, T>
where
    T: slots::Slots,
{
    #[expect(
        clippy::panic,
        reason = "code in this module must respect the protected state"
    )]
    fn drop(&mut self) {
        let tag = &self.store.tags[self.slot.into_usize()];

        match tag.compare_exchange(
            Tag::PROTECTED,
            Tag::RETIRING,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => {
                // SAFETY: The `Protected` establishes a chain of custody of this slot from
                // "owned" to "protected", and thus still owns this slot with the data
                // in the "published" state.
                //
                // The CAS is an extra safety measure to detect concurrency violations.
                unsafe { slots::Slots::retire(self.store.slots(), self.slot, Lifecycle::new()) };
                self.store.registry.enqueue_retired(self.guard, self.slot);
            }
            Err(wrong) => {
                std::hint::cold_path();

                panic!("CONCURRENCY VIOLATION: Slot was in the {wrong} state");
            }
        }
    }
}

///////////
// Tests //
///////////

/// These tests are basic functionality tests for the store.
///
/// Longer running concurrency tests are in the integration test suite.
#[cfg(test)]
mod tests {
    use super::{checked::Checked, *};

    use std::{assert_matches, panic::AssertUnwindSafe};

    /// A faulty config for [`Checked`] that doesn't respect the [`IdLimit`].
    #[derive(Debug)]
    struct FaultyConfig;

    impl slots::SlotsConfig for FaultyConfig {
        type Slots = Checked;
        type Error = diskann::error::Infallible;

        unsafe fn build(
            self,
            handle: epoch::RegistryHandle,
            tags: &tag::Authoritative,
        ) -> Result<Checked, diskann::error::Infallible> {
            let faulty = tags.id_limit().value().checked_sub(1).unwrap_or(1);
            Ok(Checked::new(handle, IdLimit::new(faulty)))
        }
    }

    // Build a store with `entries` writable slots of `entry_bytes` each, backed by `frozen`
    // zeroed frozen points. The frozen points occupy the highest slot indices.
    fn store(entries: usize, frozen: u32) -> Result<Store<Checked>, StoreError> {
        let config =
            Config::__exhaustive(NonZeroUsize::new(10).unwrap(), NonZeroU32::new(16).unwrap());

        let id_limit: u32 = (entries + frozen as usize).try_into().unwrap();
        let layout = Layout::new(IdLimit::new(id_limit), MaxDegree::new(0));
        let store = Store::new(layout, config, Checked::config())?;

        let write_guard = store.write_guard().unwrap();
        for (i, id) in (entries..(entries + frozen as usize)).enumerate() {
            let mut slot = store.slot(&write_guard, id.try_into().unwrap()).unwrap();
            slot.data().set(i as u64);
            slot.freeze();
        }

        drop(write_guard);
        Ok(store)
    }

    fn reader(store: &Store<Checked>) -> checked::Reader<'_> {
        store
            .with_read_guard(|checked, guard| checked.reader(guard))
            .unwrap()
    }

    //------------------------//
    // Constructor validation //
    //------------------------//

    #[test]
    fn new_rejects_too_many_neighbors() {
        let err = Store::new(
            Layout::new(IdLimit::new(4), MaxDegree::new(u32::MAX.into_usize() + 1)),
            Config::default(),
            Checked::config(),
        )
        .unwrap_err();
        assert_matches!(err.0, StoreErrorInner::TooManyNeighbors { .. });
    }

    #[test]
    fn new_rejects_faulty_slots() {
        let err = Store::new(
            Layout::new(IdLimit::new(4), MaxDegree::new(10)),
            Config::default(),
            FaultyConfig,
        )
        .unwrap_err();
        assert_matches!(err.0, StoreErrorInner::InvalidConstruction { .. });
    }

    //--------//
    // Layout //
    //--------//

    #[test]
    fn frozen_range_follows_writable_slots() {
        let s = store(4, 2).unwrap();

        assert_eq!(s.id_limit().value(), 6);

        let reader = reader(&s);
        for i in 0u32..4 {
            assert!(!s.can_read_approximate(i.into_usize()).unwrap());
            assert!(reader.read(i).is_none());
        }

        assert!(s.can_read_approximate(4).unwrap());
        assert_eq!(reader.read(4).unwrap().get(), 0);

        assert!(s.can_read_approximate(5).unwrap());
        assert_eq!(reader.read(5).unwrap().get(), 1);

        assert!(s.can_read_approximate(6).is_none());
        assert!(reader.read(6).is_none());
    }

    ///////////////
    // Lifecycle //
    ///////////////

    #[test]
    fn acquire_write_publish_read_roundtrip() {
        let s = store(4, 1).unwrap();

        let reader = reader(&s);

        let idx = {
            let write_guard = s.write_guard().unwrap();
            let mut slot = s
                .acquire(&write_guard)
                .expect("a fresh store has free slots");
            let idx = slot.slot();
            slot.data().set(10);

            // Before the slot is dropped - we should not be able to read it.
            assert!(reader.read(idx).is_none());
            assert!(!s.can_read_approximate(idx.into_usize()).unwrap());
            slot.protect().publish();
            idx
        };

        assert_eq!(reader.read(idx).unwrap().get(), 10,);
        assert!(s.can_read_approximate(idx.into_usize()).unwrap());
    }

    #[test]
    fn unpublished_slots_are_immediately_available() {
        let s = store(4, 1).unwrap();

        let reader = reader(&s);

        let idx = {
            let write_guard = s.write_guard().unwrap();
            let mut slot = s
                .acquire(&write_guard)
                .expect("a fresh store has free slots");
            let idx = slot.slot();
            slot.data().set(100);

            // Before the slot is dropped - we should not be able to read it.
            assert!(reader.read(idx).is_none());
            assert!(!s.can_read_approximate(idx.into_usize()).unwrap());

            // NOTE: We do not explicitly publish the slot.
            idx
        };

        assert!(reader.read(idx).is_none());
        assert!(!s.can_read_approximate(idx.into_usize()).unwrap());

        // Repeat the above to move to `Protected`.
        let idx = {
            let write_guard = s.write_guard().unwrap();
            let mut slot = s
                .acquire(&write_guard)
                .expect("a fresh store has free slots");
            slot.data().set(100);

            // Before the slot is dropped - we should not be able to read it.
            assert!(reader.read(idx).is_none());
            assert!(!s.can_read_approximate(idx.into_usize()).unwrap());

            let protected = slot.protect();
            let idx = protected.slot();

            // NOTE: We do not explicitly publish the slot.
            idx
        };

        assert!(reader.read(idx).is_none());
        assert!(!s.can_read_approximate(idx.into_usize()).unwrap());
    }

    // A panic while staging returns the slot to the store.
    #[test]
    fn staging_panic_releases_slot() {
        let s = store(4, 0).unwrap();
        let reader = reader(&s);
        let write_guard = s.write_guard().unwrap();

        // Panic during `freeze` //

        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            s.slot(&write_guard, 0).unwrap().freeze();
        }))
        .unwrap_err();

        checked::assert_value_not_set(result);
        assert!(reader.read(0).is_none());
        assert_eq!(s.tag_for(0), Tag::AVAILABLE);

        // Panic during `protect` //

        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let _ = s.slot(&write_guard, 0).unwrap().protect();
        }))
        .unwrap_err();

        checked::assert_value_not_set(result);
        assert!(reader.read(0).is_none());
        assert_eq!(s.tag_for(0), Tag::AVAILABLE);

        // The slot is still usable.
        let mut slot = s.slot(&write_guard, 0).unwrap();
        slot.data().set(10);
        slot.protect().publish();

        assert_eq!(reader.read(0).unwrap().get(), 10);
        assert_eq!(s.tag_for(0), Tag::PUBLISHED);
    }

    // A panic while committing leaks the slot instead of returning it to the store.
    #[test]
    fn commit_panic_leaks_slot() {
        let s = store(4, 0).unwrap();
        let write_guard = s.write_guard().unwrap();
        let reader = reader(&s);

        // Panic during `freeze` //

        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut slot = s.slot(&write_guard, 0).unwrap();
            slot.data().set(10);
            slot.data().panic_on_commit();
            slot.freeze();
        }))
        .unwrap_err();

        checked::assert_panic_on_commit(result);
        assert!(reader.read(0).is_none());
        assert_eq!(s.tag_for(0), Tag::OWNED);
        assert!(
            s.slot(&write_guard, 0).is_none(),
            "slot should be effectively leaked"
        );

        // Panic during `publish` //

        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut slot = s.slot(&write_guard, 1).unwrap();
            slot.data().set(10);
            slot.data().panic_on_commit();
            slot.protect().publish();
        }))
        .unwrap_err();

        checked::assert_panic_on_commit(result);
        assert!(reader.read(1).is_none());
        assert_eq!(s.tag_for(1), Tag::OWNED);
        assert!(
            s.slot(&write_guard, 1).is_none(),
            "slot should be effectively leaked"
        );
    }

    #[test]
    fn dropping_protected_retires() {
        let s = store(4, 0).unwrap();
        let write_guard = s.write_guard().unwrap();
        let reader = reader(&s);

        assert!(reader.read(0).is_none());
        assert_eq!(s.tag_for(0), Tag::AVAILABLE);

        {
            let mut exclusive = s.slot(&write_guard, 0).unwrap();
            assert_eq!(s.tag_for(0), Tag::OWNED);
            assert!(reader.read(0).is_none());

            exclusive.data().set(10);

            assert_eq!(exclusive.slot(), 0);

            let protected = exclusive.protect();
            assert_eq!(protected.slot(), 0);
            assert_eq!(s.tag_for(0), Tag::PROTECTED);
            assert_eq!(
                reader.read(0).map(|v| v.get()),
                Some(10),
                "the protected state is readable"
            );

            // `protected` gets dropped.
        }

        assert_eq!(s.tag_for(0), Tag::RETIRING);
        assert!(
            reader.read(0).is_none(),
            "dropping a `protected` should retire its slot"
        );

        // Drop our guards so epoch advancement can run.
        drop((reader, write_guard));
        assert_eq!(s.drain_all(), 1);

        assert_eq!(s.tag_for(0), Tag::AVAILABLE);

        let write_guard = s.write_guard().unwrap();

        // Acquiring the slot uses `Checked`'s error detection to ensure the full lifecycle
        // was respected.
        let _ = s.slot(&write_guard, 0).unwrap();
    }

    #[test]
    fn acquire_exhausts_then_reports_none() {
        let s = store(2, 1).unwrap();
        let write_guard = s.write_guard().unwrap();

        // Hold the guards so the slots stay owned.
        let _a = s.acquire(&write_guard).expect("first writable slot");
        let _b = s.acquire(&write_guard).expect("second writable slot");
        assert!(
            s.acquire(&write_guard).is_none(),
            "all writable slots are owned, so acquire must fail"
        );
    }

    //--------//
    // Retire //
    //--------//

    #[test]
    fn retire_out_of_bounds() {
        let s = store(4, 1).unwrap();
        let guard = s.write_guard().unwrap();
        assert!(matches!(
            s.retire(&guard, 999),
            Err(RetireError::OutOfBounds)
        ));
    }

    #[test]
    fn retire_rejects_reserved_slots() {
        let s = store(4, 1).unwrap();
        let guard = s.write_guard().unwrap();
        // An untouched writable slot is AVAILABLE, which is a reserved state.
        assert!(matches!(
            s.retire(&guard, 0),
            Err(RetireError::SlotIsReserved { .. })
        ));
        // A frozen slot is likewise reserved.
        let frozen = 4;
        assert!(matches!(
            s.retire(&guard, frozen),
            Err(RetireError::SlotIsReserved { .. })
        ));
        // An owned slot is not retirable.
        let slot = s.acquire(&guard).unwrap();
        assert!(matches!(
            s.retire(&guard, slot.slot() as usize),
            Err(RetireError::SlotIsReserved { .. })
        ));

        // A protected slot can only be retired by dropping its `Protected`. This is what
        // prevents a delete from racing an in-flight insert.
        let mut slot = s.acquire(&guard).unwrap();
        slot.data().set(10);
        let protected = slot.protect();
        assert_matches!(
            s.retire(&guard, protected.slot() as usize),
            Err(RetireError::SlotIsReserved {
                tag: Tag::PROTECTED
            })
        );
        assert_eq!(s.tag_for(protected.slot()), Tag::PROTECTED);

        // Once published, the slot can be retired.
        let i = protected.publish();
        s.retire(&guard, i as usize).unwrap();
    }

    /// Slot acquisition under a [`epoch::WriteGuard`] can advance the epoch at most once,
    /// so it cannot reclaim slots retired in the guard's own epoch. Callers must drop their
    /// guards and drain explicitly.
    #[test]
    fn acquire_advances_epoch_at_most_once() {
        let s = store(1, 0).unwrap();

        {
            let guard = s.write_guard().unwrap();
            let mut slot = s.acquire(&guard).unwrap();
            slot.data().set(10);
            let i = slot.protect().publish();
            s.retire(&guard, i as usize).unwrap();
        }

        {
            let guard = s.write_guard().unwrap();
            assert!(
                s.acquire(&guard).is_none(),
                "the retired slot needs more than one epoch advancement to be reclaimed"
            );
        }

        assert_eq!(s.drain_all(), 1);

        let guard = s.write_guard().unwrap();
        assert!(s.acquire(&guard).is_some());
    }

    #[test]
    fn retire_published_slot_then_unreadable() {
        let s = store(4, 1).unwrap();

        let idx = {
            let write_guard = s.write_guard().unwrap();
            let mut slot = s.acquire(&write_guard).unwrap();
            slot.data().set(101);
            slot.protect().publish()
        };

        let guard = s.write_guard().unwrap();
        assert!(s.retire(&guard, idx.into_usize()).is_ok());

        // A reader opened after retirement must not observe the retired slot.
        let reader = reader(&s);
        assert_matches!(reader.read(idx), None);

        // The slot can also not be retired again.
        assert_matches!(
            s.retire(&guard, idx.into_usize()),
            Err(RetireError::SlotIsReserved { .. })
        );
    }

    //---------//
    // Recycle //
    //---------//

    #[test]
    fn test_recycling() {
        let entries = if cfg!(miri) { 16 } else { 2048 };

        let s = store(entries, 2).unwrap();

        assert_eq!(s.id_limit().value() as usize, entries + 2);

        // Claim all slots.
        let mut count = 0;
        {
            let write_guard = s.write_guard().unwrap();
            while let Some(mut slot) = s.acquire(&write_guard) {
                slot.data().set(count as u64);
                slot.protect().publish();
                count += 1;
            }
        }

        assert_eq!(count, entries);

        {
            let reader = reader(&s);
            for i in 0..entries {
                assert_eq!(reader.read(i as u32).unwrap().get(), i as u64);
            }
        }

        // Now that all slots are claimed - retire all slots.
        {
            let guard = s.write_guard().unwrap();
            for i in 0..entries {
                s.retire(&guard, i.into_usize()).unwrap();
            }
        }

        assert_eq!(s.drain_all(), entries);

        // Verify that we can claim all slots again.
        let mut count = 0;
        {
            let write_guard = s.write_guard().unwrap();
            while let Some(mut slot) = s.acquire(&write_guard) {
                slot.data().set(count as u64);
                slot.protect().publish();
                count += 1;
            }
        }

        assert_eq!(count, entries);
    }
}
