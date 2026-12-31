/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! # Data Representation
//!
//! A simplified interface for [`crate::Index`] to use for building a graph index.

mod internal_docs {
    //! # Start Point Handling
    //!
    //! By default, start points get located at the beginning of the physical slot space.
    //! So if a [`super::Representation`] has 10 start points, they will be located at
    //! physical slots `0..10`.
    //!
    //! While we do not **guarantee** this for external users, this has some nice properties
    //! with respect to serialization. Serialization can compact an index to remove deleted
    //! holes - and the serialized graph can be re-loaded in either the compact form or in
    //! a form that adds extra room to enable insertions.
    //!
    //! With the start points located at the beginning, a serialized graph can be reloaded
    //! at any size and the internal edges to not need any processing to handle start point
    //! relocation.
    //!
    //! # ID Translation
    //!
    //! The indexes in this crate operate in one of two modes: a standard concurrent mode
    //! that dynamically assigns and reuses slots and a static build where users assign
    //! data to slots directly.
    //!
    //! Whether or not ID translation is enabled in the backend is controlled by [`Options`].
    //!
    //! This configuration has implications for [`private::Insert`] data assignment functions.
    //!
    //! * [`private::Insert::set`]: The dynamic assignment function. Here, it is expected
    //!   that ID translation is used and an ID is provided. [`Representation`]s must honor
    //!   the ID translation or fail if this function is called when ID translation is disabled.
    //!
    //! * [`private::Insert::set_at`]: The static assignment function. Here, there is no
    //!   ID translation. [`Representation`]s should fail if this method is called when
    //!   translation is enabled. [`store::ids::Exclusive`] will panic anyway if an ID
    //!   is not assigned for publishing, so this is largely forced.

    #[expect(unused_imports)]
    use super::*;
}

use diskann::{ANNResult, neighbor::Neighbor};
use thiserror::Error;

use crate::{
    counters::LocalCounters,
    epoch,
    index::accessors,
    num::{Capacity, IdLimit, MaxDegree},
    store,
};

// Reexport
#[doc(hidden)]
pub use crate::neighbors::Snapshot as NeighborSnapshot;

//---------//
// Modules //
//---------//

mod internal;

pub mod full;
pub use full::{Full, FullPrecision};

#[cfg(feature = "quantization")]
#[cfg_attr(docsrs, doc(cfg(feature = "quantization")))]
pub mod quantized;

#[cfg(feature = "quantization")]
#[cfg_attr(docsrs, doc(cfg(feature = "quantization")))]
pub use quantized::Quantized;

// A `Representation` dedicated to ruining our day.
#[cfg(test)]
pub(crate) mod spectre;

#[cfg(test)]
mod test;

//----------------//
// Representation //
//----------------//

/// Deferred creation of [`Representation`]s.
///
/// This is used in APIs like [`crate::Index::new`] to defer allocation of large
/// in-memory data structures.
pub trait RepresentationConfig {
    /// The type of the resulting [`Representation`].
    type Representation: Representation;

    /// Build the target [`Representation`].
    fn build(self, options: Options) -> ANNResult<Self::Representation>;
}

/// Opaque options for [`RepresentationConfig`].
#[derive(Debug)]
pub struct Options {
    /// Request internal to external ID translation.
    pub(crate) ids: Option<store::ids::Config>,
}

/// Configurable data representation for [`crate::Index`].
///
/// A representation owns the adjacency lists and vector data for a concurrent in-memory graph
/// index. Representations are expected to be indexed using `u32` IDs from
/// `0..self.id_limit()` with `self.capacity()` slots available for writing.
///
/// See also:
///
/// - [`Search`]: Search compatibility with [`crate::Index`].
/// - [`Insert`]: Insert compatibility with [`crate::Index`].
#[expect(private_bounds)]
pub trait Representation: private::Representation {}

/// Enable search over vectors defined by a [`Representation`].
#[expect(private_bounds)]
pub trait Search: Representation + for<'a> private::Search<'a, Self::Query<'a>> {
    /// The type of the query.
    type Query<'a>: Copy; // FIXME: Remove unnecessary bounds
}

/// An insert-specific specialization of [`Search`].
///
/// Note that the bounds for this trait are unnecessarily complicated, but require changes
/// to [`diskann`] to fully resolve.
#[expect(private_bounds)]
pub trait Insert: Search + for<'a> private::Insert<'a, Self::Vector<'a>> {
    type Vector<'a>: Copy; // FIXME: Remove unnecessaryBounds
}

//----------------//
// Private Traits //
//----------------//

/// A written slot awaiting publication, returned by [`private::Insert::set`] and
/// [`private::Insert::set_at`].
///
/// While protected, the slot's data is readable (so graph construction can compute distances
/// to it) but it is not yet visible through external ID translation, and it cannot be
/// retired by anyone else.
///
/// * [`Protected::id`] returns the associated internal ID.
/// * [`Protected::publish`] finishes publication, making the slot fully visible.
///
/// Dropping without calling [`Protected::publish`] indicates a failed insert and must retire
/// the slot.
#[must_use]
pub(crate) trait Protected {
    fn id(&self) -> u32;
    fn publish(self);
}

/// Errors when trying to retrieve internal to external ID translation.
///
/// Returned by [`private::Representation::try_ids`].
#[derive(Debug, Error)]
pub(crate) enum IdError {
    #[error("id translation is unavailable")]
    NotConfigured,
    #[error("id translation is available but the wrong type was requested")]
    WrongType,
}

diskann::convert_error!(IdError);

// common errors for ID state.
#[track_caller]
#[cold]
fn cannot_use_set_at_with_ids() -> diskann::ANNError {
    diskann::ANNError::message("INTERNAL ERROR: cannot use `set_at` when ID translation is enabled")
}

#[track_caller]
#[cold]
fn cannot_use_set_without_ids() -> diskann::ANNError {
    diskann::ANNError::message("INTERNAL ERROR: ID translation is not configured")
}

pub(crate) mod private {
    use super::*;

    pub(crate) trait Representation: std::fmt::Debug + Send + Sync + 'static {
        /// Return the [`MaxDegree`] of the internal graph.
        fn max_degree(&self) -> MaxDegree;

        /// Return the [`IdLimit`] for the data store.
        fn id_limit(&self) -> IdLimit;

        /// Return the functional [`Capacity`] for the data store.
        fn capacity(&self) -> Capacity;

        /// Retire the internal ID `i`. Such IDs will eventually be recycled for reuse.
        ///
        /// # Panics
        ///
        /// Should panic if `guard` was not obtained from [`Self::write_guard`] (or some
        /// other internal method that is capable of providing a write guard for the
        /// contained registry).
        fn retire(&self, guard: &epoch::WriteGuard<'_>, i: u32) -> ANNResult<()>;

        /// Attempt to reclaim internal IDs, returning the number of IDs reclaimed.
        fn reclaim(&self) -> Option<usize>;

        /// Protect the [`Representation`] against recycling IDs.
        ///
        /// Holding onto the resulting [`epoch::ReadGuard`] prevents ID reuse in the parent
        /// and thus should be held for as short a duration as possible.
        fn read_guard(&self) -> Result<epoch::ReadGuard<'_>, epoch::Unavailable>;

        /// Protect the [`Representation`] against recycling IDs.
        ///
        /// Holding onto the resulting [`epoch::WriteGuard`] prevents ID reuse in the parent
        /// and thus should be held for as short a duration as possible.
        fn write_guard(&self) -> Result<epoch::WriteGuard<'_>, epoch::Unavailable>;

        /// Return a snapshot of the current adjacency list.
        fn inspect_neighbors(&mut self) -> NeighborSnapshot<'_>;

        /// Return the stored IDs if they exist and have the requested type.
        fn try_ids<I>(&self) -> Result<store::ids::Ids<I>, IdError>
        where
            I: Send + Sync + 'static;
    }

    pub(crate) trait Search<'a, T>: 'static {
        /// Construct a [`accessors::Search`] for the query.
        ///
        /// # Panics
        ///
        /// Panics if `ReadGuard` did not come from `self`.
        fn search_accessor(
            &'a self,
            query: T,
            guard: epoch::ReadGuard<'a>,
            counters: LocalCounters<'a>,
        ) -> ANNResult<accessors::Search<'a>>;
    }

    pub(crate) trait Insert<'a, T>: Search<'a, T> {
        type Protected: Protected + Send;

        /// Attempt to write the data in `element` and `id` into the [`Representation`].
        ///
        /// The `id` is an external ID to associate with the slot for `element`. If ID
        /// translation is disabled in `self`, this function must fail since there will be
        /// no way to retrieve the stored data.
        ///
        /// Returns [`Self::Protected`] to retrieve the allocated internal ID for `element`
        /// and to defer publication until external code is ready.
        ///
        /// Dropping an unpublished [`Self::Protected`] must retire the slot.
        ///
        /// # Panics
        ///
        /// Panics if `guard` did not come from `self`.
        fn set<I>(
            &'a self,
            guard: &'a epoch::WriteGuard<'a>,
            element: T,
            id: I,
        ) -> ANNResult<Self::Protected>
        where
            I: Send + 'static;

        /// Attempt to write the data in `element` into the [`Representation`] at the specified
        /// slot.
        ///
        /// This function may only be used when ID translation is disabled.
        ///
        /// Dropping an unpublished [`Self::Protected`] must retire the slot.
        ///
        /// # Panics
        ///
        /// Panics if `guard` did not come from `self`.
        fn set_at(
            &'a self,
            guard: &'a epoch::WriteGuard<'a>,
            element: T,
            slot: u32,
        ) -> ANNResult<Self::Protected>;

        /// # Panics
        ///
        /// Panics if `WriteGuard` did not come from `self`.
        fn insert_accessors(
            &'a self,
            query: T,
            guard: &epoch::WriteGuard<'a>,
            counters: LocalCounters<'a>,
        ) -> ANNResult<(accessors::Search<'a>, accessors::Prune<'a>)> {
            let search =
                self.search_accessor(query, guard.read_guard().share(), counters.fork())?;
            let prune = self.prune_accessor(guard, counters);

            Ok((search, prune))
        }

        /// # Panics
        ///
        /// Panics if `WriteGuard` did not come from `self`.
        fn prune_accessor(
            &'a self,
            guard: &epoch::WriteGuard<'a>,
            counters: LocalCounters<'a>,
        ) -> accessors::Prune<'a>;
    }
}

/// Trait-object-based implementation of
/// [`diskann::graph::glue::SearchAccessor::expand_beam`].
///
/// Dynamic dispatch is used to enable aggressive specialization of this primitive without
/// monomorphizing the entire search algorithm. Example specializations include:
///
/// * Optimizing for certain fixed dimensions.
/// * Inlining metric-specific distance functions.
/// * Tailoring prefetching to the dimension.
///
/// # Safety
///
/// Implementors must ensure that every ID accepted by [`Self::id_limit`] can be passed to
/// [`Self::expand_beam`] without an out-of-bounds memory access, including accesses performed
/// for prefetching.
pub(crate) unsafe trait ExpandBeam: Send + Sync + std::fmt::Debug {
    /// Evaluate a raw distance against index `i`.
    fn evaluate(&self, i: u32) -> ANNResult<Option<f32>>;

    /// Return an [`IdLimit`] for this primitive.
    ///
    /// Callers must be able to use this limit to satisfy the safety pre-conditions for
    /// [`Self::expand_beam`].
    ///
    /// See also: [`IdLimit::is_in_bounds`].
    fn id_limit(&self) -> IdLimit;

    /// Compute the distance between the query and each neighbor in `list`.
    ///
    /// Unreadable entries may be omitted. Return the number of entries in `buffer` that were
    /// written so that `buffer[..returned]` contains the expansion IDs and distances.
    ///
    /// # Safety
    ///
    /// * All items in `list` must be in bounds with respect to [`Self::id_limit`].
    /// * `buffer.len() >= list.len()`.
    unsafe fn expand_beam(&self, list: &[u32], buffer: &mut [Neighbor<u32>]) -> ANNResult<usize>;
}

/// A safe entry-point for resting [`ExpandBeam::expand_beam`].
#[cfg(test)]
fn safe_expand_beam(
    expand_beam: &dyn ExpandBeam,
    list: &[u32],
    buffer: &mut [Neighbor<u32>],
) -> ANNResult<usize> {
    assert!(list.len() <= buffer.len());

    let limit = expand_beam.id_limit();
    for id in list.iter() {
        if !limit.is_in_bounds(*id) {
            panic!("id {} is not within {} -- {:?}", id, limit, expand_beam);
        }
    }

    // SAFETY: We have verified that:
    //
    // 1. All entries in `list` are less than `expand_beam.id_limit()`.
    // 2 `buffer.len() >= list.len()`.
    unsafe { expand_beam.expand_beam(list, buffer) }
}

pub(crate) trait PostProcess: Send + Sync + std::fmt::Debug {
    fn post_process(&mut self, buffer: &mut Vec<Neighbor<u32>>) -> ANNResult<()>;
}

/// Trait-object-based implementation for [`diskann::graph::glue::PruneAccessor`].
///
/// Currently, we return raw slices to the underlying data. Limitations in the prune contract
/// prevent us from doing any thing fancier.
///
/// ## Musings
///
/// Returning raw slices prevents us from doing something like hybrid pruning for PQ. At
/// least not without some unpleasantness in `evaluate`. We accept this limitation for now
/// since the performance of returning a raw slice is too tempting to give up.
///
/// A slightly better interface may be to use something like:
/// ```text
/// struct ElementRef<'a> {
///     ptr: NonNull<()>,
///     _lifetime: PhantomData<&'a ()>,
/// }
/// ```
/// allowing us to store something slightly slimmer. However, because
/// [`diskann::graph::glue::PruneAccessor::fill`] is a public method and
/// [`diskann_vector::DistanceFunction`] is a safe trait with a safe method, we cannot
/// expose these raw pointers soundly as someone in safe code could mix and match pointers.
///
/// At least slices have their length tagged. Our internal code does not yet do unsafe things
/// assuming the lengths of two slices are the same. It would be nice to get there though.
pub(crate) trait Prune: Send + Sync + std::fmt::Debug {
    /// The the data associated with `id`.
    ///
    /// Return `None` if `id` is unreadable (including out-of-bounds).
    fn get(&self, id: u32) -> Option<&[u8]>;

    /// Compute the distance between the two raw elements.
    ///
    /// Implementations may assume that `a` and `b` were produced by a call to
    /// [`Self::get`] and are allowed to panic if this is violated. This property may
    /// **not** be relied on for `unsafe` code.
    fn evaluate(&self, a: &[u8], b: &[u8]) -> f32;
}
