/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! ```text
//!          .-""""-.
//!         /  o  o  \
//!        |    O     |   oO( But did you test the error path? )
//!        |          |
//!       /            \
//!      /__/\__/\__/\__\
//!
//!       S P E C T R E
//! ```
//!
//! A test-only representation for finding your bugs and haunting your dreams.
//!
//! [`Spectre`] is a [`repr::Representation`] that panics, returns errors, and pauses at
//! deliberately inconvenient times to harden the indexing stack.
//!
//! # Overview
//!
//! There is a lot going on here. We need to:
//!
//! * Reliably inject faults (panics or errors) deep inside index build and search to test
//!   recovery.
//!
//! * Verify that a fault fired where we expected it to.
//!
//! * Suspend execution at known places to exercise specific concurrent orderings. This is
//!   particularly important for how external-to-internal ID assignment during insert
//!   interacts with deletes.
//!
//! As a result, this code is tightly coupled to the implementation details of
//! `diskann-inmem`.
//!
//! ## Haunting
//!
//! Operations or values carrying an injected fault or pause are "haunted". There are
//! currently two kinds of haunting:
//!
//! * Counting: fire after a set number of events. [`Id`] panics after a set number of
//!   clones, and [`Haunt::QueryDistance`] and [`Haunt::PruneDistance`] fire after a set
//!   number of distance computations (via [`haunt::Trigger`]).
//!
//! * Stepping: at a fixed point in control flow, optionally pause, then either resume or
//!   fault. This is [`Haunt::At`].
//!
//! Apart from [`Id`], haunts are attached to a [`Vector`] and passed into index operations.
//!
//! Not every fault is possible at every [`Site`]:
//!
//! | Site                   | Error | Panic | Pause | Haunt                    |
//! |------------------------|-------|-------|-------|--------------------------|
//! | `QueryDistance`        | ✓     | ✓     |       | [`Haunt::QueryDistance`] |
//! | `PruneDistance`        |       | ✓     |       | [`Haunt::PruneDistance`] |
//! | `IdClone`              |       | ✓     |       | [`Id::haunted`]          |
//! | `SetPreAcquisition`    | ✓     | ✓     | ✓     | [`Haunt::at`]            |
//! | `SetPostAcquisition`   | ✓     | ✓     | ✓     | [`Haunt::at`]            |
//! | `SetPostProtection`    | ✓     | ✓     | ✓     | [`Haunt::at`]            |
//! | `CreateSearchAccessor` | ✓     | ✓     | ✓     | [`Haunt::at`]            |
//!
//! Prune distances cannot error because `diskann` does not support fallible prune, and
//! `Clone` cannot return an error.
//!
//! ## Inspecting Faults
//!
//! Firing a fault is half the battle. The other half is checking that the expected fault
//! fired and propagated correctly. [`Outcome::run`] runs a potentially haunted operation,
//! catching both errors and panics, and [`Outcome::assert_fault`] checks the fault's kind
//! and site.
//!
//! Injected panics use [`Panic`] as their payload and injected errors use [`Error`].
//!
//! ## Representation
//!
//! Apart from the haunting, [`Spectre`] is a full-precision [`f32`] store.

use std::{num::NonZeroUsize, sync::Arc};

use diskann::{ANNError, ANNResult, error::ErrorContext, utils::IntoUsize};
use diskann_utils::views::rowmajor::{self, Matrix};
use diskann_vector::distance::{Distance as VDistance, Metric};

use crate::{
    counters::LocalCounters,
    epoch,
    index::accessors,
    num::{Bytes, Capacity, IdLimit, MaxDegree, Range},
    prefetch, repr,
    store::{
        self, Store,
        checked::Checked,
        ids,
        optional::Optional,
        packed::{self, Packed},
    },
};

//------------//
// Submodules //
//------------//

mod fault;
mod haunt;

pub(crate) use fault::{Error, Kind, Outcome, Panic, Site};
pub(crate) use haunt::{Haunt, Pause};

//----//
// Id //
//----//

/// An ID that can panic in annoying places.
#[derive(Debug)]
pub(crate) struct Id {
    // The ID value.
    value: Arc<str>,

    // Countdown to a panic in `Clone`, shared by all clones.
    panic_on_clone: Option<Arc<haunt::Countdown>>,
}

impl Id {
    /// Create a new [`Id`] with `value`.
    pub(crate) fn new(value: &str) -> Self {
        Self {
            value: value.into(),
            panic_on_clone: None,
        }
    }

    /// Create a haunted [`Id`].
    ///
    /// The `clones`-th clone of this ID or any of its clones panics with a [`Panic`] at
    /// [`Site::IdClone`].
    ///
    /// The returned [`Exorcism`] disarms this ID and all of its clones.
    pub(crate) fn haunted(value: &str, clones: NonZeroUsize) -> (Self, Exorcism) {
        let countdown = Arc::new(haunt::Countdown::new(clones));

        let exorcism = Exorcism { countdown };
        let this = Self {
            value: value.into(),
            panic_on_clone: Some(exorcism.countdown.clone()),
        };

        (this, exorcism)
    }

    /// Return the ID.
    pub(crate) fn as_str(&self) -> &str {
        &self.value
    }
}

impl Clone for Id {
    fn clone(&self) -> Self {
        if let Some(panic_on_clone) = self.panic_on_clone.as_ref()
            && panic_on_clone.decrement()
        {
            Panic::yeet(Site::IdClone);
        }

        Self {
            value: self.value.clone(),
            panic_on_clone: self.panic_on_clone.clone(),
        }
    }
}

impl PartialEq for Id {
    fn eq(&self, other: &Self) -> bool {
        self.value.eq(&other.value)
    }
}

impl Eq for Id {}

impl std::hash::Hash for Id {
    fn hash<H>(&self, state: &mut H)
    where
        H: std::hash::Hasher,
    {
        self.value.hash(state)
    }
}

/// A handle that permanently disarms the panic-on-clone of a haunted [`Id`].
#[derive(Debug)]
pub(crate) struct Exorcism {
    countdown: Arc<haunt::Countdown>,
}

impl Exorcism {
    /// Disarm the associated [`Id`] and all of its clones.
    pub(crate) fn exorcise(self) {
        self.countdown.disable()
    }
}

//--------//
// Config //
//--------//

/// A configuration for [`Spectre`].
#[derive(Debug)]
pub(crate) struct Config {
    layout: store::Layout,
    capacity: Capacity,
    metric: Metric,
    start_points: rowmajor::Owned<f32>,
    start_point_ids: Range,
    store: store::Config,
}

impl Config {
    /// Create a new [`Config`].
    pub(crate) fn new(
        capacity: Capacity,
        max_degree: MaxDegree,
        metric: Metric,
        start_points: rowmajor::Owned<f32>,
        store: store::Config,
    ) -> ANNResult<Self> {
        if start_points.nrows() == 0 || start_points.ncols() == 0 {
            return Err(ANNError::message("start points cannot be empty"));
        }

        let num_start_points = start_points.nrows();
        let too_many_points = || ANNError::message("too many start points!");
        let start_point_ids =
            Range::start_plus_usize(0, num_start_points).ok_or_else(too_many_points)?;

        let id_limit = capacity
            .value()
            .checked_add(num_start_points)
            .and_then(|id_limit| u32::try_from(id_limit).map(IdLimit::new).ok())
            .ok_or_else(too_many_points)?;

        Ok(Self {
            layout: store::Layout::new(id_limit, max_degree),
            capacity,
            metric,
            start_points,
            start_point_ids,
            store,
        })
    }
}

impl repr::RepresentationConfig for Config {
    type Representation = Spectre;

    fn build(self, options: repr::Options) -> ANNResult<Spectre> {
        Spectre::new(self, options)
    }
}

//---------//
// Spectre //
//---------//

type SpectreStore = Store<(Packed, Checked, Optional<ids::Untyped>)>;

/// A [`repr::Representation`] for testing fault handling in the indexing stack.
#[derive(Debug)]
pub(crate) struct Spectre {
    store: SpectreStore,
    start_point_ids: Range,
    capacity: Capacity,
    metric: Metric,
}

impl Spectre {
    /// Construct a new [`Config`].
    pub(crate) fn config(
        capacity: Capacity,
        max_degree: MaxDegree,
        metric: Metric,
        start_points: rowmajor::Owned<f32>,
        store: store::Config,
    ) -> ANNResult<Config> {
        Config::new(capacity, max_degree, metric, start_points, store)
    }

    /// Give code in this crate direct access to the underlying [`Store`].
    ///
    /// This exists purely for testing and is **not** a pattern for other representations.
    pub(crate) fn inspect_store(&self) -> &SpectreStore {
        &self.store
    }

    fn new(config: Config, options: repr::Options) -> ANNResult<Self> {
        let Config {
            layout,
            capacity,
            metric,
            start_points,
            start_point_ids,
            store,
        } = config;

        let repr::Options { ids } = options;

        let bytes = Bytes::new(start_points.ncols() * std::mem::size_of::<f32>());
        let checked = Checked::config();
        let packed = Packed::config(bytes);
        let store = Store::new(layout, store, (packed, checked, ids))?;

        {
            let write_guard = store
                .write_guard()
                .expect("stores have at least one guard slot");

            for (i, row) in std::iter::zip(start_point_ids, start_points.rows()) {
                let mut exclusive = store
                    .slot(&write_guard, i)
                    .expect("internal store should leave frozen-points available for writing");

                let data = exclusive.data();

                data.0
                    .as_mut_slice()
                    .copy_from_slice(bytemuck::must_cast_slice::<f32, u8>(row));

                data.1.set(i as u64);
                exclusive.freeze();
            }
        }

        Ok(Self {
            store,
            start_point_ids,
            capacity,
            metric,
        })
    }

    /// Construct the [`accessors::Search`] for this representation.
    fn make_search_accessor<'a>(
        &'a self,
        query: Vector<'a>,
        guard: epoch::ReadGuard<'a>,
        counters: LocalCounters<'a>,
    ) -> ANNResult<accessors::Search<'a>> {
        self.check_dim(query.data.len())?;

        if let Some(haunt) = query.haunt {
            haunt.visit(Site::CreateSearchAccessor)?;
        }

        let distance = QueryDistance::new(query, self.metric);
        let expand_beam = repr::internal::packed::ExpandBeam::new(
            self.reader(guard),
            distance,
            prefetch::Loop::new(),
            None,
            None,
        );

        Ok(crate::index::accessors::Search::new(
            self.store.neighbors(),
            expand_beam.boxed(),
            None,
            self.start_point_ids,
            counters,
        ))
    }

    /// Construct the [`accessors::Prune`] for this representation.
    fn make_prune_accessor<'a>(
        &'a self,
        haunt: Option<Haunt<'a>>,
        guard: &epoch::WriteGuard<'a>,
        counters: LocalCounters<'a>,
    ) -> accessors::Prune<'a> {
        // Arm distance faults if requested.
        let trigger = haunt.and_then(|h| h.trigger(Site::PruneDistance));

        let distance = Distance::new(self.metric, trigger);

        let prune =
            repr::internal::packed::Prune::new(self.reader(guard.read_guard().share()), distance);

        accessors::Prune::new(prune.boxed(), self.store.neighbors(), counters)
    }

    /// Return the dimension handled by `self`.
    fn dim(&self) -> usize {
        self.store.slots().0.bytes().value() / std::mem::size_of::<f32>()
    }

    fn check_dim(&self, dim: usize) -> ANNResult<()> {
        if self.dim() != dim {
            Err(ANNError::message("dim mismatch"))
        } else {
            Ok(())
        }
    }

    #[must_use]
    fn has_ids(&self) -> bool {
        let ids: Option<&ids::Untyped> = self.store.slots().2.slots();
        ids.is_some()
    }

    fn reader<'a>(&'a self, guard: epoch::ReadGuard<'a>) -> packed::Reader<'a> {
        self.store.slots().0.reader(guard)
    }
}

/// A query or insert vector for [`Spectre`], optionally carrying a [`Haunt`].
///
/// A haunt only affects the operation that uses this vector. Concurrent operations using
/// clean vectors are unaffected.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Vector<'a> {
    data: &'a [f32],
    haunt: Option<Haunt<'a>>,
}

impl<'a> Vector<'a> {
    /// A vector that will not intentionally fail.
    pub(crate) fn new(data: &'a [f32]) -> Self {
        Self { data, haunt: None }
    }

    /// A vector that will trigger `haunt` during the operation it is used in.
    pub(crate) fn haunted(data: &'a [f32], haunt: Haunt<'a>) -> Self {
        Self {
            data,
            haunt: Some(haunt),
        }
    }

    /// Return the vector data.
    pub(crate) fn data(&self) -> &'a [f32] {
        self.data
    }
}

repr::internal::macros::representation!(
    Spectre { ids = 2 }
);

repr::internal::macros::set_guard!((Packed, Checked, Optional<ids::Untyped>));

/// A distance computation that can fail at a configured point.
#[derive(Debug)]
struct Distance {
    distance: VDistance<f32, f32>,
    trigger: Option<haunt::Trigger>,
}

impl Distance {
    /// A distance computation that counts events against `trigger`, if any.
    fn new(metric: Metric, trigger: Option<haunt::Trigger>) -> Self {
        Self {
            distance: VDistance::new(metric, None),
            trigger,
        }
    }
}

impl repr::internal::RawDistance for Distance {
    type Error = Error;

    #[inline(always)]
    fn eval(&self, x: &[u8], y: &[u8]) -> Result<f32, Self::Error> {
        if let Some(trigger) = &self.trigger {
            trigger.check()?;
        }

        Ok(self.distance.call_unaligned(
            repr::full::unaligned_from_bytes(x),
            repr::full::unaligned_from_bytes(y),
        ))
    }
}

/// A query distance computation that can fail at a configured point.
#[derive(Debug)]
struct QueryDistance<'a> {
    query: &'a [f32],
    distance: Distance,
}

impl<'a> QueryDistance<'a> {
    fn new(query: Vector<'a>, metric: Metric) -> Self {
        let trigger = query.haunt.and_then(|h| h.trigger(Site::QueryDistance));

        Self {
            query: query.data,
            distance: Distance::new(metric, trigger),
        }
    }
}

impl repr::internal::RawQueryDistance for QueryDistance<'_> {
    type Error = Error;

    #[inline(always)]
    fn eval(&self, x: &[u8]) -> Result<f32, Self::Error> {
        use repr::internal::RawDistance;

        self.distance
            .eval(bytemuck::must_cast_slice::<f32, u8>(self.query), x)
    }
}

impl<'a> repr::private::Search<'a, Vector<'a>> for Spectre {
    fn search_accessor(
        &'a self,
        query: Vector<'a>,
        guard: epoch::ReadGuard<'a>,
        counters: LocalCounters<'a>,
    ) -> ANNResult<crate::index::accessors::Search<'a>> {
        self.make_search_accessor(query, guard, counters)
    }
}

impl repr::Search for Spectre {
    type Query<'a> = Vector<'a>;
}

impl<'a> repr::private::Insert<'a, Vector<'a>> for Spectre {
    type Protected = Protected<'a>;

    fn set<I>(
        &'a self,
        guard: &'a epoch::WriteGuard<'a>,
        v: Vector<'a>,
        id: I,
    ) -> ANNResult<Protected<'a>>
    where
        I: Send + 'static,
    {
        self.check_dim(v.data.len())?;

        if let Some(haunt) = v.haunt {
            haunt.visit(Site::SetPreAcquisition)?;
        }

        let mut exclusive = self
            .store
            .acquire(guard)
            .ok_or_else(|| ANNError::message("could not allocate a new slot"))?;

        if let Some(haunt) = v.haunt {
            haunt.visit(Site::SetPostAcquisition)?;
        }

        let slot = exclusive.slot();
        let data = exclusive.data();

        // Assign data.
        data.0
            .as_mut_slice()
            .copy_from_slice(bytemuck::must_cast_slice::<f32, u8>(v.data));

        // Assign `checked`.
        data.1.set(slot.into());

        // Assign IDs.
        match &mut data.2 {
            Some(ids) => ids.write(id).context("INTERNAL ERROR")?,
            None => return Err(repr::cannot_use_set_without_ids()),
        }

        let protected = Protected::new(exclusive.protect());

        if let Some(haunt) = v.haunt {
            haunt.visit(Site::SetPostProtection)?;
        }

        Ok(protected)
    }

    fn set_at(
        &'a self,
        guard: &'a epoch::WriteGuard<'a>,
        v: Vector<'a>,
        id: u32,
    ) -> ANNResult<Protected<'a>> {
        if self.has_ids() {
            return Err(repr::cannot_use_set_at_with_ids());
        }

        self.check_dim(v.data.len())?;

        if let Some(haunt) = v.haunt {
            haunt.visit(Site::SetPreAcquisition)?;
        }

        let mut exclusive = self
            .store
            .slot(guard, id)
            .ok_or_else(|| ANNError::message("could not allocate a new slot"))?;

        if let Some(haunt) = v.haunt {
            haunt.visit(Site::SetPostAcquisition)?;
        }

        let data = exclusive.data();

        // Assign data.
        data.0
            .as_mut_slice()
            .copy_from_slice(bytemuck::must_cast_slice::<f32, u8>(v.data));

        // Assign `checked`.
        data.1.set(id.into());

        let protected = Protected::new(exclusive.protect());

        if let Some(haunt) = v.haunt {
            haunt.visit(Site::SetPostProtection)?;
        }

        Ok(protected)
    }

    fn insert_accessors(
        &'a self,
        vector: Vector<'a>,
        guard: &epoch::WriteGuard<'a>,
        counters: LocalCounters<'a>,
    ) -> ANNResult<(accessors::Search<'a>, accessors::Prune<'a>)> {
        let search =
            self.make_search_accessor(vector, guard.read_guard().share(), counters.fork())?;
        let prune = self.make_prune_accessor(vector.haunt, guard, counters);
        Ok((search, prune))
    }

    fn prune_accessor(
        &'a self,
        guard: &epoch::WriteGuard<'a>,
        counters: LocalCounters<'a>,
    ) -> crate::index::accessors::Prune<'a> {
        // This interface does not receive a vector, so there is nowhere to attach a haunt.
        // Faults are not injected here.
        self.make_prune_accessor(None, guard, counters)
    }
}

impl repr::Insert for Spectre {
    type Vector<'a> = Vector<'a>;
}
