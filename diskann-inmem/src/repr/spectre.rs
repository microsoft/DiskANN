/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

#![expect(
    clippy::panic,
    reason = "injecting panics is the point of this testing module"
)]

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
//! The nasty stress test module for finding your bugs and haunting your dreams.
//!
//! This module has a configurable [`repr::Representation`] whose goal is to panic and error
//! at profoundly inconvenient times to harden the indexing stack.
//!
//! # Warning
//!
//! This code is dedicated to testing! Nothing in this module should be considered stable!
//! Use at your own risk!

use std::{
    any::Any,
    marker::PhantomData,
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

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

//-------//
// Panic //
//-------//

/// All injected panics in this module will generate a panicking paylod with this type.
///
/// Use [`Self::site`] to get the source location of the panic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Panic {
    site: Site,
}

impl Panic {
    /// Generate a panic tagged with `site`.
    #[track_caller]
    fn yeet(site: Site) -> ! {
        std::panic::panic_any(Self { site });
    }

    /// Return the [`Site`] if `payload` came from a [`Kind::Panic`] haunt.
    pub(crate) fn site(payload: &(dyn std::any::Any + Send)) -> Option<Site> {
        payload.downcast_ref::<Self>().map(|p| p.site)
    }
}

//-------//
// Error //
//-------//

/// Error type yielded by [`Kind::Error`] haunts. The resulting [`ANNError`] should downcast
/// to this type.
#[derive(Debug, thiserror::Error, Clone, Copy, PartialEq, Eq)]
#[error("operation failed at {:?}", self.site)]
#[must_use]
pub(crate) struct Error {
    site: Site,
}

diskann::convert_error!(Error);

impl Error {
    pub(crate) fn new(site: Site) -> Self {
        Self { site }
    }
}

//------//
// Site //
//------//

/// Where an error originated from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Site {
    QueryDistance,
    PruneDistance,
    IdClone,
    SetPreAcquisition,
    SetPostAcquisition,
    SetPostProtection,
    CreateSearchAccessor,
}

//---------//
// Outcome //
//---------//

/// The result of an operation that may error or panic.
#[derive(Debug)]
pub(crate) enum Outcome {
    Ok,
    Err(ANNError),
    Panic(Box<dyn Any + Send>),
}

impl Outcome {
    /// Run `f`, capturing both errors and panics.
    pub(crate) fn run(f: impl FnOnce() -> ANNResult<()>) -> Self {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
            Ok(Ok(())) => Self::Ok,
            Ok(Err(err)) => Self::Err(err),
            Err(payload) => Self::Panic(payload),
        }
    }

    pub(crate) fn is_ok(&self) -> bool {
        matches!(self, Self::Ok)
    }

    /// Assert that this outcome is the result of a [`Haunt`] with `kind` firing at `site`.
    #[track_caller]
    pub(crate) fn assert_fault(&self, site: Site, kind: Kind, remark: std::fmt::Arguments<'_>) {
        match (self, kind) {
            (Self::Err(err), Kind::Error) => assert_eq!(
                err.downcast_ref::<Error>(),
                Some(&Error::new(site)),
                "expected a `Boom` error, got: {err} -- {remark}",
            ),
            (Self::Panic(payload), Kind::Panic) => assert_eq!(
                Panic::site(payload.as_ref()),
                Some(site),
                "unexpected panic payload: {payload:?} -- {remark}",
            ),
            (other, kind) => {
                panic!("expected a {kind:?} fault at {site:?}, got {other:?} -- {remark}")
            }
        }
    }
}

//----//
// Id //
//----//

/// An ID that can panic in annoying places.
#[derive(Debug)]
pub(crate) struct Id {
    // The actual ID value.
    value: Arc<str>,

    // A countdown to panicking on a `Clone` implementation.
    panic_on_clone: Option<Arc<Countdown>>,
}

impl Id {
    /// Create a new [`Id`] with `value`.
    pub(crate) fn new(value: &str) -> Self {
        Self {
            value: value.into(),
            panic_on_clone: None,
        }
    }

    /// Create a new ID.
    ///
    /// Once this ID has been cloned `clones` times, it will panic with a [`Panic`] with
    /// [`Site::IdClone`].
    ///
    /// This ID and all its clones can be unhaunted using the returned [`Exorcism`].
    pub(crate) fn haunted(value: &str, clones: NonZeroUsize) -> (Self, Exorcism) {
        let countdown = Arc::new(Countdown::new(clones));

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

#[derive(Debug)]
pub(crate) struct Exorcism {
    countdown: Arc<Countdown>,
}

impl Exorcism {
    pub(crate) fn exorcise(self) {
        self.countdown.disable()
    }
}

//--------//
// Config //
//--------//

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

    /// The [`Spectre`] representation is special in that is allows code within this crate
    /// direct access to its [`Store`].
    ///
    /// This is purely for testing purposes and is **not** a good idea for general
    /// representations.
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
                #[expect(
                    clippy::expect_used,
                    reason = "failing this is an internal, unrecoverable bug"
                )]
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
    ///
    /// # Haunts Processed
    ///
    /// * [`Haunt::FaultQueryDistance`]: Fail after the requested number of calculations.
    /// * [`Haunt::PauseSearchAccessor`]: Pause before any actions are taken.
    fn make_search_accessor<'a>(
        &'a self,
        query: Vector<'a>,
        guard: epoch::ReadGuard<'a>,
        counters: LocalCounters<'a>,
    ) -> ANNResult<accessors::Search<'a>> {
        self.check_dim(query.data.len())?;

        if let Some(Haunt::PauseCreateSearchAccessor { pause, fault }) = query.haunt {
            pause.wait(fault, Site::CreateSearchAccessor)?;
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
    ///
    /// # Haunts Processed
    ///
    /// * [`Haunt::FaultPruneDistance`]: Fail after the requested number of calculations.
    fn make_prune_accessor<'a>(
        &'a self,
        haunt: Option<Haunt<'a>>,
        guard: &epoch::WriteGuard<'a>,
        counters: LocalCounters<'a>,
    ) -> accessors::Prune<'a> {
        // Arm distance faults if requested.
        let trigger = if let Some(haunt) = haunt
            && let Haunt::FaultPruneDistance {
                after,
                kind,
                _lifetime,
            } = haunt
        {
            Some(Trigger::new(after, kind, Site::PruneDistance))
        } else {
            None
        };

        let distance = Distance::new(self.metric, trigger);

        let prune =
            repr::internal::packed::Prune::new(self.reader(guard.read_guard().share()), distance);

        accessors::Prune::new(prune.boxed(), self.store.neighbors(), counters)
    }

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
/// Haunt are scoped to the operation using this vector. Concurrent operations using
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

/// A haunt to inject into an operation.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub(crate) enum Haunt<'a> {
    /// Trigger on the `after`-th distance computed by the search accessor.
    ///
    /// For inserts, this fires during the initial candidate search, before any edges
    /// are formed.
    FaultQueryDistance {
        after: NonZeroUsize,
        kind: Kind,
        _lifetime: PhantomData<&'a ()>,
    },

    /// Trigger on the `after`-th distance computed by the prune accessor.
    FaultPruneDistance {
        after: NonZeroUsize,
        kind: Kind,
        _lifetime: PhantomData<&'a ()>,
    },

    /// Pause during `set`, then continue or fault as requested.
    ///
    /// This happen before slot acquisition.
    PauseSetPreAcquisition {
        pause: &'a Pause,
        fault: Option<Kind>,
    },

    PauseSetPostAcquisition {
        pause: &'a Pause,
        fault: Option<Kind>,
    },

    PauseSetPostProtection {
        pause: &'a Pause,
        fault: Option<Kind>,
    },

    PauseCreateSearchAccessor {
        pause: &'a Pause,
        fault: Option<Kind>,
    },
}

impl Haunt<'_> {
    /// Convenience constructor for [`Haunt::FaultQueryDistance`].
    pub(crate) fn fault_query_distance(after: NonZeroUsize, kind: Kind) -> Self {
        Self::FaultQueryDistance {
            after,
            kind,
            _lifetime: PhantomData,
        }
    }

    /// Convenience constructor for [`Haunt::PruneDistance`].
    pub(crate) fn fault_prune_distance(after: NonZeroUsize, kind: Kind) -> Self {
        Self::FaultPruneDistance {
            after,
            kind,
            _lifetime: PhantomData,
        }
    }
}

/// How a [`Haunt`] manifests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Return an error that converts to an [`ANNError`] downcastable to [`Error`].
    Error,
    /// Panic with a [`Panic`] payload.
    Panic,
}

impl Kind {
    fn fire(self, site: Site) -> Error {
        match self {
            Self::Error => Error::new(site),
            Self::Panic => Panic::yeet(site),
        }
    }
}

/// An armed countdown for a single [`Haunt`].
#[derive(Debug)]
struct Trigger {
    countdown: Countdown,
    kind: Kind,
    site: Site,
}

impl Trigger {
    fn new(after: NonZeroUsize, kind: Kind, site: Site) -> Self {
        Self {
            countdown: Countdown::new(after),
            kind,
            site,
        }
    }

    fn check(&self) -> Result<(), Error> {
        if self.countdown.decrement() {
            Err(self.kind.fire(self.site))
        } else {
            Ok(())
        }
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
    trigger: Option<Trigger>,
}

impl Distance {
    /// A distance computation that fires `haunt` if it targets `site`.
    fn new(metric: Metric, trigger: Option<Trigger>) -> Self {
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

#[derive(Debug)]
struct QueryDistance<'a> {
    query: &'a [f32],
    distance: Distance,
}

impl<'a> QueryDistance<'a> {
    fn new(query: Vector<'a>, metric: Metric) -> Self {
        let trigger = if let Some(haunt) = query.haunt
            && let Haunt::FaultQueryDistance {
                after,
                kind,
                _lifetime,
            } = haunt
        {
            Some(Trigger::new(after, kind, Site::QueryDistance))
        } else {
            None
        };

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

        if let Some(Haunt::PauseSetPreAcquisition { pause, fault }) = v.haunt {
            pause.wait(fault, Site::SetPreAcquisition)?;
        }

        let mut exclusive = self
            .store
            .acquire(guard)
            .ok_or_else(|| ANNError::message("could not allocate a new slot"))?;

        if let Some(Haunt::PauseSetPostAcquisition { pause, fault }) = v.haunt {
            pause.wait(fault, Site::SetPostAcquisition)?;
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

        if let Some(Haunt::PauseSetPostProtection { pause, fault }) = v.haunt {
            pause.wait(fault, Site::SetPostProtection)?;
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

        if let Some(Haunt::PauseSetPreAcquisition { pause, fault }) = v.haunt {
            pause.wait(fault, Site::SetPreAcquisition)?;
        }

        let mut exclusive = self
            .store
            .slot(guard, id)
            .ok_or_else(|| ANNError::message("could not allocate a new slot"))?;

        if let Some(Haunt::PauseSetPostAcquisition { pause, fault }) = v.haunt {
            pause.wait(fault, Site::SetPostAcquisition)?;
        }

        let data = exclusive.data();

        // Assign data.
        data.0
            .as_mut_slice()
            .copy_from_slice(bytemuck::must_cast_slice::<f32, u8>(v.data));

        // Assign `checked`.
        data.1.set(id.into());

        let protected = Protected::new(exclusive.protect());

        if let Some(Haunt::PauseSetPostProtection { pause, fault }) = v.haunt {
            pause.wait(fault, Site::SetPostProtection)?;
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
        // With just the raw `prune_accessor` interface, we don't have a great local way
        // of injecting errors, so we don't.
        self.make_prune_accessor(None, guard, counters)
    }
}

impl repr::Insert for Spectre {
    type Vector<'a> = Vector<'a>;
}

//-----------//
// Countdown //
//-----------//

/// An atomic countdown that notifies the caller once when it hits zero and then remains
/// disabled.
#[derive(Debug)]
pub(crate) struct Countdown(AtomicUsize);

impl Countdown {
    /// Create a countdown that will trigger once `count` decrements have been triggered.
    pub(crate) fn new(count: NonZeroUsize) -> Self {
        Self(AtomicUsize::new(count.get()))
    }

    /// Permanently disable the countdown.
    pub(crate) fn disable(&self) {
        self.0.store(0, Ordering::Relaxed);
    }

    /// Decrement the countdown.
    ///
    /// Returns `true` only if this decrement causes the countdown to hit 0.
    #[must_use = "countdowns are meant to trigger an error deep in call stack"]
    pub(crate) fn decrement(&self) -> bool {
        let mut current = self.0.load(Ordering::Relaxed);
        loop {
            if current == 0 {
                return false;
            }

            match self.0.compare_exchange(
                current,
                current - 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return current == 1,
                Err(actual) => current = actual,
            }
        }
    }
}

//---------//
// Pausing //
//---------//

#[derive(Debug)]
pub(crate) struct Pause(crate::test::Sequencer);

impl Pause {
    pub(crate) fn new() -> Self {
        Self(crate::test::Sequencer::new())
    }

    /// Test side: pause until released.
    pub(super) fn wait(&self, fault: Option<Kind>, site: Site) -> Result<(), Error> {
        self.0.wait_for(0);
        if let Some(fault) = fault {
            Err(fault.fire(site))
        } else {
            Ok(())
        }
    }

    /// Control side: block until the unit under test is paused.
    pub(crate) fn until_paused(&self) -> Unpause<'_> {
        self.0.until_waiting_for(0);
        Unpause(&self.0)
    }
}

pub(crate) struct Unpause<'a>(&'a crate::test::Sequencer);

impl Unpause<'_> {
    /// Unpause the waiting device under test.
    pub(crate) fn unpause(self) {
        /* implemented in `Drop` */
    }
}

impl Drop for Unpause<'_> {
    fn drop(&mut self) {
        self.0.advance_past(0);
    }
}
