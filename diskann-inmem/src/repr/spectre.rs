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
//! The nasty stress test module for finding your bugs and haunting your dreams.
//!
//! This module has a configurable [`repr::Representation`] whose goal is to panic and error
//! at profoundly inconvenient times to harden the indexing stack.
//!
//! # Warning
//!
//! This code is dedicated to testing! Nothing in this module should be considered stable!
//! Use at your own risk!

use std::{num::NonZeroUsize, sync::Arc};

use diskann::{ANNError, ANNResult, error::ErrorContext, utils::IntoUsize};
use diskann_utils::views::rowmajor::{self, Matrix};
use diskann_vector::distance::{Distance as VDistance, Metric};
use thiserror::Error;

use crate::{
    counters::{Countdown, LocalCounters},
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

//----//
// Id //
//----//

/// An ID that can panic in annoying places.
#[derive(Debug)]
pub struct Id {
    // The actual ID value.
    value: Arc<str>,

    // A countdown to panicking on a `Clone` implementation.
    panic_on_clone: Option<Arc<Countdown>>,
}

impl Id {
    /// Create a new [`Id`] with `value`.
    pub fn new(value: &str) -> Self {
        Self {
            value: value.into(),
            panic_on_clone: None,
        }
    }

    /// Create a new ID.
    ///
    /// Once this ID has been cloned `clones` times, it will panic. The panic message can be
    /// verified with [`Self::is_panic_on_clone`].
    ///
    /// Providing `None` will never panic.
    pub fn panic_on_clone(value: &str, clones: NonZeroUsize) -> Self {
        Self {
            value: value.into(),
            panic_on_clone: Some(Arc::new(Countdown::new(clones.get()))),
        }
    }

    /// Disable the clone panic for `self` and all clones.
    ///
    /// This is useful once the operation under test has finished to avoid panics during
    /// later verification.
    pub fn disarm(&self) {
        if let Some(panic_on_clone) = self.panic_on_clone.as_ref() {
            panic_on_clone.disable()
        }
    }

    /// Return the ID.
    pub fn as_str(&self) -> &str {
        &self.value
    }

    /// Return `true` if `payload` came from an [`Id`] panicking on clone.
    pub fn is_panic_on_clone(payload: &(dyn std::any::Any + Send)) -> bool {
        payload
            .downcast_ref::<String>()
            .is_some_and(|message| message.ends_with("panicking on clone"))
    }
}

impl Clone for Id {
    fn clone(&self) -> Self {
        if let Some(panic_on_clone) = self.panic_on_clone.as_ref()
            && panic_on_clone.decrement()
        {
            panic!("id \"{}\" panicking on clone", self.value);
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

//--------//
// Config //
//--------//

#[derive(Debug)]
pub struct Config {
    layout: store::Layout,
    capacity: Capacity,
    metric: Metric,
    start_points: rowmajor::Owned<f32>,
    start_point_ids: Range,
    store: store::Config,
}

impl Config {
    pub fn new(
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
pub struct Spectre {
    store: SpectreStore,
    start_point_ids: Range,
    capacity: Capacity,
    metric: Metric,
}

impl Spectre {
    /// Construct a new [`Config`].
    pub fn config(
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
    #[cfg(test)]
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

    fn make_prune_accessor<'a>(
        &'a self,
        fault: Option<Fault>,
        guard: &epoch::WriteGuard<'a>,
        counters: LocalCounters<'a>,
    ) -> accessors::Prune<'a> {
        let distance = Distance::new(self.metric, fault, Site::PruneDistance);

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

/// A query or insert vector for [`Spectre`], optionally carrying a [`Fault`].
///
/// Faults are scoped to the operation using this vector. Concurrent operations using
/// clean vectors are unaffected.
#[derive(Debug, Clone, Copy)]
pub struct Vector<'a> {
    data: &'a [f32],
    fault: Option<Fault>,
}

impl<'a> Vector<'a> {
    /// A vector that will not intentionally fail.
    pub fn new(data: &'a [f32]) -> Self {
        Self { data, fault: None }
    }

    /// A vector that will trigger `fault` during the operation it is used in.
    pub fn with_fault(data: &'a [f32], fault: Fault) -> Self {
        Self {
            data,
            fault: Some(fault),
        }
    }

    /// Return the vector data.
    pub fn data(&self) -> &'a [f32] {
        self.data
    }
}

/// A fault to inject into an operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fault {
    /// Trigger on the `after`-th distance computed by the search accessor.
    ///
    /// For inserts, this fires during the initial candidate search, before any edges
    /// are formed.
    QueryDistance { after: NonZeroUsize, kind: Kind },

    /// Trigger on the `after`-th distance computed by the prune accessor.
    ///
    /// Only active for inserts (see [`repr::private::Insert::insert_accessors`]).
    PruneDistance { after: NonZeroUsize, kind: Kind },

    /// Panic while committing the slot data in `set`. This leaks the slot in the `OWNED`
    /// state by design.
    #[cfg(test)]
    CommitPanic,
}

impl Fault {
    /// Convenience constructor for [`Fault::QueryDistance`].
    pub fn query_distance(after: NonZeroUsize, kind: Kind) -> Self {
        Self::QueryDistance { after, kind }
    }

    /// Convenience constructor for [`Fault::PruneDistance`].
    pub fn prune_distance(after: NonZeroUsize, kind: Kind) -> Self {
        Self::PruneDistance { after, kind }
    }

    fn trigger(self, site: Site) -> Option<Trigger> {
        match (self, site) {
            (Self::QueryDistance { after, kind }, Site::QueryDistance)
            | (Self::PruneDistance { after, kind }, Site::PruneDistance) => {
                Some(Trigger::new(after, kind, site))
            }
            _ => None,
        }
    }
}

/// How a [`Fault`] manifests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Return an error that converts to an [`ANNError`] downcastable to [`Boom`].
    Error,
    /// Panic with a [`SpectrePanic`] payload.
    Panic,
}

/// Where a distance-based [`Fault`] fired.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Site {
    QueryDistance,
    PruneDistance,
}

/// The panic payload used by [`Kind::Panic`] faults.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpectrePanic {
    pub site: Site,
}

impl SpectrePanic {
    /// Return the [`Site`] if `payload` came from a [`Kind::Panic`] fault.
    pub fn site(payload: &(dyn std::any::Any + Send)) -> Option<Site> {
        payload.downcast_ref::<Self>().map(|p| p.site)
    }
}

/// An armed countdown for a single [`Fault`].
#[derive(Debug)]
struct Trigger {
    countdown: Countdown,
    kind: Kind,
    site: Site,
}

impl Trigger {
    fn new(after: NonZeroUsize, kind: Kind, site: Site) -> Self {
        Self {
            countdown: Countdown::new(after.get()),
            kind,
            site,
        }
    }

    fn check(&self) -> Result<(), Boom> {
        if self.countdown.decrement() {
            match self.kind {
                Kind::Error => Err(Boom),
                #[expect(
                    clippy::panic,
                    reason = "injecting panics is the point of `Kind::Panic`"
                )]
                Kind::Panic => std::panic::panic_any(SpectrePanic { site: self.site }),
            }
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
    /// A distance computation that fires `fault` if it targets `site`.
    fn new(metric: Metric, fault: Option<Fault>, site: Site) -> Self {
        Self {
            distance: VDistance::new(metric, None),
            trigger: fault.and_then(|f| f.trigger(site)),
        }
    }
}

impl repr::internal::RawDistance for Distance {
    type Error = Boom;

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
        Self {
            query: query.data,
            distance: Distance::new(metric, query.fault, Site::QueryDistance),
        }
    }
}

impl repr::internal::RawQueryDistance for QueryDistance<'_> {
    type Error = Boom;

    #[inline(always)]
    fn eval(&self, x: &[u8]) -> Result<f32, Self::Error> {
        use repr::internal::RawDistance;

        self.distance
            .eval(bytemuck::must_cast_slice::<f32, u8>(self.query), x)
    }
}

/// Error type yielded by [`Kind::Error`] faults. The resulting [`ANNError`] should downcast
/// to this type.
#[derive(Debug, Error)]
#[error("distance calculation failed")]
pub struct Boom;

diskann::convert_error!(Boom);

impl<'a> repr::private::Search<'a, Vector<'a>> for Spectre {
    fn search_accessor(
        &'a self,
        query: Vector<'a>,
        guard: epoch::ReadGuard<'a>,
        counters: LocalCounters<'a>,
    ) -> ANNResult<crate::index::accessors::Search<'a>> {
        self.check_dim(query.data.len())?;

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
}

impl repr::Search for Spectre {
    type Query<'a> = Vector<'a>;
}

impl repr::Insert for Spectre {
    type Vector<'a> = Vector<'a>;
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

        let mut exclusive = self
            .store
            .acquire(guard)
            .ok_or_else(|| ANNError::message("could not allocate a new slot"))?;

        let slot = exclusive.slot();
        let data = exclusive.data();

        // Assign data.
        data.0
            .as_mut_slice()
            .copy_from_slice(bytemuck::must_cast_slice::<f32, u8>(v.data));

        // Assign `checked`.
        data.1.set(slot.into());

        #[cfg(test)]
        if v.fault == Some(Fault::CommitPanic) {
            data.1.panic_on_commit();
        }

        // Assign IDs.
        match &mut data.2 {
            Some(ids) => ids.write(id).context("INTERNAL ERROR")?,
            None => return Err(repr::cannot_use_set_without_ids()),
        }

        Ok(Protected::new(exclusive.protect()))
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

        let mut exclusive = self
            .store
            .slot(guard, id)
            .ok_or_else(|| ANNError::message("could not allocate a new slot"))?;

        let data = exclusive.data();

        // Assign data.
        data.0
            .as_mut_slice()
            .copy_from_slice(bytemuck::must_cast_slice::<f32, u8>(v.data));

        // Assign `checked`.
        data.1.set(id.into());

        Ok(Protected::new(exclusive.protect()))
    }

    fn insert_accessors(
        &'a self,
        vector: Vector<'a>,
        guard: &epoch::WriteGuard<'a>,
        counters: LocalCounters<'a>,
    ) -> ANNResult<(accessors::Search<'a>, accessors::Prune<'a>)> {
        let search = repr::private::Search::search_accessor(
            self,
            vector,
            guard.read_guard().share(),
            counters.fork(),
        )?;

        let prune = self.make_prune_accessor(vector.fault, guard, counters);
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
