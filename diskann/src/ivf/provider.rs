/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! An in-memory IVF provider with squared-L2 centroid selection and scanning.

#[cfg(any(test, feature = "testing"))]
use std::sync::atomic::AtomicUsize;
use std::{
    cmp,
    collections::{BTreeMap, BTreeSet},
    io::Read,
    num::NonZeroUsize,
    ops::Range,
    sync::{
        Arc, PoisonError, RwLock, RwLockReadGuard,
        atomic::{AtomicBool, Ordering},
    },
};

use diskann_quantization::{
    CompressInto, Parallelism,
    algorithms::{Transform, transforms::NullTransform},
    minmax::{Data, DataMutRef, DataRef, MinMaxCompensation, MinMaxL2Squared, MinMaxQuantizer},
    num::POSITIVE_ONE_F32,
};
use diskann_utils::{
    future::SendFuture,
    views::rowmajor::{self, Matrix},
};
use diskann_vector::PureDistanceFunction;
use thiserror::Error;

#[cfg(any(test, feature = "testing"))]
use crate::internal::counter::Counter;
use crate::{
    ANNResult, convert_error,
    error::message,
    ivf::{
        Config, insert_batch,
        region::{self, List},
        traits::{self, Accumulator, ScanStats},
    },
};

//////////////
// Provider //
//////////////

/// An in-memory provider for IVF builds and searches.
///
/// * Only one build can be live; successful finish publishes its changes atomically.
/// * Each scan reads one published state. Publication waits for active scans.
///
/// Regions enforce filled-list access; see [`Region`] for read/write visibility.
/// Use [`Snapshot::is_consistent`] to check the final state.
///
/// The `testing` feature enables counters and one-shot faults.
#[derive(Debug)]
pub struct Provider {
    published: RwLock<Snapshot>,
    building: AtomicBool,
    #[cfg(any(test, feature = "testing"))]
    counters: Counters,
    #[cfg(any(test, feature = "testing"))]
    fault: Option<Fault>,
}

impl Provider {
    /// Construct a provider that publishes `snapshot`.
    ///
    /// All counters will be initialized to zero.
    pub fn new(snapshot: Snapshot) -> Self {
        Self {
            published: RwLock::new(snapshot),
            building: AtomicBool::new(false),
            #[cfg(any(test, feature = "testing"))]
            counters: Counters::new(),
            #[cfg(any(test, feature = "testing"))]
            fault: None,
        }
    }

    /// Construct a provider publishing [`Snapshot::from_lists`].
    ///
    /// All counters will be initialized to zero.
    pub fn from_lists<L, P>(dim: NonZeroUsize, lists: L) -> ANNResult<Self>
    where
        L: IntoIterator<Item = (Vec<f32>, P)>,
        P: IntoIterator<Item = Vec<f32>>,
    {
        Ok(Self::new(Snapshot::from_lists(dim, lists)?))
    }

    /// Fail the zero-based `nth` subsequent call of kind `call`, once.
    #[cfg(any(test, feature = "testing"))]
    pub fn with_fault(self, call: Call, nth: usize) -> Self {
        Self {
            fault: Some(Fault::new(call, nth)),
            ..self
        }
    }

    /// Inspect the published state without copying it. The read lock lasts only for `inspect`;
    /// do not re-enter the provider from the callback.
    pub fn with_snapshot<T>(&self, inspect: impl FnOnce(&Snapshot) -> T) -> T {
        inspect(&self.read())
    }

    /// Copy the published state for a caller that needs to keep it across a build.
    /// Prefer [`Self::with_snapshot`] for a short-lived inspection.
    pub fn snapshot(&self) -> Arc<Snapshot> {
        Arc::new(self.with_snapshot(Snapshot::clone))
    }

    /// Export one published state, excluding in-flight builds and runtime instrumentation.
    /// Build configuration and external row mappings belong to the caller.
    ///
    /// After `IVF\x02`, dimension, next list ID and list count, each list stores its ID,
    /// member count, centroid, then each member's ID and vector in scan order. IDs and
    /// counts are little-endian `u32`; centroids and vectors are lossy MinMax8 codes.
    pub fn export_ivf(&self) -> ANNResult<Vec<u8>> {
        self.export_ivf_with(|_, _, _, _| {})
    }

    /// Report each list's encoded centroid and complete record range in graph-node
    /// order while writing [`Self::export_ivf`]. The callback holds the snapshot read lock.
    pub fn export_ivf_with(
        &self,
        visit: impl FnMut(u32, &StoredList, &[u8], Range<usize>),
    ) -> ANNResult<Vec<u8>> {
        self.with_snapshot(|snapshot| snapshot.encode(visit))
    }

    /// Restore the original MinMax8 codes without reconstructing or requantizing points.
    pub fn import_ivf(bytes: &[u8]) -> ANNResult<Self> {
        Ok(Self::new(Snapshot::decode(bytes)?))
    }

    /// Build a new snapshot with point IDs assigned in input order, starting at zero.
    pub async fn from_vectors<V: AsRef<[f32]>>(
        config: &Config,
        vectors: &[V],
        parallelism: Parallelism,
    ) -> ANNResult<Self> {
        let points = vectors
            .iter()
            .enumerate()
            .map(|(index, vector)| {
                let id = u32::try_from(index).map_err(|_| message!("point IDs are exhausted"))?;
                Ok((id, vector.as_ref()))
            })
            .collect::<ANNResult<Vec<_>>>()?;
        Self::build_snapshot(Snapshot::new(config.dim()), config, &points, parallelism).await
    }

    /// Create a new snapshot without modifying the source. Deletes use internal point IDs;
    /// inserting a deleted ID in the same operation replaces its vector. Surviving IDs are stable.
    /// Unknown or repeated deletes and conflicting inserts fail the operation.
    pub async fn consolidate(
        &self,
        config: &Config,
        inserts: &[(u32, &[f32])],
        deletes: &[u32],
        parallelism: Parallelism,
    ) -> ANNResult<Self> {
        let mut snapshot = self.with_snapshot(Snapshot::clone);
        if snapshot.dim != config.dim().get() {
            return Err(message!("IVF configuration dimension mismatch"));
        }
        for id in deletes {
            if snapshot.vectors.remove(id).is_none() {
                return Err(message!("cannot delete missing point {id}"));
            }
        }
        if !deletes.is_empty() {
            snapshot.lists.retain(|_, list| {
                list.members.retain(|id| snapshot.vectors.contains_key(id));
                !list.members.is_empty()
            });
        }
        Self::build_snapshot(snapshot, config, inserts, parallelism).await
    }

    async fn build_snapshot(
        mut snapshot: Snapshot,
        config: &Config,
        points: &[(u32, &[f32])],
        parallelism: Parallelism,
    ) -> ANNResult<Self> {
        let seed = snapshot.lists.is_empty();
        if seed && let Some(&(point, first)) = points.first() {
            let code = MinMax8Codec::new(config.dim()).encode(first)?;
            let id = snapshot.next_id;
            snapshot.next_id = id
                .checked_add(1)
                .ok_or_else(|| message!("list IDs are exhausted"))?;
            snapshot.lists.insert(
                id,
                StoredList {
                    centroid: code.clone(),
                    members: vec![point],
                },
            );
            snapshot.vectors.insert(point, code);
        }
        let provider = Self::new(snapshot);
        for (index, batch) in points.chunks(config.split_threshold().get()).enumerate() {
            let batch = if seed && index == 0 {
                &batch[1..]
            } else {
                batch
            };
            if batch.is_empty() {
                continue;
            }
            insert_batch(config, Build::new(&provider)?, batch, parallelism).await?;
        }
        Ok(provider)
    }

    /// Return the calls served so far, including failed ones and those of abandoned builds.
    ///
    /// Each count is read separately, so calls made meanwhile may show in some counts and not
    /// in others.
    #[cfg(any(test, feature = "testing"))]
    pub fn metrics(&self) -> Metrics {
        self.counters.metrics()
    }

    /// Count a call of kind `call`, and fail it if it is the faulty one.
    #[cfg(any(test, feature = "testing"))]
    fn enter(&self, call: Call) -> ANNResult<()> {
        self.counters.get(call).increment();
        match &self.fault {
            Some(fault) => fault.check(call),
            None => Ok(()),
        }
    }

    #[cfg(not(any(test, feature = "testing")))]
    fn enter(&self, _call: Call) -> ANNResult<()> {
        Ok(())
    }

    /// Wait for current readers, then apply the entire build in place.
    fn publish(&self, changes: Changes) {
        self.published
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .apply(changes);
    }

    fn read(&self) -> RwLockReadGuard<'_, Snapshot> {
        self.published
            .read()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

impl traits::HasIds for Provider {
    type Id = u32;
    type ListId = u32;
}

#[cfg(test)]
impl Provider {
    /// Seed a 1D fixture: list IDs follow slice order, point IDs follow flattened member order.
    pub(super) fn line(lists: &[(f32, &[f32])]) -> Self {
        Self::new(Snapshot::line(lists))
    }

    #[track_caller]
    pub(super) fn assert_abandoned(&self, before: &Snapshot) {
        assert_eq!(
            &*self.read(),
            before,
            "an abandoned build must not change the index"
        );
        drop(Build::new(self).expect("an abandoned build must release its lease"));
    }
}

//---------//
// Metrics //
//---------//

/// A provider call kind that can be counted or fault-injected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Call {
    Route,
    Find,
    Fill,
    AppendMembers,
    RemoveMembers,
    Retire,
    Create,
    /// The finish of a region.
    RegionFinish,
    /// The finish of a build.
    Finish,
    /// The scan of one list by a search.
    Scan,
}

#[cfg(test)]
impl Call {
    pub(super) const ALL: [Self; 10] = [
        Self::Route,
        Self::Find,
        Self::Fill,
        Self::AppendMembers,
        Self::RemoveMembers,
        Self::Retire,
        Self::Create,
        Self::RegionFinish,
        Self::Finish,
        Self::Scan,
    ];
}

/// Provider calls and point distances accumulated across operations.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(test, derive(serde::Serialize, serde::Deserialize))]
#[cfg(any(test, feature = "testing"))]
pub struct Metrics {
    pub route: usize,
    pub find: usize,
    pub fill: usize,
    pub append_members: usize,
    pub remove_members: usize,
    pub retire: usize,
    pub create: usize,
    pub region_finish: usize,
    pub finish: usize,
    /// List scans attempted, including injected failures.
    pub scan: usize,
    /// Distances computed by scans.
    pub distances: usize,
}

#[cfg(test)]
crate::test::cmp::verbose_eq!(Metrics {
    route,
    find,
    fill,
    append_members,
    remove_members,
    retire,
    create,
    region_finish,
    finish,
    scan,
    distances,
});

#[cfg(test)]
impl Metrics {
    pub(super) fn count(self, call: Call) -> usize {
        match call {
            Call::Route => self.route,
            Call::Find => self.find,
            Call::Fill => self.fill,
            Call::AppendMembers => self.append_members,
            Call::RemoveMembers => self.remove_members,
            Call::Retire => self.retire,
            Call::Create => self.create,
            Call::RegionFinish => self.region_finish,
            Call::Finish => self.finish,
            Call::Scan => self.scan,
        }
    }

    pub(super) fn since(self, before: Self) -> Self {
        Self {
            route: self.route - before.route,
            find: self.find - before.find,
            fill: self.fill - before.fill,
            append_members: self.append_members - before.append_members,
            remove_members: self.remove_members - before.remove_members,
            retire: self.retire - before.retire,
            create: self.create - before.create,
            region_finish: self.region_finish - before.region_finish,
            finish: self.finish - before.finish,
            scan: self.scan - before.scan,
            distances: self.distances - before.distances,
        }
    }

    /// Scanning should do no work other than visiting lists and scoring their members.
    #[track_caller]
    pub(super) fn assert_scans(self, lists: usize, points: usize) {
        crate::test::cmp::assert_eq_verbose!(
            self,
            Self {
                scan: lists,
                distances: points,
                ..Self::default()
            }
        );
    }
}

/// The calls a provider serves, counted atomically.
#[derive(Debug)]
#[cfg(any(test, feature = "testing"))]
struct Counters {
    route: Counter,
    find: Counter,
    fill: Counter,
    append_members: Counter,
    remove_members: Counter,
    retire: Counter,
    create: Counter,
    region_finish: Counter,
    finish: Counter,
    scan: Counter,
    distances: Counter,
}

#[cfg(any(test, feature = "testing"))]
impl Counters {
    fn new() -> Self {
        Self {
            route: Counter::new(),
            find: Counter::new(),
            fill: Counter::new(),
            append_members: Counter::new(),
            remove_members: Counter::new(),
            retire: Counter::new(),
            create: Counter::new(),
            region_finish: Counter::new(),
            finish: Counter::new(),
            scan: Counter::new(),
            distances: Counter::new(),
        }
    }

    fn get(&self, call: Call) -> &Counter {
        match call {
            Call::Route => &self.route,
            Call::Find => &self.find,
            Call::Fill => &self.fill,
            Call::AppendMembers => &self.append_members,
            Call::RemoveMembers => &self.remove_members,
            Call::Retire => &self.retire,
            Call::Create => &self.create,
            Call::RegionFinish => &self.region_finish,
            Call::Finish => &self.finish,
            Call::Scan => &self.scan,
        }
    }

    fn metrics(&self) -> Metrics {
        Metrics {
            route: self.route.value(),
            find: self.find.value(),
            fill: self.fill.value(),
            append_members: self.append_members.value(),
            remove_members: self.remove_members.value(),
            retire: self.retire.value(),
            create: self.create.value(),
            region_finish: self.region_finish.value(),
            finish: self.finish.value(),
            scan: self.scan.value(),
            distances: self.distances.value(),
        }
    }
}

//-------//
// Fault //
//-------//

/// A one-shot fault counted independently for one call kind.
#[derive(Debug)]
#[cfg(any(test, feature = "testing"))]
struct Fault {
    call: Call,
    nth: usize,
    /// The calls of kind `call` checked so far.
    seen: AtomicUsize,
}

#[cfg(any(test, feature = "testing"))]
impl Fault {
    fn new(call: Call, nth: usize) -> Self {
        Self {
            call,
            nth,
            seen: AtomicUsize::new(0),
        }
    }

    fn check(&self, call: Call) -> ANNResult<()> {
        if call == self.call && self.seen.fetch_add(1, Ordering::Relaxed) == self.nth {
            Err(message!("injected {call:?} failure"))
        } else {
            Ok(())
        }
    }
}

//////////////
// Snapshot //
//////////////

/// The lists and points that a provider publishes.
///
/// Vectors are stored by point ID, so changes can name points by ID alone.
#[derive(Debug, Clone)]
#[cfg_attr(test, derive(PartialEq))]
pub struct Snapshot {
    dim: usize,
    lists: BTreeMap<u32, StoredList>,
    vectors: BTreeMap<u32, Vec<u8>>,
    /// Next list ID; IDs allocated by a published build are not reused.
    next_id: u32,
}

/// Canonical per-vector MinMax8 with no rotation. Its parameters travel with each
/// code, so the same encoding can be used for routing, scans and offline updates.
pub struct MinMax8Codec(MinMaxQuantizer);

impl MinMax8Codec {
    pub(crate) fn from_code(code: &[u8]) -> ANNResult<Self> {
        let dim = MinMaxCompensation::read_dimension(code)
            .ok()
            .and_then(NonZeroUsize::new)
            .ok_or_else(|| message!("invalid MinMax8 dimension"))?;
        Ok(Self::new(dim))
    }

    pub fn new(dim: NonZeroUsize) -> Self {
        Self(MinMaxQuantizer::new(
            Transform::Null(NullTransform::new(dim)),
            POSITIVE_ONE_F32,
        ))
    }

    pub fn width(&self) -> usize {
        Data::<8>::canonical_bytes(self.0.dim())
    }

    pub fn distance(&self, left: &[u8], right: &[u8]) -> ANNResult<f32> {
        let distance: diskann_quantization::distances::Result<f32> =
            MinMaxL2Squared::evaluate(self.validate(left)?, self.validate(right)?);
        distance
            .map(|value| value.max(0.0))
            .map_err(|error| message!("MinMax8 distance failed: {error}"))
    }

    /// Add one code to a centroid sum without materializing a decoded vector.
    pub fn accumulate(&self, code: &[u8], sum: &mut [f32]) -> ANNResult<()> {
        if sum.len() != self.0.dim() {
            return Err(message!("invalid MinMax8 accumulator dimension"));
        }
        let data = self.validate(code)?;
        let meta = data.meta();
        let values = data.vector();
        for (index, total) in sum.iter_mut().enumerate() {
            let value = values
                .get(index)
                .map_err(|error| message!("invalid MinMax8 coordinate: {error}"))?;
            *total += value as f32 * meta.a + meta.b;
        }
        Ok(())
    }

    pub fn encode(&self, vector: &[f32]) -> ANNResult<Vec<u8>> {
        if vector.len() != self.0.dim() || !vector.iter().all(|value| value.is_finite()) {
            return Err(message!("invalid MinMax8 vector"));
        }
        let mut bytes = vec![0; self.width()];
        let target = DataMutRef::<8>::from_canonical_front_mut(&mut bytes, self.0.dim())
            .map_err(|error| message!("invalid MinMax8 output: {error}"))?;
        self.0
            .compress_into(vector, target)
            .map_err(|error| message!("MinMax8 compression failed: {error}"))?;
        self.validate(&bytes)?;
        Ok(bytes)
    }

    pub fn validate<'a>(&self, bytes: &'a [u8]) -> ANNResult<DataRef<'a, 8>> {
        let data = DataRef::<8>::from_canonical_front(bytes, self.0.dim())
            .map_err(|error| message!("invalid MinMax8 code: {error}"))?;
        let meta = data.meta();
        if meta.dim as usize != self.0.dim()
            || !meta.a.is_finite()
            || meta.a <= 0.0
            || !meta.b.is_finite()
            || !meta.n.is_finite()
            || !meta.norm_squared.is_finite()
        {
            return Err(message!("invalid MinMax8 metadata"));
        }
        Ok(data)
    }
}

impl Snapshot {
    const MAGIC: &[u8; 4] = b"IVF\x02";

    fn encode(
        &self,
        mut visit: impl FnMut(u32, &StoredList, &[u8], Range<usize>),
    ) -> ANNResult<Vec<u8>> {
        self.is_consistent()?;
        let mut bytes = Self::MAGIC.to_vec();
        let word = |value| u32::try_from(value).map_err(|_| message!("IVF size exceeds u32"));
        bytes.extend(word(self.dim)?.to_le_bytes());
        bytes.extend(self.next_id.to_le_bytes());
        bytes.extend(word(self.lists.len())?.to_le_bytes());
        for (&id, list) in &self.lists {
            let start = bytes.len();
            bytes.extend(id.to_le_bytes());
            bytes.extend(word(list.members.len())?.to_le_bytes());
            bytes.extend_from_slice(&list.centroid);
            for member in &list.members {
                bytes.extend(member.to_le_bytes());
                bytes.extend_from_slice(&self.vectors[member]);
            }
            visit(id, list, &list.centroid, start..bytes.len());
        }
        Ok(bytes)
    }

    fn decode(bytes: &[u8]) -> ANNResult<Self> {
        fn word(input: &mut &[u8]) -> ANNResult<u32> {
            let mut bytes = [0; 4];
            input.read_exact(&mut bytes)?;
            Ok(u32::from_le_bytes(bytes))
        }

        let mut input = bytes
            .strip_prefix(Self::MAGIC)
            .ok_or_else(|| message!("invalid IVF format or version"))?;
        let dim = NonZeroUsize::new(word(&mut input)? as usize)
            .ok_or_else(|| message!("zero IVF dimension"))?;
        let mut snapshot = Self::new(dim);
        snapshot.next_id = word(&mut input)?;
        let codec = MinMax8Codec::new(dim);
        let vector = |input: &mut &[u8]| -> ANNResult<Vec<u8>> {
            let (code, rest) = input
                .split_at_checked(codec.width())
                .ok_or_else(|| message!("truncated MinMax8 vector"))?;
            *input = rest;
            Ok(code.to_vec())
        };
        for _ in 0..word(&mut input)? {
            let id = word(&mut input)?;
            let count = word(&mut input)?;
            let centroid = vector(&mut input)?;
            let mut members = Vec::new();
            for _ in 0..count {
                let member = word(&mut input)?;
                if snapshot
                    .vectors
                    .insert(member, vector(&mut input)?)
                    .is_some()
                {
                    return Err(message!("duplicate IVF point {member}"));
                }
                members.push(member);
            }
            if snapshot
                .lists
                .insert(id, StoredList { centroid, members })
                .is_some()
            {
                return Err(message!("duplicate IVF list {id}"));
            }
        }
        if !input.is_empty() {
            return Err(message!("trailing IVF bytes"));
        }
        snapshot.is_consistent()?;
        Ok(snapshot)
    }

    /// Construct a snapshot of `dim`-dimensional vectors with no lists.
    pub fn new(dim: NonZeroUsize) -> Self {
        Self {
            dim: dim.get(),
            lists: BTreeMap::new(),
            vectors: BTreeMap::new(),
            next_id: 0,
        }
    }

    /// Construct a validated snapshot from `(centroid, points)` lists.
    ///
    /// List IDs follow iterator order from zero; point IDs follow flattened member order
    /// from zero.
    ///
    /// # Errors
    ///
    /// Fails if any centroid or vector does not match `dim`, or if list or point IDs
    /// overflow `u32`.
    pub fn from_lists<L, P>(dim: NonZeroUsize, lists: L) -> ANNResult<Self>
    where
        L: IntoIterator<Item = (Vec<f32>, P)>,
        P: IntoIterator<Item = Vec<f32>>,
    {
        let mut snapshot = Self::new(dim);
        let codec = MinMax8Codec::new(dim);
        for (centroid, points) in lists {
            let list_id = snapshot.next_id;
            if centroid.len() != dim.get() {
                return Err(message!(
                    "list {list_id} has a centroid of {} entries, expected {dim}",
                    centroid.len()
                ));
            }
            let centroid = codec.encode(&centroid)?;

            snapshot.next_id = list_id
                .checked_add(1)
                .ok_or_else(|| message!("list IDs are exhausted"))?;

            let mut members = Vec::new();

            for vector in points {
                let point_id = u32::try_from(snapshot.vectors.len())
                    .map_err(|_| message!("point IDs are exhausted"))?;
                if vector.len() != dim.get() {
                    return Err(message!(
                        "point {point_id} has a vector of {} entries, expected {dim}",
                        vector.len()
                    ));
                }
                snapshot.vectors.insert(point_id, codec.encode(&vector)?);
                members.push(point_id);
            }
            snapshot
                .lists
                .insert(list_id, StoredList { centroid, members });
        }

        snapshot.is_consistent()?;
        Ok(snapshot)
    }

    /// Return the dimension of the vectors and centroids.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Return the live lists, by ID.
    pub fn lists(&self) -> &BTreeMap<u32, StoredList> {
        &self.lists
    }

    /// Return the canonical MinMax8 code of point `id`, if it exists.
    pub fn vector_code(&self, id: u32) -> Option<&[u8]> {
        self.vectors.get(&id).map(Vec::as_slice)
    }

    fn codec(&self) -> ANNResult<MinMax8Codec> {
        Ok(MinMax8Codec::new(
            NonZeroUsize::new(self.dim).ok_or_else(|| message!("zero IVF dimension"))?,
        ))
    }

    /// Return the ID of the next list created.
    pub fn next_list(&self) -> u32 {
        self.next_id
    }

    /// Check dimensions and list-ID bounds, and require every stored point to appear in
    /// exactly one live list. Every member must have a vector.
    ///
    /// # Errors
    ///
    /// Returns the first violation. Not run automatically when a build publishes.
    pub fn is_consistent(&self) -> ANNResult<()> {
        let codec = self.codec()?;

        // The lists holding each member, once per membership.
        let mut lists_of = BTreeMap::<u32, Vec<u32>>::new();
        for (&id, list) in &self.lists {
            if id >= self.next_id {
                return Err(message!(
                    "list {id} is not below the next list ID {}",
                    self.next_id
                ));
            }
            codec.validate(&list.centroid)?;
            for &member in &list.members {
                if !self.vectors.contains_key(&member) {
                    return Err(message!("member {member} of list {id} has no vector"));
                }
                lists_of.entry(member).or_default().push(id);
            }
        }

        for (&point, vector) in &self.vectors {
            codec.validate(vector)?;
            match lists_of.get(&point).map(Vec::as_slice) {
                Some([_]) => {}
                None => return Err(message!("point {point} is in no list")),
                Some(lists) => return Err(message!("point {point} is in lists {lists:?}")),
            }
        }

        Ok(())
    }

    fn apply(&mut self, changes: Changes) {
        changes.lists.apply(&mut self.lists);
        self.vectors.extend(changes.vectors);
        self.next_id = changes.next_id;
    }
}

#[cfg(test)]
impl Snapshot {
    /// Seed a 1D snapshot with the same list and point ordering as [`Self::from_lists`].
    pub(super) fn line(lists: &[(f32, &[f32])]) -> Self {
        Self::from_lists(
            crate::utils::ONE,
            lists
                .iter()
                .map(|&(centroid, xs)| (vec![centroid], xs.iter().map(|&x| vec![x]))),
        )
        .unwrap()
    }

    pub(super) fn vectors(&self) -> &BTreeMap<u32, Vec<u8>> {
        &self.vectors
    }

    pub(super) fn vector(&self, id: u32) -> Option<Vec<f32>> {
        self.vector_code(id).map(decoded)
    }

    /// Return `(list ID, centroid, member coordinates)` without reordering members.
    #[track_caller]
    pub(super) fn layout_1d(&self) -> Vec<(u32, f32, Vec<f32>)> {
        assert_eq!(
            self.dim(),
            1,
            "layout_1d requires a one-dimensional snapshot"
        );
        self.is_consistent().unwrap();
        self.lists()
            .iter()
            .map(|(&id, list)| {
                let points = list
                    .members()
                    .iter()
                    .map(|&point| self.vector(point).unwrap()[0])
                    .collect();
                (id, list.centroid()[0], points)
            })
            .collect()
    }
}

#[cfg(test)]
fn decoded(code: &[u8]) -> Vec<f32> {
    let codec = MinMax8Codec::from_code(code).unwrap();
    let mut values = vec![0.0; codec.0.dim()];
    codec
        .validate(code)
        .unwrap()
        .decompress_into(&mut values)
        .unwrap();
    values
}

/// A list: its centroid and its members.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredList {
    centroid: Vec<u8>,
    members: Vec<u32>,
}

impl StoredList {
    /// Return the canonical MinMax8 centroid code.
    pub fn centroid_code(&self) -> &[u8] {
        &self.centroid
    }

    #[cfg(test)]
    pub(super) fn centroid(&self) -> Vec<f32> {
        decoded(&self.centroid)
    }

    /// Return the members.
    pub fn members(&self) -> &[u32] {
        &self.members
    }
}

/// An exclusive build with unpublished edits.
///
/// [`traits::BuildAccessor::finish`] publishes all edits while retaining the lease in its
/// returned future. Dropping the build or the future abandons unpublished edits and
/// releases the lease. No lock is held between build stages.
#[derive(Debug)]
pub struct Build<'p> {
    provider: &'p Provider,
    changes: Changes,
    _lease: Lease<'p>,
}

impl<'p> Build<'p> {
    /// Begin a build over the published snapshot, failing while another build is live.
    pub fn new(provider: &'p Provider) -> Result<Self, BuildIsLive> {
        // The lease keeps the published base stable between this build's reads.
        let lease = Lease::take(&provider.building)?;
        Ok(Self {
            provider,
            changes: Changes::new(provider.read().next_list()),
            _lease: lease,
        })
    }
}

impl traits::HasIds for Build<'_> {
    type Id = u32;
    type ListId = u32;
}

impl<'p, 'b, 'v> traits::BuildAccessor<&'b [(u32, &'v [f32])]> for Build<'p> {
    type VectorsRef<'a> = rowmajor::Ref<'a, u8>;

    type Region<'a>
        = Region<'a>
    where
        Self: 'a;

    fn find<P, F>(
        &self,
        id: u32,
        nprobe: NonZeroUsize,
        pred: P,
        mut emit: F,
    ) -> impl SendFuture<ANNResult<usize>>
    where
        P: Fn(u32) -> bool + Send,
        F: FnMut(u32, f32) -> ANNResult<()> + Send,
    {
        async move {
            self.provider.enter(Call::Find)?;

            let found = {
                let base = self.provider.read();

                let list = self
                    .changes
                    .list(&base, id)
                    .ok_or_else(|| message!("list {id} is not live"))?;

                nearest(
                    self.changes.lists(&base),
                    &base.codec()?,
                    &list.centroid,
                    nprobe.get(),
                    pred,
                )?
            };

            for &(id, distance) in &found {
                emit(id, distance)?;
            }

            Ok(found.len())
        }
    }

    fn route<F>(
        &mut self,
        points: &'b [(u32, &'v [f32])],
        emit: F,
    ) -> impl SendFuture<ANNResult<NonZeroUsize>>
    where
        F: FnMut(u32, NonZeroUsize) + Send,
    {
        async move {
            self.provider.enter(Call::Route)?;
            let count = NonZeroUsize::new(points.len())
                .ok_or_else(|| message!("cannot insert an empty batch"))?;

            self.changes.route(&self.provider.read(), points, emit)?;
            Ok(count)
        }
    }

    fn fill<Itr>(&mut self, lists: Itr) -> impl SendFuture<ANNResult<Region<'_>>>
    where
        Itr: Iterator<Item = u32> + Clone + Send + Sync,
    {
        async move {
            self.provider.enter(Call::Fill)?;
            Region::new(self.provider, &mut self.changes, lists)
        }
    }

    fn finish(self) -> impl SendFuture<ANNResult<()>> {
        async move {
            let _lease = self._lease;
            self.provider.enter(Call::Finish)?;
            self.provider.publish(self.changes);
            Ok(())
        }
    }
}

//-------//
// Lease //
//-------//

/// Marks a build as live until it is dropped.
#[derive(Debug)]
struct Lease<'p>(&'p AtomicBool);

impl<'p> Lease<'p> {
    /// Take the lease of `building`, failing while another build holds it.
    fn take(building: &'p AtomicBool) -> Result<Self, BuildIsLive> {
        if building.swap(true, Ordering::Acquire) {
            Err(BuildIsLive)
        } else {
            Ok(Self(building))
        }
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// The error of [`Build::new`] while another build is live.
#[derive(Debug, Clone, Copy, Error)]
#[error("another build is live")]
pub struct BuildIsLive;

convert_error!(BuildIsLive);

//---------//
// Changes //
//---------//

/// Unpublished edits of one build. On reads, edits take precedence over the leased base.
#[derive(Debug)]
struct Changes {
    lists: Edits,
    vectors: BTreeMap<u32, Vec<u8>>,
    next_id: u32,
}

impl Changes {
    fn new(next_id: u32) -> Self {
        Self {
            lists: Edits::default(),
            vectors: BTreeMap::new(),
            next_id,
        }
    }

    /// Return live list `id`, as the build has changed it.
    fn list<'a>(&'a self, base: &'a Snapshot, id: u32) -> Option<&'a StoredList> {
        match self.lists.get(id) {
            Some(edited) => edited,
            None => base.lists.get(&id),
        }
    }

    /// Return each live list once, preferring edits over the base snapshot.
    fn lists<'a>(&'a self, base: &'a Snapshot) -> impl Iterator<Item = (&'a u32, &'a StoredList)> {
        let unedited = base
            .lists
            .iter()
            .filter(|&(&id, _)| !self.lists.contains(id));

        unedited.chain(self.lists.live())
    }

    fn vector<'a>(&'a self, base: &'a Snapshot, id: u32) -> Option<&'a [u8]> {
        self.vectors
            .get(&id)
            .or_else(|| base.vectors.get(&id))
            .map(Vec::as_slice)
    }

    /// Add each of `points` to the list with the closest centroid, and call `emit` with every
    /// list that receives points and its new size.
    fn route(
        &mut self,
        base: &Snapshot,
        points: &[(u32, &[f32])],
        mut emit: impl FnMut(u32, NonZeroUsize),
    ) -> ANNResult<()> {
        let mut routed = BTreeMap::<u32, Vec<u32>>::new();
        let codec = base.codec()?;
        let mut batch = BTreeMap::new();
        for &(id, vector) in points {
            if vector.len() != base.dim {
                return Err(message!(
                    "point {id} has dimension {}, expected {}",
                    vector.len(),
                    base.dim
                ));
            }
            if self.vector(base, id).is_some() || batch.contains_key(&id) {
                return Err(message!("point {id} already exists"));
            }
            let code = codec.encode(vector)?;
            let list = closest(self.lists(base), &codec, &code)?
                .ok_or_else(|| message!("there is no list to route point {id} to"))?;
            batch.insert(id, code);
            routed.entry(list).or_default().push(id);
        }

        self.vectors.extend(batch);

        for (id, ids) in routed {
            let list = self
                .lists
                .write(id, || base.lists.get(&id).cloned())
                .ok_or_else(|| message!("list {id} is not live"))?;
            list.members.extend(ids);
            if let Some(size) = NonZeroUsize::new(list.members.len()) {
                emit(id, size);
            }
        }
        Ok(())
    }

    fn next_list_id(&mut self) -> ANNResult<u32> {
        let id = self.next_id;
        self.next_id = id
            .checked_add(1)
            .ok_or_else(|| message!("list IDs are exhausted"))?;
        Ok(id)
    }
}

//-------//
// Edits //
//-------//

/// Lists written, created or retired over lists kept elsewhere. An edited list maps to its
/// new contents, or to `None` once retired.
#[derive(Debug, Default)]
struct Edits(BTreeMap<u32, Option<StoredList>>);

impl Edits {
    /// Distinguish unedited lists (`None`) from retired ones (`Some(None)`).
    fn get(&self, id: u32) -> Option<Option<&StoredList>> {
        self.0.get(&id).map(Option::as_ref)
    }

    fn contains(&self, id: u32) -> bool {
        self.0.contains_key(&id)
    }

    fn live(&self) -> impl Iterator<Item = (&u32, &StoredList)> {
        self.0
            .iter()
            .filter_map(|(id, list)| Some((id, list.as_ref()?)))
    }

    /// Return list `id` to write, starting from `original` on the first write, or `None` if
    /// the list is retired.
    fn write(
        &mut self,
        id: u32,
        original: impl FnOnce() -> Option<StoredList>,
    ) -> Option<&mut StoredList> {
        self.0.entry(id).or_insert_with(original).as_mut()
    }

    fn create(&mut self, id: u32, list: StoredList) {
        self.0.insert(id, Some(list));
    }

    /// Retire list `id`, and return whether it was live.
    fn retire(&mut self, id: u32) -> bool {
        !matches!(self.0.insert(id, None), Some(None))
    }

    /// Add the edits of `later`, which supersede these.
    fn extend(&mut self, later: Self) {
        self.0.extend(later.0);
    }

    fn apply(self, lists: &mut BTreeMap<u32, StoredList>) {
        for (id, list) in self.0 {
            if let Some(list) = list {
                lists.insert(id, list);
            } else {
                lists.remove(&id);
            }
        }
    }
}

////////////
// Region //
////////////

/// A filled view with buffered list edits.
///
/// Only filled lists can be read, edited, or retired; newly created lists are outside
/// this set. Reads keep the fill-time state, even after writes or retirement.
/// [`region::Region::finish`] merges drafts into the build. Dropping the region discards
/// drafts but does not roll back list IDs allocated within that build.
///
/// Vector reads borrow from one matrix gathered at fill time.
#[derive(Debug)]
pub struct Region<'a> {
    provider: &'a Provider,
    changes: &'a mut Changes,
    filled: Filled,
    drafts: Edits,
}

impl<'a> Region<'a> {
    /// Gather the fill-time state before releasing the read lock.
    fn new(
        provider: &'a Provider,
        changes: &'a mut Changes,
        lists: impl Iterator<Item = u32>,
    ) -> ANNResult<Self> {
        let filled = Filled::new(&provider.read(), changes, lists)?;
        Ok(Self {
            provider,
            changes,
            filled,
            drafts: Edits::default(),
        })
    }

    /// Return the draft of list `id`, copying the list as filled on the first write.
    fn draft(&mut self, id: u32) -> ANNResult<&mut StoredList> {
        let list = self.filled.require_list(id)?;
        self.drafts
            .write(id, || Some(list.clone()))
            .ok_or_else(|| message!("list {id} is retired"))
    }
}

impl region::Region<u32, u32> for Region<'_> {
    type VectorsRef<'a> = rowmajor::Ref<'a, u8>;

    type Vectors<'a>
        = rowmajor::Ref<'a, u8>
    where
        Self: 'a;

    fn get_list(&self, id: u32) -> Option<List<'_, u32>> {
        self.filled.list(id).map(|list| List {
            centroid: &list.centroid,
            members: &list.members,
        })
    }

    fn get_vectors(&self, id: u32) -> Option<rowmajor::Ref<'_, u8>> {
        self.filled.vectors(id)
    }

    fn create(&mut self, centroid: &[u8], members: &[u32]) -> ANNResult<u32> {
        self.provider.enter(Call::Create)?;
        self.provider.read().codec()?.validate(centroid)?;
        let id = self.changes.next_list_id()?;
        let list = StoredList {
            centroid: centroid.to_vec(),
            members: members.to_vec(),
        };
        self.drafts.create(id, list);
        Ok(id)
    }

    fn retire(&mut self, list: u32) -> ANNResult<()> {
        self.provider.enter(Call::Retire)?;
        self.filled.require_list(list)?;
        if self.drafts.retire(list) {
            Ok(())
        } else {
            Err(message!("list {list} is retired"))
        }
    }

    fn append_members(&mut self, list: u32, ids: &[u32]) -> ANNResult<()> {
        self.provider.enter(Call::AppendMembers)?;
        distinct(ids)?;
        let draft = self.draft(list)?;
        if let Some(id) = ids.iter().find(|id| draft.members.contains(id)) {
            return Err(message!("point {id} is already in list {list}"));
        }

        draft.members.extend_from_slice(ids);
        Ok(())
    }

    fn remove_members(&mut self, list: u32, ids: &[u32]) -> ANNResult<()> {
        self.provider.enter(Call::RemoveMembers)?;
        let ids = distinct(ids)?;
        let draft = self.draft(list)?;
        if let Some(id) = ids.iter().find(|id| !draft.members.contains(id)) {
            return Err(message!("point {id} is not in list {list}"));
        }

        draft.members.retain(|id| !ids.contains(id));
        Ok(())
    }

    fn finish(self) -> impl SendFuture<ANNResult<()>> {
        async move {
            self.provider.enter(Call::RegionFinish)?;
            self.changes.lists.extend(self.drafts);
            Ok(())
        }
    }
}

//--------//
// Filled //
//--------//

/// A region owns its filled lists and vector rows, so it can lend both without a lock.
#[derive(Debug)]
struct Filled {
    lists: BTreeMap<u32, (StoredList, Range<usize>)>,
    vectors: rowmajor::Owned<u8>,
}

impl Filled {
    fn new(base: &Snapshot, changes: &Changes, ids: impl Iterator<Item = u32>) -> ANNResult<Self> {
        let mut lists = BTreeMap::new();
        let mut data = Vec::new();
        let mut end = 0;
        for id in ids {
            let list = changes
                .list(base, id)
                .ok_or_else(|| message!("list {id} is not live"))?;

            for &point in &list.members {
                let vector = changes
                    .vector(base, point)
                    .ok_or_else(|| message!("point {point} has no vector"))?;
                data.extend_from_slice(vector);
            }

            let start = end;
            end += list.members.len();
            lists.insert(id, (list.clone(), start..end));
        }

        let vectors = rowmajor::Owned::try_from_data(data.into(), end, base.codec()?.width())
            .map_err(|err| message!("cannot gather the vectors of the filled lists: {err}"))?;
        Ok(Self { lists, vectors })
    }

    fn list(&self, id: u32) -> Option<&StoredList> {
        self.lists.get(&id).map(|(list, _)| list)
    }

    fn require_list(&self, id: u32) -> ANNResult<&StoredList> {
        self.list(id)
            .ok_or_else(|| message!("list {id} was not filled"))
    }

    fn vectors(&self, id: u32) -> Option<rowmajor::Ref<'_, u8>> {
        let (_, rows) = self.lists.get(&id)?;
        self.vectors.subview(rows.clone())
    }
}

////////////
// Search //
////////////

/// A query over the state published when each scan begins.
#[derive(Debug)]
pub struct Search<'p> {
    provider: &'p Provider,
    query: ANNResult<Vec<u8>>,
}

impl<'p> Search<'p> {
    /// Encode once without taking a read lock. Scan reports invalid queries.
    pub fn new(provider: &'p Provider, query: &[f32]) -> Self {
        let query = NonZeroUsize::new(query.len())
            .ok_or_else(|| message!("empty IVF query"))
            .and_then(|dim| MinMax8Codec::new(dim).encode(query));
        Self { provider, query }
    }
}

impl traits::HasIds for Search<'_> {
    type Id = u32;
    type ListId = u32;
}

impl traits::SearchAccessor for Search<'_> {
    fn scan<A>(
        &self,
        nprobe: NonZeroUsize,
        results: &mut A,
    ) -> impl SendFuture<ANNResult<ScanStats>>
    where
        A: Accumulator<Self::Id>,
    {
        async move {
            let published = self.provider.read();
            let Snapshot { lists, vectors, .. } = &*published;
            let codec = published.codec()?;
            let query = self.query.as_deref().map_err(|error| message!("{error}"))?;
            codec.validate(query)?;
            let centroid_cmps = lists.len();
            let mut stats = ScanStats {
                cmps: centroid_cmps,
                centroid_cmps,
                lists_scanned: 0,
            };
            #[cfg(any(test, feature = "testing"))]
            let mut distances = self.provider.counters.distances.local();
            for (id, _) in nearest(lists, &codec, query, nprobe.get(), |_| true)? {
                self.provider.enter(Call::Scan)?;
                let members = &lists[&id].members;
                for &member in members {
                    results.push(member, codec.distance(query, &vectors[&member])?);
                }
                #[cfg(any(test, feature = "testing"))]
                distances.increment_by(members.len());
                stats.cmps += members.len();
                stats.lists_scanned += 1;
            }
            Ok(stats)
        }
    }
}

/////////////
// Helpers //
/////////////

/// Filter before truncating to `n`; order accepted centroids by squared L2, then list ID.
fn nearest<'a>(
    lists: impl IntoIterator<Item = (&'a u32, &'a StoredList)>,
    codec: &MinMax8Codec,
    query: &[u8],
    n: usize,
    pred: impl Fn(u32) -> bool,
) -> ANNResult<Vec<(u32, f32)>> {
    let mut found: Vec<_> = lists
        .into_iter()
        .filter(|&(&id, _)| pred(id))
        .map(|(&id, list)| Ok((id, codec.distance(query, &list.centroid)?)))
        .collect::<ANNResult<_>>()?;

    found.sort_by(nearer);
    found.truncate(n);
    Ok(found)
}

/// Return the list with the centroid nearest `query`, breaking ties by the lowest ID.
fn closest<'a>(
    lists: impl IntoIterator<Item = (&'a u32, &'a StoredList)>,
    codec: &MinMax8Codec,
    query: &[u8],
) -> ANNResult<Option<u32>> {
    let mut best = None;
    for (&id, list) in lists {
        let candidate = (id, codec.distance(query, &list.centroid)?);
        if best
            .as_ref()
            .is_none_or(|previous| nearer(&candidate, previous).is_lt())
        {
            best = Some(candidate);
        }
    }
    Ok(best.map(|(id, _)| id))
}

fn nearer(a: &(u32, f32), b: &(u32, f32)) -> cmp::Ordering {
    a.1.total_cmp(&b.1).then(a.0.cmp(&b.0))
}

/// Return `ids` as a set, failing if one repeats.
fn distinct(ids: &[u32]) -> ANNResult<BTreeSet<u32>> {
    let mut set = BTreeSet::new();
    for &id in ids {
        if !set.insert(id) {
            return Err(message!("point {id} repeats"));
        }
    }
    Ok(set)
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use diskann_utils::assert_contains;

    use super::*;

    use crate::{
        ANNError,
        ivf::{
            region::Region as _,
            test::assert_fails,
            traits::{BuildAccessor as _, SearchAccessor as _},
        },
        test::cmp::assert_eq_verbose,
        utils::ONE,
    };
    fn provider() -> Provider {
        Provider::line(&[(0.0, &[0.0, 1.0]), (10.0, &[10.0]), (20.0, &[])])
    }

    /// Collect routed list sizes, checking point counts and that errors emit nothing.
    async fn route(build: &mut Build<'_>, points: &[(u32, f32)]) -> ANNResult<Vec<(u32, usize)>> {
        let batch: Vec<_> = points
            .iter()
            .map(|(id, x)| (*id, std::slice::from_ref(x)))
            .collect();
        let mut reported = Vec::new();
        let routed = build
            .route(&batch[..], |list, size| reported.push((list, size.get())))
            .await;

        match routed {
            Ok(count) => {
                assert_eq!(count.get(), points.len(), "route should count every point");
                Ok(reported)
            }
            Err(err) => {
                assert!(reported.is_empty(), "a failed route should report no list");
                Err(err)
            }
        }
    }

    /// Collect ranked lists and check that `find`'s count matches its emissions.
    async fn find(
        build: &Build<'_>,
        id: u32,
        nprobe: usize,
        pred: impl Fn(u32) -> bool + Send,
    ) -> ANNResult<Vec<(u32, f32)>> {
        let nprobe = NonZeroUsize::new(nprobe).unwrap();
        let mut found = Vec::new();
        let count = build
            .find(id, nprobe, pred, |list, distance| {
                found.push((list, distance));
                Ok(())
            })
            .await?;

        assert_eq!(count, found.len(), "find should return how many it emitted");
        Ok(found)
    }

    /// Record emissions in order.
    #[derive(Default)]
    struct Pushes {
        points: Vec<(u32, f32)>,
    }

    impl Accumulator<u32> for Pushes {
        fn empty_like(&self) -> Self {
            Self::default()
        }

        fn push(&mut self, id: u32, distance: f32) {
            self.points.push((id, distance));
        }

        fn merge(&mut self, other: Self) {
            self.points.extend(other.points);
        }
    }

    /// Record raw scan emissions, without top-k selection or reordering.
    async fn scan(search: &Search<'_>, nprobe: usize) -> ANNResult<Vec<(u32, f32)>> {
        let nprobe = NonZeroUsize::new(nprobe).unwrap();
        let mut pushes = Pushes::default();
        search.scan(nprobe, &mut pushes).await?;
        Ok(pushes.points)
    }

    //----------//
    // Snapshot //
    //----------//

    #[tokio::test]
    async fn build_and_consolidate_saved_snapshots() {
        let config = Config::new(
            ONE,
            NonZeroUsize::new(2).unwrap(),
            NonZeroUsize::new(2).unwrap(),
            crate::ivf::ReassignCount::None,
            ONE,
        )
        .unwrap();
        let mode = Parallelism::Sequential;
        let built = Provider::from_vectors(&config, &[[0.0], [1.0], [10.0], [11.0]], mode)
            .await
            .unwrap();
        let bytes = built.export_ivf().unwrap();
        let source = Provider::import_ivf(&bytes).unwrap();
        assert!(source.snapshot().lists().len() > 1);
        let updated = source
            .consolidate(&config, &[(42, &[8.0]), (2, &[9.0])], &[1, 2], mode)
            .await
            .unwrap();
        let restored = Provider::import_ivf(&updated.export_ivf().unwrap()).unwrap();
        let state = restored.snapshot();
        assert_eq!(state.vector(1), None);
        assert_eq!(state.vector(2), Some(vec![9.0]));
        assert_eq!(state.vector(3), Some(vec![11.0]));
        assert_eq!(state.vector(42), Some(vec![8.0]));
        assert!(
            source
                .consolidate(&config, &[], &[1, 1], mode)
                .await
                .is_err()
        );
        assert!(
            source
                .consolidate(&config, &[(0, &[7.0])], &[1], mode)
                .await
                .is_err()
        );
        assert!(
            source
                .consolidate(&config, &[(5, &[])], &[], mode)
                .await
                .is_err()
        );
        assert_eq!(source.export_ivf().unwrap(), bytes);
        let empty = restored
            .consolidate(&config, &[], &[0, 2, 3, 42], mode)
            .await
            .unwrap();
        assert!(empty.snapshot().lists().is_empty());
        let fresh = empty
            .consolidate(&config, &[(7, &[3.0])], &[], mode)
            .await
            .unwrap();
        assert_eq!(fresh.snapshot().vector(7), Some(vec![3.0]));
    }

    #[tokio::test]
    async fn ivf_round_trip_preserves_published_search_and_build_state() {
        use crate::ivf::{Config, ReassignCount, insert_batch};
        use diskann_quantization::Parallelism;

        let original = provider();
        let config = Config::new(
            ONE,
            NonZeroUsize::new(2).unwrap(),
            NonZeroUsize::new(2).unwrap(),
            ReassignCount::None,
            ONE,
        )
        .unwrap();
        let batch = [(77, &[2.0][..])];
        let stats = insert_batch(
            &config,
            Build::new(&original).unwrap(),
            &batch[..],
            Parallelism::Sequential,
        )
        .await
        .unwrap();
        assert_eq!(stats.splits, 1);
        let bytes = original.export_ivf().unwrap();
        let mut pending = Build::new(&original).unwrap();
        route(&mut pending, &[(88, 10.5)]).await.unwrap();
        assert_eq!(original.export_ivf().unwrap(), bytes);
        let restored = Provider::import_ivf(&bytes).unwrap();
        assert_eq!(restored.snapshot(), original.snapshot());
        assert_eq!(restored.export_ivf().unwrap(), bytes);
        assert_eq!(
            scan(&Search::new(&restored, &[1.5]), 3).await.unwrap(),
            scan(&Search::new(&original, &[1.5]), 3).await.unwrap()
        );
        pending.finish().await.unwrap();
        let mut resumed = Build::new(&restored).unwrap();
        route(&mut resumed, &[(88, 10.5)]).await.unwrap();
        resumed.finish().await.unwrap();
        assert_eq!(restored.snapshot(), original.snapshot());
    }

    #[test]
    fn minmax8_distance_and_accumulation_use_each_codes_scale() {
        let codec = MinMax8Codec::new(NonZeroUsize::new(3).unwrap());
        let left = codec.encode(&[-2.0, 0.0, 1.0]).unwrap();
        let right = codec.encode(&[2.0, 2.0, 2.0]).unwrap();
        let mut sum = [0.0; 3];
        codec.accumulate(&left, &mut sum).unwrap();
        codec.accumulate(&right, &mut sum).unwrap();
        assert_eq!(sum, [0.0, 2.0, 3.0]);
        assert!((codec.distance(&left, &right).unwrap() - 21.0).abs() < 1e-5);
    }

    #[test]
    fn minmax8_snapshot_round_trip() {
        let dim = NonZeroUsize::new(128).unwrap();
        let vector: Vec<f32> = (0..128).map(|index| index as f32 / 32.0 - 2.0).collect();
        let source = Provider::from_lists(dim, [(vec![3.0; 128], [vector.clone()])]).unwrap();
        let mut bytes = source
            .export_ivf_with(|_, _, code, range| {
                assert_eq!(code.len(), 128 + 20);
                assert_eq!(range, 16..324);
            })
            .unwrap();
        assert_eq!(bytes.len(), 324);
        let restored = Provider::import_ivf(&bytes).unwrap().snapshot();
        assert_eq!(restored.lists()[&0].centroid(), &[3.0; 128]);
        for (&actual, expected) in restored.vector(0).unwrap().iter().zip(vector) {
            assert!((actual - expected).abs() < 0.008);
        }
        assert!(Provider::import_ivf(&bytes[..bytes.len() - 1]).is_err());
        bytes[24..28].copy_from_slice(&100u32.to_le_bytes());
        assert_fails(Provider::import_ivf(&bytes), "metadata");
    }

    #[test]
    fn ivf_rejects_malformed_payloads() {
        let mut bytes = Provider::line(&[(1.0, &[2.0]), (3.0, &[4.0])])
            .export_ivf()
            .unwrap();
        for end in 0..bytes.len() {
            assert!(Provider::import_ivf(&bytes[..end]).is_err());
        }
        for (offset, value, expected) in [
            (0, 0u32, "format"),
            (4, 0, "dimension"),
            (4, u32::MAX, "truncated"),
            (8, 1, "next list ID"),
            (70, 0, "duplicate IVF list"),
            (99, 0, "duplicate IVF point"),
        ] {
            let mut invalid = bytes.clone();
            invalid[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            assert_fails(Provider::import_ivf(&invalid), expected);
        }
        bytes.push(0);
        assert_fails(Provider::import_ivf(&bytes), "trailing");
    }

    #[test]
    fn from_lists_populates_prescribed_lists_with_zero_metrics() {
        // Routing would put point 0 at 6 in list 1, and point 2 at 1 in list 0.
        let provider = Provider::line(&[(0.0, &[6.0, -1.0]), (10.0, &[]), (20.0, &[1.0])]);
        let snapshot = provider.read();

        assert_eq!(
            snapshot.layout_1d(),
            [
                (0, 0.0, vec![6.0, -1.0]),
                (1, 10.0, vec![]),
                (2, 20.0, vec![1.0])
            ]
        );
        for (id, x) in [(0, 6.0), (1, -1.0), (2, 1.0)] {
            assert_eq!(
                snapshot.vector(id),
                Some(vec![x]),
                "points are numbered in order"
            );
        }
        assert_eq!(snapshot.next_list(), 3);
        assert_eq!(
            provider.metrics(),
            Metrics::default(),
            "seeding should not count"
        );

        assert!(Provider::line(&[]).read().layout_1d().is_empty());

        // Dimension mismatches fail validation.
        assert_fails(
            Snapshot::from_lists(ONE, [(vec![0.0, 1.0], std::iter::empty::<Vec<f32>>())]),
            "list 0 has a centroid of 2 entries, expected 1",
        );
        assert_fails(
            Snapshot::from_lists(ONE, [(vec![0.0], [vec![1.0, 2.0]])]),
            "point 0 has a vector of 2 entries, expected 1",
        );
    }

    /// A change that breaks a snapshot.
    type Corrupt = fn(&mut Snapshot);

    #[test]
    fn is_consistent_reports_each_violation() {
        let valid = Provider::line(&[(0.0, &[0.0, 1.0]), (5.0, &[5.0])]).snapshot();
        valid.is_consistent().unwrap();

        let cases: [(Corrupt, &str); 7] = [
            (|s| s.next_id = 1, "list 1 is not below the next list ID 1"),
            (
                |s| s.lists.get_mut(&1).unwrap().centroid.clear(),
                "invalid MinMax8 code",
            ),
            (
                |s| s.lists.get_mut(&1).unwrap().members.push(9),
                "member 9 of list 1 has no vector",
            ),
            (
                |s| s.vectors.get_mut(&2).unwrap().clear(),
                "invalid MinMax8 code",
            ),
            (
                |s| {
                    s.vectors.insert(3, code(3.0));
                },
                "point 3 is in no list",
            ),
            (
                |s| s.lists.get_mut(&1).unwrap().members.push(0),
                "point 0 is in lists [0, 1]",
            ),
            (
                |s| s.lists.get_mut(&0).unwrap().members.push(0),
                "point 0 is in lists [0, 0]",
            ),
        ];
        for (corrupt, expected) in cases {
            let mut snapshot = Snapshot::clone(&valid);
            corrupt(&mut snapshot);
            assert_fails(snapshot.is_consistent(), expected);
        }
    }

    //-------//
    // Route //
    //-------//

    #[tokio::test(flavor = "current_thread")]
    async fn route_appends_each_point_to_its_nearest_list() {
        let provider = provider();
        let mut build = Build::new(&provider).unwrap();

        // Point 4 at 5 is as near list 0 as list 1, and goes to the lower ID.
        let reported = route(&mut build, &[(3, 9.0), (4, 5.0), (5, -1.0)]).await;
        assert_eq!(
            reported.unwrap(),
            [(0, 4), (1, 2)],
            "each list that receives points is reported once, with its new size"
        );

        build.finish().await.unwrap();
        assert_eq!(
            provider.read().layout_1d(),
            [
                (0, 0.0, vec![0.0, 1.0, 5.0, -1.0]),
                (1, 10.0, vec![10.0, 9.0]),
                (2, 20.0, vec![]),
            ]
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn route_rejects_bad_batches_without_changes() {
        let provider = provider();
        let before = provider.read().layout_1d();

        let cases: [(&[(u32, f32)], &str); 3] = [
            (&[], "cannot insert an empty batch"),
            (&[(3, 1.0), (3, 2.0)], "point 3 already exists"),
            (&[(3, 1.0), (2, 1.0)], "point 2 already exists"),
        ];
        for (points, expected) in cases {
            let mut build = Build::new(&provider).unwrap();
            assert_fails(route(&mut build, points).await, expected);

            build.finish().await.unwrap();
            assert_eq!(provider.read().layout_1d(), before);
        }

        let provider = Provider::line(&[]);
        let mut build = Build::new(&provider).unwrap();
        assert_fails(
            route(&mut build, &[(0, 1.0)]).await,
            "there is no list to route point 0 to",
        );
    }

    //------//
    // Fill //
    //------//

    #[tokio::test(flavor = "current_thread")]
    async fn fill_lends_lists_and_their_vectors() {
        let provider = provider();
        let mut build = Build::new(&provider).unwrap();
        route(&mut build, &[(3, 2.0)]).await.unwrap();

        let region = build.fill([1, 0].into_iter()).await.unwrap();

        // Filled lists include the routed points.
        assert_filled_list(&region, 0, 0.0, &[0, 1, 3], &[0.0, 1.0, 2.0]);
        assert_filled_list(&region, 1, 10.0, &[2], &[10.0]);

        // A list that was not filled cannot be read.
        assert_unfilled(&region, 2);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn fill_rejects_lists_it_cannot_gather() {
        let provider = provider();
        let mut build = Build::new(&provider).unwrap();

        assert_fails(build.fill([0, 3].into_iter()).await, "list 3 is not live");

        // Error: a member without a vector, which regions take as given.
        let mut region = build.fill(std::iter::empty()).await.unwrap();
        assert_eq!(region.create(&code(30.0), &[9]).unwrap(), 3);
        region.finish().await.unwrap();
        assert_fails(build.fill([3].into_iter()).await, "point 9 has no vector");
    }

    //--------//
    // Region //
    //--------//

    /// A write through a region.
    type Write = fn(&mut Region<'_>) -> ANNResult<()>;

    fn code(value: f32) -> Vec<u8> {
        MinMax8Codec::new(ONE).encode(&[value]).unwrap()
    }

    /// Check the centroid, member IDs and vector rows of a filled one-dimensional list.
    #[track_caller]
    fn assert_filled_list(
        region: &Region<'_>,
        id: u32,
        centroid: f32,
        members: &[u32],
        vectors: &[f32],
    ) {
        let list = region.get_list(id).unwrap();
        assert_eq!(list.centroid, code(centroid), "centroid of list {id}");
        assert_eq!(list.members, members, "members of list {id}");
        assert_eq!(
            region.get_vectors(id).unwrap().as_slice(),
            vectors.iter().copied().flat_map(code).collect::<Vec<_>>(),
            "vectors of list {id}"
        );
    }

    /// Check that neither read interface exposes a list outside the filled region.
    #[track_caller]
    fn assert_unfilled(region: &Region<'_>, id: u32) {
        assert!(
            region.get_list(id).is_none(),
            "list {id} should not be filled"
        );
        assert!(
            region.get_vectors(id).is_none(),
            "vectors of list {id} should not be filled"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn region_reads_see_the_lists_as_filled() {
        let provider = provider();
        let mut build = Build::new(&provider).unwrap();
        let mut region = build.fill([0, 1].into_iter()).await.unwrap();

        region.remove_members(0, &[1]).unwrap();
        region.retire(1).unwrap();
        let created = region.create(&code(30.0), &[1, 2]).unwrap();

        // Writes are drafts until the region finishes; created lists are not filled.
        assert_filled_list(&region, 0, 0.0, &[0, 1], &[0.0, 1.0]);
        assert_filled_list(&region, 1, 10.0, &[2], &[10.0]);
        assert_unfilled(&region, created);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn region_writes_edit_members_and_lists() {
        let provider = Provider::line(&[
            (0.0, &[0.0, 1.0, 2.0, 3.0]),
            (10.0, &[10.0]),
            (20.0, &[20.0]),
        ]);
        let mut build = Build::new(&provider).unwrap();
        let mut region = build.fill([0, 1, 2].into_iter()).await.unwrap();

        // Removing keeps the other members in order; appending adds in the order given.
        region.remove_members(0, &[2, 0]).unwrap();
        region.append_members(1, &[2, 0]).unwrap();

        // Created lists take the next IDs.
        region.retire(2).unwrap();
        assert_eq!(region.create(&code(30.0), &[5]).unwrap(), 3);
        assert_eq!(region.create(&code(40.0), &[]).unwrap(), 4);

        region.finish().await.unwrap();
        build.finish().await.unwrap();

        let snapshot = provider.read();
        assert_eq!(
            snapshot.layout_1d(),
            [
                (0, 0.0, vec![1.0, 3.0]),
                (1, 10.0, vec![10.0, 2.0, 0.0]),
                (3, 30.0, vec![20.0]),
                (4, 40.0, vec![]),
            ]
        );
        assert_eq!(snapshot.next_list(), 5);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn region_writes_reject_contract_violations() {
        let cases: [(Write, &str); 11] = [
            (|r| r.append_members(2, &[0]), "list 2 was not filled"),
            (|r| r.remove_members(2, &[]), "list 2 was not filled"),
            (|r| r.retire(2), "list 2 was not filled"),
            (
                |r| r.append_members(0, &[2, 1]),
                "point 1 is already in list 0",
            ),
            (|r| r.append_members(0, &[2, 2]), "point 2 repeats"),
            (|r| r.remove_members(0, &[2]), "point 2 is not in list 0"),
            (|r| r.remove_members(0, &[1, 1]), "point 1 repeats"),
            (
                |r| {
                    r.retire(0)?;
                    r.append_members(0, &[2])
                },
                "list 0 is retired",
            ),
            (
                |r| {
                    r.retire(0)?;
                    r.remove_members(0, &[])
                },
                "list 0 is retired",
            ),
            (
                |r| {
                    r.retire(0)?;
                    r.retire(0)
                },
                "list 0 is retired",
            ),
            (
                |r| {
                    let created = r.create(&code(30.0), &[])?;
                    r.append_members(created, &[2])
                },
                "list 3 was not filled",
            ),
        ];

        let provider = provider();
        for (write, expected) in cases {
            let mut build = Build::new(&provider).unwrap();
            let mut region = build.fill([0, 1].into_iter()).await.unwrap();
            assert_fails(write(&mut region), expected);
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn region_finish_shows_its_changes_to_the_rest_of_the_build() {
        let provider = provider();
        let mut build = Build::new(&provider).unwrap();
        let mut region = build.fill([0].into_iter()).await.unwrap();
        region.retire(0).unwrap();
        assert_eq!(region.create(&code(25.0), &[0, 1]).unwrap(), 3);
        region.finish().await.unwrap();

        // Later fills see list 3 in place of list 0...
        assert_fails(build.fill([0].into_iter()).await, "list 0 is not live");
        {
            let region = build.fill([3].into_iter()).await.unwrap();
            assert_filled_list(&region, 3, 25.0, &[0, 1], &[0.0, 1.0]);
        }

        // ... and so does `find`.
        assert_eq!(
            find(&build, 2, 4, |_| true).await.unwrap(),
            [(2, 0.0), (3, 25.0), (1, 100.0)]
        );

        // Finishing the build publishes the changes.
        build.finish().await.unwrap();
        assert_eq!(
            provider.read().layout_1d(),
            [
                (1, 10.0, vec![10.0]),
                (2, 20.0, vec![]),
                (3, 25.0, vec![0.0, 1.0])
            ]
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn region_dropped_without_finish_discards_its_changes() {
        let provider = provider();
        let before = provider.read().layout_1d();
        let mut build = Build::new(&provider).unwrap();
        let mut region = build.fill([0, 1].into_iter()).await.unwrap();
        region.remove_members(0, &[1]).unwrap();
        region.append_members(1, &[1]).unwrap();
        let created = region.create(&code(30.0), &[]).unwrap();
        drop(region);

        {
            let region = build.fill([0, 1].into_iter()).await.unwrap();
            assert_filled_list(&region, 0, 0.0, &[0, 1], &[0.0, 1.0]);
            assert_filled_list(&region, 1, 10.0, &[2], &[10.0]);
        }
        assert_fails(
            build.fill([created].into_iter()).await,
            &format!("list {created} is not live"),
        );

        build.finish().await.unwrap();
        assert_eq!(provider.read().layout_1d(), before);
    }

    //------//
    // Find //
    //------//

    #[tokio::test(flavor = "current_thread")]
    async fn find_emits_the_nearest_live_lists_that_pred_accepts() {
        let provider = Provider::line(&[(0.0, &[]), (10.0, &[]), (20.0, &[]), (30.0, &[])]);
        let build = Build::new(&provider).unwrap();

        // Nearest first and then by ID, the list itself included.
        let all = [(1, 0.0), (0, 100.0), (2, 100.0), (3, 400.0)];
        for (nprobe, expected) in [(4, &all[..]), (2, &all[..2]), (5, &all[..])] {
            assert_eq!(
                find(&build, 1, nprobe, |_| true).await.unwrap(),
                expected,
                "nprobe {nprobe}"
            );
        }

        // Only lists that `pred` accepts.
        assert_eq!(find(&build, 1, 2, |id| id > 1).await.unwrap(), all[2..]);

        assert_fails(find(&build, 4, 1, |_| true).await, "list 4 is not live");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn find_propagates_emit_errors_without_further_callbacks() {
        #[derive(Debug, Error)]
        #[error("emit failure at list {0}")]
        struct EmitError(u32);

        let provider = provider();
        let build = Build::new(&provider).unwrap();
        let all = [0, 1, 2];

        for (i, &stop) in all.iter().enumerate() {
            let mut emitted = Vec::new();
            let err = build
                .find(
                    0,
                    NonZeroUsize::new(all.len()).unwrap(),
                    |_| true,
                    |id, _| {
                        emitted.push(id);
                        if id == stop {
                            return Err(ANNError::new(EmitError(id)));
                        }
                        Ok(())
                    },
                )
                .await
                .unwrap_err();

            assert!(matches!(
                err.downcast_ref::<EmitError>(),
                Some(EmitError(id)) if *id == stop
            ));
            assert_eq!(emitted, all[..=i], "stop at list {stop}");
        }
    }

    //-------//
    // Build //
    //-------//

    #[tokio::test(flavor = "current_thread")]
    async fn build_new_fails_while_another_build_is_live() {
        let provider = provider().with_fault(Call::Finish, 0);

        let build = Build::new(&provider).unwrap();
        assert_fails(Build::new(&provider), "another build is live");
        assert_contains!(
            ANNError::from(BuildIsLive).to_string(),
            "another build is live"
        );

        // Finishing a build ends it, even if finishing fails...
        let finish = build.finish();
        assert_fails(Build::new(&provider), "another build is live");
        assert_fails(finish.await, "injected Finish failure");

        // ... and so does dropping it.
        drop(Build::new(&provider).unwrap());
        assert!(Build::new(&provider).is_ok());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn build_dropped_without_finish_publishes_nothing() {
        let provider = provider();
        let before = provider.snapshot();

        let mut build = Build::new(&provider).unwrap();
        route(&mut build, &[(3, 4.0)]).await.unwrap();
        let mut region = build.fill([2].into_iter()).await.unwrap();
        region.retire(2).unwrap();
        region.finish().await.unwrap();
        drop(build);

        provider.assert_abandoned(&before);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn build_finish_dropped_without_polling_publishes_nothing() {
        let provider = provider();
        let before = provider.snapshot();

        let mut build = Build::new(&provider).unwrap();
        route(&mut build, &[(3, 4.0)]).await.unwrap();
        let finish = build.finish();
        assert_fails(Build::new(&provider), "another build is live");
        drop(finish);

        provider.assert_abandoned(&before);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn build_finish_publishes_between_scans_on_the_same_accessor() {
        let provider = provider();
        let search = Search::new(&provider, &[14.0]);

        let mut build = Build::new(&provider).unwrap();
        route(&mut build, &[(3, 4.0), (4, 14.0)]).await.unwrap();
        let finish = build.finish();
        assert_fails(Build::new(&provider), "another build is live");

        assert_eq!(scan(&search, 1).await.unwrap(), [(2, 16.0)]);
        finish.await.unwrap();

        assert_eq!(scan(&search, 1).await.unwrap(), [(2, 16.0), (4, 0.0)]);
    }

    //--------//
    // Search //
    //--------//

    #[tokio::test(flavor = "current_thread")]
    async fn scan_pushes_every_member_of_the_nearest_lists() {
        // Query 5 is as near list 0 as list 1, so list 0 comes first; list 2 is empty.
        let all = [(0, 25.0), (1, 16.0), (2, 25.0)];
        for (nprobe, expected) in [(1, &all[..2]), (2, &all[..]), (4, &all[..])] {
            let provider = provider();
            let search = Search::new(&provider, &[5.0]);
            assert_eq!(scan(&search, nprobe).await.unwrap(), expected);

            provider
                .metrics()
                .assert_scans(nprobe.min(3), expected.len());
        }

        let provider = Provider::line(&[]);
        let search = Search::new(&provider, &[5.0]);
        let mut pushes = Pushes::default();
        let stats = search.scan(ONE, &mut pushes).await.unwrap();
        assert!(pushes.points.is_empty());
        assert_eq!(stats, ScanStats::default());
    }

    //--------------------//
    // Metrics and faults //
    //--------------------//

    #[tokio::test(flavor = "current_thread")]
    async fn metrics_count_every_call_served() {
        let provider = provider();

        // The calls of an abandoned build count, failed ones included.
        let mut build = Build::new(&provider).unwrap();
        route(&mut build, &[(3, 4.0)]).await.unwrap();
        find(&build, 0, 1, |_| true).await.unwrap();
        assert_fails(build.fill([9].into_iter()).await, "list 9 is not live");

        let mut region = build.fill([0, 1, 2].into_iter()).await.unwrap();
        region.remove_members(0, &[3]).unwrap();
        region.append_members(2, &[3]).unwrap();
        region.retire(1).unwrap();
        region.create(&code(30.0), &[2]).unwrap();
        region.finish().await.unwrap();
        drop(build);

        Build::new(&provider).unwrap().finish().await.unwrap();
        let search = Search::new(&provider, &[4.0]);
        scan(&search, 2).await.unwrap();

        let expected = Metrics {
            route: 1,
            find: 1,
            fill: 2,
            append_members: 1,
            remove_members: 1,
            retire: 1,
            create: 1,
            region_finish: 1,
            finish: 1,
            scan: 2,
            distances: 3,
        };
        assert_eq_verbose!(provider.metrics(), expected);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn with_fault_fails_only_the_nth_call_of_its_kind() {
        // Fill 1 fails, and fills 0 and 2 succeed.
        {
            let provider = provider().with_fault(Call::Fill, 1);
            let mut build = Build::new(&provider).unwrap();
            build.fill([0].into_iter()).await.unwrap();
            assert_fails(build.fill([0].into_iter()).await, "injected Fill failure");
            build.fill([0].into_iter()).await.unwrap();
            assert_eq!(provider.metrics().fill, 3);
        }

        // A scan stopped by a fault counts the distances of the list it scanned.
        {
            let provider = provider().with_fault(Call::Scan, 1);
            let search = Search::new(&provider, &[4.0]);
            assert_fails(scan(&search, 2).await, "injected Scan failure");

            provider.metrics().assert_scans(2, 2);
        }
    }
}
