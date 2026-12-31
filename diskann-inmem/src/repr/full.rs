/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! # Full-Precision
//!
//! A concurrent data store for [`crate::Index`] enabling full-precision searches and
//! inserts for collections consisting of `f32`, `f16`, `u8`, or `i8` data types.
//!
//! The [`FullPrecision`] generic bound can be used to constrain these data types.

mod internal_docs {
    //! Internally, the [`super::repr::Search`] and [`super::repr::Insert`] traits
    //! are implemented via [`super::FullPrecisionImpl`], which creates:
    //!
    //! * [`crate::repr::internal::packed::ExpandBeam`]: For index search.
    //! * [`crate::repr::internal::packed::Prune`]: For index construction.
    //!
    //! These two structs are modular with respect to their exact distance function and
    //! prefetcher. Since [`super::repr::ExpandBeam`] and [`super::repr::Prune`] are
    //! used as trait objects, this allows the implementation structs in this module to be
    //! highly specialized, including:
    //!
    //! * Inlining of distance functions.
    //! * Specializing distance functions on dimension.
    //! * Specializing prefetches on dimension.
    //! * Dispatching to different micro-architecture levels.
    //! * Specialized query preprocessing.
    //!
    //! Picking the best combination of all of these requires extensive experimentation.
    //! The choices made here are mainly heuristic defaults, meant to try to balance
    //! performance with compile time.
    //!
    //! Feel free to experiment and create optimized implementations for workloads that need it.
}

use std::{fmt::Debug, marker::PhantomData, num::NonZeroUsize};

use diskann::{ANNError, ANNResult, error::ErrorContext, utils::IntoUsize};
use diskann_utils::views::rowmajor::{self, Matrix};
use diskann_vector::{
    UnalignedSlice,
    conversion::SliceCast,
    distance::{
        Cosine, CosineNormalized, Distance as VDistance, InnerProduct, Metric, Specialize,
        SquaredL2,
    },
};
use diskann_wide::{
    ARCH,
    arch::{Current, FTarget2},
};
use half::f16;
use thiserror::Error;

use crate::{
    counters::LocalCounters,
    epoch,
    num::{Bytes, Capacity, IdLimit, MaxDegree, Range},
    prefetch::{self, Prefetch},
    repr::{self, internal::Calf},
    store::{
        self, Store, ids,
        optional::Optional,
        packed::{self, Packed},
    },
};

/// Construct an [`UnalignedSlice`] over `bytes`.
///
/// In release builds, this method truncates `bytes.len()` to a multiple of `size_of::<T>()`.
///
/// Debug builds assert that the length is in fact a multiple.
pub(super) fn unaligned_from_bytes<T>(bytes: &[u8]) -> UnalignedSlice<'_, T>
where
    T: bytemuck::Pod,
{
    debug_assert!(bytes.len().is_multiple_of(std::mem::size_of::<T>()));

    // SAFETY: The slice `bytes` attests that the memory spanned by
    // `[ptr, ptr.add(size_of::<T>() * (len / size_of::<T>())))` is valid.
    //
    // Since `T: Pod`, all bit patterns are valid, so unaligned loads yield well-defined values.
    unsafe {
        UnalignedSlice::new(
            bytes.as_ptr().cast::<T>(),
            bytes.len() / std::mem::size_of::<T>(),
        )
    }
}

/// A useful trait bound for types compatible with [`Full`].
///
/// This encompasses *everything* required for `Full: repr::Insert` and can be used as
/// a single bound.
#[expect(
    private_bounds,
    reason = "this is a marker trait for Index functionality"
)]
pub trait FullPrecision: FullPrecisionImpl {}

/// A configuration struct for [`Full`].
#[derive(Debug, Clone)]
pub struct Config<T> {
    layout: store::Layout,
    capacity: Capacity,
    metric: Metric,
    start_points: rowmajor::Owned<T>,
    start_point_ids: Range,
    store: store::Config,
    lookahead: Option<NonZeroUsize>,
}

const DEFAULT_LOOKAHEAD: NonZeroUsize = NonZeroUsize::new(12).unwrap();

impl<T> Config<T> {
    /// Create a new [`Config`] for a [`Full`].
    ///
    /// The resulting store will hold `capacity` writable items and `start_points.nrows()`
    /// frozen points. The dimensionality of the full-precision data will be inferred from
    /// `start_points.ncols()`.
    ///
    /// The associated graph will be bounded with `max_degree` and `metric` will be used to
    /// compute distances among the stored points.
    ///
    /// # Errors
    ///
    /// Returns an error if the number of start points exceeds `u32::MAX` or the number of
    /// bytes required for each point exceeds `usize::MAX`.
    pub fn new(
        capacity: Capacity,
        max_degree: MaxDegree,
        metric: Metric,
        start_points: rowmajor::Owned<T>,
    ) -> Result<Self, ConfigError> {
        // Check that we won't overflow when computing the number of bytes required for each
        // data point. This can happen if `start_points` has 0 rows but a large number of
        // columns.
        if start_points
            .ncols()
            .checked_mul(std::mem::size_of::<T>())
            .is_none()
        {
            return Err(ConfigError::dim_too_large(start_points.ncols()));
        }

        let num_start_points = start_points.nrows();
        let too_many_points = || ConfigError::too_many_points(capacity, num_start_points);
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
            store: store::Config::default(),
            lookahead: Some(DEFAULT_LOOKAHEAD),
        })
    }

    /// Override the [`store::Config`] for tailoring concurrency details.
    pub fn store(mut self, config: store::Config) -> Self {
        self.store = config;
        self
    }

    /// Set the prefetch lookahead.
    ///
    /// This controls how many iterations ahead in
    /// [`diskann::graph::glue::SearchAccessor::expand_beam`] data is prefetched into the CPU
    /// cache. Passing `None` disables prefetching.
    pub fn prefetch(mut self, lookahead: Option<NonZeroUsize>) -> Self {
        self.lookahead = lookahead;
        self
    }

    /// Return the vector dimension of this configuration and the resulting [`Full`].
    pub fn dim(&self) -> usize {
        self.start_points.ncols()
    }

    /// Manually control the internal IDs used for the start points.
    ///
    /// This requires:
    ///
    /// * `at.len()` to be equal to the number of start points.
    /// * `at.end()` to be less than the sum of `self`'s construction `Capacity` and the
    ///   number of start points.
    pub fn locate_start_point_ids_at(mut self, at: crate::num::Range) -> Result<Self, ConfigError> {
        if at.len() != self.start_points.nrows() {
            Err(ConfigError::relocated_point_mismatch(
                at.len(),
                self.start_points.nrows(),
            ))
        } else if at.end() > self.layout.id_limit().value() {
            Err(ConfigError::invalid_range(at.end(), self.layout.id_limit()))
        } else {
            self.start_point_ids = at;
            Ok(self)
        }
    }

    /// Construct a [`Full`] from the [`Config`].
    pub fn build(self, options: repr::Options) -> ANNResult<Full<T>>
    where
        T: FullPrecision,
    {
        let repr::Options { ids } = options;
        Full::new(self, ids)
    }
}

/// Errors that can arise when constructing [`Config`].
#[derive(Debug, Error)]
#[error(transparent)]
pub struct ConfigError {
    inner: ConfigErrorInner,
}

impl ConfigError {
    fn dim_too_large(dim: usize) -> Self {
        Self {
            inner: ConfigErrorInner::DimTooLarge(dim),
        }
    }

    fn too_many_points(capacity: Capacity, num_start_points: usize) -> Self {
        Self {
            inner: ConfigErrorInner::TooManyPoints {
                capacity,
                num_start_points,
            },
        }
    }

    fn relocated_point_mismatch(num_relocated_ids: usize, num_start_points: usize) -> Self {
        Self {
            inner: ConfigErrorInner::RelocatedPointMismatch {
                num_relocated_ids,
                num_start_points,
            },
        }
    }

    fn invalid_range(end: u32, id_limit: IdLimit) -> Self {
        Self {
            inner: ConfigErrorInner::InvalidRange { end, id_limit },
        }
    }
}

diskann::convert_error!(ConfigError);

#[derive(Debug, Error)]
enum ConfigErrorInner {
    #[error("the number of bytes to hold {0}-dimensional data exceeds `usize::MAX`")]
    DimTooLarge(usize),
    #[error(
        "requested number of points ({} + {} start points) exceeds u32::MAX",
        capacity,
        num_start_points
    )]
    TooManyPoints {
        capacity: Capacity,
        num_start_points: usize,
    },
    #[error(
        "number of relocated start point ids ({}) differs from number of start points ({})",
        num_relocated_ids,
        num_start_points
    )]
    RelocatedPointMismatch {
        num_relocated_ids: usize,
        num_start_points: usize,
    },
    #[error("end of relocated range ({}) exceeds {}", end, id_limit)]
    InvalidRange { end: u32, id_limit: IdLimit },
}

impl<T> repr::RepresentationConfig for Config<T>
where
    T: FullPrecision,
{
    type Representation = Full<T>;

    fn build(self, options: repr::Options) -> ANNResult<Full<T>> {
        <Config<T>>::build(self, options)
    }
}

/// Internal helper for implementing [`FullPrecision`].
trait FullPrecisionImpl: bytemuck::Pod + std::fmt::Debug + Send + Sync {
    fn make_search_accessor<'a>(
        representation: &'a Full<Self>,
        query: &'a [Self],
        guard: epoch::ReadGuard<'a>,
        counters: LocalCounters<'a>,
    ) -> ANNResult<crate::index::accessors::Search<'a>>;

    fn make_prune_accessor<'a>(
        representation: &'a Full<Self>,
        guard: &epoch::WriteGuard<'a>,
        counters: LocalCounters<'a>,
    ) -> crate::index::accessors::Prune<'a>;
}

/// Full-precision data representation.
#[derive(Debug)]
pub struct Full<T>
where
    T: 'static,
{
    store: Store<(Packed, Optional<ids::Untyped>)>,
    start_point_ids: Range,
    capacity: Capacity,
    metric: Metric,
    lookahead: Option<NonZeroUsize>,
    _type: PhantomData<T>,
}

impl<T> Full<T>
where
    T: 'static,
{
    /// Initialize a [`Config`] for this representation.
    ///
    /// See also: [`Config::new`].
    ///
    /// # Errors
    ///
    /// Returns the errors described by [`Config::new`].
    pub fn config(
        capacity: Capacity,
        max_degree: MaxDegree,
        metric: Metric,
        start_points: rowmajor::Owned<T>,
    ) -> Result<Config<T>, ConfigError> {
        Config::new(capacity, max_degree, metric, start_points)
    }

    /// Create a new full-precision representation from `config`.
    ///
    /// See: [`Config::build`].
    fn new(config: Config<T>, ids: Option<ids::Config>) -> ANNResult<Self>
    where
        T: FullPrecision,
    {
        let Config {
            layout,
            capacity,
            metric,
            start_points,
            start_point_ids,
            store,
            lookahead,
        } = config;

        let bytes = Bytes::new(start_points.ncols() * std::mem::size_of::<T>());
        let packed = Packed::config(bytes);
        let store = Store::new(layout, store, (packed, ids))?;

        // Initialize start points.
        {
            #[expect(clippy::expect_used, reason = "stores have at least one guard slot")]
            let write_guard = store
                .write_guard()
                .expect("stores have at least one guard slot");

            for (i, row) in std::iter::zip(start_point_ids, start_points.rows()) {
                #[expect(
                    clippy::expect_used,
                    reason = "failing this is an internal, unrecoverable bug"
                )]
                let mut slot = store
                    .slot(&write_guard, i)
                    .expect("internal store should leave frozen-points available for writing");
                slot.data()
                    .0
                    .as_mut_slice()
                    .copy_from_slice(bytemuck::must_cast_slice::<T, u8>(row));

                slot.freeze();
            }
        }

        Ok(Self {
            store,
            start_point_ids,
            capacity,
            metric,
            lookahead,
            _type: PhantomData,
        })
    }

    /// Return the logical dimension of the data handled by this [`repr::Representation`].
    pub fn dim(&self) -> usize {
        self.bytes().value() / std::mem::size_of::<T>()
    }

    /// Return the number of payload bytes in each stored vector.
    pub fn bytes(&self) -> Bytes {
        self.store.slots().0.bytes()
    }

    /// Return the [`Metric`] for this representation.
    pub fn metric(&self) -> Metric {
        self.metric
    }

    fn check_dim(&self, dim: usize) -> Result<(), ExpandBeamError> {
        if self.dim() != dim {
            Err(ExpandBeamError {
                expected: self.dim(),
                xlen: dim,
            })
        } else {
            Ok(())
        }
    }

    #[must_use]
    fn has_ids(&self) -> bool {
        let ids: Option<&ids::Untyped> = self.store.slots().1.slots();
        ids.is_some()
    }

    /// Construct a reader into `self`'s data.
    ///
    /// # Panics
    ///
    /// Panics if `guard` is provided and was not obtained from `self.store`.
    fn reader<'a>(&'a self, guard: epoch::ReadGuard<'a>) -> packed::Reader<'a> {
        self.store.slots().0.reader(guard)
    }
}

// FIXME: This will be needed when we restore the ability to use `VisitedAndTopK`.
//
// impl<T> Full<T>
// where
//     T: FullPrecision,
// {
//     pub(crate) fn get(&self, i: u32) -> ANNResult<Box<[T]>> {
//         let reader = self.reader(None)?;
//         let data = match reader.read(i) {
//             Some(data) => data,
//             None => {
//                 return Err(ANNError::message("item could not be read"));
//             }
//         };
//
//         let mut buf: Box<[_]> = std::iter::repeat_n(T::zeroed(), self.dim()).collect();
//         bytemuck::must_cast_slice_mut::<T, u8>(&mut buf).copy_from_slice(data);
//         Ok(buf)
//     }
// }

repr::internal::macros::representation!(
    { T } Full<T> { ids = 1 } where T: FullPrecision
);

repr::internal::macros::set_guard!(
    /// A [`repr::Packed`] for [`Full`].
    (Packed, Optional<ids::Untyped>)
);

impl<'a, T> repr::private::Search<'a, &'a [T]> for Full<T>
where
    T: FullPrecision,
{
    fn search_accessor(
        &'a self,
        query: &'a [T],
        guard: epoch::ReadGuard<'a>,
        counters: LocalCounters<'a>,
    ) -> ANNResult<crate::index::accessors::Search<'a>> {
        T::make_search_accessor(self, query, guard, counters)
    }
}

impl<T> repr::Search for Full<T>
where
    T: FullPrecision,
{
    type Query<'a> = &'a [T];
}

impl<'a, T> repr::private::Insert<'a, &'a [T]> for Full<T>
where
    T: FullPrecision,
{
    type Protected = Protected<'a>;

    fn set<I>(
        &'a self,
        guard: &'a epoch::WriteGuard<'a>,
        v: &'a [T],
        id: I,
    ) -> ANNResult<Protected<'a>>
    where
        I: Send + 'static,
    {
        self.check_dim(v.len())?;

        let mut exclusive = self
            .store
            .acquire(guard)
            .ok_or_else(|| ANNError::message("could not allocate a new slot"))?;

        let data = exclusive.data();

        // Assign data
        data.0
            .as_mut_slice()
            .copy_from_slice(bytemuck::must_cast_slice::<T, u8>(v));

        // Assign IDs.
        match &mut data.1 {
            Some(ids) => ids.write(id).context("INTERNAL ERROR")?,
            None => return Err(repr::cannot_use_set_without_ids()),
        }

        Ok(Protected::new(exclusive.protect()))
    }

    fn set_at(
        &'a self,
        guard: &'a epoch::WriteGuard<'a>,
        v: &[T],
        id: u32,
    ) -> ANNResult<Protected<'a>> {
        if self.has_ids() {
            return Err(repr::cannot_use_set_at_with_ids());
        }

        self.check_dim(v.len())?;

        let mut exclusive = self
            .store
            .slot(guard, id)
            .ok_or_else(|| ANNError::message("could not allocate a new slot"))?;

        exclusive
            .data()
            .0
            .as_mut_slice()
            .copy_from_slice(bytemuck::must_cast_slice::<T, u8>(v));

        Ok(Protected::new(exclusive.protect()))
    }

    fn prune_accessor(
        &'a self,
        guard: &epoch::WriteGuard<'a>,
        counters: LocalCounters<'a>,
    ) -> crate::index::accessors::Prune<'a> {
        T::make_prune_accessor(self, guard, counters)
    }
}

impl<T> repr::Insert for Full<T>
where
    T: FullPrecision,
{
    type Vector<'a> = &'a [T];
}

//----------//
// Distance //
//----------//

trait Distance<T, U>: std::fmt::Debug + Send + Sync + 'static {
    fn eval(&self, x: UnalignedSlice<'_, T>, y: UnalignedSlice<'_, U>) -> f32;
}

#[derive(Debug)]
struct Pure<T, U, D>(PhantomData<(T, U, D)>);

impl<T, U, D> Pure<T, U, D> {
    const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<T, U, D> Distance<T, U> for Pure<T, U, D>
where
    D: for<'any> FTarget2<Current, f32, UnalignedSlice<'any, T>, UnalignedSlice<'any, U>>
        + std::fmt::Debug
        + Send
        + Sync
        + 'static,
    T: std::fmt::Debug + Send + Sync + 'static,
    U: std::fmt::Debug + Send + Sync + 'static,
{
    #[inline(always)]
    fn eval(&self, x: UnalignedSlice<'_, T>, y: UnalignedSlice<'_, U>) -> f32 {
        D::run(ARCH, x, y)
    }
}

impl<T, U, D> repr::internal::RawDistance for Pure<T, U, D>
where
    Self: Distance<T, U>,
    T: bytemuck::Pod + std::fmt::Debug + Send + Sync,
    U: bytemuck::Pod + std::fmt::Debug + Send + Sync,
{
    /// Not techncially true since we panic on length miematches.
    type Error = diskann::error::Infallible;

    #[inline(always)]
    fn eval(&self, x: &[u8], y: &[u8]) -> Result<f32, Self::Error> {
        Ok(Distance::eval(
            self,
            unaligned_from_bytes(x),
            unaligned_from_bytes(y),
        ))
    }
}

impl<T, U> Distance<T, U> for diskann_vector::distance::Distance<T, U>
where
    T: std::fmt::Debug + 'static,
    U: std::fmt::Debug + 'static,
{
    #[inline(always)]
    fn eval(&self, x: UnalignedSlice<'_, T>, y: UnalignedSlice<'_, U>) -> f32 {
        self.call_unaligned(x, y)
    }
}

impl<T, U> repr::internal::RawDistance for diskann_vector::distance::Distance<T, U>
where
    T: bytemuck::Pod + std::fmt::Debug + 'static,
    U: bytemuck::Pod + std::fmt::Debug + 'static,
{
    /// Not techncially true since we panic on length miematches.
    type Error = diskann::error::Infallible;

    #[inline(always)]
    fn eval(&self, x: &[u8], y: &[u8]) -> Result<f32, Self::Error> {
        Ok(Distance::eval(
            self,
            unaligned_from_bytes(x),
            unaligned_from_bytes(y),
        ))
    }
}

#[derive(Debug)]
pub(super) struct QueryDistance<'a, T, U, D> {
    query: Calf<'a, [T]>,
    distance: D,
    _cast: PhantomData<U>,
}

impl<'a, T, U, D> QueryDistance<'a, T, U, D> {
    pub(super) fn new(query: Calf<'a, [T]>, distance: D) -> Self {
        Self {
            query,
            distance,
            _cast: PhantomData,
        }
    }
}

impl<T, U, D> repr::internal::RawQueryDistance for QueryDistance<'_, T, U, D>
where
    D: Distance<T, U>,
    T: std::fmt::Debug + Send + Sync + 'static,
    U: bytemuck::Pod + std::fmt::Debug + Send + Sync,
{
    /// Not techncially true since we panic on length miematches.
    type Error = diskann::error::Infallible;

    #[inline(always)]
    fn eval(&self, x: &[u8]) -> Result<f32, Self::Error> {
        Ok(self
            .distance
            .eval(UnalignedSlice::from(&*self.query), unaligned_from_bytes(x)))
    }
}

//----------------------//
// Expand Beam (Search) //
//----------------------//

/// A temporary precursor for [`repr::internal::packed::ExpandBeam`] to simplify macros.
#[derive(Debug)]
struct IntoExpandBeam<'a, T, U> {
    query: Calf<'a, [T]>,
    reader: store::packed::Reader<'a>,
    lookahead: Option<NonZeroUsize>,
    _data: PhantomData<U>,
}

impl<'a, T, U> IntoExpandBeam<'a, T, U> {
    /// Construct a new [`IntoExpandBeam`], validating the query dimension and acquiring a
    /// reader for `full`.
    fn new(
        full: &'a Full<U>,
        query: Calf<'a, [T]>,
        guard: epoch::ReadGuard<'a>,
    ) -> ANNResult<Self> {
        full.check_dim(query.len())?;
        let reader = full.reader(guard);
        let lookahead = full.lookahead;
        Ok(Self {
            query,
            reader,
            lookahead,
            _data: PhantomData,
        })
    }

    fn into_expand_beam<D, P>(
        self,
        distance: D,
        prefetch: P,
    ) -> repr::internal::packed::ExpandBeam<'a, QueryDistance<'a, T, U, D>, P>
    where
        D: Distance<T, U>,
        P: Prefetch,
    {
        repr::internal::packed::ExpandBeam::new(
            self.reader,
            QueryDistance::new(self.query, distance),
            prefetch,
            self.lookahead,
            self.lookahead,
        )
    }
}

#[derive(Debug, Error)]
#[error(
    "expected slice of length {} - instead got {}",
    self.expected,
    self.xlen,
)]
struct ExpandBeamError {
    expected: usize,
    xlen: usize,
}

diskann::convert_error!(ExpandBeamError);

/////////////////
// Dispatching //
/////////////////

const fn compute_bytes<T>(dim: usize) -> usize {
    dim * std::mem::size_of::<T>()
}

macro_rules! expand_beam {
    ($into:ident, { $T:ty, $N:literal, $f:ident }) => {{
        $into
            .into_expand_beam(
                Pure::<_, _, Specialize<$N, $f>>::new(),
                prefetch::Unrolled::<{ compute_bytes::<$T>($N) }>::new(),
            )
            .boxed()
    }};
    ($into:ident, $f:ident) => {{
        $into
            .into_expand_beam(Pure::<_, _, $f>::new(), prefetch::Loop::new())
            .boxed()
    }};
}

macro_rules! prune {
    ($self:ty, $reader:ident, $f:ident) => {{ repr::internal::packed::Prune::new($reader, Pure::<$self, $self, $f>::new()).boxed() }};
    ($self:ty, $reader:ident, { $N:literal, $f:ident }) => {{
        repr::internal::packed::Prune::new($reader, Pure::<$self, $self, Specialize<$N, $f>>::new())
            .boxed()
    }};
}

impl FullPrecisionImpl for f32 {
    fn make_search_accessor<'a>(
        full: &'a Full<Self>,
        query: &'a [Self],
        guard: epoch::ReadGuard<'a>,
        counters: LocalCounters<'a>,
    ) -> ANNResult<crate::index::accessors::Search<'a>> {
        let into = IntoExpandBeam::new(full, Calf::Borrowed(query), guard)?;

        let expand_beam: Box<dyn repr::ExpandBeam> = match full.metric {
            Metric::L2 => {
                if full.dim() == 100 {
                    expand_beam!(into, { f32, 100, SquaredL2 })
                } else {
                    expand_beam!(into, SquaredL2)
                }
            }
            Metric::InnerProduct => expand_beam!(into, InnerProduct),
            Metric::Cosine => expand_beam!(into, Cosine),
            Metric::CosineNormalized => expand_beam!(into, CosineNormalized),
        };

        Ok(crate::index::accessors::Search::new(
            full.store.neighbors(),
            expand_beam,
            None,
            full.start_point_ids,
            counters,
        ))
    }

    fn make_prune_accessor<'a>(
        full: &'a Full<Self>,
        guard: &epoch::WriteGuard<'a>,
        counters: LocalCounters<'a>,
    ) -> crate::index::accessors::Prune<'a> {
        let reader = full.reader(guard.read_guard().share());

        let prune: Box<dyn repr::Prune> = match full.metric {
            Metric::L2 => prune!(Self, reader, SquaredL2),
            Metric::InnerProduct => prune!(Self, reader, InnerProduct),
            Metric::Cosine => prune!(Self, reader, Cosine),
            Metric::CosineNormalized => prune!(Self, reader, CosineNormalized),
        };

        crate::index::accessors::Prune::new(prune, full.store.neighbors(), counters)
    }
}

impl FullPrecisionImpl for f16 {
    fn make_search_accessor<'a>(
        full: &'a Full<Self>,
        query: &'a [Self],
        guard: epoch::ReadGuard<'a>,
        counters: LocalCounters<'a>,
    ) -> ANNResult<crate::index::accessors::Search<'a>> {
        full.check_dim(query.len())?;

        let mut as_f32: Box<[f32]> = std::iter::repeat_n(0.0, full.dim()).collect();
        diskann_wide::arch::dispatch2(SliceCast::new(), &mut *as_f32, query);
        let query = Calf::Owned(as_f32);

        let into = IntoExpandBeam::new(full, query, guard)?;

        let expand_beam: Box<dyn repr::ExpandBeam> = match full.metric {
            Metric::L2 => {
                if full.dim() == 100 {
                    expand_beam!(into, { f16, 100, SquaredL2 })
                } else {
                    expand_beam!(into, SquaredL2)
                }
            }
            Metric::InnerProduct => expand_beam!(into, InnerProduct),
            Metric::Cosine => expand_beam!(into, Cosine),
            Metric::CosineNormalized => expand_beam!(into, CosineNormalized),
        };

        Ok(crate::index::accessors::Search::new(
            full.store.neighbors(),
            expand_beam,
            None,
            full.start_point_ids,
            counters,
        ))
    }

    fn make_prune_accessor<'a>(
        full: &'a Full<Self>,
        guard: &epoch::WriteGuard<'a>,
        counters: LocalCounters<'a>,
    ) -> crate::index::accessors::Prune<'a> {
        let reader = full.reader(guard.read_guard().share());

        let prune: Box<dyn repr::Prune> = match full.metric {
            Metric::L2 => prune!(Self, reader, SquaredL2),
            Metric::InnerProduct => prune!(Self, reader, InnerProduct),
            Metric::Cosine => prune!(Self, reader, Cosine),
            Metric::CosineNormalized => prune!(Self, reader, CosineNormalized),
        };

        crate::index::accessors::Prune::new(prune, full.store.neighbors(), counters)
    }
}

impl FullPrecisionImpl for u8 {
    fn make_search_accessor<'a>(
        full: &'a Full<Self>,
        query: &'a [Self],
        guard: epoch::ReadGuard<'a>,
        counters: LocalCounters<'a>,
    ) -> ANNResult<crate::index::accessors::Search<'a>> {
        let into = IntoExpandBeam::new(full, Calf::Borrowed(query), guard)?;

        let expand_beam: Box<dyn repr::ExpandBeam> = match full.metric {
            Metric::L2 => {
                if full.dim() == 128 {
                    expand_beam!(into, { u8, 128, SquaredL2 })
                } else {
                    expand_beam!(into, SquaredL2)
                }
            }
            Metric::InnerProduct => expand_beam!(into, InnerProduct),
            Metric::Cosine | Metric::CosineNormalized => expand_beam!(into, Cosine),
        };

        Ok(crate::index::accessors::Search::new(
            full.store.neighbors(),
            expand_beam,
            None,
            full.start_point_ids,
            counters,
        ))
    }

    fn make_prune_accessor<'a>(
        full: &'a Full<Self>,
        guard: &epoch::WriteGuard<'a>,
        counters: LocalCounters<'a>,
    ) -> crate::index::accessors::Prune<'a> {
        let reader = full.reader(guard.read_guard().share());

        let prune: Box<dyn repr::Prune> = match full.metric {
            Metric::L2 => prune!(Self, reader, SquaredL2),
            Metric::InnerProduct => prune!(Self, reader, InnerProduct),
            Metric::Cosine => prune!(Self, reader, Cosine),
            Metric::CosineNormalized => prune!(Self, reader, CosineNormalized),
        };

        crate::index::accessors::Prune::new(prune, full.store.neighbors(), counters)
    }
}

impl FullPrecisionImpl for i8 {
    fn make_search_accessor<'a>(
        full: &'a Full<Self>,
        query: &'a [Self],
        guard: epoch::ReadGuard<'a>,
        counters: LocalCounters<'a>,
    ) -> ANNResult<crate::index::accessors::Search<'a>> {
        let into = IntoExpandBeam::new(full, Calf::Borrowed(query), guard)?;

        let distance = VDistance::<Self, Self>::new(full.metric(), Some(full.dim()));

        let expand_beam: Box<dyn repr::ExpandBeam + 'a> = into
            .into_expand_beam(distance, prefetch::Loop::new())
            .boxed();

        Ok(crate::index::accessors::Search::new(
            full.store.neighbors(),
            expand_beam,
            None,
            full.start_point_ids,
            counters,
        ))
    }

    fn make_prune_accessor<'a>(
        full: &'a Full<Self>,
        guard: &epoch::WriteGuard<'a>,
        counters: LocalCounters<'a>,
    ) -> crate::index::accessors::Prune<'a> {
        let reader = full.reader(guard.read_guard().share());

        let distance = VDistance::<Self, Self>::new(full.metric(), Some(full.dim()));

        let prune: Box<dyn repr::Prune> =
            repr::internal::packed::Prune::new(reader, distance).boxed();

        crate::index::accessors::Prune::new(prune, full.store.neighbors(), counters)
    }
}

impl FullPrecision for f32 {}
impl FullPrecision for f16 {}
impl FullPrecision for u8 {}
impl FullPrecision for i8 {}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    use std::{assert_matches, fmt::Display};

    use diskann::graph::test::synthetic::Grid;
    use diskann_utils::{assert_contains, lazy_format, views::rowmajor::MatrixMut};
    use diskann_vector::distance::DistanceProvider;
    use hashbrown::HashMap;
    use rand::{Rng, SeedableRng, rngs::StdRng};

    use crate::{
        counters::Counters,
        num::{LogicalId, SlotId},
        repr::test::Reference,
    };

    //--------//
    // Config //
    //--------//

    const IDS: ids::Config = ids::Config::new::<usize>();

    #[test]
    fn test_locate_start_point_ids_at() {
        let mut start_points = rowmajor::Owned::from_element(2, 2, -2.0f32);
        start_points.row_mut(1).fill(2.0);
        let make_config = || {
            Full::config(
                Capacity::new(4),
                MaxDegree::new(0),
                Metric::L2,
                start_points.clone(),
            )
            .unwrap()
        };

        for count in [1, 3] {
            let err = make_config()
                .locate_start_point_ids_at(Range::start_plus(0, count).unwrap())
                .unwrap_err();
            assert_contains!(
                err.to_string(),
                format!(
                    "number of relocated start point ids ({count}) differs from number of start points (2)"
                ),
            );
        }

        let err = make_config()
            .locate_start_point_ids_at(Range::new(5, 7).unwrap())
            .unwrap_err();
        assert_contains!(
            err.to_string(),
            "end of relocated range (7) exceeds IdLimit(6)"
        );

        for start in [2, 4] {
            let at = Range::start_plus(start, 2).unwrap();
            let full = make_config()
                .locate_start_point_ids_at(at)
                .unwrap()
                .build(repr::Options { ids: None })
                .unwrap();
            let guard = repr::private::Representation::read_guard(&full).unwrap();
            let reader = full.reader(guard);
            for (id, point) in std::iter::zip(at, start_points.rows()) {
                assert_eq!(
                    reader.read(id).unwrap(),
                    bytemuck::must_cast_slice::<f32, u8>(point),
                );
            }
        }
    }

    /// See the description for [`make_test_repr`].
    const TEST_LIMIT: IdLimit = IdLimit::new(11);

    /// Use the canonical grid layout, but center the data around the origin.
    ///
    /// This allows cosine distances to return reasonable results as the data is distributed
    /// around the origin.
    ///
    /// To keep computation mostly tractable, we only use a 2D grid with 9 points. The
    /// coordinates are as follows:
    ///
    /// 0:  [-1, -1]
    /// 1:  [-1,  0]
    /// 2:  [-1, +1]
    ///
    /// 3:  [ 0, -1]
    /// 4:  [ 0,  0]
    /// 5:  [ 0, +1]
    ///
    /// 6:  [+1, -1]
    /// 7:  [+1,  0]
    /// 8:  [+1, +1]
    ///
    /// We put two start points at `[-2, -2]` and `[+2, +2]`.
    ///
    /// Overall, there are a total of 11 points.
    fn make_test_repr(metric: Metric) -> (Full<f32>, Reference) {
        let grid = Grid::Two;
        let mut data = grid.data(3);
        let offset = 1.0;
        data.as_mut_slice().iter_mut().for_each(|v| *v -= offset);

        let mut start_points = rowmajor::Owned::from_element(2, data.ncols(), 0.0);
        start_points.row_mut(0).fill(-2.0);
        start_points.row_mut(1).fill(2.0);

        let options = repr::Options { ids: Some(IDS) };

        let full = <_ as repr::RepresentationConfig>::build(
            Full::<f32>::config(
                Capacity::new(data.nrows()),
                MaxDegree::new(0),
                metric,
                start_points.clone(),
            )
            .unwrap(),
            options,
        )
        .unwrap();

        let bytes = std::mem::size_of_val(data.row(0));
        assert_eq!(full.dim(), data.ncols());
        assert_eq!(full.bytes().value(), bytes);
        assert_eq!(full.metric(), metric);
        assert_eq!(repr::private::Representation::id_limit(&full), TEST_LIMIT,);
        assert_eq!(
            repr::private::Representation::capacity(&full),
            Capacity::new(data.nrows())
        );

        let mut reference = Reference::new(grid.dim().into());

        {
            let guard = repr::private::Representation::read_guard(&full).unwrap();
            let reader = full.reader(guard);
            for (i, (slot, start)) in
                std::iter::zip(full.start_point_ids, start_points.rows()).enumerate()
            {
                assert_eq!(
                    reader.read(slot).unwrap(),
                    bytemuck::must_cast_slice::<f32, u8>(start),
                );
                reference.insert(LogicalId(usize::MAX - i), SlotId(slot), start);
            }
        }

        let write_guard = repr::private::Representation::write_guard(&full).unwrap();
        for (i, row) in data.rows().enumerate() {
            let protected = repr::private::Insert::set(&full, &write_guard, row, i).unwrap();
            let slot = repr::Protected::id(&protected);
            reference.insert(LogicalId(i), SlotId(slot), row);
            repr::Protected::publish(protected);
        }

        drop(write_guard);

        (full, reference)
    }

    /// These tests focus on accessor and distance-computer wiring. Exhaustive backend
    /// behavior is covered by [`repr::internal::packed`].
    ///
    /// We use:
    ///
    /// * `ExpandBeam::evaluate` and `ExpandBeam::expand_beam` to verify that the correct
    ///   distance computer is created.
    ///
    /// * `Prune` to validate that the correct distance computer is made.
    fn test_distances(
        full: &Full<f32>,
        reference: &mut Reference,
        metric: Metric,
        ctx: &dyn std::fmt::Display,
    ) {
        assert_eq!(
            repr::private::Representation::id_limit(full),
            TEST_LIMIT,
            "{ctx}"
        );

        let query = [10.0, -10.0];

        // Select a few data points from the dataset.
        let i0 = LogicalId(2);
        let s0 = reference.slot_id_for(i0);

        let i1 = LogicalId(5);
        let s1 = reference.slot_id_for(i1);

        let i2 = LogicalId(usize::MAX);
        let s2 = reference.slot_id_for(i2);

        // Delete values.
        let i3_deleted = LogicalId(8);
        let s3_deleted = reference.slot_id_for(i3_deleted);

        let i4_deleted = LogicalId(4);
        let s4_deleted = reference.slot_id_for(i4_deleted);

        {
            let guard = full.store.write_guard().unwrap();
            for (id, slot) in [(i3_deleted, s3_deleted), (i4_deleted, s4_deleted)] {
                repr::private::Representation::retire(full, &guard, slot.value()).unwrap();
                reference.delete(id);
            }
        }

        // Extract values.
        let v0 = &reference[i0];
        let v1 = &reference[i1];
        let v2 = &reference[i2];

        let f = VDistance::<f32, f32>::new(metric, None);

        // Expected distances between the query and the selected dataset vectors.
        let query_distances = HashMap::from_iter([
            (s0, f.call(&query, v0)),
            (s1, f.call(&query, v1)),
            (s2, f.call(&query, v2)),
        ]);

        // Search/Insert
        {
            let counters = Counters::new();
            let guard = repr::private::Representation::read_guard(full).unwrap();
            let sa = repr::private::Search::search_accessor(
                full,
                query.as_slice(),
                guard,
                counters.local(),
            )
            .unwrap();

            repr::test::test_expand_beam(
                sa.get_expand_beam(),
                TEST_LIMIT,
                query_distances,
                &[s0, s1, s3_deleted, s2, s4_deleted],
                ctx,
            );
        }

        // Prune
        {
            let v00 = f.call(v0, v0);
            let v01 = f.call(v0, v1);
            let v02 = f.call(v0, v2);

            let v10 = v01;
            let v11 = f.call(v1, v1);
            let v12 = f.call(v1, v2);

            let v20 = v02;
            let v21 = v12;
            let v22 = f.call(v2, v2);

            let distances = HashMap::from_iter([
                ((s0, s0), v00),
                ((s0, s1), v01),
                ((s0, s2), v02),
                ((s1, s0), v10),
                ((s1, s1), v11),
                ((s1, s2), v12),
                ((s2, s0), v20),
                ((s2, s1), v21),
                ((s2, s2), v22),
            ]);

            let guard = repr::private::Representation::write_guard(full).unwrap();
            let counters = Counters::new();
            let mut pa = repr::private::Insert::prune_accessor(full, &guard, counters.local());

            repr::test::test_prune(
                pa.get_prune(),
                distances,
                &[s0, s1, s3_deleted, s2, s4_deleted],
                ctx,
            );
        }
    }

    /// The happy-path entry point for all supported metrics.
    #[test]
    fn test_full() {
        let metrics = [
            Metric::L2,
            Metric::InnerProduct,
            Metric::Cosine,
            Metric::CosineNormalized,
        ];
        for metric in metrics {
            let (full, mut reference) = make_test_repr(metric);
            test_distances(
                &full,
                &mut reference,
                metric,
                &format_args!("metric = {:?}", metric),
            );
        }
    }

    /// Test that:
    ///
    /// 1. Slot exhaustion is handled properly.
    /// 2. Data is not visible until publishing.
    /// 3. Dropping a [`Guard`] avoids publishing.
    /// 4. We can properly reuse slots.
    #[test]
    fn test_guard_and_reuse() {
        let (full, mut reference) = make_test_repr(Metric::L2);

        {
            let write_guard = repr::private::Representation::write_guard(&full).unwrap();
            let err = repr::private::Insert::set(&full, &write_guard, &[-10.0, -10.0], 1000usize)
                .unwrap_err()
                .to_string();
            assert_contains!(err, "could not allocate a new slot");
        }

        let id = LogicalId(2);
        let slot = reference.slot_id_for(id);

        // Create a reader.
        //
        // This reader observes the retirement of `id/slot`. Dropping it should allow the
        // system to progress so we can reuse the slot.
        {
            let write_guard = repr::private::Representation::write_guard(&full).unwrap();
            let reader = full.reader(write_guard.read_guard().share());
            assert_eq!(
                reader.read(slot.value()).unwrap(),
                bytemuck::bytes_of(&[-1.0f32, 1.0])
            );

            repr::private::Representation::retire(&full, &write_guard, slot.value()).unwrap();
            reference.delete(id);

            assert!(reader.read(slot.value()).is_none());

            let err = repr::private::Insert::set(&full, &write_guard, &[-2.0, 1.0], 1000usize)
                .unwrap_err()
                .to_string();
            assert_contains!(err, "could not allocate a new slot");

            // `reader` gets dropped.
        }

        // Reclaim.
        //
        // We subtract 2 from the guaranteed reclaim depth:
        //
        // * The `set` above will have advanced the epoch while trying to find space, but
        //   is limited to a single advancement.
        //
        // * The `set` below will also try to advance the epoch and will succeed.
        let reclaim = || {
            for i in 0..epoch::Registry::RECLAIM_DEPTH - 2 {
                assert_eq!(
                    repr::private::Representation::reclaim(&full),
                    Some(0),
                    "failed on cycle {i}",
                );
            }
        };

        reclaim();

        // Values are readable in the `protected` state.
        //
        // Dropping a `guard` undoes this action.
        {
            let data: &[f32] = &[-10.0, -10.0];
            let write_guard = repr::private::Representation::write_guard(&full).unwrap();
            let protected =
                repr::private::Insert::set(&full, &write_guard, data, 1000usize).unwrap();
            assert_eq!(
                repr::Protected::id(&protected),
                slot.value(),
                "expected the same slot to be reused because of the tight capacity"
            );

            let read_guard = repr::private::Representation::read_guard(&full).unwrap();
            let reader = full.reader(read_guard);
            assert_eq!(
                reader.read(slot.value()).unwrap(),
                bytemuck::must_cast_slice::<f32, u8>(data)
            );

            drop(protected);

            assert!(
                reader.read(slot.value()).is_none(),
                "dropping a `protected` marks the slot as retiring"
            );
        }

        reclaim();

        {
            let write_guard = repr::private::Representation::write_guard(&full).unwrap();
            let reader = full.reader(write_guard.read_guard().share());
            let protected =
                repr::private::Insert::set(&full, &write_guard, &[-10.0, -10.0], 1000usize)
                    .unwrap();
            assert_eq!(
                repr::Protected::id(&protected),
                slot.value(),
                "expected the same slot to be reused because of the tight capacity"
            );

            repr::Protected::publish(protected);
            assert_eq!(
                reader.read(slot.value()).unwrap(),
                bytemuck::bytes_of(&[-10.0f32, -10.0]),
            );
        }
    }

    #[test]
    fn test_set_dim_mismatch() {
        let (full, _) = make_test_repr(Metric::L2);

        let write_guard = repr::private::Representation::write_guard(&full).unwrap();
        for dim in [1, 3] {
            let err = repr::private::Insert::set(
                &full,
                &write_guard,
                vec![1.0; dim].as_slice(),
                1000usize,
            )
            .unwrap_err();
            assert_contains!(
                err.to_string(),
                format!("expected slice of length 2 - instead got {dim}"),
            );
        }
    }

    #[test]
    fn test_set_without_ids() {
        let start_points = rowmajor::Owned::from_element(1, 2, 0.0f32);
        let full = Full::<f32>::config(
            Capacity::new(1),
            MaxDegree::new(0),
            Metric::L2,
            start_points,
        )
        .unwrap()
        .build(repr::Options { ids: None })
        .unwrap();

        let write_guard = repr::private::Representation::write_guard(&full).unwrap();

        let err = repr::private::Insert::set(&full, &write_guard, &[1.0, 2.0], 0usize).unwrap_err();
        assert_contains!(err.to_string(), "ID translation is not configured");

        // The only slot must have been released - otherwise this fails to allocate.
        let err = repr::private::Insert::set(&full, &write_guard, &[1.0, 2.0], 0usize).unwrap_err();
        assert_contains!(err.to_string(), "ID translation is not configured");
    }

    #[test]
    fn test_set_at_with_ids() {
        let (full, _) = make_test_repr(Metric::L2);

        let write_guard = repr::private::Representation::write_guard(&full).unwrap();

        let err = repr::private::Insert::set_at(&full, &write_guard, &[1.0, 2.0], 0).unwrap_err();
        assert_contains!(
            err.to_string(),
            "cannot use `set_at` when ID translation is enabled"
        );
    }

    #[test]
    fn test_try_ids() {
        use repr::private::Representation;

        let (full, _) = make_test_repr(Metric::L2);
        assert!(full.try_ids::<usize>().is_ok());
        assert_matches!(full.try_ids::<u32>().err(), Some(repr::IdError::WrongType));

        let start_points = rowmajor::Owned::from_element(1, 2, 0.0f32);
        let full = Full::<f32>::config(
            Capacity::new(1),
            MaxDegree::new(0),
            Metric::L2,
            start_points,
        )
        .unwrap()
        .build(repr::Options { ids: None })
        .unwrap();
        assert_matches!(
            full.try_ids::<usize>().err(),
            Some(repr::IdError::NotConfigured)
        );
    }

    #[test]
    fn test_search_dim_mismatch() {
        let (full, _) = make_test_repr(Metric::L2);
        let counters = Counters::new();

        for dim in [1, 3] {
            let query = vec![1.0; dim];
            let err = repr::private::Search::search_accessor(
                &full,
                query.as_slice(),
                repr::private::Representation::read_guard(&full).unwrap(),
                counters.local(),
            )
            .unwrap_err();
            assert_contains!(
                err.to_string(),
                format!("expected slice of length 2 - instead got {dim}"),
            );
        }
    }

    #[test]
    fn test_config_dim_too_large() {
        let dim = usize::MAX / std::mem::size_of::<f32>() + 1;
        let start_points = rowmajor::Owned::from_element(0, dim, 0.0f32);
        let err = Full::config(
            Capacity::new(1),
            MaxDegree::new(0),
            Metric::L2,
            start_points,
        )
        .unwrap_err();

        assert_contains!(
            err.to_string(),
            format!("the number of bytes to hold {dim}-dimensional data exceeds `usize::MAX`"),
        );
    }

    #[test]
    fn test_config_too_many_points() {
        for (capacity, num_start_points) in [
            (Capacity::new(u32::MAX as usize), 1),
            (Capacity::new(usize::MAX), 1),
            (Capacity::new(0), u32::MAX as usize + 1),
        ] {
            let start_points = rowmajor::Owned::from_element(num_start_points, 0, 0.0f32);
            let err =
                Full::config(capacity, MaxDegree::new(0), Metric::L2, start_points).unwrap_err();

            assert_contains!(
                err.to_string(),
                format!(
                    "requested number of points ({capacity} + {num_start_points} start points) exceeds u32::MAX"
                ),
            );
        }
    }

    //----------------------//
    // Specialization Tests //
    //----------------------//

    /// Generate random elements of a representation's data type from a seeded RNG.
    trait Sample: bytemuck::Pod {
        fn sample<R: Rng>(rng: &mut R) -> Self;
    }

    impl Sample for f32 {
        fn sample<R: Rng>(rng: &mut R) -> Self {
            rng.random_range(-1.0f32..1.0f32)
        }
    }

    impl Sample for f16 {
        fn sample<R: Rng>(rng: &mut R) -> Self {
            diskann_wide::cast_f32_to_f16(rng.random_range(-1.0f32..1.0f32))
        }
    }

    impl Sample for u8 {
        fn sample<R: Rng>(rng: &mut R) -> Self {
            rng.random()
        }
    }

    impl Sample for i8 {
        fn sample<R: Rng>(rng: &mut R) -> Self {
            rng.random()
        }
    }

    fn gen_vec<T: Sample>(dim: usize, rng: &mut impl Rng) -> Vec<T> {
        (0..dim).map(|_| T::sample(rng)).collect()
    }

    /// Compare two distances allowing for floating-point reassociation between the
    /// specialized / converted kernels and the dynamic reference.
    #[must_use]
    fn approx_eq(got: f32, want: f32) -> bool {
        (got - want).abs() <= 1e-3 + 1e-4 * want.abs()
    }

    // These tests check that metric and specialization dispatches are routed correctly.
    // They do not exhaustively test `ExpandBeam` mechanics, which are covered by the
    // backend tests.
    fn test_dispatch<T>(dim: usize, metric: Metric, seed: u64, ctx: &dyn Display)
    where
        T: FullPrecision + FullPrecisionImpl + Sample + DistanceProvider<T>,
    {
        let mut rng = StdRng::seed_from_u64(seed);
        let counters = Counters::new();

        let start_point = gen_vec::<T>(dim, &mut rng);
        let query = gen_vec::<T>(dim, &mut rng);

        let options = repr::Options { ids: Some(IDS) };

        let full = <_ as repr::RepresentationConfig>::build(
            Full::<T>::config(
                Capacity::new(1),
                MaxDegree::new(0),
                metric,
                rowmajor::Owned::<T>::row_vector(start_point.clone().into()),
            )
            .unwrap(),
            options,
        )
        .unwrap();

        // We know the internal start IDs begin at 0. This is not a stability guarantee.
        let start_id: u32 = 0;
        let internal_query = {
            let write_guard = repr::private::Representation::write_guard(&full).unwrap();
            let protected =
                repr::private::Insert::set(&full, &write_guard, &query, 1usize).unwrap();
            let id = <_ as repr::Protected>::id(&protected);
            <_ as repr::Protected>::publish(protected);
            id
        };

        let distance = VDistance::<T, T>::new(metric, None);
        let expected = distance.call(&start_point, &query);

        // Expand Beam - both `evaluate` and `expand_beam` share the same distance computer,
        // so we can just test `evaluate`.
        {
            let expand_beam = <T as FullPrecisionImpl>::make_search_accessor(
                &full,
                &query,
                repr::private::Representation::read_guard(&full).unwrap(),
                counters.local(),
            )
            .unwrap();

            let got = expand_beam
                .get_expand_beam()
                .evaluate(start_id)
                .unwrap()
                .unwrap();

            assert!(
                approx_eq(expected, got),
                "{ctx} - expected {expected}, got {got}"
            );
        }

        // Ensure that larget and small vectors returns errors and don't panic.
        {
            let too_short = gen_vec::<T>(dim - 1, &mut rng);
            let err = <T as FullPrecisionImpl>::make_search_accessor(
                &full,
                &too_short,
                repr::private::Representation::read_guard(&full).unwrap(),
                counters.local(),
            )
            .unwrap_err()
            .to_string();
            assert_contains!(err, "expected slice of length");

            let too_long = gen_vec::<T>(dim + 1, &mut rng);
            let err = <T as FullPrecisionImpl>::make_search_accessor(
                &full,
                &too_long,
                repr::private::Representation::read_guard(&full).unwrap(),
                counters.local(),
            )
            .unwrap_err()
            .to_string();
            assert_contains!(err, "expected slice of length");
        }

        // Prune
        {
            let guard = repr::private::Representation::write_guard(&full).unwrap();
            let mut prune =
                <T as FullPrecisionImpl>::make_prune_accessor(&full, &guard, counters.local());
            let inner = prune.get_prune();

            let query = inner.get(internal_query).unwrap();
            let start = inner.get(start_id).unwrap();
            let got = inner.evaluate(query, start);
            assert!(
                approx_eq(expected, got),
                "{ctx} - expected {expected}, got {got}"
            );
        }
    }

    fn metrics() -> [Metric; 4] {
        [
            Metric::L2,
            Metric::InnerProduct,
            Metric::Cosine,
            Metric::CosineNormalized,
        ]
    }

    #[test]
    fn test_f32_dynamic() {
        let dim = 10;
        for m in metrics() {
            test_dispatch::<f32>(dim, m, 0x917a80fc68f66e04, &lazy_format!("dynamic-{m}-f32"));
        }
    }

    // Test the specialized dispatches.
    #[test]
    fn test_f32_specialized() {
        test_dispatch::<f32>(
            100,
            Metric::L2,
            0x917a80fc68f66e04,
            &lazy_format!("dynamic-l2-f32-100"),
        );
    }

    #[test]
    fn test_f16_dynamic() {
        let dim = 10;
        for m in metrics() {
            test_dispatch::<f16>(dim, m, 0x917a80fc68f66e04, &lazy_format!("dynamic-{m}-f16"));
        }
    }

    // Test the specialized dispatches.
    #[test]
    fn test_f16_specialized() {
        test_dispatch::<f16>(
            100,
            Metric::L2,
            0x917a80fc68f66e04,
            &lazy_format!("dynamic-l2-f16-100"),
        );
    }

    #[test]
    fn test_u8_dynamic() {
        let dim = 10;
        for m in [Metric::L2, Metric::InnerProduct, Metric::Cosine] {
            test_dispatch::<u8>(dim, m, 0x917a80fc68f66e04, &lazy_format!("dynamic-{m}-u8"));
        }
    }

    #[test]
    fn test_u8_specialized() {
        test_dispatch::<u8>(
            128,
            Metric::L2,
            0x917a80fc68f66e04,
            &lazy_format!("dynamic-l2-u8-100"),
        );
    }

    #[test]
    fn test_i8_dynamic() {
        let dim = 10;
        for m in [Metric::L2, Metric::InnerProduct, Metric::Cosine] {
            test_dispatch::<i8>(dim, m, 0x917a80fc68f66e04, &lazy_format!("dynamic-{m}-i8"));
        }
    }
}
