/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{borrow::BorrowMut, fmt::Debug, future::Future, marker::PhantomData};

use diskann::default_post_processor;
use diskann::{
    ANNError, ANNResult, HasId,
    error::IntoANNResult,
    graph::{
        AdjacencyList, SearchOutputBuffer,
        compat::{
            DefaultContext, ExecutionContext, InplaceDeleteStrategy, InsertStrategy,
            MultiInsertStrategy, PruneStrategy, SearchStrategy,
        },
        glue::{self, DefaultPostProcessor},
        workingset,
    },
    neighbor::{self, Neighbor},
    utils::{IntoUsize, VectorRepr},
};

use diskann_utils::future::AsyncFriendly;
use diskann_utils::views::rowmajor::{self, MatrixMut};
use diskann_vector::{DistanceFunction, PreprocessedDistanceFunction, distance::Metric};

use crate::model::graph::provider::async_::{
    FastMemoryVectorProviderAsync, SimpleNeighborProviderAsync,
    common::{
        CreateVectorStore, FullPrecision, NoDeletes, NoStore, Panics, PrefetchCacheLineLevel,
        SetElementHelper,
    },
    inmem::DefaultProvider,
    postprocess::{AsDeletionCheck, DeletionCheck, RemoveDeletedIdsAndCopy},
};
use crate::model::graph::provider::{DeterminantDiversityParams, determinant_diversity};

/// The number of neighbors whose distances are computed together during beam expansion.
const DISTANCE_BATCH_SIZE: usize = 4;

/// A type alias for the DefaultProvider with full-precision as the primary vector store.
pub type FullPrecisionProvider<T, Q = NoStore, D = NoDeletes, Ctx = DefaultContext> =
    DefaultProvider<FullPrecisionStore<T>, Q, D, Ctx>;

/// The default full-precision vector store.
pub type FullPrecisionStore<T> = FastMemoryVectorProviderAsync<T>;

/// A default full-precision vector store provider.
#[derive(Clone)]
pub struct CreateFullPrecision<T: VectorRepr> {
    dim: usize,
    prefetch_cache_line_level: Option<PrefetchCacheLineLevel>,
    _phantom: std::marker::PhantomData<T>,
}

impl<T> CreateFullPrecision<T>
where
    T: VectorRepr,
{
    /// Create a new full-precision vector store provider.
    pub fn new(dim: usize, prefetch_cache_line_level: Option<PrefetchCacheLineLevel>) -> Self {
        Self {
            dim,
            prefetch_cache_line_level,
            _phantom: std::marker::PhantomData,
        }
    }
}

impl<T> CreateVectorStore for CreateFullPrecision<T>
where
    T: VectorRepr,
{
    type Target = FullPrecisionStore<T>;
    fn create(
        self,
        max_points: usize,
        metric: Metric,
        prefetch_lookahead: Option<usize>,
    ) -> Self::Target {
        FullPrecisionStore::new(
            max_points,
            self.dim,
            metric,
            self.prefetch_cache_line_level,
            prefetch_lookahead,
        )
    }
}

////////////////
// SetElement //
////////////////

impl<T> SetElementHelper<T> for FullPrecisionStore<T>
where
    T: VectorRepr,
{
    /// Set the element at the given index.
    fn set_element(&self, id: &u32, element: &[T]) -> Result<(), ANNError> {
        unsafe { self.set_vector_sync(id.into_usize(), element) }
    }
}

///////////////////
// PruneAccessor //
///////////////////

pub struct PruneAccessor<'a, T>
where
    T: VectorRepr,
{
    store: &'a FastMemoryVectorProviderAsync<T>,
    neighbors: &'a SimpleNeighborProviderAsync,
    distance: <T as VectorRepr>::Distance,
}

impl<T> HasId for PruneAccessor<'_, T>
where
    T: VectorRepr,
{
    type Id = u32;
}

impl<T> glue::PruneAccessor for PruneAccessor<'_, T>
where
    T: VectorRepr,
{
    type ElementRef<'a> = &'a [T];

    type View<'a>
        = &'a Self
    where
        Self: 'a;

    type Distance<'a>
        = &'a <T as VectorRepr>::Distance
    where
        Self: 'a;

    type Neighbors<'a>
        = &'a SimpleNeighborProviderAsync
    where
        Self: 'a;

    async fn fill<Itr>(&mut self, _itr: Itr) -> ANNResult<(Self::View<'_>, Self::Distance<'_>)>
    where
        Itr: ExactSizeIterator<Item = Self::Id> + Clone + Send + Sync,
    {
        Ok((self, &self.distance))
    }

    fn neighbors(&mut self) -> impl BorrowMut<Self::Neighbors<'_>> + Send {
        self.neighbors
    }
}

// Pass-through view.
impl<T> workingset::View<u32> for &PruneAccessor<'_, T>
where
    T: VectorRepr,
{
    type ElementRef<'a> = &'a [T];
    type Element<'a>
        = &'a [T]
    where
        Self: 'a;

    fn get(&self, id: u32) -> Option<&[T]> {
        // SAFETY: This is unsound. We assume no concurrent writes to this slot, but
        // this invariant is not enforced. See `get_vector_sync` for details
        Some(unsafe { self.store.get_vector_sync(id.into_usize()) })
    }
}

//////////////////
// FullAccessor //
//////////////////

/// An accessor for retrieving full-precision vectors from the `DefaultProvider`.
///
/// This type implements [`glue::SearchAccessor`] for the [`DefaultProvider`], retrieving
/// vectors and computing full-precision distances.
pub struct FullAccessor<'a, T, Q, D, Ctx>
where
    T: VectorRepr,
{
    /// The host provider.
    provider: &'a FullPrecisionProvider<T, Q, D, Ctx>,

    query: &'a [T],

    /// The distance computer.
    computer: T::QueryDistance,

    /// Whether `computer` scores groups of [`DISTANCE_BATCH_SIZE`] vectors with a batched
    /// kernel.
    batched: bool,

    /// A buffer for resolving iterators given during bulk operations.
    ///
    /// The accessor reuses this allocation to amortize allocation cost over multiple bulk
    /// operations.
    id_buffer: AdjacencyList<u32>,
}

impl<'a, T, Q, D, Ctx> FullAccessor<'a, T, Q, D, Ctx>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly,
    Ctx: ExecutionContext,
{
    pub fn new(provider: &'a FullPrecisionProvider<T, Q, D, Ctx>, query: &'a [T]) -> Self {
        let computer = T::query_distance(query, provider.metric);
        Self {
            provider,
            query,
            batched: T::has_batched_query_distances(&computer),
            computer,
            id_buffer: AdjacencyList::new(),
        }
    }
}

impl<T, Q, D, Ctx> GetFullPrecision for FullAccessor<'_, T, Q, D, Ctx>
where
    T: VectorRepr,
{
    type Repr = T;
    fn as_full_precision(&self) -> &FullPrecisionStore<T> {
        &self.provider.base_vectors
    }
}

impl<T, Q, D, Ctx> HasId for FullAccessor<'_, T, Q, D, Ctx>
where
    T: VectorRepr,
{
    type Id = u32;
}

impl<T, Q, D, Ctx> glue::SearchAccessor for FullAccessor<'_, T, Q, D, Ctx>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly,
    Ctx: ExecutionContext,
{
    fn starting_points(&mut self) -> impl Future<Output = ANNResult<Vec<u32>>> {
        std::future::ready(self.provider.starting_points())
    }

    fn num_starting_points(&mut self) -> impl Future<Output = ANNResult<usize>> {
        std::future::ready(Ok(self.provider.num_start_points()))
    }

    fn start_point_distances<F>(
        &mut self,
        mut f: F,
    ) -> impl std::future::Future<Output = ANNResult<()>> + Send
    where
        F: FnMut(Self::Id, f32) + Send,
    {
        let mut f = move || -> ANNResult<()> {
            for i in self.provider.starting_points()? {
                // SAFETY: We're accepting the consequences of potential unsynchronized,
                // concurrent mutation.
                let distance = self.computer.evaluate_similarity(unsafe {
                    self.provider.base_vectors.get_vector_sync(i.into_usize())
                });

                f(i, distance);
            }
            Ok(())
        };

        std::future::ready(f())
    }

    fn expand_beam<Itr, P, F>(
        &mut self,
        ids: Itr,
        mut pred: P,
        mut on_neighbors: F,
    ) -> impl std::future::Future<Output = ANNResult<()>> + Send
    where
        Itr: Iterator<Item = Self::Id> + Send,
        P: glue::HybridPredicate<Self::Id> + Send + Sync,
        F: FnMut(Self::Id, f32) + Send,
    {
        let f = move || -> ANNResult<()> {
            let id_buffer = &mut self.id_buffer;
            for n in ids {
                self.provider
                    .neighbor_provider
                    .get_neighbors_sync(n.into_usize(), id_buffer)?;

                id_buffer.retain(|i| pred.eval_mut(i));
                let len = id_buffer.len();
                let lookahead = self.provider.base_vectors.prefetch_lookahead();

                // Prefetch the first few vectors.
                for id in id_buffer.iter().take(lookahead) {
                    self.provider.base_vectors.prefetch_hint(id.into_usize());
                }

                // Score full groups with the batched kernel. Everything else uses the
                // per-neighbor loop below.
                let groups = if self.batched {
                    id_buffer.as_chunks::<DISTANCE_BATCH_SIZE>().0
                } else {
                    &[]
                };
                for (group, ids) in groups.iter().enumerate() {
                    for i in group * DISTANCE_BATCH_SIZE..(group + 1) * DISTANCE_BATCH_SIZE {
                        // Prefetch `lookahead` iterations ahead as long as it is safe.
                        if lookahead > 0 && i + lookahead < len {
                            self.provider
                                .base_vectors
                                .prefetch_hint(id_buffer[i + lookahead].into_usize());
                        }
                    }

                    let vectors = ids.map(|id| {
                        // SAFETY: We're accepting the consequences of potential unsynchronized,
                        // concurrent mutation.
                        unsafe { self.provider.base_vectors.get_vector_sync(id.into_usize()) }
                    });
                    let mut distances = [0.0; DISTANCE_BATCH_SIZE];
                    T::query_distances(&self.computer, &vectors, &mut distances);
                    for (id, distance) in ids.iter().zip(distances) {
                        on_neighbors(*id, distance);
                    }
                }

                let start = groups.len() * DISTANCE_BATCH_SIZE;
                for (i, id) in id_buffer.iter().enumerate().skip(start) {
                    // Prefetch `lookahead` iterations ahead as long as it is safe.
                    if lookahead > 0 && i + lookahead < len {
                        self.provider
                            .base_vectors
                            .prefetch_hint(id_buffer[i + lookahead].into_usize());
                    }

                    // Invoke the passed closure on the full-precision vector.
                    //
                    // SAFETY: We're accepting the consequences of potential unsynchronized,
                    // concurrent mutation.
                    let v = unsafe { self.provider.base_vectors.get_vector_sync(id.into_usize()) };
                    let distance = self.computer.evaluate_similarity(v);
                    on_neighbors(*id, distance);
                }
            }
            Ok(())
        };

        std::future::ready(f())
    }
}

//-------------------//
// In-mem Extensions //
//-------------------//

impl<'a, T, Q, D, Ctx> AsDeletionCheck for FullAccessor<'a, T, Q, D, Ctx>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly + DeletionCheck,
    Ctx: ExecutionContext,
{
    type Checker = D;
    fn as_deletion_check(&self) -> &D {
        &self.provider.deleted
    }
}

//////////////////
// Post Process //
//////////////////

pub trait GetFullPrecision {
    type Repr: VectorRepr;
    fn as_full_precision(&self) -> &FastMemoryVectorProviderAsync<Self::Repr>;
}

pub trait GetQuery<T> {
    fn get_query(&self) -> &[T];
}

impl<T, Q, D, Ctx> GetQuery<T> for FullAccessor<'_, T, Q, D, Ctx>
where
    T: VectorRepr,
{
    fn get_query(&self) -> &[T] {
        self.query
    }
}

/// A [`glue::SearchPostProcess`] implementation that:
///
/// 1. Filters out deleted ids from being returned.
/// 2. Reranks a candidate stream using full-precision distances.
/// 3. Copies back the results to the output buffer.
#[derive(Debug, Default, Clone, Copy)]
pub struct Rerank<T>(PhantomData<T>);

impl<A, T> glue::SearchPostProcess<A> for Rerank<T>
where
    T: VectorRepr,
    A: HasId<Id = u32> + GetQuery<T> + GetFullPrecision<Repr = T> + AsDeletionCheck,
{
    type Error = Panics;

    fn post_process<I, B>(
        &self,
        accessor: &mut A,
        candidates: I,
        output: &mut B,
    ) -> impl Future<Output = Result<usize, Self::Error>> + Send
    where
        I: Iterator<Item = Neighbor<u32>>,
        B: SearchOutputBuffer<u32> + ?Sized,
    {
        let full = accessor.as_full_precision();
        let checker = accessor.as_deletion_check();
        let query = accessor.get_query();
        let f = full.distance();

        // Filter before computing the full precision distances.
        let mut reranked: Vec<_> = candidates
            .filter_map(|n| {
                if checker.deletion_check(*n.id()) {
                    None
                } else {
                    Some(Neighbor::new(
                        *n.id(),
                        f.evaluate_similarity(query, unsafe {
                            full.get_vector_sync(n.id().into_usize())
                        }),
                    ))
                }
            })
            .collect();

        // Sort the full precision distances.
        reranked.sort_unstable_by(neighbor::ord::fast_distance);

        // Store the reranked results.
        std::future::ready(Ok(output.extend(reranked)))
    }
}

/// A [`glue::SearchPostProcess`] implementation that reranks a full-precision candidate stream using the
/// Determinant-Diversity algorithm, reordering results to promote geometric diversity
/// while preserving relevance to the query.
#[derive(Debug, Clone, Copy)]
pub struct DeterminantDiversity {
    params: DeterminantDiversityParams,
}

impl DeterminantDiversity {
    /// Construct a new [`DeterminantDiversity`] post-processor with the given parameters.
    pub const fn new(params: DeterminantDiversityParams) -> Self {
        Self { params }
    }
}

impl<A> glue::SearchPostProcess<A, A::Id> for DeterminantDiversity
where
    A: HasId<Id = u32> + GetQuery<f32> + GetFullPrecision<Repr = f32> + Send + Sync,
{
    type Error = ANNError;

    fn post_process<I, B>(
        &self,
        accessor: &mut A,
        candidates: I,
        output: &mut B,
    ) -> impl Future<Output = Result<usize, Self::Error>> + Send
    where
        I: Iterator<Item = Neighbor<A::Id>> + Send,
        B: SearchOutputBuffer<A::Id> + Send + ?Sized,
    {
        let query = accessor.get_query();
        let candidates: Vec<Neighbor<A::Id>> = candidates.collect();
        let candidate_count = candidates.len();
        let store: &FullPrecisionStore<f32> = accessor.as_full_precision();
        let mut vectors =
            match rowmajor::Owned::try_from_element(candidate_count, query.len(), 0.0f32) {
                Ok(vectors) => vectors,
                Err(error) => return std::future::ready(Err(error.into())),
            };
        let mut ids = Vec::with_capacity(candidate_count);
        let mut distances = Vec::with_capacity(candidate_count);

        for (i, candidate) in candidates.into_iter().enumerate() {
            // SAFETY: We accept potential unsynchronized concurrent mutation, matching the
            // pattern used by `Rerank` above.
            let vector = unsafe { store.get_vector_sync(candidate.id().into_usize()) };
            ids.push(*candidate.id());
            distances.push(*candidate.distance());
            vectors.row_mut(i).copy_from_slice(vector);
        }

        let indices = match determinant_diversity(
            vectors.as_view_mut(),
            &distances,
            query,
            candidate_count,
            &self.params,
        ) {
            Ok(indices) => indices,
            Err(error) => return std::future::ready(Err(error.into())),
        };

        let reranked = indices
            .into_iter()
            .map(|idx| Neighbor::new(ids[idx], distances[idx]));

        std::future::ready(Ok(output.extend(reranked)))
    }
}

////////////////
// Strategies //
////////////////

/// Perform a search entirely in the full-precision space.
impl<'a, T, Q, D, Ctx> SearchStrategy<'a, FullPrecisionProvider<T, Q, D, Ctx>, &'a [T]>
    for FullPrecision
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly + DeletionCheck,
    Ctx: ExecutionContext,
{
    type SearchAccessor = FullAccessor<'a, T, Q, D, Ctx>;
    type SearchAccessorError = Panics;

    fn search_accessor(
        &'a self,
        provider: &'a FullPrecisionProvider<T, Q, D, Ctx>,
        _context: &'a Ctx,
        query: &'a [T],
    ) -> Result<Self::SearchAccessor, Self::SearchAccessorError> {
        Ok(FullAccessor::new(provider, query))
    }
}

impl<T, Q, D, Ctx> DefaultPostProcessor<u32> for FullAccessor<'_, T, Q, D, Ctx>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly + DeletionCheck,
    Ctx: ExecutionContext,
{
    default_post_processor!(glue::Pipeline<glue::FilterStartPoints, RemoveDeletedIdsAndCopy>);
}

// Pruning
impl<T, Q, D, Ctx> PruneStrategy<FullPrecisionProvider<T, Q, D, Ctx>> for FullPrecision
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly,
    Ctx: ExecutionContext,
{
    type PruneAccessor<'a> = PruneAccessor<'a, T>;
    type PruneAccessorError = diskann::error::Infallible;

    fn prune_accessor<'a>(
        &'a self,
        provider: &'a FullPrecisionProvider<T, Q, D, Ctx>,
        _context: &'a Ctx,
        _capacity: usize,
    ) -> Result<Self::PruneAccessor<'a>, Self::PruneAccessorError> {
        let accessor = PruneAccessor {
            store: &provider.base_vectors,
            neighbors: provider.neighbors(),
            distance: T::distance(provider.metric, Some(provider.base_vectors.dim())),
        };
        Ok(accessor)
    }
}

impl<'a, T, Q, D, Ctx> InsertStrategy<'a, FullPrecisionProvider<T, Q, D, Ctx>, &'a [T]>
    for FullPrecision
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly + DeletionCheck,
    Ctx: ExecutionContext,
{
    type SearchAccessor = FullAccessor<'a, T, Q, D, Ctx>;
    type SearchAccessorError = Panics;

    type PruneStrategy = Self;

    fn insert_search_accessor(
        &'a self,
        provider: &'a FullPrecisionProvider<T, Q, D, Ctx>,
        context: &'a Ctx,
        query: &'a [T],
    ) -> Result<Self::SearchAccessor, Self::SearchAccessorError> {
        self.search_accessor(provider, context, query)
    }

    fn prune_strategy(&self) -> Self::PruneStrategy {
        *self
    }
}

impl<T, Q, D, Ctx, B> MultiInsertStrategy<FullPrecisionProvider<T, Q, D, Ctx>, B> for FullPrecision
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly + DeletionCheck,
    Ctx: ExecutionContext,
    B: glue::Batch,
    Self: for<'a> InsertStrategy<
            'a,
            FullPrecisionProvider<T, Q, D, Ctx>,
            B::Element<'a>,
            PruneStrategy = Self,
        >,
{
    type Seed = ();
    type FinishError = diskann::error::Infallible;
    type PruneStrategy = Self;
    type InsertStrategy = Self;

    fn insert_strategy(&self) -> Self::InsertStrategy {
        *self
    }

    fn finish<Itr>(
        &self,
        _provider: &FullPrecisionProvider<T, Q, D, Ctx>,
        _ctx: &Ctx,
        _batch: &std::sync::Arc<B>,
        _ids: Itr,
    ) -> impl std::future::Future<Output = Result<Self::Seed, Self::FinishError>> + Send
    where
        Itr: ExactSizeIterator<Item = u32> + Send,
    {
        std::future::ready(Ok(()))
    }

    fn seeded_prune_accessor<'a>(
        &'a self,
        provider: &'a FullPrecisionProvider<T, Q, D, Ctx>,
        context: &'a Ctx,
        _seed: &'a (),
        capacity: usize,
    ) -> ANNResult<PruneAccessor<'a, T>> {
        self.prune_accessor(provider, context, capacity)
            .into_ann_result()
    }
}

// Inplace Delete //
impl<T, Q, D, Ctx> InplaceDeleteStrategy<FullPrecisionProvider<T, Q, D, Ctx>> for FullPrecision
where
    T: VectorRepr,
    Q: AsyncFriendly,
    D: AsyncFriendly + DeletionCheck,
    Ctx: ExecutionContext,
{
    type DeleteElementError = Panics;
    type DeleteElement<'a> = &'a [T];
    type DeleteElementGuard = Box<[T]>;
    type PruneStrategy = Self;
    type DeleteSearchAccessor<'a> = FullAccessor<'a, T, Q, D, Ctx>;
    type SearchPostProcessor = RemoveDeletedIdsAndCopy;
    type SearchStrategy = Self;
    fn search_strategy(&self) -> Self::SearchStrategy {
        *self
    }

    fn prune_strategy(&self) -> Self::PruneStrategy {
        Self
    }

    fn search_post_processor(&self) -> Self::SearchPostProcessor {
        RemoveDeletedIdsAndCopy
    }

    async fn get_delete_element<'a>(
        &'a self,
        provider: &'a FullPrecisionProvider<T, Q, D, Ctx>,
        _context: &'a Ctx,
        id: u32,
    ) -> Result<Self::DeleteElementGuard, Self::DeleteElementError> {
        Ok(unsafe { provider.base_vectors.get_vector_sync(id.into_usize()) }.into())
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;
    use diskann::graph::glue::{NotInMut, SearchAccessor};
    use half::f16;

    use super::*;
    use crate::model::graph::provider::async_::inmem::DefaultProviderParameters;

    const METRICS: [Metric; 4] = [
        Metric::L2,
        Metric::InnerProduct,
        Metric::Cosine,
        Metric::CosineNormalized,
    ];

    fn new_provider<T: VectorRepr>(
        max_points: usize,
        dim: usize,
        metric: Metric,
        max_degree: u32,
    ) -> FullPrecisionProvider<T> {
        DefaultProvider::new_empty(
            DefaultProviderParameters::simple(max_points, dim, metric, max_degree),
            CreateFullPrecision::new(dim, None),
            NoStore,
            NoDeletes,
        )
        .unwrap()
    }

    fn set_vector<T: VectorRepr>(provider: &FullPrecisionProvider<T>, id: usize, vector: &[T]) {
        // SAFETY: The provider is not accessed concurrently in these tests.
        unsafe { provider.base_vectors.set_vector_sync(id, vector).unwrap() };
    }

    async fn expand<T: VectorRepr>(
        provider: &FullPrecisionProvider<T>,
        query: &[T],
        ids: &[u32],
    ) -> Vec<(u32, f32)> {
        let mut visited = Default::default();
        let mut output = Vec::new();
        let mut accessor = FullAccessor::new(provider, query);
        accessor
            .expand_beam(
                ids.iter().copied(),
                NotInMut::new(&mut visited),
                |id, distance| output.push((id, distance)),
            )
            .await
            .unwrap();
        output
    }

    #[tokio::test]
    async fn expand_beam_preserves_order_and_visited_semantics_across_batches() {
        let provider = new_provider::<f32>(128, 2, Metric::L2, 128);
        for id in 0..provider.total_points() {
            set_vector(&provider, id, &[id as f32, 0.0]);
        }

        let first_neighbors: Vec<_> = (1..=128).collect();
        provider
            .neighbor_provider
            .set_neighbors_sync(0, &first_neighbors)
            .unwrap();
        provider
            .neighbor_provider
            .set_neighbors_sync(1, &[128, 1, 0])
            .unwrap();

        let output = expand(&provider, &[0.0, 0.0], &[0, 1]).await;

        let expected_ids: Vec<_> = (1..=128).chain([0]).collect();
        assert_eq!(
            output.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            expected_ids
        );
        for (id, distance) in output {
            assert_eq!(distance, (id as f32).powi(2));
        }
    }

    /// Check that every metric uses the batched path for `T` exactly when `batched` is set and
    /// matches the per-vector distances, where `element(id, j)` is the `j`-th element of
    /// vector `id`.
    async fn check_expand_distances<T: VectorRepr>(element: fn(usize, usize) -> T, batched: bool) {
        const DIM: usize = 37;
        for metric in METRICS {
            let provider = new_provider::<T>(16, DIM, metric, 16);
            for id in 0..provider.total_points() {
                let vector: Vec<T> = (0..DIM).map(|j| element(id, j)).collect();
                set_vector(&provider, id, &vector);
            }
            // Ten neighbors exercise two full batches and a partial one; the second expansion
            // revisits already visited ids.
            provider
                .neighbor_provider
                .set_neighbors_sync(0, &[3, 1, 4, 15, 9, 2, 6, 5, 16, 8])
                .unwrap();
            provider
                .neighbor_provider
                .set_neighbors_sync(1, &[9, 7, 3, 11])
                .unwrap();

            let query: Vec<T> = (0..DIM).map(|j| element(42, j)).collect();
            assert_eq!(
                FullAccessor::new(&provider, &query).batched,
                batched,
                "{metric:?}"
            );

            let output = expand(&provider, &query, &[0, 1]).await;

            let expected_ids = [3, 1, 4, 15, 9, 2, 6, 5, 16, 8, 7, 11];
            assert_eq!(
                output.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
                expected_ids,
                "{metric:?}"
            );

            let scalar = T::query_distance(&query, metric);
            for (id, distance) in output {
                // SAFETY: The provider is not accessed concurrently in these tests.
                let vector = unsafe { provider.base_vectors.get_vector_sync(id.into_usize()) };
                let expected = scalar.evaluate_similarity(vector);
                assert_relative_eq!(distance, expected, epsilon = 1e-5, max_relative = 1e-5);
            }
        }
    }

    /// A deterministic value in `0..23`.
    fn pattern(id: usize, j: usize) -> usize {
        (id * 31 + j * 17) % 23
    }

    fn float_element(id: usize, j: usize) -> f32 {
        pattern(id, j) as f32 / 23.0 - 0.5
    }

    #[tokio::test]
    async fn expand_beam_batches_f32() {
        check_expand_distances::<f32>(float_element, true).await;
    }

    #[tokio::test]
    async fn expand_beam_batches_f16() {
        check_expand_distances::<f16>(|id, j| f16::from_f32(float_element(id, j)), true).await;
    }

    #[tokio::test]
    async fn expand_beam_does_not_batch_u8() {
        check_expand_distances::<u8>(|id, j| (pattern(id, j) * 11) as u8, false).await;
    }

    #[tokio::test]
    async fn expand_beam_does_not_batch_i8() {
        check_expand_distances::<i8>(|id, j| (pattern(id, j) as i8 - 11) * 11, false).await;
    }
}
