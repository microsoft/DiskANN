/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{
    collections::HashMap,
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize},
    },
    time::Instant,
};

use crate::data_model::GraphDataType;
use diskann::{
    ANNError, ANNResult, HasId,
    error::IntoANNResult,
    flat::{DistancesUnordered, SearchStats as FlatSearchStats, knn_search as flat_knn_search},
    graph::{
        self,
        ext::labeled::{self, QueryLabelProvider},
        glue::{self, DefaultPostProcessor, SearchPostProcess},
        search::{
            Knn,
            filtered::{AdaptiveL, InlineFilterSearch},
        },
        search_output_buffer::{self, BufferState, IdDistanceAssociatedData},
    },
    neighbor::{self, Neighbor, NeighborPriorityQueue},
    utils::{IntoUsize, VectorRepr},
};
use diskann_providers::storage::StorageReadProvider;
use diskann_providers::{
    model::{
        compute_pq_distance,
        graph::provider::{DeterminantDiversityParams, determinant_diversity},
    },
    storage::{LoadWith, get_compressed_pq_file, get_disk_index_file, get_pq_pivot_file},
};
use diskann_utils::{
    future::SendFuture,
    object_pool::{ObjectPool, PoolOption, TryAsPooled},
    views::rowmajor::{self, Matrix, MatrixMut},
};

use crate::search::pq::{PQData, PQScratch};
use diskann_vector::{DistanceFunction, distance::Metric};
use tracing::debug;

use crate::{
    data_model::{CachingStrategy, GraphHeader},
    error::{ErrorKind, diskann_error},
    search::{
        provider::{
            aligned_file_reader::AlignedFileReaderFactory,
            disk_vertex_provider_factory::DiskVertexProviderFactory,
        },
        search_mode::SearchMode,
        traits::{SubmitOutcome, VertexProvider, VertexProviderFactory},
    },
    storage::{api::AsyncDiskLoadContext, disk_index_reader::DiskIndexReader},
    utils::QueryStatistics,
};

///////////////////
// Disk Provider //
///////////////////

/// The DiskProvider is a data provider that loads data from disk using the disk readers
/// The data format for disk is different from that of the in-memory providers.
/// The disk format stores both the vectors and the adjacency list next to each other for
/// better locality for quicker access.
pub struct DiskProvider<Data>
where
    Data: GraphDataType<VectorIdType = u32>,
{
    /// Holds the graph header information that contains metadata about disk-index file.
    graph_header: GraphHeader,

    // Full precision distance comparer used in post_process to reorder results.
    distance_comparer: <Data::VectorDataType as VectorRepr>::Distance,

    /// The PQ data used for quantization.
    pq_data: Arc<PQData>,

    /// The number of points in the graph.
    num_points: usize,

    /// Metric used for distance computation.
    metric: Metric,

    /// The number of IO operations that can be done in parallel.
    search_io_limit: usize,
}

impl<Data> LoadWith<AsyncDiskLoadContext> for DiskProvider<Data>
where
    Data: GraphDataType<VectorIdType = u32>,
{
    type Error = ANNError;

    async fn load_with<P>(provider: &P, ctx: &AsyncDiskLoadContext) -> ANNResult<Self>
    where
        P: StorageReadProvider,
    {
        debug!(
            "DiskProvider::load_with() called with file: {:?}",
            get_disk_index_file(ctx.quant_load_context.metadata.prefix())
        );

        let graph_header = {
            let caching_strategy = if ctx.num_nodes_to_cache > 0 {
                CachingStrategy::StaticCacheWithBfsNodes(ctx.num_nodes_to_cache)
            } else {
                CachingStrategy::None
            };

            let vertex_provider_factory =
                DiskVertexProviderFactory::<Data, AlignedFileReaderFactory>::from_disk_index_path(
                    get_disk_index_file(ctx.quant_load_context.metadata.prefix()),
                    caching_strategy,
                )?;
            VertexProviderFactory::get_header(&vertex_provider_factory)?
        };

        let metric = ctx.quant_load_context.metric;
        let num_points = ctx.num_points;

        let index_path_prefix = ctx.quant_load_context.metadata.prefix();
        let index_reader = DiskIndexReader::new(
            get_pq_pivot_file(index_path_prefix),
            get_compressed_pq_file(index_path_prefix),
            provider,
        )?;

        Self::new(
            &index_reader,
            graph_header,
            metric,
            num_points,
            ctx.search_io_limit,
        )
    }
}

impl<Data> DiskProvider<Data>
where
    Data: GraphDataType<VectorIdType = u32>,
{
    fn new(
        disk_index_reader: &DiskIndexReader,
        graph_header: GraphHeader,
        metric: Metric,
        num_points: usize,
        search_io_limit: usize,
    ) -> ANNResult<Self> {
        let distance_comparer =
            Data::VectorDataType::distance(metric, Some(graph_header.metadata().dims));

        let pq_data = disk_index_reader.get_pq_data();

        Ok(Self {
            graph_header,
            distance_comparer,
            pq_data,
            num_points,
            metric,
            search_io_limit,
        })
    }
}

/// The search strategy for the disk provider. This is used to create the search accessor
/// for use in search in quant space and post_process function to reorder with full precision vectors.
///
/// # Why vertex_provider_factory and scratch_pool are here instead of DiskProvider
///
/// The DataProvider trait requires 'static bounds for multi-threaded async contexts,
/// but vertex_provider_factory may have non-'static lifetime bounds (e.g., borrowing
/// from local data structures). Moving these components to the search strategy allows
/// DiskProvider to satisfy 'static constraints while enabling flexible per-search
/// resource management.
/// Borrowed predicate used internally by the disk search pipeline.
/// Spelled out here to keep the field/parameter signatures under
/// `clippy::type_complexity`'s default threshold.
type IdFilter<'a> = &'a (dyn Fn(&u32) -> bool + Send + Sync);

/// Encodes whether to accept all candidates at rerank time or apply a
/// specific predicate. Used by `RerankAndFilter` and
/// `DeterminantDiversityAndFilter` instead of `Option<IdFilter>`
/// so call sites are self-documenting without relying on comments to
/// explain what `None` means.
#[derive(Clone, Copy)]
pub enum PostprocessStrategy<'a> {
    /// Accept every candidate — no predicate is called. Used by `FlatScan`
    /// (filtered at scan time) and `InlineFilter` (filtered at visit time).
    AcceptAll,
    /// Apply the given predicate; non-matching candidates are dropped.
    Apply(IdFilter<'a>),
}

pub struct DiskSearchStrategy<'a, Data, ProviderFactory>
where
    Data: GraphDataType<VectorIdType = u32>,
    ProviderFactory: VertexProviderFactory<Data>,
{
    // Borrowed from `search_internal` so the strategy can be passed by value
    io_tracker: &'a IOTracker,
    cache_indexed_vectors: bool,
    /// Consumed only by `default_post_processor()` → `RerankAndFilter`.
    /// `FlatScan` and `InlineFilter` filter earlier in their pipelines and
    /// pass `AcceptAll` here to avoid a redundant second pass.
    postprocess_filter: PostprocessStrategy<'a>,

    /// The vertex provider factory is used to create the vertex provider for each search instance.
    vertex_provider_factory: &'a ProviderFactory,

    /// Scratch pool for disk search operations that need allocations.
    scratch_pool: &'a Arc<ObjectPool<DiskSearchScratch<Data, ProviderFactory::VertexProviderType>>>,
}

// Struct to track IO. This is used by single thread, but needs to be Atomic as the Strategy has "Send" trait bound.
// There should be minimal to no overhead compared to using a raw reference.
struct IOTracker {
    io_time_us: AtomicU64,
    preprocess_time_us: AtomicU64,
    io_count: AtomicUsize,
}

impl Default for IOTracker {
    fn default() -> Self {
        Self {
            io_time_us: AtomicU64::new(0),
            preprocess_time_us: AtomicU64::new(0),
            io_count: AtomicUsize::new(0),
        }
    }
}

impl IOTracker {
    fn add_time(category: &AtomicU64, time: u64) {
        category.fetch_add(time, std::sync::atomic::Ordering::Relaxed);
    }

    fn time(category: &AtomicU64) -> u64 {
        category.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn add_io_count(&self, count: usize) {
        self.io_count
            .fetch_add(count, std::sync::atomic::Ordering::Relaxed);
    }

    fn io_count(&self) -> usize {
        self.io_count.load(std::sync::atomic::Ordering::Relaxed)
    }
}

#[derive(Clone, Copy)]
pub struct RerankAndFilter<'a> {
    filter: PostprocessStrategy<'a>,
}

#[derive(Clone, Copy)]
pub struct DeterminantDiversityAndFilter<'a> {
    filter: PostprocessStrategy<'a>,
    params: DeterminantDiversityParams,
}

/// Internal dispatch wrapper used by `search_internal`'s `DiverseGraph` arm
/// to feed `DiskANNIndex::search_with`. Hidden behind `SearchMode` from the
/// public API.
#[derive(Clone, Copy)]
pub enum DiskSearchPostProcessor<'a> {
    RerankAndFilter(RerankAndFilter<'a>),
    DeterminantDiversity(DeterminantDiversityAndFilter<'a>),
}

impl<'a> RerankAndFilter<'a> {
    pub fn new(filter: PostprocessStrategy<'a>) -> Self {
        Self { filter }
    }
}

impl<'a> DeterminantDiversityAndFilter<'a> {
    pub fn new(filter: PostprocessStrategy<'a>, params: DeterminantDiversityParams) -> Self {
        Self { filter, params }
    }
}

type IndexedVector<VectorData> = Option<Box<[VectorData]>>;
type DistanceCacheEntry<AssociatedData, VectorData> =
    (f32, AssociatedData, IndexedVector<VectorData>);
type IndexedVectorOutput<'a, VectorData> = Option<&'a mut [IndexedVector<VectorData>]>;
type SearchPayload<AssociatedData, VectorData> = (u32, AssociatedData, IndexedVector<VectorData>);

struct SearchOutput<'a, A, V> {
    output: IdDistanceAssociatedData<'a, u32, A>,
    indexed_vectors: IndexedVectorOutput<'a, V>,
}

impl<'a, A, V> SearchOutput<'a, A, V> {
    fn new(
        ids: &'a mut [u32],
        distances: &'a mut [f32],
        associated_data: &'a mut [A],
        indexed_vectors: IndexedVectorOutput<'a, V>,
    ) -> ANNResult<Self> {
        if indexed_vectors
            .as_ref()
            .is_some_and(|vectors| ids.len() != vectors.len())
        {
            return Err(diskann_error!(
                ErrorKind::IndexError,
                "ids and indexed_vectors must have the same length",
            ));
        }
        Ok(Self {
            output: IdDistanceAssociatedData::new(ids, distances, associated_data),
            indexed_vectors,
        })
    }
}

impl<A: Clone + Send, V> search_output_buffer::SearchOutputBuffer<SearchPayload<A, V>>
    for SearchOutput<'_, A, V>
{
    fn size_hint(&self) -> Option<usize> {
        search_output_buffer::SearchOutputBuffer::size_hint(&self.output)
    }

    fn push(&mut self, neighbor: Neighbor<SearchPayload<A, V>>) -> BufferState {
        let position = self.current_len();
        if position == self.output.capacity() {
            return BufferState::Full;
        }

        let ((id, data, vector), distance) = neighbor.as_tuple();
        let state = search_output_buffer::SearchOutputBuffer::push(
            &mut self.output,
            Neighbor::new((id, data), distance),
        );
        if let Some(vectors) = &mut self.indexed_vectors {
            vectors[position] = vector;
        }
        state
    }

    fn current_len(&self) -> usize {
        search_output_buffer::SearchOutputBuffer::current_len(&self.output)
    }

    fn extend<Iter>(&mut self, iter: Iter) -> usize
    where
        Iter: IntoIterator<Item = Neighbor<SearchPayload<A, V>>>,
    {
        let start = self.current_len();
        for neighbor in iter {
            if self.push(neighbor).is_full() {
                break;
            }
        }
        self.current_len() - start
    }
}

fn extend_output<Data, VP, B, I>(
    accessor: &mut DiskAccessor<'_, Data, VP>,
    reranked: I,
    output: &mut B,
) -> ANNResult<usize>
where
    Data: GraphDataType<VectorIdType = u32>,
    VP: VertexProvider<Data>,
    I: IntoIterator<Item = Neighbor<(u32, Data::AssociatedDataType)>>,
    B: search_output_buffer::SearchOutputBuffer<
            SearchPayload<Data::AssociatedDataType, Data::VectorDataType>,
        > + Send
        + ?Sized,
{
    if !accessor.cache_indexed_vectors {
        return Ok(output.extend(reranked.into_iter().map(|candidate| {
            let ((id, data), distance) = candidate.as_tuple();
            Neighbor::new((id, data, None), distance)
        })));
    }

    let mut count = 0;
    for candidate in reranked {
        if output.size_hint() == Some(0) {
            break;
        }
        let ((id, data), distance) = candidate.as_tuple();
        let vector = match accessor
            .scratch
            .distance_cache
            .remove(&id)
            .and_then(|(_, _, vector)| vector)
        {
            Some(vector) => vector,
            None => Box::from(accessor.scratch.vertex_provider.get_vector(&id)?),
        };
        count += 1;
        if output
            .push(Neighbor::new((id, data, Some(vector)), distance))
            .is_full()
        {
            break;
        }
    }
    Ok(count)
}

impl<Data, VP>
    SearchPostProcess<
        DiskAccessor<'_, Data, VP>,
        SearchPayload<Data::AssociatedDataType, Data::VectorDataType>,
    > for RerankAndFilter<'_>
where
    Data: GraphDataType<VectorIdType = u32>,
    VP: VertexProvider<Data>,
{
    type Error = ANNError;
    async fn post_process<I, B>(
        &self,
        accessor: &mut DiskAccessor<'_, Data, VP>,
        candidates: I,
        output: &mut B,
    ) -> Result<usize, Self::Error>
    where
        I: Iterator<Item = Neighbor<u32>> + Send,
        B: search_output_buffer::SearchOutputBuffer<
                SearchPayload<Data::AssociatedDataType, Data::VectorDataType>,
            > + Send
            + ?Sized,
    {
        let provider = accessor.provider;

        let mut uncached_ids = Vec::new();
        let mut reranked: Vec<_> = {
            let mut process = |n: u32| {
                if let Some(entry) = accessor.scratch.distance_cache.get(&n) {
                    Some(Neighbor::new((n, entry.1), entry.0))
                } else {
                    uncached_ids.push(n);
                    None
                }
            };
            match self.filter {
                PostprocessStrategy::AcceptAll => candidates
                    .map(|n| *n.id())
                    .filter_map(&mut process)
                    .collect(),
                PostprocessStrategy::Apply(f) => candidates
                    .map(|n| *n.id())
                    .filter(|id| f(id))
                    .filter_map(&mut process)
                    .collect(),
            }
        };
        if !uncached_ids.is_empty() {
            ensure_vertex_loaded(&mut accessor.scratch.vertex_provider, &uncached_ids)?;
            for n in &uncached_ids {
                let v = accessor.scratch.vertex_provider.get_vector(n)?;
                let d = provider
                    .distance_comparer
                    .evaluate_similarity(accessor.query, v);
                let a = accessor.scratch.vertex_provider.get_associated_data(n)?;
                reranked.push(Neighbor::new((*n, *a), d));
            }
        }

        // Sort the full precision distances.
        reranked.sort_unstable_by(neighbor::ord::fast_distance);

        // Store the reranked results.
        extend_output(accessor, reranked, output)
    }
}

impl<Data, VP>
    SearchPostProcess<
        DiskAccessor<'_, Data, VP>,
        SearchPayload<Data::AssociatedDataType, Data::VectorDataType>,
    > for DeterminantDiversityAndFilter<'_>
where
    Data: GraphDataType<VectorIdType = u32>,
    VP: VertexProvider<Data>,
{
    type Error = ANNError;
    async fn post_process<I, B>(
        &self,
        accessor: &mut DiskAccessor<'_, Data, VP>,
        candidates: I,
        output: &mut B,
    ) -> Result<usize, Self::Error>
    where
        I: Iterator<Item = Neighbor<u32>> + Send,
        B: search_output_buffer::SearchOutputBuffer<
                SearchPayload<Data::AssociatedDataType, Data::VectorDataType>,
            > + Send
            + ?Sized,
    {
        let provider = accessor.provider;
        let query_f32 = Data::VectorDataType::as_f32(accessor.query).map_err(Into::into)?;

        let candidate_ids: Vec<u32> = match self.filter {
            PostprocessStrategy::AcceptAll => candidates.map(|candidate| *candidate.id()).collect(),
            PostprocessStrategy::Apply(f) => candidates
                .map(|candidate| *candidate.id())
                .filter(|id| f(id))
                .collect(),
        };

        if candidate_ids.is_empty() {
            return Ok(0);
        }

        ensure_vertex_loaded(&mut accessor.scratch.vertex_provider, &candidate_ids)?;

        let mut candidate_vectors =
            rowmajor::Owned::try_from_element(candidate_ids.len(), query_f32.len(), 0.0)?;
        let mut candidate_distances = Vec::with_capacity(candidate_ids.len());
        let mut associated_data = Vec::with_capacity(candidate_ids.len());

        for (row_idx, id) in candidate_ids.iter().enumerate() {
            let vector = accessor.scratch.vertex_provider.get_vector(id)?;
            let distance = provider
                .distance_comparer
                .evaluate_similarity(accessor.query, vector);
            let vector_f32 = Data::VectorDataType::as_f32(vector).map_err(Into::into)?;
            let data = accessor.scratch.vertex_provider.get_associated_data(id)?;

            candidate_vectors
                .row_mut(row_idx)
                .copy_from_slice(&vector_f32);
            candidate_distances.push(distance);
            associated_data.push(*data);
        }

        let reranked = determinant_diversity(
            candidate_vectors.as_view_mut(),
            &candidate_distances,
            &query_f32,
            usize::MAX,
            &self.params,
        )?;

        extend_output(
            accessor,
            reranked.into_iter().map(|idx| {
                let id = candidate_ids[idx];
                let distance = candidate_distances[idx];
                Neighbor::new((id, associated_data[idx]), distance)
            }),
            output,
        )
    }
}

impl<Data, VP>
    SearchPostProcess<
        DiskAccessor<'_, Data, VP>,
        SearchPayload<Data::AssociatedDataType, Data::VectorDataType>,
    > for DiskSearchPostProcessor<'_>
where
    Data: GraphDataType<VectorIdType = u32>,
    VP: VertexProvider<Data>,
{
    type Error = ANNError;
    async fn post_process<I, B>(
        &self,
        accessor: &mut DiskAccessor<'_, Data, VP>,
        candidates: I,
        output: &mut B,
    ) -> Result<usize, Self::Error>
    where
        I: Iterator<Item = Neighbor<u32>> + Send,
        B: search_output_buffer::SearchOutputBuffer<
                SearchPayload<Data::AssociatedDataType, Data::VectorDataType>,
            > + Send
            + ?Sized,
    {
        match self {
            DiskSearchPostProcessor::RerankAndFilter(pp) => {
                pp.post_process(accessor, candidates, output).await
            }
            DiskSearchPostProcessor::DeterminantDiversity(pp) => {
                pp.post_process(accessor, candidates, output).await
            }
        }
    }
}

impl<'this, Data, VP>
    DefaultPostProcessor<SearchPayload<Data::AssociatedDataType, Data::VectorDataType>>
    for DiskAccessor<'this, Data, VP>
where
    Data: GraphDataType<VectorIdType = u32>,
    VP: VertexProvider<Data>,
{
    type Processor = RerankAndFilter<'this>;

    fn default_post_processor(&self) -> Self::Processor {
        RerankAndFilter::new(self.postprocess_filter)
    }
}

// Scratch space for disk search operations that need allocations.
// These allocations are amortized across searches using the scratch pool.
struct DiskSearchScratch<Data, VP>
where
    Data: GraphDataType<VectorIdType = u32>,
    VP: VertexProvider<Data>,
{
    distance_cache:
        HashMap<u32, DistanceCacheEntry<Data::AssociatedDataType, Data::VectorDataType>>,
    pq_scratch: PQScratch,
    vertex_provider: VP,
}

#[derive(Clone)]
struct DiskSearchScratchArgs<'a, ProviderFactory> {
    graph_degree: usize,
    pq_dim: usize,
    num_pq_chunks: usize,
    num_pq_centers: usize,
    vertex_factory: &'a ProviderFactory,
    graph_header: &'a GraphHeader,
}

impl<Data, ProviderFactory> TryAsPooled<&DiskSearchScratchArgs<'_, ProviderFactory>>
    for DiskSearchScratch<Data, ProviderFactory::VertexProviderType>
where
    Data: GraphDataType<VectorIdType = u32>,
    ProviderFactory: VertexProviderFactory<Data>,
{
    type Error = ANNError;

    fn try_create(args: &DiskSearchScratchArgs<ProviderFactory>) -> Result<Self, Self::Error> {
        let pq_scratch = PQScratch::new(
            args.graph_degree,
            args.pq_dim,
            args.num_pq_chunks,
            args.num_pq_centers,
        )?;

        const DEFAULT_BEAM_WIDTH: usize = 0; // Setting as 0 to avoid preallocation of memory.
        let vertex_provider = args
            .vertex_factory
            .create_vertex_provider(DEFAULT_BEAM_WIDTH, args.graph_header)?;

        Ok(Self {
            distance_cache: HashMap::new(),
            pq_scratch,
            vertex_provider,
        })
    }

    fn try_modify(
        &mut self,
        _args: &DiskSearchScratchArgs<ProviderFactory>,
    ) -> Result<(), Self::Error> {
        self.distance_cache.clear();
        self.vertex_provider.clear();
        Ok(())
    }
}

impl<Data, VP> DiskSearchScratch<Data, VP>
where
    Data: GraphDataType<VectorIdType = u32>,
    VP: VertexProvider<Data>,
{
    fn pooled_for_query<VPF>(
        pool: &Arc<ObjectPool<Self>>,
        provider: &DiskProvider<Data>,
        io_tracker: &IOTracker,
        query: &[Data::VectorDataType],
        vertex_provider_factory: &VPF,
    ) -> ANNResult<PoolOption<Self>>
    where
        VPF: VertexProviderFactory<Data, VertexProviderType = VP>,
    {
        let mut scratch = PoolOption::try_pooled(
            pool,
            &DiskSearchScratchArgs {
                graph_degree: provider.graph_header.max_degree::<Data::VectorDataType>()?,
                pq_dim: provider.pq_data.get_dim(),
                num_pq_chunks: provider.pq_data.get_num_chunks(),
                num_pq_centers: provider.pq_data.get_num_centers(),
                vertex_factory: vertex_provider_factory,
                graph_header: &provider.graph_header,
            },
        )?;

        let timer = Instant::now();
        let query = Data::VectorDataType::as_f32(query).into_ann_result()?;
        scratch
            .pq_scratch
            .prepare_query(&provider.pq_data, provider.metric, &query)?;
        IOTracker::add_time(
            &io_tracker.preprocess_time_us,
            timer.elapsed().as_micros() as u64,
        );
        Ok(scratch)
    }
}

pub struct DiskAccessor<'a, Data, VP>
where
    Data: GraphDataType<VectorIdType = u32>,
    VP: VertexProvider<Data>,
{
    provider: &'a DiskProvider<Data>,
    io_tracker: &'a IOTracker,
    scratch: PoolOption<DiskSearchScratch<Data, VP>>,
    query: &'a [Data::VectorDataType],
    cache_indexed_vectors: bool,
    postprocess_filter: PostprocessStrategy<'a>,
    flat_scan_filter: Option<IdFilter<'a>>,
}

impl<Data, VP> DiskAccessor<'_, Data, VP>
where
    Data: GraphDataType<VectorIdType = u32>,
    VP: VertexProvider<Data>,
{
    // Compute the PQ distance between each ID in `ids` and the distance table stored in
    // `self`, invoking the callback with the results of each computation in order.
    fn pq_distances<F>(&mut self, ids: &[u32], mut f: F) -> ANNResult<()>
    where
        F: FnMut(f32, u32),
    {
        let pq_scratch = &mut self.scratch.pq_scratch;
        compute_pq_distance(
            ids,
            self.provider.pq_data.get_num_chunks(),
            &pq_scratch.aligned_pqtable_dist_scratch,
            self.provider.pq_data.pq_compressed_data().as_slice(),
            &mut pq_scratch.aligned_pq_coord_scratch,
            &mut pq_scratch.aligned_dist_scratch,
        )?;

        for (i, id) in ids.iter().enumerate() {
            let distance = self.scratch.pq_scratch.aligned_dist_scratch[i];
            f(distance, *id);
        }

        Ok(())
    }
}

impl<Data, VP> HasId for DiskAccessor<'_, Data, VP>
where
    Data: GraphDataType<VectorIdType = u32>,
    VP: VertexProvider<Data>,
{
    type Id = u32;
}

impl<Data, VP> DistancesUnordered for DiskAccessor<'_, Data, VP>
where
    Data: GraphDataType<VectorIdType = u32>,
    VP: VertexProvider<Data>,
{
    type Error = ANNError;

    fn distances_unordered<F>(&mut self, mut f: F) -> impl SendFuture<Result<(), Self::Error>>
    where
        F: Send + FnMut(Self::Id, f32),
    {
        async move {
            let batch_size = self.scratch.pq_scratch.max_vectors();
            if batch_size == 0 {
                return Err(diskann_error!(
                    ErrorKind::IndexError,
                    "pq scratch must support at least one vector",
                ));
            }

            let mut ids = Vec::with_capacity(batch_size);
            let filter = self.flat_scan_filter;
            let mut remaining = (0..self.provider.num_points as u32)
                .filter(|id| filter.is_none_or(|filter| filter(id)));

            loop {
                ids.clear();
                ids.extend(remaining.by_ref().take(batch_size));
                if ids.is_empty() {
                    break;
                }

                self.pq_distances(&ids, |distance, id| f(id, distance))?;
            }

            Ok(())
        }
    }
}

impl<Data, VP> glue::SearchAccessor for DiskAccessor<'_, Data, VP>
where
    Data: GraphDataType<VectorIdType = u32>,
    VP: VertexProvider<Data>,
{
    async fn starting_points(&mut self) -> ANNResult<Vec<u32>> {
        let start_vertex_id = self.provider.graph_header.metadata().medoid as u32;
        Ok(vec![start_vertex_id])
    }

    async fn start_point_distances<F>(&mut self, mut f: F) -> ANNResult<()>
    where
        F: FnMut(Self::Id, f32) + Send,
    {
        let start_vertex_id = self.provider.graph_header.metadata().medoid as u32;
        self.pq_distances(&[start_vertex_id], |dist, id| f(id, dist))
    }

    fn expand_beam<Itr, P, F>(
        &mut self,
        ids: Itr,
        mut pred: P,
        mut f: F,
    ) -> impl std::future::Future<Output = ANNResult<()>> + Send
    where
        Itr: Iterator<Item = Self::Id> + Send,
        P: glue::HybridPredicate<Self::Id> + Send + Sync,
        F: FnMut(Self::Id, f32) + Send,
    {
        let result = (|| {
            let io_limit = self.provider.search_io_limit - self.io_tracker.io_count();
            let load_ids: Box<[_]> = ids.take(io_limit).collect();

            self.ensure_loaded(&load_ids)?;
            let mut ids = Vec::new();
            for i in load_ids {
                ids.clear();
                ids.extend(
                    self.scratch
                        .vertex_provider
                        .get_adjacency_list(&i)?
                        .iter()
                        .copied()
                        .filter(|id| pred.eval_mut(id)),
                );

                self.pq_distances(&ids, &mut |dist, id| f(id, dist))?;
            }

            Ok(())
        })();

        std::future::ready(result)
    }

    fn terminate_early(&mut self) -> bool {
        self.io_tracker.io_count() > self.provider.search_io_limit
    }
}

impl<'a, Data, VP> DiskAccessor<'a, Data, VP>
where
    Data: GraphDataType<VectorIdType = u32>,
    VP: VertexProvider<Data>,
{
    fn new<ProviderFactory>(
        provider: &'a DiskProvider<Data>,
        query: &'a [Data::VectorDataType],
        strategy: &'a DiskSearchStrategy<'a, Data, ProviderFactory>,
    ) -> ANNResult<Self>
    where
        ProviderFactory: VertexProviderFactory<Data, VertexProviderType = VP>,
    {
        let pq_points = provider.pq_data.pq_compressed_data().nrows();
        if pq_points != provider.num_points {
            return Err(diskann_error!(
                ErrorKind::IndexError,
                "PQ data contains {pq_points} points, expected {}",
                provider.num_points,
            ));
        }

        let scratch = DiskSearchScratch::pooled_for_query(
            strategy.scratch_pool,
            provider,
            strategy.io_tracker,
            query,
            strategy.vertex_provider_factory,
        )?;

        Ok(Self {
            provider,
            io_tracker: strategy.io_tracker,
            scratch,
            query,
            cache_indexed_vectors: strategy.cache_indexed_vectors,
            postprocess_filter: strategy.postprocess_filter,
            flat_scan_filter: None,
        })
    }

    fn with_flat_scan_filter(mut self, filter: Option<IdFilter<'a>>) -> Self {
        self.flat_scan_filter = filter;
        self
    }

    fn ensure_loaded(&mut self, ids: &[u32]) -> Result<(), ANNError> {
        if ids.is_empty() {
            return Ok(());
        }
        let scratch = &mut self.scratch;
        let timer = Instant::now();
        ensure_vertex_loaded(&mut scratch.vertex_provider, ids)?;
        IOTracker::add_time(
            &self.io_tracker.io_time_us,
            timer.elapsed().as_micros() as u64,
        );
        self.io_tracker.add_io_count(ids.len());
        for id in ids {
            let vector = scratch.vertex_provider.get_vector(id)?;
            let distance = self
                .provider
                .distance_comparer
                .evaluate_similarity(self.query, vector);
            let associated_data = *scratch.vertex_provider.get_associated_data(id)?;
            let indexed_vector = self.cache_indexed_vectors.then(|| Box::from(vector));
            scratch
                .distance_cache
                .insert(*id, (distance, associated_data, indexed_vector));
        }
        Ok(())
    }

    /// Execute fine-grained pipelined disk graph search, overlapping asynchronous vertex
    /// loads with CPU PQ neighbor evaluation while progressively ramping in-flight width
    /// from `1` up to `max_width`.
    fn pipelined_search(
        &mut self,
        l_value: usize,
        max_width: usize,
    ) -> ANNResult<(graph::algorithms::SearchStats, NeighborPriorityQueue<u32>)> {
        // Matches `MAX_IO_CONCURRENCY` in Linux/Windows aligned readers.
        const MAX_PIPELINE_CONCURRENCY: usize = 128;

        let max_width = max_width.clamp(1, MAX_PIPELINE_CONCURRENCY);
        let max_degree = self
            .provider
            .graph_header
            .max_degree::<Data::VectorDataType>()
            .unwrap_or(32);

        self.scratch.vertex_provider.prepare_pipeline(max_width)?;

        let mut best = NeighborPriorityQueue::new(l_value + 1);
        let mut visited =
            hashbrown::HashSet::with_capacity(max_degree.saturating_mul(l_value).max(64));

        let start_vertex_id = self.provider.graph_header.metadata().medoid as u32;
        visited.insert(start_vertex_id);
        let mut cmps: u32 = 0;
        self.pq_distances(&[start_vertex_id], |dist, id| {
            best.insert(Neighbor::new(id, dist));
            cmps += 1;
        })?;

        let mut hops: u32 = 0;
        let mut cur_width: usize = 1;

        let mut unvisited_nbrs: Vec<u32> = Vec::with_capacity(max_degree);
        let mut pq_neighbors: Vec<Neighbor<u32>> = Vec::with_capacity(max_degree);
        let mut cached_ready: Vec<u32> = Vec::with_capacity(max_width);

        let expand_node = |this: &mut Self,
                           vid: u32,
                           visited: &mut hashbrown::HashSet<u32>,
                           best: &mut NeighborPriorityQueue<u32>,
                           unvisited_nbrs: &mut Vec<u32>,
                           pq_neighbors: &mut Vec<Neighbor<u32>>,
                           cmps: &mut u32,
                           hops: &mut u32,
                           cur_width: &mut usize|
         -> ANNResult<()> {
            let vector = this.scratch.vertex_provider.get_vector(&vid)?;
            let exact_dist = this
                .provider
                .distance_comparer
                .evaluate_similarity(this.query, vector);
            let associated_data = *this.scratch.vertex_provider.get_associated_data(&vid)?;
            let indexed_vector = this.cache_indexed_vectors.then(|| Box::from(vector));
            this.scratch
                .distance_cache
                .insert(vid, (exact_dist, associated_data, indexed_vector));

            unvisited_nbrs.clear();
            for &nb in this.scratch.vertex_provider.get_adjacency_list(&vid)? {
                if visited.insert(nb) {
                    unvisited_nbrs.push(nb);
                }
            }

            pq_neighbors.clear();
            if !unvisited_nbrs.is_empty() {
                this.pq_distances(unvisited_nbrs, |dist, id| {
                    pq_neighbors.push(Neighbor::new(id, dist));
                })?;
                *cmps += pq_neighbors.len() as u32;
                best.batch_insert(pq_neighbors);
            }

            *hops += 1;
            *cur_width = (*cur_width).saturating_mul(2).min(max_width);
            Ok(())
        };

        let loop_result: ANNResult<()> = (|| {
            loop {
                while let Some(vid) = cached_ready.pop() {
                    expand_node(
                        self,
                        vid,
                        &mut visited,
                        &mut best,
                        &mut unvisited_nbrs,
                        &mut pq_neighbors,
                        &mut cmps,
                        &mut hops,
                        &mut cur_width,
                    )?;
                }

                while let Some(vid) = self.scratch.vertex_provider.try_pop_ready_vertex()? {
                    expand_node(
                        self,
                        vid,
                        &mut visited,
                        &mut best,
                        &mut unvisited_nbrs,
                        &mut pq_neighbors,
                        &mut cmps,
                        &mut hops,
                        &mut cur_width,
                    )?;
                }

                let mut submitted_any = false;
                while self.scratch.vertex_provider.in_flight_count() < cur_width
                    && self.io_tracker.io_count() < self.provider.search_io_limit
                {
                    let Some(next) = best.closest_notvisited() else {
                        break;
                    };
                    let vid = *next.id();
                    let submit_timer = Instant::now();
                    let outcome = self.scratch.vertex_provider.submit_vertex(vid)?;
                    match outcome {
                        SubmitOutcome::Cached(cached_vid) => {
                            self.io_tracker.add_io_count(1);
                            cached_ready.push(cached_vid);
                            // Expand cached hits immediately so subsequent disk submissions
                            // benefit from their neighbors without speculative waste.
                            break;
                        }
                        SubmitOutcome::Pending => {
                            IOTracker::add_time(
                                &self.io_tracker.io_time_us,
                                submit_timer.elapsed().as_micros() as u64,
                            );
                            self.io_tracker.add_io_count(1);
                            submitted_any = true;
                        }
                    }
                }

                if submitted_any {
                    let timer = Instant::now();
                    self.scratch.vertex_provider.flush_pipeline()?;
                    IOTracker::add_time(
                        &self.io_tracker.io_time_us,
                        timer.elapsed().as_micros() as u64,
                    );
                }

                if !cached_ready.is_empty() {
                    continue;
                }

                if self.scratch.vertex_provider.in_flight_count() == 0 {
                    break;
                }

                let timer = Instant::now();
                let completed_vid = self.scratch.vertex_provider.wait_next_vertex()?;
                IOTracker::add_time(
                    &self.io_tracker.io_time_us,
                    timer.elapsed().as_micros() as u64,
                );

                expand_node(
                    self,
                    completed_vid,
                    &mut visited,
                    &mut best,
                    &mut unvisited_nbrs,
                    &mut pq_neighbors,
                    &mut cmps,
                    &mut hops,
                    &mut cur_width,
                )?;
            }
            Ok(())
        })();

        // Always drain any remaining in-flight reads before returning or propagating an error.
        let drain_result = self.scratch.vertex_provider.drain_pipeline();
        loop_result?;
        drain_result?;

        Ok((
            graph::algorithms::SearchStats {
                cmps,
                hops,
                result_count: 0,
                range_search_second_round: false,
            },
            best,
        ))
    }
}

impl<Data, VP> Drop for DiskAccessor<'_, Data, VP>
where
    Data: GraphDataType<VectorIdType = u32>,
    VP: VertexProvider<Data>,
{
    fn drop(&mut self) {
        self.scratch.distance_cache.clear();
    }
}

/// [`DiskIndexSearcher`] is a helper class to make it easy to construct index
/// and do repeated search operations. It is a wrapper around the index.
/// This is useful for drivers such as search_disk_index.exe in tools.
pub struct DiskIndexSearcher<
    Data,
    ProviderFactory = DiskVertexProviderFactory<Data, AlignedFileReaderFactory>,
> where
    Data: GraphDataType<VectorIdType = u32>,
    ProviderFactory: VertexProviderFactory<Data>,
{
    provider: DiskProvider<Data>,

    /// The vertex provider factory is used to create the vertex provider for each search instance.
    vertex_provider_factory: ProviderFactory,

    /// Scratch pool for disk search operations that need allocations.
    scratch_pool: Arc<ObjectPool<DiskSearchScratch<Data, ProviderFactory::VertexProviderType>>>,
}

#[derive(Debug)]
pub struct SearchResultStats {
    pub cmps: u32,
    pub result_count: u32,
    pub query_statistics: QueryStatistics,
}

/// `SearchResult` is a struct representing the result of a search operation.
///
/// It contains a list of vector results and a statistics object
///
pub struct SearchResult<AssociatedData> {
    /// A list of nearest neighbors resulting from the search.
    pub results: Vec<SearchResultItem<AssociatedData>>,
    pub stats: SearchResultStats,
}

/// `VectorResult` is a struct representing a nearest neighbor resulting from a search.
///
/// It contains the vertex id, associated data, and the distance to the query vector.
///
pub struct SearchResultItem<AssociatedData> {
    /// The vertex id of the nearest neighbor.
    pub vertex_id: u32,
    /// The associated data of the nearest neighbor as a fixed size byte array.
    /// The length is determined when the index is created.
    pub data: AssociatedData,
    /// The distance between the nearest neighbor and the query vector.
    pub distance: f32,
}

/// Search results that include the native indexed vector for each neighbor.
pub struct SearchResultWithVectors<AssociatedData, VectorData> {
    pub results: Vec<SearchResultItemWithIndexedVector<AssociatedData, VectorData>>,
    pub stats: SearchResultStats,
}

/// A nearest-neighbor result with its native indexed vector.
pub struct SearchResultItemWithIndexedVector<AssociatedData, VectorData> {
    pub vertex_id: u32,
    pub data: AssociatedData,
    pub distance: f32,
    pub indexed_vector: Box<[VectorData]>,
}

impl<Data, ProviderFactory> DiskIndexSearcher<Data, ProviderFactory>
where
    Data: GraphDataType<VectorIdType = u32>,
    ProviderFactory: VertexProviderFactory<Data>,
{
    /// Create a new asynchronous disk searcher instance.
    ///
    /// # Arguments
    /// * `search_io_limit` - I/O operation limit.
    /// * `disk_index_reader` - The disk index reader.
    /// * `vertex_provider_factory` - The vertex provider factory.
    /// * `metric` - Distance metric used for vector similarity calculations.
    pub fn new(
        search_io_limit: usize,
        disk_index_reader: &DiskIndexReader,
        vertex_provider_factory: ProviderFactory,
        metric: Metric,
    ) -> ANNResult<Self> {
        let graph_header = vertex_provider_factory.get_header()?;
        let metadata = graph_header.metadata();

        let graph_header = vertex_provider_factory.get_header()?;
        let pq_data = disk_index_reader.get_pq_data();
        let scratch_pool_args = DiskSearchScratchArgs {
            graph_degree: graph_header.max_degree::<Data::VectorDataType>()?,
            pq_dim: pq_data.get_dim(),
            num_pq_chunks: pq_data.get_num_chunks(),
            num_pq_centers: pq_data.get_num_centers(),
            vertex_factory: &vertex_provider_factory,
            graph_header: &graph_header,
        };
        let scratch_pool = Arc::new(ObjectPool::try_new(&scratch_pool_args, 0, None)?);

        let provider = DiskProvider::new(
            disk_index_reader,
            graph_header,
            metric,
            metadata.num_pts.into_usize(),
            search_io_limit,
        )?;

        Ok(Self {
            provider,
            vertex_provider_factory,
            scratch_pool,
        })
    }

    fn search_strategy<'a>(
        &'a self,
        io_tracker: &'a IOTracker,
        postprocess_filter: PostprocessStrategy<'a>,
        cache_indexed_vectors: bool,
    ) -> DiskSearchStrategy<'a, Data, ProviderFactory> {
        DiskSearchStrategy {
            io_tracker,
            cache_indexed_vectors,
            postprocess_filter,
            vertex_provider_factory: &self.vertex_provider_factory,
            scratch_pool: &self.scratch_pool,
        }
    }

    /// Perform a brute-force linear scan of all points in the index, returning the
    /// nearest neighbors that pass `vector_filter`.
    ///
    /// `vector_filter = None` scans every vector (recall baseline) and skips
    /// the per-ID dyn-fn call entirely.
    ///
    /// The top `neighbors_before_reranking` candidates from the quantized scan will be
    /// provided to full-precision reranking.
    async fn flat_search<OB>(
        &self,
        strategy: &DiskSearchStrategy<'_, Data, ProviderFactory>,
        query: &[Data::VectorDataType],
        vector_filter: Option<&(dyn Fn(&u32) -> bool + Send + Sync)>,
        neighbors_before_reranking: usize,
        output: &mut OB,
    ) -> ANNResult<graph::algorithms::SearchStats>
    where
        OB: search_output_buffer::SearchOutputBuffer<
                SearchPayload<Data::AssociatedDataType, Data::VectorDataType>,
            > + Send,
    {
        let k = NonZeroUsize::new(neighbors_before_reranking).ok_or_else(|| {
            diskann_error!(
                ErrorKind::IndexError,
                "flat search list size must be greater than zero",
            )
        })?;
        let mut visitor = DiskAccessor::new(&self.provider, query, strategy)?
            .with_flat_scan_filter(vector_filter);
        let FlatSearchStats { cmps, result_count } = flat_knn_search(
            &mut visitor,
            k,
            RerankAndFilter::new(PostprocessStrategy::AcceptAll),
            output,
        )
        .await?;

        Ok(graph::algorithms::SearchStats {
            cmps,
            hops: 0,
            result_count,
            range_search_second_round: false,
        })
    }

    /// Run inline label-filtered graph search with optional adaptive-L sizing.
    ///
    /// Wraps `Knn` in an `InlineFilterSearch` that tracks matched candidates
    /// during traversal. When `adaptive_l = Some(_)`, the beam (`l_search`)
    /// is grown mid-query if the observed match specificity is low (see
    /// `diskann::graph::search::AdaptiveL`).
    ///
    /// The label-provider trait object is built once in
    /// `SearchMode::inline_filter` from a generic adapter, so each filter
    /// evaluation costs exactly one indirect dispatch (through the
    /// `&dyn QueryLabelProvider` boundary required by `labeled::Filtered`),
    /// not two.
    ///
    /// Reuses the same `DiskAccessor` surface as the plain `Knn` graph path:
    /// `start_point_distances` and `expand_beam`, both of which call
    /// `pq_distances` internally.
    async fn filter_search<'a, OB>(
        &self,
        strategy: DiskSearchStrategy<'a, Data, ProviderFactory>,
        query: &[Data::VectorDataType],
        knn: Knn,
        label_provider: &(dyn QueryLabelProvider<u32> + 'a),
        adaptive_l: Option<AdaptiveL>,
        output: &mut OB,
    ) -> ANNResult<graph::algorithms::SearchStats>
    where
        OB: search_output_buffer::SearchOutputBuffer<
                SearchPayload<Data::AssociatedDataType, Data::VectorDataType>,
            > + Send,
    {
        let mut accessor = labeled::FilteredAccessor::new(
            DiskAccessor::new(&self.provider, query, &strategy)?,
            label_provider,
        );

        let search = InlineFilterSearch::new(knn, adaptive_l);
        let post_processor = accessor.default_post_processor();
        graph::search::FilteredSearch::filtered_search(
            search,
            &mut accessor,
            post_processor,
            output,
        )
        .await
    }

    /// Perform a search on the disk index.
    /// return the list of nearest neighbors and associated data.
    pub fn search<'a>(
        &'a self,
        query: &'a [Data::VectorDataType],
        return_list_size: u32,
        search_list_size: u32,
        beam_width: Option<usize>,
        mode: SearchMode<'a>,
    ) -> impl SendFuture<ANNResult<SearchResult<Data::AssociatedDataType>>> + 'a {
        async move {
            let mut query_stats = QueryStatistics::default();
            let mut indices = vec![0u32; return_list_size as usize];
            let mut distances = vec![0f32; return_list_size as usize];
            let mut associated_data =
                vec![Data::AssociatedDataType::default(); return_list_size as usize];

            if search_list_size < return_list_size {
                return Err(diskann_error!(
                    ErrorKind::IndexError,
                    "search list size must be at least as large as the number of results requested",
                ));
            }

            let stats = self
                .search_internal(
                    query,
                    return_list_size as usize,
                    search_list_size,
                    beam_width,
                    &mut query_stats,
                    &mut indices,
                    &mut distances,
                    &mut associated_data,
                    None,
                    &mode,
                )
                .await?;

            let mut search_result = SearchResult {
                results: Vec::with_capacity(return_list_size as usize),
                stats,
            };

            for ((vertex_id, distance), associated_data) in
                indices.into_iter().zip(distances).zip(associated_data)
            {
                search_result.results.push(SearchResultItem {
                    vertex_id,
                    distance,
                    data: associated_data,
                });
            }

            Ok(search_result)
        }
    }

    /// Perform a search on the disk index and return each result with its native indexed vector.
    ///
    /// Unlike [`Self::search`], this returns only valid results, so the result list length equals
    /// `stats.result_count`.
    pub fn search_with_indexed_vectors<'a>(
        &'a self,
        query: &'a [Data::VectorDataType],
        return_list_size: u32,
        search_list_size: u32,
        beam_width: Option<usize>,
        mode: SearchMode<'a>,
    ) -> impl SendFuture<
        ANNResult<SearchResultWithVectors<Data::AssociatedDataType, Data::VectorDataType>>,
    > + 'a {
        async move {
            let result_count = return_list_size as usize;
            let mut query_stats = QueryStatistics::default();
            let mut indices = vec![0u32; result_count];
            let mut distances = vec![0f32; result_count];
            let mut associated_data = vec![Data::AssociatedDataType::default(); result_count];
            let mut indexed_vectors = std::iter::repeat_with(|| None)
                .take(result_count)
                .collect::<Vec<_>>();

            let stats = self
                .search_internal(
                    query,
                    result_count,
                    search_list_size,
                    beam_width,
                    &mut query_stats,
                    &mut indices,
                    &mut distances,
                    &mut associated_data,
                    Some(&mut indexed_vectors),
                    &mode,
                )
                .await?;

            let results = indices
                .into_iter()
                .zip(distances)
                .zip(associated_data)
                .zip(indexed_vectors)
                .take(stats.result_count as usize)
                .map(|(((vertex_id, distance), data), indexed_vector)| {
                    Ok(SearchResultItemWithIndexedVector {
                        vertex_id,
                        data,
                        distance,
                        indexed_vector: indexed_vector.ok_or_else(|| {
                            diskann_error!(
                                ErrorKind::IndexError,
                                "missing indexed vector for vertex {vertex_id}"
                            )
                        })?,
                    })
                })
                .collect::<ANNResult<Vec<_>>>()?;

            Ok(SearchResultWithVectors { results, stats })
        }
    }

    #[expect(clippy::too_many_arguments)]
    async fn search_internal(
        &self,
        query: &[Data::VectorDataType],
        k_value: usize,
        search_list_size: u32,
        beam_width: Option<usize>,
        query_stats: &mut QueryStatistics,
        indices: &mut [u32],
        distances: &mut [f32],
        associated_data: &mut [Data::AssociatedDataType],
        indexed_vectors: IndexedVectorOutput<'_, Data::VectorDataType>,
        mode: &SearchMode<'_>,
    ) -> ANNResult<SearchResultStats> {
        let l = search_list_size as usize;

        if l < k_value {
            return Err(diskann_error!(
                ErrorKind::IndexError,
                "search list size must be at least as large as the number of results requested",
            ));
        }

        let cache_indexed_vectors = indexed_vectors.is_some();
        let mut result_output_buffer = SearchOutput::new(
            &mut indices[..k_value],
            &mut distances[..k_value],
            &mut associated_data[..k_value],
            indexed_vectors.map(|vectors| &mut vectors[..k_value]),
        )?;

        let timer = Instant::now();

        let io_tracker = IOTracker::default();

        // * `FlatScan`     — `flat_search` filters the scan iterator at
        //                    construction; non-matching IDs never enter `best`.
        // * `Graph`        — plain greedy traversal doesn't consult any predicate;
        //                    if a predicate is set, `RerankAndFilter` filters out
        //                    non-matching nodes at rerank time.
        // * `InlineFilter` — `InlineFilterSearch` only forwards `Accept` nodes
        //                    into `matched_results`; no filtering in post-process.
        // * `DiverseGraph` — `index.search_with` runs `DeterminantDiversityAndFilter`
        //                    as the post-processor over the L candidate pool.
        let stats = match mode {
            SearchMode::FlatScan { filter } => {
                let strategy = self.search_strategy(
                    &io_tracker,
                    PostprocessStrategy::AcceptAll,
                    cache_indexed_vectors,
                );
                self.flat_search(
                    &strategy,
                    query,
                    filter.as_deref(),
                    l,
                    &mut result_output_buffer,
                )
                .await?
            }
            SearchMode::Graph { filter } => {
                let strategy = self.search_strategy(
                    &io_tracker,
                    filter
                        .as_deref()
                        .map_or(PostprocessStrategy::AcceptAll, PostprocessStrategy::Apply),
                    cache_indexed_vectors,
                );
                let knn_search = Knn::new(l, beam_width)
                    .map_err(|e| diskann_error!(ErrorKind::IndexError, e))?;

                let mut accessor = DiskAccessor::new(&self.provider, query, &strategy)?;
                let post_process = accessor.default_post_processor();

                graph::search::Search::search(
                    knn_search,
                    &mut accessor,
                    post_process,
                    &mut result_output_buffer,
                )
                .await?
            }
            SearchMode::PipelinedGraph { filter } => {
                let strategy = self.search_strategy(
                    &io_tracker,
                    filter
                        .as_deref()
                        .map_or(PostprocessStrategy::AcceptAll, PostprocessStrategy::Apply),
                    cache_indexed_vectors,
                );
                let knn_search = Knn::new(l, beam_width)
                    .map_err(|e| diskann_error!(ErrorKind::IndexError, e))?;

                let mut accessor = DiskAccessor::new(&self.provider, query, &strategy)?;
                let post_process = accessor.default_post_processor();
                let (mut stats, best) = accessor
                    .pipelined_search(knn_search.l_value().get(), knn_search.beam_width().get())?;
                let result_count = post_process
                    .post_process(&mut accessor, best.iter(), &mut result_output_buffer)
                    .await
                    .into_ann_result()?;
                stats.result_count = result_count as u32;
                stats
            }
            SearchMode::InlineFilter { filter, adaptive_l } => {
                // Strategy is passed by value into `filter_search` so that the
                // `labeled::Filtered` wrapper can own it; `io_tracker` keeps
                // its counters reachable from this scope.
                let strategy = self.search_strategy(
                    &io_tracker,
                    PostprocessStrategy::AcceptAll,
                    cache_indexed_vectors,
                );
                let knn_search = Knn::new(l, beam_width)?;
                self.filter_search(
                    strategy,
                    query,
                    knn_search,
                    filter.as_ref(),
                    adaptive_l.clone(),
                    &mut result_output_buffer,
                )
                .await?
            }
            SearchMode::DiverseGraph { filter, params } => {
                // Strategy installs the filter so `RerankAndFilter` would also
                // honor it, but the active post-processor here is the
                // diversity selector built from `DiskSearchPostProcessor`.
                let postprocess_config = filter
                    .as_deref()
                    .map_or(PostprocessStrategy::AcceptAll, PostprocessStrategy::Apply);
                let strategy =
                    self.search_strategy(&io_tracker, postprocess_config, cache_indexed_vectors);
                let knn_search = Knn::new(l, beam_width)?;
                let mut accessor = DiskAccessor::new(&self.provider, query, &strategy)?;
                let processor = DiskSearchPostProcessor::DeterminantDiversity(
                    DeterminantDiversityAndFilter::new(postprocess_config, *params),
                );

                graph::search::Search::search(
                    knn_search,
                    &mut accessor,
                    processor,
                    &mut result_output_buffer,
                )
                .await?
            }
        };
        query_stats.total_comparisons = stats.cmps;
        query_stats.search_hops = stats.hops;

        query_stats.total_execution_time_us = timer.elapsed().as_micros();
        query_stats.io_time_us = IOTracker::time(&io_tracker.io_time_us) as u128;
        query_stats.total_io_operations = io_tracker.io_count() as u32;
        query_stats.total_vertices_loaded = io_tracker.io_count() as u32;
        query_stats.query_pq_preprocess_time_us =
            IOTracker::time(&io_tracker.preprocess_time_us) as u128;
        query_stats.cpu_time_us = query_stats.total_execution_time_us
            - query_stats.io_time_us
            - query_stats.query_pq_preprocess_time_us;
        Ok(SearchResultStats {
            cmps: query_stats.total_comparisons,
            result_count: stats.result_count,
            query_statistics: query_stats.clone(),
        })
    }
}

/// Helper function to ensure vertices are loaded and processed.
///
/// This is a convenience function that combines `load_vertices` and `process_loaded_node`
/// for each vertex ID. It first loads all the vertices in batch, then processes each
/// loaded node.
fn ensure_vertex_loaded<Data: GraphDataType, V: VertexProvider<Data>>(
    vertex_provider: &mut V,
    ids: &[Data::VectorIdType],
) -> ANNResult<()> {
    vertex_provider.load_vertices(ids)?;
    for (idx, id) in ids.iter().enumerate() {
        vertex_provider.process_loaded_node(id, idx)?;
    }
    Ok(())
}

#[cfg(test)]
mod disk_provider_tests {
    use crate::test_utils::{GraphDataF32VectorU32Data, GraphDataF32VectorUnitData};
    use diskann::{
        graph::search::{Knn, record::VisitedSearchRecord},
        utils::IntoUsize,
    };
    use diskann_providers::storage::{
        DynWriteProvider, StorageReadProvider, VirtualStorageProvider,
    };
    use diskann_providers::utils::{PQPathNames, ParallelIteratorInPool, create_thread_pool};
    use diskann_utils::{
        io::read_bin,
        test_data_root,
        views::rowmajor::{self, Matrix},
    };
    use diskann_vector::distance::Metric;
    use rayon::prelude::IndexedParallelIterator;
    use rstest::rstest;
    use vfs::OverlayFS;

    use super::*;
    use crate::{
        build::builder::core::disk_index_builder_tests::{IndexBuildFixture, TestParams},
        error::{ErrorKind, error_kind},
        search::provider::aligned_file_reader::VirtualAlignedReaderFactory,
        utils::QueryStatistics,
    };

    const TEST_INDEX_PREFIX_128DIM: &str =
        "/disk_index_search/disk_index_sift_learn_R4_L50_A1.2_truth_search";
    const TEST_INDEX_128DIM: &str =
        "/disk_index_search/disk_index_sift_learn_R4_L50_A1.2_truth_search_disk.index";
    const TEST_PQ_PIVOT_128DIM: &str =
        "/disk_index_search/disk_index_sift_learn_R4_L50_A1.2_truth_search_pq_pivots.bin";
    const TEST_PQ_COMPRESSED_128DIM: &str =
        "/disk_index_search/disk_index_sift_learn_R4_L50_A1.2_truth_search_pq_compressed.bin";
    const TEST_TRUTH_RESULT_10PTS_128DIM: &str =
        "/disk_index_search/disk_index_10pts_idx_uint32_truth_search_res.bin";
    /// Search results for an index built by the current builder, unlike
    /// [`TEST_TRUTH_RESULT_10PTS_128DIM`], which matches the prebuilt [`TEST_INDEX_128DIM`].
    const TEST_TRUTH_RESULT_ASSOCIATED_DATA_10PTS_128DIM: &str = "/disk_index_search/disk_index_sift_learn_R4_L50_A1.2_associated_data_10pts_truth_search_res.bin";
    const TEST_QUERY_10PTS_128DIM: &str = "/disk_index_search/disk_index_sample_query_10pts.fbin";

    const TEST_INDEX_PREFIX_100DIM: &str = "/disk_index_search/256pts_100dim_f32_truth_Index";
    const TEST_INDEX_100DIM: &str = "/disk_index_search/256pts_100dim_f32_truth_Index_disk.index";
    const TEST_PQ_PIVOT_100DIM: &str =
        "/disk_index_search/256pts_100dim_f32_truth_Index_pq_pivots.bin";
    const TEST_PQ_COMPRESSED_100DIM: &str =
        "/disk_index_search/256pts_100dim_f32_truth_Index_pq_compressed.bin";
    const TEST_TRUTH_RESULT_10PTS_100DIM: &str =
        "/disk_index_search/256pts_100dim_f32_truth_query_result.bin";
    const TEST_QUERY_10PTS_100DIM: &str = "/disk_index_search/10pts_100dim_f32_base_query.bin";
    const TEST_DATA_FILE: &str = "/disk_index_search/disk_index_siftsmall_learn_256pts_data.fbin";
    const TEST_INDEX: &str =
        "/disk_index_search/disk_index_sift_learn_R4_L50_A1.2_truth_search_disk.index";
    const TEST_INDEX_PREFIX: &str =
        "/disk_index_search/disk_index_sift_learn_R4_L50_A1.2_truth_search";
    const TEST_PQ_PIVOT: &str =
        "/disk_index_search/disk_index_sift_learn_R4_L50_A1.2_truth_search_pq_pivots.bin";
    const TEST_PQ_COMPRESSED: &str =
        "/disk_index_search/disk_index_sift_learn_R4_L50_A1.2_truth_search_pq_compressed.bin";

    // These SIFT squared-L2 distances are around 256_000, where one f32 ULP is
    // 0.015625. Allow one ULP for architecture-dependent SIMD accumulation;
    // an absolute tolerance of 1e-4 would require identical f32 results.
    const SIFT_DISTANCE_ABS_TOLERANCE: f32 = 0.02;

    #[test]
    fn test_disk_search_k10_l20_single_or_multi_thread_100dim() {
        let storage_provider = Arc::new(VirtualStorageProvider::new_overlay(test_data_root()));

        let search_engine = create_disk_index_searcher(
            CreateDiskIndexSearcherParams {
                pq_pivot_file_path: TEST_PQ_PIVOT_100DIM,
                pq_compressed_file_path: TEST_PQ_COMPRESSED_100DIM,
                index_path: TEST_INDEX_100DIM,
                index_path_prefix: TEST_INDEX_PREFIX_100DIM,
                ..Default::default()
            },
            &storage_provider,
        );
        // Test single thread.
        test_disk_search(TestDiskSearchParams {
            storage_provider: storage_provider.as_ref(),
            index_search_engine: &search_engine,
            thread_num: 1,
            query_file_path: TEST_QUERY_10PTS_100DIM,
            truth_result_file_path: TEST_TRUTH_RESULT_10PTS_100DIM,
            source_data_file_path: None,
            k: 10,
            l: 20,
        });
        // Test multi thread.
        test_disk_search(TestDiskSearchParams {
            storage_provider: storage_provider.as_ref(),
            index_search_engine: &search_engine,
            thread_num: 5,
            query_file_path: TEST_QUERY_10PTS_100DIM,
            truth_result_file_path: TEST_TRUTH_RESULT_10PTS_100DIM,
            source_data_file_path: None,
            k: 10,
            l: 20,
        });
    }

    #[rstest]
    #[case(CachingStrategy::None)]
    #[case(CachingStrategy::StaticCacheWithBfsNodes(32))]
    fn test_disk_search_k10_l20_single_or_multi_thread_128dim(
        #[case] caching_strategy: CachingStrategy,
    ) {
        let storage_provider = Arc::new(VirtualStorageProvider::new_overlay(test_data_root()));

        let search_engine = create_disk_index_searcher::<GraphDataF32VectorUnitData>(
            CreateDiskIndexSearcherParams {
                pq_pivot_file_path: TEST_PQ_PIVOT_128DIM,
                pq_compressed_file_path: TEST_PQ_COMPRESSED_128DIM,
                index_path: TEST_INDEX_128DIM,
                index_path_prefix: TEST_INDEX_PREFIX_128DIM,
                caching_strategy,
                ..Default::default()
            },
            &storage_provider,
        );
        // Test single thread.
        test_disk_search(TestDiskSearchParams {
            storage_provider: storage_provider.as_ref(),
            index_search_engine: &search_engine,
            thread_num: 1,
            query_file_path: TEST_QUERY_10PTS_128DIM,
            truth_result_file_path: TEST_TRUTH_RESULT_10PTS_128DIM,
            source_data_file_path: Some(TEST_DATA_FILE),
            k: 10,
            l: 20,
        });
        // Test multi thread.
        test_disk_search(TestDiskSearchParams {
            storage_provider: storage_provider.as_ref(),
            index_search_engine: &search_engine,
            thread_num: 5,
            query_file_path: TEST_QUERY_10PTS_128DIM,
            truth_result_file_path: TEST_TRUTH_RESULT_10PTS_128DIM,
            source_data_file_path: Some(TEST_DATA_FILE),
            k: 10,
            l: 20,
        });
    }

    fn get_truth_associated_data<StorageReader: StorageReadProvider>(
        storage_provider: &StorageReader,
    ) -> Vec<u32> {
        const ASSOCIATED_DATA_FILE: &str = "/sift/siftsmall_learn_256pts_u32_associated_data.fbin";

        let data =
            read_bin::<u32>(&mut storage_provider.open_reader(ASSOCIATED_DATA_FILE).unwrap())
                .unwrap();
        data.into_inner().into_vec()
    }

    #[test]
    fn test_disk_search_with_associated_data_k10_l20_single_or_multi_thread_128dim() {
        let storage_provider = VirtualStorageProvider::new_overlay(test_data_root());
        let index_path_prefix = "/disk_index_search/disk_index_sift_learn_R4_L50_A1.2_test_disk_index_search_associated_data";
        let params = TestParams {
            data_path: TEST_DATA_FILE.to_string(),
            index_path_prefix: index_path_prefix.to_string(),
            associated_data_path: Some(
                "/sift/siftsmall_learn_256pts_u32_associated_data.fbin".to_string(),
            ),
            ..TestParams::default()
        };
        let fixture = IndexBuildFixture::new(storage_provider, params).unwrap();
        // Build the index with the associated data
        fixture.build::<GraphDataF32VectorU32Data>().unwrap();
        {
            let search_engine = create_disk_index_searcher::<GraphDataF32VectorU32Data>(
                CreateDiskIndexSearcherParams {
                    pq_pivot_file_path: format!("{}_pq_pivots.bin", index_path_prefix).as_str(),
                    pq_compressed_file_path: format!("{}_pq_compressed.bin", index_path_prefix)
                        .as_str(),
                    index_path: format!("{}_disk.index", index_path_prefix).as_str(), //TEST_INDEX_128DIM,
                    index_path_prefix,
                    ..Default::default()
                },
                &fixture.storage_provider,
            );

            // Test single thread.
            test_disk_search_with_associated(
                TestDiskSearchAssociateParams {
                    storage_provider: fixture.storage_provider.as_ref(),
                    index_search_engine: &search_engine,
                    thread_num: 1,
                    query_file_path: TEST_QUERY_10PTS_128DIM,
                    truth_result_file_path: TEST_TRUTH_RESULT_ASSOCIATED_DATA_10PTS_128DIM,
                    k: 10,
                    l: 20,
                },
                None,
            );

            // Test multi thread.
            test_disk_search_with_associated(
                TestDiskSearchAssociateParams {
                    storage_provider: fixture.storage_provider.as_ref(),
                    index_search_engine: &search_engine,
                    thread_num: 5,
                    query_file_path: TEST_QUERY_10PTS_128DIM,
                    truth_result_file_path: TEST_TRUTH_RESULT_ASSOCIATED_DATA_10PTS_128DIM,
                    k: 10,
                    l: 20,
                },
                None,
            );
        }

        fixture
            .storage_provider
            .delete(&format!("{}_disk.index", index_path_prefix))
            .expect("Failed to delete file");
        fixture
            .storage_provider
            .delete(&format!("{}_pq_pivots.bin", index_path_prefix))
            .expect("Failed to delete file");
        fixture
            .storage_provider
            .delete(&format!("{}_pq_compressed.bin", index_path_prefix))
            .expect("Failed to delete file");
    }

    struct CreateDiskIndexSearcherParams<'a> {
        pq_pivot_file_path: &'a str,
        pq_compressed_file_path: &'a str,
        index_path: &'a str,
        index_path_prefix: &'a str,
        io_limit: usize,
        caching_strategy: CachingStrategy,
    }

    impl Default for CreateDiskIndexSearcherParams<'_> {
        fn default() -> Self {
            Self {
                pq_pivot_file_path: "",
                pq_compressed_file_path: "",
                index_path: "",
                index_path_prefix: "",
                io_limit: usize::MAX,
                caching_strategy: CachingStrategy::None,
            }
        }
    }

    fn create_disk_index_searcher<Data>(
        params: CreateDiskIndexSearcherParams,
        storage_provider: &Arc<VirtualStorageProvider<OverlayFS>>,
    ) -> DiskIndexSearcher<
        Data,
        DiskVertexProviderFactory<Data, VirtualAlignedReaderFactory<OverlayFS>>,
    >
    where
        Data: GraphDataType<VectorIdType = u32>,
    {
        assert!(params.io_limit > 0);

        let disk_index_reader = DiskIndexReader::new(
            params.pq_pivot_file_path.to_string(),
            params.pq_compressed_file_path.to_string(),
            storage_provider.as_ref(),
        )
        .unwrap();

        let aligned_reader_factory = VirtualAlignedReaderFactory::new(
            get_disk_index_file(params.index_path_prefix),
            Arc::clone(storage_provider),
        );
        let vertex_provider_factory = DiskVertexProviderFactory::<Data, _>::new(
            aligned_reader_factory,
            params.caching_strategy,
        )
        .unwrap();

        DiskIndexSearcher::<Data, DiskVertexProviderFactory<Data, _>>::new(
            params.io_limit,
            &disk_index_reader,
            vertex_provider_factory,
            Metric::L2,
        )
        .unwrap()
    }

    fn load_query_result<StorageReader: StorageReadProvider>(
        storage_provider: &StorageReader,
        query_result_path: &str,
    ) -> Vec<u32> {
        let result =
            read_bin::<u32>(&mut storage_provider.open_reader(query_result_path).unwrap()).unwrap();
        result.into_inner().into_vec()
    }

    fn load_source_data<StorageReader: StorageReadProvider>(
        storage_provider: &StorageReader,
        path: &str,
    ) -> rowmajor::Owned<f32> {
        read_bin(&mut storage_provider.open_reader(path).unwrap()).unwrap()
    }

    fn assert_indexed_results_match(
        indexed: &SearchResultWithVectors<(), f32>,
        expected_result_count: u32,
        expected_io_operations: u32,
        expected_results: impl IntoIterator<Item = (u32, f32)>,
        source: Option<&rowmajor::Owned<f32>>,
        vector_dimension: usize,
    ) {
        assert_eq!(indexed.stats.result_count, expected_result_count);
        assert_eq!(indexed.results.len(), expected_result_count as usize);
        assert_eq!(
            indexed.stats.query_statistics.total_io_operations,
            expected_io_operations
        );
        for (actual, expected) in indexed.results.iter().zip(expected_results) {
            assert_eq!((actual.vertex_id, actual.distance), expected);
            if let Some(source) = source {
                assert_eq!(
                    actual.indexed_vector.as_ref(),
                    source.row(actual.vertex_id as usize)
                );
            } else {
                assert_eq!(actual.indexed_vector.len(), vector_dimension);
            }
        }
    }

    fn assert_indexed_search_results_match(
        result: &SearchResult<()>,
        indexed: &SearchResultWithVectors<(), f32>,
        source: &rowmajor::Owned<f32>,
    ) {
        assert_indexed_results_match(
            indexed,
            result.stats.result_count,
            result.stats.query_statistics.total_io_operations,
            result
                .results
                .iter()
                .map(|item| (item.vertex_id, item.distance)),
            Some(source),
            source.ncols(),
        );
    }

    struct TestDiskSearchParams<'a, StorageType> {
        storage_provider: &'a StorageType,
        index_search_engine: &'a DiskIndexSearcher<
            GraphDataF32VectorUnitData,
            DiskVertexProviderFactory<
                GraphDataF32VectorUnitData,
                VirtualAlignedReaderFactory<OverlayFS>,
            >,
        >,
        thread_num: u64,
        query_file_path: &'a str,
        truth_result_file_path: &'a str,
        source_data_file_path: Option<&'a str>,
        k: usize,
        l: usize,
    }

    struct TestDiskSearchAssociateParams<'a, StorageType> {
        storage_provider: &'a StorageType,
        index_search_engine: &'a DiskIndexSearcher<
            GraphDataF32VectorU32Data,
            DiskVertexProviderFactory<
                GraphDataF32VectorU32Data,
                VirtualAlignedReaderFactory<OverlayFS>,
            >,
        >,
        thread_num: u64,
        query_file_path: &'a str,
        truth_result_file_path: &'a str,
        k: usize,
        l: usize,
    }

    fn test_disk_search<StorageType: StorageReadProvider>(
        params: TestDiskSearchParams<StorageType>,
    ) {
        let queries = read_bin::<f32>(
            &mut params
                .storage_provider
                .open_reader(params.query_file_path)
                .unwrap(),
        )
        .unwrap();
        let truth_result =
            load_query_result(params.storage_provider, params.truth_result_file_path);
        let source = params
            .source_data_file_path
            .map(|path| load_source_data(params.storage_provider, path));

        let pool = create_thread_pool(params.thread_num.into_usize()).unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        queries
            .par_rows()
            .enumerate()
            .for_each_in_pool(pool.as_ref(), |(i, query)| {
                let result = runtime.block_on(params.index_search_engine.search(
                    query,
                    params.k as u32,
                    params.l as u32,
                    None, // beam_width
                    SearchMode::graph(),
                ));

                // Calculate the range of the truth_result for this query
                let truth_slice = &truth_result[i * params.k..(i + 1) * params.k];

                assert!(result.is_ok(), "Expected search to succeed");

                let result_unwrapped = result.unwrap();
                assert!(
                    result_unwrapped.stats.query_statistics.total_io_operations > 0,
                    "Expected IO operations to be greater than 0"
                );
                assert!(
                    result_unwrapped
                        .stats
                        .query_statistics
                        .total_vertices_loaded
                        > 0,
                    "Expected vertices loaded to be greater than 0"
                );

                let indexed = runtime
                    .block_on(params.index_search_engine.search_with_indexed_vectors(
                        query,
                        params.k as u32,
                        params.l as u32,
                        None,
                        SearchMode::graph(),
                    ))
                    .unwrap();
                assert_indexed_results_match(
                    &indexed,
                    result_unwrapped.stats.result_count,
                    result_unwrapped.stats.query_statistics.total_io_operations,
                    result_unwrapped
                        .results
                        .iter()
                        .map(|item| (item.vertex_id, item.distance)),
                    source.as_ref(),
                    query.len(),
                );

                // Compare res with truth_slice using assert_eq!
                let indices: Vec<_> = result_unwrapped
                    .results
                    .iter()
                    .map(|item| item.vertex_id)
                    .collect();
                assert_eq!(
                    indices, truth_slice,
                    "Results DO NOT match with the truth result for query {}",
                    i
                );
            });
    }

    fn test_disk_search_with_associated<StorageType: StorageReadProvider>(
        params: TestDiskSearchAssociateParams<StorageType>,
        beam_width: Option<usize>,
    ) {
        let queries = read_bin::<f32>(
            &mut params
                .storage_provider
                .open_reader(params.query_file_path)
                .unwrap(),
        )
        .unwrap();
        let truth_result =
            load_query_result(params.storage_provider, params.truth_result_file_path);
        let pool = create_thread_pool(params.thread_num.into_usize()).unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        queries
            .par_rows()
            .enumerate()
            .for_each_in_pool(pool.as_ref(), |(i, query)| {
                let result = runtime.block_on(params
                    .index_search_engine
                    .search(
                        query,
                        params.k as u32,
                        params.l as u32,
                        beam_width,
                        SearchMode::graph(),
                    ))
                    .unwrap();
                let indices: Vec<u32> = result.results.iter().map(|item| item.vertex_id).collect();
                let associated_data: Vec<u32> =
                    result.results.iter().map(|item| item.data).collect();
                let truth_data = get_truth_associated_data(params.storage_provider);
                let associated_data_truth: Vec<u32> = indices
                    .iter()
                    .map(|&vid| truth_data[vid as usize])
                    .collect();
                assert_eq!(
                    associated_data, associated_data_truth,
                    "Associated data DO NOT match with the truth result for query {}, associated_data from search: {:?}, associated_data from truth result: {:?}",
                    i,associated_data, associated_data_truth
                );
                let truth_slice = &truth_result[i * params.k..(i + 1) * params.k];
                assert_eq!(
                    indices, truth_slice,
                    "Results DO NOT match with the truth result for query {}",
                    i
                );
            });
    }

    #[tokio::test]
    async fn test_disk_search_invalid_input() {
        let storage_provider = Arc::new(VirtualStorageProvider::new_overlay(test_data_root()));

        let params = CreateDiskIndexSearcherParams {
            pq_pivot_file_path: TEST_PQ_PIVOT_128DIM,
            pq_compressed_file_path: TEST_PQ_COMPRESSED_128DIM,
            index_path: TEST_INDEX_128DIM,
            index_path_prefix: TEST_INDEX_PREFIX_128DIM,
            ..Default::default()
        };

        let paths = PQPathNames::for_disk_index(TEST_INDEX_PREFIX_128DIM);
        assert_eq!(
            paths.pivots, params.pq_pivot_file_path,
            "pq_pivot_file_path is not correct"
        );
        assert_eq!(
            paths.compressed_data, params.pq_compressed_file_path,
            "pq_compressed_file_path is not correct"
        );
        assert_eq!(
            params.index_path,
            format!("{}_disk.index", params.index_path_prefix),
            "index_path is not correct"
        );

        // Test error case: beam_width = 0
        let res = Knn::new(10, Some(0));
        assert!(res.is_err());

        let search_engine =
            create_disk_index_searcher::<GraphDataF32VectorU32Data>(params, &storage_provider);

        let query = vec![0f32; 128];
        let mut query_stats = QueryStatistics::default();
        let mut indices = vec![0u32; 10];
        let mut distances = vec![0f32; 10];
        let mut associated_data = vec![0u32; 10];

        // Set L: {} to a value of at least K:
        let result = search_engine
            .search_internal(
                &query,
                10,
                10 - 1,
                None,
                &mut query_stats,
                &mut indices,
                &mut distances,
                &mut associated_data,
                None,
                &SearchMode::graph(),
            )
            .await;

        assert!(result.is_err());
        assert_eq!(error_kind(&result.unwrap_err()), ErrorKind::IndexError);
    }

    #[tokio::test]
    async fn test_search_rejects_search_list_size_less_than_return_list_size() {
        let storage_provider = Arc::new(VirtualStorageProvider::new_overlay(test_data_root()));

        let search_engine = create_disk_index_searcher::<GraphDataF32VectorUnitData>(
            CreateDiskIndexSearcherParams {
                pq_pivot_file_path: TEST_PQ_PIVOT_128DIM,
                pq_compressed_file_path: TEST_PQ_COMPRESSED_128DIM,
                index_path: TEST_INDEX_128DIM,
                index_path_prefix: TEST_INDEX_PREFIX_128DIM,
                ..Default::default()
            },
            &storage_provider,
        );

        let query = vec![0f32; 128];
        let return_list_size = 10u32;
        let search_list_size = return_list_size - 1;

        let result = search_engine
            .search(
                &query,
                return_list_size,
                search_list_size,
                None,
                SearchMode::graph(),
            )
            .await;

        match result {
            Err(_) => {}
            Ok(_) => panic!("Expected error when search_list_size < return_list_size"),
        }

        match search_engine
            .search_with_indexed_vectors(
                &query,
                return_list_size,
                search_list_size,
                None,
                SearchMode::graph(),
            )
            .await
        {
            Err(error) => assert_eq!(error_kind(&error), ErrorKind::IndexError),
            Ok(_) => panic!("Expected error when search_list_size < return_list_size"),
        }
    }

    #[tokio::test]
    async fn test_disk_search_beam_search() {
        let storage_provider = Arc::new(VirtualStorageProvider::new_overlay(test_data_root()));

        let search_engine = create_disk_index_searcher::<GraphDataF32VectorUnitData>(
            CreateDiskIndexSearcherParams {
                pq_pivot_file_path: TEST_PQ_PIVOT,
                pq_compressed_file_path: TEST_PQ_COMPRESSED,
                index_path: TEST_INDEX,
                index_path_prefix: TEST_INDEX_PREFIX,
                ..Default::default()
            },
            &storage_provider,
        );

        let query_vector: &[f32] = &[1f32; 128];
        let k = 10;
        let mut indices = vec![0u32; k];
        let mut distances = vec![0f32; k];
        let mut associated_data = vec![(); k];

        let mut result_output_buffer =
            SearchOutput::new(&mut indices, &mut distances, &mut associated_data, None).unwrap();
        let io_tracker = IOTracker::default();
        let strategy =
            search_engine.search_strategy(&io_tracker, PostprocessStrategy::AcceptAll, false);
        let mut search_record = VisitedSearchRecord::new(0);
        let search_params = Knn::new(10, Some(4)).unwrap();
        let recorded_search =
            diskann::graph::search::RecordedKnn::new(search_params, &mut search_record);

        let mut accessor =
            DiskAccessor::new(&search_engine.provider, query_vector, &strategy).unwrap();
        let post_processor = accessor.default_post_processor();

        graph::search::Search::search(
            recorded_search,
            &mut accessor,
            post_processor,
            &mut result_output_buffer,
        )
        .await
        .unwrap();

        let ids = search_record
            .visited
            .iter()
            .map(|n| *n.id())
            .collect::<Vec<_>>();

        const EXPECTED_NODES: [u32; 18] = [
            72, 118, 108, 86, 84, 152, 170, 82, 114, 87, 207, 176, 79, 153, 67, 165, 141, 180,
        ]; //Expected nodes for query = [1f32; 128] with beam_width=4

        assert_eq!(ids, &EXPECTED_NODES);

        let search_list_size = 10;
        let result = search_engine
            .search(
                query_vector,
                k as u32,
                search_list_size,
                Some(4),
                SearchMode::graph(),
            )
            .await;
        assert!(result.is_ok(), "Expected search to succeed");
        let search_result = result.unwrap();
        assert_eq!(
            search_result.results.len(),
            k,
            "Expected result count to match"
        );
        assert_eq!(
            indices,
            vec![152, 72, 170, 118, 87, 165, 79, 141, 108, 86],
            "Expected indices to match"
        );
    }

    #[tokio::test]
    async fn test_disk_search_determinant_diversity() {
        let storage_provider = Arc::new(VirtualStorageProvider::new_overlay(test_data_root()));
        let search_engine = create_disk_index_searcher::<GraphDataF32VectorUnitData>(
            CreateDiskIndexSearcherParams {
                pq_pivot_file_path: TEST_PQ_PIVOT,
                pq_compressed_file_path: TEST_PQ_COMPRESSED,
                index_path: TEST_INDEX,
                index_path_prefix: TEST_INDEX_PREFIX,
                ..Default::default()
            },
            &storage_provider,
        );

        let query_vector: [f32; 128] = [1f32; 128];
        let return_list_size = 10u32;
        let search_list_size = 20u32;

        // Baseline: no post-processor. Det-div selects from the same L=20 candidate pool,
        // so all det-div IDs must be a subset of the baseline candidates.
        let baseline = search_engine
            .search(
                &query_vector,
                search_list_size,
                search_list_size,
                Some(4),
                SearchMode::graph(),
            )
            .await
            .unwrap();
        let baseline_ids: std::collections::HashSet<u32> =
            baseline.results.iter().map(|r| r.vertex_id).collect();
        let baseline_top1 = baseline
            .results
            .first()
            .expect("baseline returned no results");

        // Run with determinant-diversity post-processor (default-ish params).
        let params = DeterminantDiversityParams::new(2.0, 0.01).unwrap();
        let result = search_engine
            .search(
                &query_vector,
                return_list_size,
                search_list_size,
                Some(4),
                SearchMode::diverse_graph(params),
            )
            .await
            .unwrap();
        let indexed = search_engine
            .search_with_indexed_vectors(
                &query_vector,
                return_list_size,
                search_list_size,
                Some(4),
                SearchMode::diverse_graph(params),
            )
            .await
            .unwrap();
        let source = load_source_data(storage_provider.as_ref(), TEST_DATA_FILE);
        assert_indexed_search_results_match(&result, &indexed, &source);

        let det_div_ids: Vec<u32> = result.results.iter().map(|r| r.vertex_id).collect();

        assert_eq!(
            det_div_ids.len(),
            return_list_size as usize,
            "det-div should return k results when the candidate pool is large enough"
        );
        for id in &det_div_ids {
            assert!(
                baseline_ids.contains(id),
                "det-div selected id {} that is not in the search candidate pool",
                id
            );
        }

        let mut unique = std::collections::HashSet::new();
        for id in &det_div_ids {
            assert!(unique.insert(*id), "det-div produced duplicate id {}", id);
        }

        // Greedy det-div with power > 0 and eta > 0 selects the highest-similarity
        // candidate first.
        assert_eq!(
            result.results[0].vertex_id, baseline_top1.vertex_id,
            "det-div top-1 should be the nearest neighbor (highest similarity)"
        );

        // Pure greedy orthogonalization (eta == 0) should also produce a valid subset.
        let pure_params = DeterminantDiversityParams::new(2.0, 0.0).unwrap();
        let pure_result = search_engine
            .search(
                &query_vector,
                return_list_size,
                search_list_size,
                Some(4),
                SearchMode::diverse_graph(pure_params),
            )
            .await
            .unwrap();
        let pure_ids: Vec<u32> = pure_result.results.iter().map(|r| r.vertex_id).collect();
        for id in &pure_ids {
            assert!(
                baseline_ids.contains(id),
                "det-div(eta=0) selected id {} that is not in the search candidate pool",
                id
            );
        }

        // The vector_filter is honored by det-div: filter out the baseline top-1 and
        // verify it is excluded from the det-div results.
        let excluded = baseline_top1.vertex_id;
        let filtered = search_engine
            .search(
                &query_vector,
                return_list_size,
                search_list_size,
                Some(4),
                SearchMode::diverse_graph_filtered(move |id: &u32| *id != excluded, params),
            )
            .await
            .unwrap();
        let filtered_ids: Vec<u32> = filtered.results.iter().map(|r| r.vertex_id).collect();
        assert!(
            !filtered_ids.contains(&excluded),
            "det-div results must respect the vector filter"
        );
    }

    #[cfg(feature = "experimental_diversity_search")]
    #[tokio::test]
    async fn test_disk_search_diversity_search() {
        use diskann::graph::search::DiverseSearchParams;
        use diskann::neighbor::AttributeValueProvider;
        use std::collections::HashMap;

        // Simple test attribute provider
        #[derive(Debug, Clone)]
        struct TestAttributeProvider {
            attributes: HashMap<u32, u32>,
        }
        impl TestAttributeProvider {
            fn new() -> Self {
                Self {
                    attributes: HashMap::new(),
                }
            }
            fn insert(&mut self, id: u32, attribute: u32) {
                self.attributes.insert(id, attribute);
            }
        }
        impl diskann::HasId for TestAttributeProvider {
            type Id = u32;
        }

        impl AttributeValueProvider for TestAttributeProvider {
            type Value = u32;

            fn get(&self, id: Self::Id) -> Option<Self::Value> {
                self.attributes.get(&id).copied()
            }
        }

        let storage_provider = Arc::new(VirtualStorageProvider::new_overlay(test_data_root()));

        let search_engine = create_disk_index_searcher::<GraphDataF32VectorUnitData>(
            CreateDiskIndexSearcherParams {
                pq_pivot_file_path: TEST_PQ_PIVOT,
                pq_compressed_file_path: TEST_PQ_COMPRESSED,
                index_path: TEST_INDEX,
                index_path_prefix: TEST_INDEX_PREFIX,
                ..Default::default()
            },
            &storage_provider,
        );

        let query_vector: [f32; 128] = [1f32; 128];

        // Create attribute provider with random labels (1 to 3) for all vectors
        let mut attribute_provider = TestAttributeProvider::new();
        let num_vectors = 256; // Number of vectors in the test dataset
        for i in 0..num_vectors {
            // Assign labels 1-3 based on modulo to ensure distribution
            let label = (i % 15) + 1;
            attribute_provider.insert(i, label);
        }
        // Wrap in Arc once to avoid cloning the HashMap later
        let attribute_provider = std::sync::Arc::new(attribute_provider);

        let original_k = 10;
        let mut indices = vec![0u32; original_k];
        let mut distances = vec![0f32; original_k];
        let mut associated_data = vec![(); original_k];

        let mut result_output_buffer =
            SearchOutput::new(&mut indices, &mut distances, &mut associated_data, None).unwrap();
        let io_tracker = IOTracker::default();
        let strategy =
            search_engine.search_strategy(&io_tracker, PostprocessStrategy::AcceptAll, false);

        // Create diverse search parameters with attribute provider
        let diverse_params = DiverseSearchParams::new(
            0, // diverse_attribute_id
            3, // diverse_results_k
            original_k,
            attribute_provider.clone(),
        )
        .unwrap();

        let search_params = Knn::new(20, None).unwrap();

        let diverse_search =
            diskann::graph::search::Diverse::new(search_params, diverse_params).unwrap();

        let mut accessor =
            DiskAccessor::new(&search_engine.provider, &query_vector, &strategy).unwrap();

        let post_process = accessor.default_post_processor();
        let stats = <_ as diskann::graph::search::Search<_>>::search(
            diverse_search,
            &mut accessor,
            post_process,
            &mut result_output_buffer,
        )
        .await
        .unwrap();

        // Verify that search was performed and returned some results
        assert!(
            stats.result_count > 0,
            "Expected to get some results during diversity search"
        );

        let search_list_size = 20;
        let diverse_results_k = 1;
        let diverse_params = DiverseSearchParams::new(
            0, // diverse_attribute_id
            diverse_results_k,
            original_k,
            attribute_provider.clone(),
        )
        .unwrap();

        // Test diverse search using the search API
        let mut indices2 = vec![0u32; original_k];
        let mut distances2 = vec![0f32; original_k];
        let mut associated_data2 = vec![(); original_k];
        let mut result_output_buffer2 =
            SearchOutput::new(&mut indices2, &mut distances2, &mut associated_data2, None).unwrap();
        let io_tracker2 = IOTracker::default();
        let strategy2 =
            search_engine.search_strategy(&io_tracker2, PostprocessStrategy::AcceptAll, false);

        let search_params2 = Knn::new(search_list_size as usize, None).unwrap();
        let diverse_search2 =
            diskann::graph::search::Diverse::new(search_params2, diverse_params).unwrap();

        let mut accessor =
            DiskAccessor::new(&search_engine.provider, &query_vector, &strategy2).unwrap();

        let stats = <_ as diskann::graph::search::Search<_>>::search(
            diverse_search2,
            &mut accessor,
            post_process,
            &mut result_output_buffer2,
        )
        .await
        .unwrap();

        // let stats = search_engine
        //     .index
        //     .search(
        //         diverse_search2,
        //         &strategy2,
        //         &DefaultContext,
        //         query_vector.as_slice(),
        //         &mut result_output_buffer2,
        //     )
        //     .await
        //     .unwrap();

        // Verify results
        assert!(
            stats.result_count > 0,
            "Expected diversity search to return results"
        );
        assert!(
            stats.result_count <= original_k as u32,
            "Expected result count to be <= {}",
            original_k
        );

        // Verify that we got some results
        assert!(
            stats.result_count > 0,
            "Expected to get some search results"
        );

        // Print search results with their attributes
        println!("\n=== Diversity Search Results ===");
        println!("Query: [1f32; 128]");
        println!("diverse_results_k: {}", diverse_results_k);
        println!("Total results: {}\n", stats.result_count);
        println!("{:<10} {:<15} {:<10}", "Vertex ID", "Distance", "Label");
        println!("{}", "-".repeat(35));
        for i in 0..stats.result_count as usize {
            let attribute_value = attribute_provider.get(indices2[i]).unwrap_or(0);
            println!(
                "{:<10} {:<15.2} {:<10}",
                indices2[i], distances2[i], attribute_value
            );
        }

        // Verify that distances are non-negative and sorted
        for i in 0..(stats.result_count as usize).saturating_sub(1) {
            assert!(distances2[i] >= 0.0, "Expected non-negative distance");
            assert!(
                distances2[i] <= distances2[i + 1],
                "Expected distances to be sorted in ascending order"
            );
        }

        // Verify diversity: Check that we have diverse attribute values in the results
        let mut attribute_counts = HashMap::new();
        for item in indices2.iter().take(stats.result_count as usize) {
            if let Some(attribute_value) = attribute_provider.get(*item) {
                *attribute_counts.entry(attribute_value).or_insert(0) += 1;
            }
        }

        // Print attribute distribution
        println!("\n=== Attribute Distribution ===");
        let mut sorted_attrs: Vec<_> = attribute_counts.iter().collect();
        sorted_attrs.sort_by_key(|(k, _)| *k);
        for (attribute_value, count) in &sorted_attrs {
            println!(
                "Label {}: {} occurrences (max allowed: {})",
                attribute_value, count, diverse_results_k
            );
        }
        println!("Total unique labels: {}", attribute_counts.len());
        println!("================================\n");

        // With diverse_results_k = 5, we expect at most 5 results per attribute value
        for (attribute_value, count) in &attribute_counts {
            println!(
                "Assert: Label {} has {} occurrences (max: {})",
                attribute_value, count, diverse_results_k
            );
            assert!(
                *count <= diverse_results_k,
                "Attribute value {} appears {} times, which exceeds diverse_results_k of {}",
                attribute_value,
                count,
                diverse_results_k
            );
        }

        // Verify that we have multiple different attribute values (diversity)
        // With 3 possible labels and diverse_results_k=5, we should see at least 2 different labels
        println!(
            "Assert: Found {} unique labels (expected at least 2)",
            attribute_counts.len()
        );
        assert!(
            attribute_counts.len() >= 2,
            "Expected at least 2 different attribute values for diversity, got {}",
            attribute_counts.len()
        );
    }

    #[rstest]
    // This case checks expected behavior of unfiltered search.
    #[case(
        |_id: &u32| true,
        false,
        10,
        vec![152, 118, 72, 170, 87, 141, 79, 207, 124, 86],
        vec![256101.7, 256675.3, 256709.69, 256712.5, 256760.08, 256958.5, 257006.1, 257025.7, 257105.67, 257107.67],
        false,
    )]
    // This case validates post-filtering using 2 ids which are not present in the unfiltered result set.
    // It is expected that the post-filtering will return an empty result
    #[case(
        |id: &u32| *id == 0 || *id == 1,
        false,
        0,
        vec![0; 10],
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        false,
    )]
    // This case validates pre-filtering using 2 ids which are not present in the unfiltered result set.
    // It is expected that the pre-filtering will do search over matching ids.
    // It also verifies indexed-vector output for FlatScan.
    #[case(
        |id: &u32| *id == 0 || *id == 1,
        true,
        2,
        vec![1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        vec![257247.28, 258179.28, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        true,
    )]
    // This case validates post-filtering using 3 ids from the unfiltered result set.
    // It is expected that the post-filtering will filter out non-matching ids.
    // It also verifies indexed-vector output and partial-result alignment for Graph.
    #[case(
        |id: &u32| *id == 72 || *id == 87 || *id == 170,
        false,
        3,
        vec![72, 170, 87, 0, 0, 0, 0, 0, 0, 0],
        vec![256709.69, 256712.5, 256760.08, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        true,
    )]
    // This case validates pre-filtering using 3 ids from the unfiltered result set.
    // It is expected that the pre-filtering will do search over matching ids
    #[case(
        |id: &u32| *id == 72 || *id == 87 || *id == 170,
        true,
        3,
        vec![72, 170, 87, 0, 0, 0, 0, 0, 0, 0],
        vec![256709.69, 256712.5, 256760.08, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        false,
    )]
    #[tokio::test]
    async fn test_search_with_vector_filter(
        #[case] vector_filter: fn(&u32) -> bool,
        #[case] is_flat_search: bool,
        #[case] expected_result_count: u32,
        #[case] expected_indices: Vec<u32>,
        #[case] expected_distances: Vec<f32>,
        #[case] check_indexed_vectors: bool,
    ) {
        let check_distances = |got: &[f32], expected: &[f32]| -> bool {
            assert_eq!(got.len(), expected.len());
            for (i, (g, e)) in std::iter::zip(got.iter(), expected.iter()).enumerate() {
                if (g - e).abs() > SIFT_DISTANCE_ABS_TOLERANCE {
                    panic!(
                        "distances differ at position {} by more than {}\n\n\
                         got: {:?}\nexpected: {:?}",
                        i, SIFT_DISTANCE_ABS_TOLERANCE, got, expected,
                    );
                }
            }
            true
        };

        let storage_provider = Arc::new(VirtualStorageProvider::new_overlay(test_data_root()));

        let search_engine = create_disk_index_searcher::<GraphDataF32VectorUnitData>(
            CreateDiskIndexSearcherParams {
                pq_pivot_file_path: TEST_PQ_PIVOT_128DIM,
                pq_compressed_file_path: TEST_PQ_COMPRESSED_128DIM,
                index_path: TEST_INDEX_128DIM,
                index_path_prefix: TEST_INDEX_PREFIX_128DIM,
                ..Default::default()
            },
            &storage_provider,
        );
        let query = vec![0.1f32; 128];

        // Reconstruct `SearchMode` for each search. `vector_filter` is a `fn` pointer
        // (Copy), so each call reconstructs a fresh mode with the same filter.
        let make_mode = || -> SearchMode<'static> {
            if is_flat_search {
                SearchMode::flat_filtered(vector_filter)
            } else {
                SearchMode::graph_filtered(vector_filter)
            }
        };

        let result_with_filter = search_engine
            .search(
                &query,
                10,
                10,
                None, // beam_width
                make_mode(),
            )
            .await;

        assert!(result_with_filter.is_ok(), "Expected search to succeed");
        let result_with_filter_unwrapped = result_with_filter.unwrap();
        assert_eq!(
            result_with_filter_unwrapped.stats.result_count, expected_result_count,
            "Expected result count to match"
        );
        let actual_indices = result_with_filter_unwrapped
            .results
            .iter()
            .map(|x| x.vertex_id)
            .collect::<Vec<_>>();
        assert_eq!(
            actual_indices, expected_indices,
            "Expected indices to match"
        );
        let actual_distances = result_with_filter_unwrapped
            .results
            .iter()
            .map(|x| x.distance)
            .collect::<Vec<_>>();
        assert!(
            check_distances(&actual_distances, &expected_distances),
            "Expected distances to match"
        );

        if check_indexed_vectors {
            let indexed = search_engine
                .search_with_indexed_vectors(&query, 10, 10, None, make_mode())
                .await
                .unwrap();
            let source = load_source_data(storage_provider.as_ref(), TEST_DATA_FILE);
            assert_indexed_search_results_match(&result_with_filter_unwrapped, &indexed, &source);
        }
    }

    #[tokio::test]
    async fn unfiltered_flat_scan_matches_baseline() {
        let storage_provider = Arc::new(VirtualStorageProvider::new_overlay(test_data_root()));
        let search_engine = create_disk_index_searcher::<GraphDataF32VectorUnitData>(
            CreateDiskIndexSearcherParams {
                pq_pivot_file_path: TEST_PQ_PIVOT_128DIM,
                pq_compressed_file_path: TEST_PQ_COMPRESSED_128DIM,
                index_path: TEST_INDEX_128DIM,
                index_path_prefix: TEST_INDEX_PREFIX_128DIM,
                ..Default::default()
            },
            &storage_provider,
        );

        let result = search_engine
            .search(&[0.1; 128], 10, 10, None, SearchMode::flat())
            .await
            .unwrap();

        let expected = [
            (152, 256101.7),
            (115, 256400.48),
            (98, 256451.28),
            (73, 256572.89),
            (20, 256623.28),
            (173, 256636.9),
            (95, 256661.28),
            (137, 256673.7),
            (118, 256675.3),
            (72, 256709.69),
        ];
        assert_eq!(result.results.len(), expected.len());
        for (index, (actual, (expected_id, expected_distance))) in
            std::iter::zip(&result.results, expected).enumerate()
        {
            assert_eq!(
                actual.vertex_id, expected_id,
                "flat baseline ID mismatch at result {index}",
            );
            assert!(
                (actual.distance - expected_distance).abs() <= SIFT_DISTANCE_ABS_TOLERANCE,
                "flat baseline distance mismatch at result {index}: expected \
                 {expected_distance}, got {}",
                actual.distance,
            );
        }

        assert!(
            result
                .results
                .windows(2)
                .all(|pair| pair[0].distance <= pair[1].distance)
        );
        assert_eq!(result.stats.cmps, 256);
        assert_eq!(result.stats.result_count, 10);
    }

    #[tokio::test]
    async fn flat_filter_runs_once_per_point() {
        let storage_provider = Arc::new(VirtualStorageProvider::new_overlay(test_data_root()));
        let search_engine = create_disk_index_searcher::<GraphDataF32VectorUnitData>(
            CreateDiskIndexSearcherParams {
                pq_pivot_file_path: TEST_PQ_PIVOT_128DIM,
                pq_compressed_file_path: TEST_PQ_COMPRESSED_128DIM,
                index_path: TEST_INDEX_128DIM,
                index_path_prefix: TEST_INDEX_PREFIX_128DIM,
                ..Default::default()
            },
            &storage_provider,
        );
        let calls = AtomicUsize::new(0);

        let result = search_engine
            .search(
                &[0.1; 128],
                10,
                10,
                None,
                SearchMode::flat_filtered(|id| {
                    calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    id % 64 == 0
                }),
            )
            .await
            .unwrap();

        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 256);
        assert_eq!(result.stats.cmps, 4);
        assert_eq!(result.stats.result_count, 4);
        assert!(result.results.iter().all(|item| item.vertex_id % 64 == 0));
    }

    #[tokio::test]
    async fn graph_and_flat_queries_isolate_pooled_query_state() {
        let storage_provider = Arc::new(VirtualStorageProvider::new_overlay(test_data_root()));
        let search_engine = create_disk_index_searcher::<GraphDataF32VectorUnitData>(
            CreateDiskIndexSearcherParams {
                pq_pivot_file_path: TEST_PQ_PIVOT_128DIM,
                pq_compressed_file_path: TEST_PQ_COMPRESSED_128DIM,
                index_path: TEST_INDEX_128DIM,
                index_path_prefix: TEST_INDEX_PREFIX_128DIM,
                ..Default::default()
            },
            &storage_provider,
        );

        let graph_before = search_engine
            .search(&[0.1; 128], 10, 10, None, SearchMode::graph())
            .await
            .unwrap();
        let flat_before = search_engine
            .search(&[0.9; 128], 10, 10, None, SearchMode::flat())
            .await
            .unwrap();
        let graph_after = search_engine
            .search(&[0.1; 128], 10, 10, None, SearchMode::graph())
            .await
            .unwrap();
        let flat_after = search_engine
            .search(&[0.9; 128], 10, 10, None, SearchMode::flat())
            .await
            .unwrap();

        let assert_same = |before: &SearchResult<()>, after: &SearchResult<()>| {
            assert_eq!(before.stats.cmps, after.stats.cmps);
            assert_eq!(before.results.len(), after.results.len());
            for (before, after) in std::iter::zip(&before.results, &after.results) {
                assert_eq!(before.vertex_id, after.vertex_id);
                assert_eq!(before.distance, after.distance);
            }
        };
        assert_same(&graph_before, &graph_after);
        assert_same(&flat_before, &flat_after);
    }

    // ===========================================================================
    // Inline filter + AdaptiveL behavioral tests
    // ===========================================================================
    //
    // Two basic invariants from the design review:
    //
    // 1. `adaptive_l = Some(_)` with an always-true predicate visits every
    //    candidate as a "match," computes specificity = 100%, never triggers
    //    a resize, and produces the same top-k as plain `Knn`. This is the
    //    "no-op equivalence" guard.
    //
    // 2. `adaptive_l = Some(_)` with a selective predicate must produce a
    //    valid result set whose IDs all satisfy the predicate. Doesn't assert
    //    recall@k (would need filter-selective ground truth) — just that the
    //    inline path runs end-to-end and produces filter-conforming output.

    #[tokio::test]
    async fn test_adaptive_l_with_no_filter_matches_plain_knn() {
        let storage_provider = Arc::new(VirtualStorageProvider::new_overlay(test_data_root()));
        let search_engine = create_disk_index_searcher::<GraphDataF32VectorUnitData>(
            CreateDiskIndexSearcherParams {
                pq_pivot_file_path: TEST_PQ_PIVOT_128DIM,
                pq_compressed_file_path: TEST_PQ_COMPRESSED_128DIM,
                index_path: TEST_INDEX_128DIM,
                index_path_prefix: TEST_INDEX_PREFIX_128DIM,
                ..Default::default()
            },
            &storage_provider,
        );
        let query = vec![0.1f32; 128];

        let plain = search_engine
            .search(&query, 10, 10, None, SearchMode::graph())
            .await
            .expect("plain Knn must succeed");

        let inline_no_filter = search_engine
            .search(
                &query,
                10,
                10,
                None,
                SearchMode::inline_filter(
                    |_| true,
                    Some(AdaptiveL::new(10, 16.0).expect("valid AdaptiveL")),
                ),
            )
            .await
            .expect("inline filter with accept-all predicate must succeed");

        let plain_ids: Vec<u32> = plain.results.iter().map(|r| r.vertex_id).collect();
        let inline_ids: Vec<u32> = inline_no_filter
            .results
            .iter()
            .map(|r| r.vertex_id)
            .collect();

        assert_eq!(
            plain.stats.result_count, inline_no_filter.stats.result_count,
            "no-filter inline path must return same result count as plain Knn"
        );
        assert_eq!(
            plain_ids, inline_ids,
            "no-filter inline path must return the same top-k IDs as plain Knn"
        );
    }

    #[tokio::test]
    async fn test_adaptive_l_with_selective_predicate_returns_only_matches() {
        let storage_provider = Arc::new(VirtualStorageProvider::new_overlay(test_data_root()));
        let search_engine = create_disk_index_searcher::<GraphDataF32VectorUnitData>(
            CreateDiskIndexSearcherParams {
                pq_pivot_file_path: TEST_PQ_PIVOT_128DIM,
                pq_compressed_file_path: TEST_PQ_COMPRESSED_128DIM,
                index_path: TEST_INDEX_128DIM,
                index_path_prefix: TEST_INDEX_PREFIX_128DIM,
                ..Default::default()
            },
            &storage_provider,
        );
        let query = vec![0.1f32; 128];
        // Predicate from `test_search_with_vector_filter::case_4` — three IDs
        // known to be in the unfiltered top-10 for this query+fixture.
        let predicate = |id: &u32| *id == 72 || *id == 87 || *id == 170;

        let result = search_engine
            .search(
                &query,
                10,
                10,
                None,
                SearchMode::inline_filter(
                    predicate,
                    Some(AdaptiveL::new(10, 16.0).expect("valid AdaptiveL")),
                ),
            )
            .await
            .expect("inline filter search with AdaptiveL must succeed");
        let indexed = search_engine
            .search_with_indexed_vectors(
                &query,
                10,
                10,
                None,
                SearchMode::inline_filter(
                    predicate,
                    Some(AdaptiveL::new(10, 16.0).expect("valid AdaptiveL")),
                ),
            )
            .await
            .expect("indexed-vector inline filter search with AdaptiveL must succeed");
        let source = load_source_data(storage_provider.as_ref(), TEST_DATA_FILE);
        assert_indexed_search_results_match(&result, &indexed, &source);

        // `result.results` is pre-allocated to `return_list_size`; only the
        // first `result_count` entries are populated. The trailing entries
        // are default zeros — not search output — so slice before asserting.
        let count = result.stats.result_count as usize;
        let ids: Vec<u32> = result
            .results
            .iter()
            .take(count)
            .map(|r| r.vertex_id)
            .collect();
        for id in &ids {
            assert!(
                predicate(id),
                "AdaptiveL result must only contain predicate-matching IDs; got {id} in {ids:?}"
            );
        }
        assert!(
            !ids.is_empty(),
            "AdaptiveL on a fixture with reachable matches must return at least one match"
        );
    }

    #[tokio::test]
    async fn test_beam_search_respects_io_limit() {
        let io_limit = 11; // Set a small IO limit for testing
        let storage_provider = Arc::new(VirtualStorageProvider::new_overlay(test_data_root()));

        let search_engine = create_disk_index_searcher::<GraphDataF32VectorUnitData>(
            CreateDiskIndexSearcherParams {
                pq_pivot_file_path: TEST_PQ_PIVOT,
                pq_compressed_file_path: TEST_PQ_COMPRESSED,
                index_path: TEST_INDEX,
                index_path_prefix: TEST_INDEX_PREFIX,
                io_limit,
                ..Default::default()
            },
            &storage_provider,
        );
        let query_vector: &[f32] = &[1f32; 128];

        let k = 10;
        let mut indices = vec![0u32; k];
        let mut distances = vec![0f32; k];
        let mut associated_data = vec![(); k];

        let mut result_output_buffer =
            SearchOutput::new(&mut indices, &mut distances, &mut associated_data, None).unwrap();

        let io_tracker = IOTracker::default();
        let strategy =
            search_engine.search_strategy(&io_tracker, PostprocessStrategy::AcceptAll, false);

        let mut search_record = VisitedSearchRecord::new(0);
        let search_params = Knn::new(10, Some(4)).unwrap();
        let recorded_search =
            diskann::graph::search::RecordedKnn::new(search_params, &mut search_record);

        let mut accessor =
            DiskAccessor::new(&search_engine.provider, query_vector, &strategy).unwrap();
        let post_processor = accessor.default_post_processor();
        <_ as graph::search::Search<_>>::search(
            recorded_search,
            &mut accessor,
            post_processor,
            &mut result_output_buffer,
        )
        .await
        .unwrap();

        let visited_ids = search_record
            .visited
            .iter()
            .map(|n| *n.id())
            .collect::<Vec<_>>();

        let query_stats = strategy.io_tracker;
        //Verify the IO limit was respected
        assert!(
            query_stats.io_count() <= io_limit,
            "Expected IO operations to be <= {}, but got {}",
            io_limit,
            query_stats.io_count()
        );

        const EXPECTED_NODES: [u32; 17] = [
            72, 118, 108, 86, 84, 152, 170, 82, 114, 87, 207, 176, 79, 153, 67, 165, 141,
        ]; //Expected nodes for query = [1f32; 128] with beam_width=4

        // Count matching results
        let mut matching_count = 0;
        for expected_node in EXPECTED_NODES.iter() {
            if visited_ids.contains(expected_node) {
                matching_count += 1;
            }
        }

        // Calculate recall
        let recall = (matching_count as f32 / EXPECTED_NODES.len() as f32) * 100.0;

        //Verify the recall is above 60%. The threshold her eis arbitrary, just to make sure when
        // search hits io_limit that it doesn't break and the recall degrades gracefully
        assert!(recall >= 60.0, "Match percentage is below 60%: {}", recall);
    }

    #[rstest]
    #[case(0, 1)]
    #[case(0, 4)]
    #[case(0, 8)]
    #[case(32, 4)]
    #[case(32, 8)]
    #[tokio::test]
    async fn test_pipeann_dyn_search_matches_truth_and_indexed_vectors(
        #[case] num_nodes_to_cache: usize,
        #[case] max_width: usize,
    ) {
        let storage_provider = Arc::new(VirtualStorageProvider::new_overlay(test_data_root()));
        let caching_strategy = if num_nodes_to_cache > 0 {
            CachingStrategy::StaticCacheWithBfsNodes(num_nodes_to_cache)
        } else {
            CachingStrategy::None
        };
        let search_engine = create_disk_index_searcher::<GraphDataF32VectorUnitData>(
            CreateDiskIndexSearcherParams {
                pq_pivot_file_path: TEST_PQ_PIVOT_128DIM,
                pq_compressed_file_path: TEST_PQ_COMPRESSED_128DIM,
                index_path: TEST_INDEX_128DIM,
                index_path_prefix: TEST_INDEX_PREFIX_128DIM,
                caching_strategy,
                ..Default::default()
            },
            &storage_provider,
        );

        let queries = read_bin::<f32>(
            &mut storage_provider
                .open_reader(TEST_QUERY_10PTS_128DIM)
                .unwrap(),
        )
        .unwrap();
        let exact_gt = load_query_result(
            storage_provider.as_ref(),
            "/disk_index_search/disk_index_10pts_idx_uint32_exact_ground_truth.bin",
        );
        let source = load_source_data(storage_provider.as_ref(), TEST_DATA_FILE);

        let k = 10usize;
        let l = 30usize;
        let mut pipe_exact_hits = 0usize;

        for (i, query) in queries.rows().enumerate() {
            let graph_res = search_engine
                .search(
                    query,
                    k as u32,
                    l as u32,
                    Some(max_width),
                    SearchMode::graph(),
                )
                .await
                .unwrap();
            let result = search_engine
                .search(
                    query,
                    k as u32,
                    l as u32,
                    Some(max_width),
                    SearchMode::pipelined_graph(),
                )
                .await
                .unwrap();
            assert_eq!(result.stats.result_count, k as u32);
            assert!(result.stats.query_statistics.total_io_operations > 0);
            assert!(result.stats.query_statistics.search_hops > 0);

            if max_width == 1 {
                let pipe_ids: Vec<u32> = result.results.iter().map(|r| r.vertex_id).collect();
                let graph_ids: Vec<u32> = graph_res.results.iter().map(|r| r.vertex_id).collect();
                assert_eq!(
                    pipe_ids, graph_ids,
                    "W=1 pipelined search should match W=1 lock-step graph search identically"
                );
            }

            let indexed = search_engine
                .search_with_indexed_vectors(
                    query,
                    k as u32,
                    l as u32,
                    Some(max_width),
                    SearchMode::pipelined_graph(),
                )
                .await
                .unwrap();
            assert_indexed_search_results_match(&result, &indexed, &source);

            let gt_slice = &exact_gt[i * k..(i + 1) * k];
            pipe_exact_hits += result
                .results
                .iter()
                .filter(|item| gt_slice.contains(&item.vertex_id))
                .count();
        }

        let pipe_recall = pipe_exact_hits as f32 / (queries.nrows() * k) as f32;
        assert!(
            pipe_recall >= 0.90,
            "PipeANN-Dyn exact recall {pipe_recall:.3} below 0.90 (cache={num_nodes_to_cache}, W={max_width})"
        );
    }

    #[tokio::test]
    async fn test_pipeann_dyn_filtered_and_io_limit() {
        let storage_provider = Arc::new(VirtualStorageProvider::new_overlay(test_data_root()));

        // Filtered pipelined search: every returned ID must satisfy the predicate.
        let search_engine = create_disk_index_searcher::<GraphDataF32VectorUnitData>(
            CreateDiskIndexSearcherParams {
                pq_pivot_file_path: TEST_PQ_PIVOT_128DIM,
                pq_compressed_file_path: TEST_PQ_COMPRESSED_128DIM,
                index_path: TEST_INDEX_128DIM,
                index_path_prefix: TEST_INDEX_PREFIX_128DIM,
                caching_strategy: CachingStrategy::StaticCacheWithBfsNodes(16),
                ..Default::default()
            },
            &storage_provider,
        );

        let queries = read_bin::<f32>(
            &mut storage_provider
                .open_reader(TEST_QUERY_10PTS_128DIM)
                .unwrap(),
        )
        .unwrap();
        let query = queries.row(0);

        let filtered = search_engine
            .search(
                query,
                5,
                30,
                Some(4),
                SearchMode::pipelined_graph_filtered(|id| id % 2 == 0),
            )
            .await
            .unwrap();
        assert_eq!(filtered.stats.result_count, 5);
        for item in &filtered.results {
            assert_eq!(item.vertex_id % 2, 0, "filter predicate violated");
        }

        // IO limit enforcement: pipeline must respect `search_io_limit` and still succeed.
        let io_limit = 8usize;
        let limited_engine = create_disk_index_searcher::<GraphDataF32VectorUnitData>(
            CreateDiskIndexSearcherParams {
                pq_pivot_file_path: TEST_PQ_PIVOT_128DIM,
                pq_compressed_file_path: TEST_PQ_COMPRESSED_128DIM,
                index_path: TEST_INDEX_128DIM,
                index_path_prefix: TEST_INDEX_PREFIX_128DIM,
                io_limit,
                ..Default::default()
            },
            &storage_provider,
        );
        let limited = limited_engine
            .search(query, 5, 40, Some(8), SearchMode::pipelined_graph())
            .await
            .unwrap();
        assert!(
            limited.stats.query_statistics.total_io_operations as usize <= io_limit,
            "expected IO count <= {io_limit}, got {}",
            limited.stats.query_statistics.total_io_operations
        );
        assert_eq!(limited.stats.result_count, 5);
    }

    #[test]
    fn test_pipeann_dyn_real_aligned_file_reader_multithreaded() {
        let root = test_data_root();
        let disk_index_path = root
            .join("disk_index_search/disk_index_sift_learn_R4_L50_A1.2_truth_search_disk.index")
            .to_string_lossy()
            .into_owned();
        let pivot_path = root
            .join("disk_index_search/disk_index_sift_learn_R4_L50_A1.2_truth_search_pq_pivots.bin")
            .to_string_lossy()
            .into_owned();
        let comp_path = root
            .join(
                "disk_index_search/disk_index_sift_learn_R4_L50_A1.2_truth_search_pq_compressed.bin",
            )
            .to_string_lossy()
            .into_owned();

        let file_storage = diskann_providers::storage::FileStorageProvider;
        let index_reader = DiskIndexReader::new(pivot_path, comp_path, &file_storage).unwrap();
        let factory = DiskVertexProviderFactory::<
            GraphDataF32VectorUnitData,
            AlignedFileReaderFactory,
        >::from_disk_index_path(
            disk_index_path,
            CachingStrategy::StaticCacheWithBfsNodes(16),
        )
        .unwrap();
        let searcher =
            DiskIndexSearcher::new(usize::MAX, &index_reader, factory, Metric::L2).unwrap();

        let virtual_storage = VirtualStorageProvider::new_overlay(root);
        let queries = read_bin::<f32>(
            &mut virtual_storage
                .open_reader(TEST_QUERY_10PTS_128DIM)
                .unwrap(),
        )
        .unwrap();
        let exact_gt = load_query_result(
            &virtual_storage,
            "/disk_index_search/disk_index_10pts_idx_uint32_exact_ground_truth.bin",
        );

        let pool = create_thread_pool(4).unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let total_hits = AtomicUsize::new(0);
        queries
            .par_rows()
            .enumerate()
            .for_each_in_pool(pool.as_ref(), |(i, query)| {
                let res = runtime
                    .block_on(searcher.search(
                        query,
                        10,
                        30,
                        Some(8),
                        SearchMode::pipelined_graph(),
                    ))
                    .unwrap();
                assert_eq!(res.stats.result_count, 10);
                let gt_slice = &exact_gt[i * 10..(i + 1) * 10];
                let hits = res
                    .results
                    .iter()
                    .filter(|item| gt_slice.contains(&item.vertex_id))
                    .count();
                total_hits.fetch_add(hits, std::sync::atomic::Ordering::Relaxed);
            });
        let recall = total_hits.load(std::sync::atomic::Ordering::Relaxed) as f32
            / (queries.nrows() * 10) as f32;
        assert!(
            recall >= 0.90,
            "real OS reader multithreaded PipeANN-Dyn recall {recall:.3} below 0.90"
        );
    }
}
