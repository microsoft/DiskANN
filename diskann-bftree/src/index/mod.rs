/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

mod algorithms;

use std::{
    fmt::Debug,
    future::Future,
    io::{Read, Write},
    num::NonZeroUsize,
    str::FromStr,
    sync::Arc,
};

use diskann_quantization::{
    alloc::{GlobalAllocator, Poly},
    spherical::iface::{self as spherical_iface, try_deserialize, Opaque, Quantizer},
};
use serde::{Deserialize, Serialize};

use bf_tree::{BfTree, Config};
use diskann::{
    default_post_processor,
    error::{ErrorExt, RankedError},
    graph::{
        algorithms::{
            batch,
            inplace_delete::{self, InplaceDeleteMethod},
            insert, SearchStats,
        },
        glue::{self, CopyIds, DefaultPostProcessor},
        search::Knn,
        workingset::map,
        AdjacencyList, Config as GraphConfig, SearchOutputBuffer,
    },
    neighbor::{self, Neighbor},
    utils::VectorRepr,
    ANNError, ANNResult, HasId,
};
use diskann_utils::{
    future::{poll_synchronous, AsyncFriendly, SendFuture},
    lazy_format,
    views::rowmajor::{self, Matrix},
};
use diskann_vector::{distance::Metric, DistanceFunction, PreprocessedDistanceFunction};

use super::{
    neighbors::{NeighborAccessor, NeighborProvider},
    quant::QuantVectorProvider,
    vectors::VectorProvider,
    AccessError, BfTreeId, NoStore,
};
use crate::locks::StripedLocks;
use diskann_providers::storage::{LoadWith, SaveWith, StorageReadProvider, StorageWriteProvider};

///////////
// Index //
///////////

/// A Bf-tree based graph index built around the idea of having up to two layers of vector
/// stores: a full-precision store and an optional quantized store.
///
/// IDs supplied by callers are used directly as graph IDs. Valid IDs for insertion are
/// `0..max_points`. The IDs `max_points..max_points + num_start_points` are reserved for the
/// start points.
///
/// # Type Parameters:
///
/// * `T`: The primitive element type of the full-precision vector. This is typically some
///   type like `f32` or `half::f16`.
///
/// * `Q`: The quantized vector store, which also selects the strategy used for graph
///   operations. See [`QuantStore`]:
///
///   - [`NoStore`]: Search, insert, and delete operate entirely on full-precision vectors.
///     Start points are filtered from search results.
///
///   - [`QuantVectorProvider`]: A Bf-Tree based spherical quantized vector store. Search,
///     insert, and delete operate in the quantized space. Search results are reranked using
///     the full-precision vectors with start points filtered out.
///
/// * `I`: The ID type. See [`BfTreeId`].
///
/// # Examples
///
/// ## Full-Precision Only
///
/// ```
/// use diskann::graph::{self, search::Knn};
/// use diskann_bftree::{Index, IndexParameters, NoStore};
/// use diskann_vector::distance::Metric;
/// use diskann_utils::views::rowmajor::{Owned, Matrix};
/// use bf_tree::Config;
/// use std::num::NonZeroUsize;
///
/// let parameters = IndexParameters {
///     max_points: 5,
///     num_start_points: NonZeroUsize::new(1).unwrap(),
///     dim: 4,
///     metric: Metric::L2,
///     max_degree: 32,
///     vector_provider_config: Config::default(),
///     quant_vector_provider_config: Config::default(),
///     neighbor_list_provider_config: Config::default(),
///     graph_params: None,
///     use_snapshot: false,
/// };
///
/// let graph = graph::config::Builder::new(
///     32,
///     graph::config::MaxDegree::same(),
///     10,
///     Metric::L2.into(),
/// )
/// .build()
/// .unwrap();
///
/// // Create a table that supports 5 points and 1 start point.
/// let start_points = Owned::from_element(1, 4, 0.0f32);
/// let index = Index::<f32, _>::new(parameters, graph, start_points.as_view(), NoStore)
///     .unwrap();
///
/// index.insert(0u32, &[1.0, 0.0, 0.0, 0.0]).unwrap();
/// index.insert(1u32, &[0.0, 1.0, 0.0, 0.0]).unwrap();
///
/// let mut ids = [0u32; 1];
/// let mut distances = [0.0f32; 1];
/// let mut output = diskann::graph::IdDistance::new(&mut ids, &mut distances);
/// let knn = Knn::new(10, None).unwrap();
/// index.search(&[1.0, 0.0, 0.0, 0.0], knn, &mut output).unwrap();
/// assert_eq!(ids[0], 0);
/// ```
///
/// ## Full-Precision and Spherical Quantization
///
/// To create a two-level index with a spherical quantization-based quant vector store,
/// a `Poly<dyn Quantizer>` can be supplied for the `quant_precursor` argument, as this
/// implements the [`CreateQuantProvider`] trait.
/// ```
/// use diskann::graph;
/// use diskann_quantization::{
///     alloc::{GlobalAllocator},
///     algorithms::TransformKind,
///     spherical::{SphericalQuantizer, SupportedMetric, PreScale},
/// };
/// use diskann_utils::views::rowmajor::{Owned, Matrix};
/// use diskann_bftree::{Index, IndexParameters};
/// use diskann_vector::distance::Metric;
/// use bf_tree::Config;
/// use std::num::NonZeroUsize;
/// use rand::rngs::StdRng;
/// use rand::SeedableRng;
///
/// let dim = 4;
/// let data = Owned::from_element(4, dim, 1.0f32);
/// let mut rng = StdRng::seed_from_u64(42);
/// let quantizer = SphericalQuantizer::train(
///     data.as_view(), TransformKind::Null,
///     SupportedMetric::SquaredL2, PreScale::None,
///     &mut rng, GlobalAllocator,
/// )
/// .unwrap()
/// .as_quantizer::<1>()
/// .unwrap();
///
/// let parameters = IndexParameters {
///     max_points: 5,
///     num_start_points: NonZeroUsize::new(1).unwrap(),
///     dim: 4,
///     metric: Metric::L2,
///     max_degree: 32,
///     vector_provider_config: Config::default(),
///     quant_vector_provider_config: Config::default(),
///     neighbor_list_provider_config: Config::default(),
///     graph_params: None,
///     use_snapshot: false,
/// };
///
/// let graph = graph::config::Builder::new(
///     32,
///     graph::config::MaxDegree::same(),
///     10,
///     Metric::L2.into(),
/// )
/// .build()
/// .unwrap();
///
/// // Create a table that supports 5 points and 1 start point.
/// let start_points = Owned::from_element(1, 4, 0.0f32);
/// let index = Index::<f32, _>::new(parameters, graph, start_points.as_view(), quantizer)
///     .unwrap();
/// ```
pub struct Index<T, Q = QuantVectorProvider, I = u32>
where
    T: VectorRepr,
    I: BfTreeId,
{
    // The quant vector store. If `Q == NoStore`, the quantized operations are disabled.
    //
    pub(super) quant_vectors: Q,

    // The full vector store.
    //
    pub(super) full_vectors: VectorProvider<T>,

    // Provider that holds the graph structure as neighbors of vectors.
    //
    pub(crate) neighbor_provider: NeighborProvider<I>,

    // The metric to use for distances
    //
    pub(super) metric: Metric,

    // Configuration for the graph algorithms.
    //
    pub(crate) graph: GraphConfig,

    // Graph configuration parameters for persistence
    //
    pub(crate) graph_params: Option<GraphParams>,

    // Whether CPR snapshot support is enabled for this index's trees.
    pub(crate) use_snapshot: bool,
    // Striped locks serializing writers to a vertex's records.
    //
    // Vector writes (`set`), vector deletes (`delete`), and neighbor writes (`set_neighbors`,
    // `append_vector`, `write_neighbors`) each hold the stripe for one id for the duration of
    // the write and never take a second stripe, so they cannot deadlock. `append_vector` reads
    // and rewrites the list under the stripe, so concurrent appends do not lose edges.
    //
    // Reads take no lock. Each bf-tree read returns a complete record (the old or new value,
    // never a partial write), but there is no atomicity across records:
    //
    // * A vertex's full-precision vector, quantized vector, and neighbor list are separate
    //   records in separate trees. Readers can observe any interleaving of their updates.
    //
    // * `set_neighbors` replaces the whole list. Callers that read a list without the stripe
    //   and later replace it (e.g. pruning in `diskann`'s `add_edge_and_prune`) can drop an
    //   append made to the same vertex in between.
    //
    // * A deleted id is indistinguishable from one that was never written. If the id is
    //   inserted again, in-flight operations that captured it and any in-edges missed by the
    //   delete repair silently observe the new vector.
    pub(crate) locks: StripedLocks,
}

#[derive(Debug, Clone)]
pub struct IndexParameters {
    // The maximum number of valid points that the index can hold.
    pub max_points: usize,

    // The number of start points (frozen points) for graph search entry.
    pub num_start_points: NonZeroUsize,

    // The dimension of the full-precision vectors.
    pub dim: usize,

    // The metric to use for distance computations
    pub metric: Metric,

    // The physical maximum degree (maximum neighbor list capacity per vertex).
    // Callers are responsible for applying any slack factor externally before
    // passing this value. Must be at least the maximum degree of the graph config.
    pub max_degree: u32,

    // bf-tree config for vector provider.
    // bf-tree requires a minimum circular buffer size relative to leaf_page_size:
    //   - Cache-only mode: cb_size_byte >= 4 * leaf_page_size
    //   - Non cache-only mode: cb_size_byte >= 2 * leaf_page_size
    // The default leaf_page_size is 4096 and default cb_size_byte is 32MB.
    pub vector_provider_config: Config,

    // bf-tree config for quant vector provider.
    // Same minimum circular buffer constraint as above.
    pub quant_vector_provider_config: Config,

    // bf-tree config for neighbor list provider.
    // Same minimum circular buffer constraint as above.
    pub neighbor_list_provider_config: Config,

    // Optional graph configuration parameters for persistence
    pub graph_params: Option<GraphParams>,

    // Whether to enable CPR snapshot support on the underlying bf-trees.
    pub use_snapshot: bool,
}

/// Ensure the graph's maximum degree fits within the neighbor store's capacity.
fn validate_graph_config(graph: &GraphConfig, max_degree: u32) -> ANNResult<()> {
    if graph.max_degree_u32().get() > max_degree {
        return Err(ANNError::message(format!(
            "graph config max degree ({}) exceeds the index max degree ({max_degree})",
            graph.max_degree(),
        )));
    }
    Ok(())
}

impl<T, Q, I> Index<T, Q, I>
where
    T: VectorRepr,
    Q: QuantStore<T, I>,
    I: BfTreeId,
{
    /// Construct a new index from empty. Callers of this are required to manually set start
    /// points before performing search tasks.
    fn new_empty<TQ>(
        mut params: IndexParameters,
        graph: GraphConfig,
        quant_precursor: TQ,
    ) -> ANNResult<Self>
    where
        TQ: CreateQuantProvider<Target = Q>,
    {
        validate_graph_config(&graph, params.max_degree)?;

        // Force all configs to match the index-level use_snapshot setting so the
        // underlying bf-trees are always consistent with our snapshot guard.
        params
            .vector_provider_config
            .use_snapshot(params.use_snapshot);
        params
            .neighbor_list_provider_config
            .use_snapshot(params.use_snapshot);
        params
            .quant_vector_provider_config
            .use_snapshot(params.use_snapshot);

        let id_capacity = params
            .max_points
            .checked_add(params.num_start_points.get())
            .ok_or_else(|| {
                ANNError::message("max_points + num_start_points overflows usize".to_string())
            })?;
        crate::id::validate_id_capacity::<I>(id_capacity)?;

        Ok(Self {
            quant_vectors: quant_precursor.create(params.quant_vector_provider_config)?,
            full_vectors: VectorProvider::new_with_config(
                params.max_points,
                params.dim,
                params.num_start_points.get(),
                params.vector_provider_config,
            )?,
            neighbor_provider: NeighborProvider::new_with_config(
                params.max_degree,
                params.neighbor_list_provider_config,
            )?,
            metric: params.metric,
            graph,
            graph_params: params.graph_params,
            use_snapshot: params.use_snapshot,
            locks: StripedLocks::new(),
        })
    }

    /// Construct a new index with start points initialized.
    ///
    /// # Arguments
    /// * `params`: An instance of [`IndexParameters`] collecting shared
    ///   configuration information.
    /// * `graph`: Configuration for the graph algorithms. Its maximum degree must not
    ///   exceed `params.max_degree`.
    /// * `start_points`: A matrix view containing the start point vectors. The number
    ///   of rows must match `params.num_start_points.get()`.
    /// * `quant_precursor`: A precursor type for the quantizer layer.
    pub fn new<TQ>(
        params: IndexParameters,
        graph: GraphConfig,
        start_points: rowmajor::Ref<'_, T>,
        quant_precursor: TQ,
    ) -> ANNResult<Self>
    where
        TQ: CreateQuantProvider<Target = Q>,
    {
        // Early validation before allocating resources
        if start_points.nrows() != params.num_start_points.get() {
            return Err(ANNError::message(format!(
                "start_points matrix has {} rows, but params.num_start_points is {}",
                start_points.nrows(),
                params.num_start_points.get(),
            )));
        }

        let index = Self::new_empty(params, graph, quant_precursor)?;
        index.set_start_points(start_points)?;
        // Neighbor lists are created lazily on first write. `get_neighbors`
        // treats a bf-tree `NotFound` as an empty adjacency list, so there is no
        // need to eagerly initialize an empty list for every id up front. This
        // keeps construction O(num_start_points) instead of O(max_points),
        // which matters for billion-scale, larger-than-memory datasets.
        Ok(index)
    }

    /// Write the start point vectors and initialize their neighbor lists.
    fn set_start_points(&self, start_points: rowmajor::Ref<'_, T>) -> ANNResult<()> {
        let start_point_ids: Vec<I> = self.full_vectors.starting_points()?;
        if start_points.nrows() != start_point_ids.len() {
            return Err(ANNError::message(format!(
                "expected start_points to contain `{}` rows, instead it has {}",
                start_point_ids.len(),
                start_points.nrows(),
            )));
        }

        let mut scratch = self.neighbor_provider.scratch(&self.locks);
        for (id, v) in std::iter::zip(start_point_ids, start_points.rows()) {
            self.full_vectors.set_vector_sync(id.as_index(), v)?;
            self.quant_vectors.set_vector(id, v)?;
            scratch.write_neighbors(id, &[])?;
        }

        Ok(())
    }

    /// Insert `vector` into the index and associate it with `id`.
    ///
    /// # Errors
    ///
    /// Returns an error if `id` is out of range (or is a start point) or if `vector` cannot
    /// be stored.
    ///
    /// Inserting an `id` that is already present overwrites its vector data and adds
    /// new edges, but does not remove existing edges.
    pub fn insert(&self, id: I, vector: &[T]) -> ANNResult<()> {
        self.set(id, vector)?;
        let mut access =
            algorithms::Insert::new(Q::search_accessor(self, vector)?, Q::prune_accessor(self)?);
        poll_synchronous(insert::insert(&mut access, &self.graph, id))
    }

    /// Insert all rows of `data` into the index using the batch insert algorithm, where row
    /// `i` of `data` is associated with `ids[i]`.
    ///
    /// This will spawn [`GraphConfig::max_minibatch_par`] tasks using `spawn`.
    ///
    /// # Errors
    ///
    /// Returns an error if `ids` contains duplicates, the length of `ids` differs from the
    /// number of rows in `data`, any `id` is out of range (or is a start point), or any
    /// vector cannot be stored.
    pub async fn batch_insert<S>(
        self: &Arc<Self>,
        spawn: &S,
        data: rowmajor::Owned<T>,
        ids: &[I],
    ) -> ANNResult<()>
    where
        S: diskann::tokio::Spawn,
    {
        let batch = algorithms::BatchInsert::new(self.clone(), data, ids)?;
        for (id, vector) in batch.rows() {
            self.set(id, vector)?;
        }

        batch::insert::standard(spawn, &self.graph, ids.iter().copied(), || batch.clone()).await
    }

    /// Delete `id` from the index and repair the graph around it using `method`.
    ///
    /// Vector data for `id` is erased (hard deleted) before the graph is repaired. For
    /// [`InplaceDeleteMethod::VisitedAndTopK`], the full-precision vector is captured
    /// beforehand to drive the replacement search.
    ///
    /// # Errors
    ///
    /// Returns an error if `id` is out of range, is a start point, or is not present.
    pub fn delete(&self, id: I, method: &InplaceDeleteMethod) -> ANNResult<()> {
        self.check_id(id)?;
        let vector: Box<[T]> = {
            let _guard = self.locks.lock(id.as_index());
            let vector = self
                .full_vectors
                .get_vector_sync(id.as_index())
                .escalate(lazy_format!("cannot delete id {:?}", id))?;

            // Only delete vector data here. Neighbor adjacency cleanup is handled by the
            // inplace delete algorithm below.
            self.full_vectors.delete_vector(id.as_index());
            self.quant_vectors.delete_vector(id);
            vector.into()
        };

        let access = algorithms::InplaceDelete::new(self, Q::prune_accessor(self)?);
        let mut workspace = inplace_delete::Workspace::new();
        match method {
            InplaceDeleteMethod::OneHop(one_hop) => {
                let mut access = access;
                poll_synchronous(workspace.one_hop(&mut access, one_hop, &self.graph, id))
            }
            InplaceDeleteMethod::TwoHopAndOneHop(two_hop) => {
                let mut access = access;
                poll_synchronous(workspace.two_hop_and_one_hop(
                    &mut access,
                    two_hop,
                    &self.graph,
                    id,
                ))
            }
            InplaceDeleteMethod::VisitedAndTopK(topk) => {
                let mut access = access.with_search(Q::search_accessor(self, &vector)?);
                poll_synchronous(workspace.visited_and_topk(&mut access, topk, &self.graph, id))
            }
        }
    }

    /// Perform a K-nearest neighbors search for `query`, storing the results in `output`.
    pub fn search<O>(&self, query: &[T], knn: Knn, output: &mut O) -> ANNResult<SearchStats>
    where
        O: SearchOutputBuffer<I> + Send + ?Sized,
    {
        let mut accessor = Q::search_accessor(self, query)?;
        let processor = accessor.default_post_processor();
        poll_synchronous(<Knn as diskann::graph::Search<I>>::search(
            knn,
            &mut accessor,
            processor,
            output,
        ))
    }

    /// Write `vector` for `id` into the full-precision and quantized stores.
    ///
    /// Full-precision is written first as the authoritative store. This ensures that
    /// if the quant write fails, the worst case is a vector reachable in full-precision
    /// but not yet in quantized search (benign), rather than a quantized ghost with no
    /// full-precision backing data.
    fn set(&self, id: I, vector: &[T]) -> ANNResult<()> {
        self.check_id(id)?;
        let _guard = self.locks.lock(id.as_index());
        self.full_vectors.set_vector_sync(id.as_index(), vector)?;
        if let Err(err) = self.quant_vectors.set_vector(id, vector) {
            debug_assert!(
                false,
                "quant write failed after full-precision success: {err}"
            );
            return Err(err);
        }
        Ok(())
    }
}

impl<T, Q, I> Index<T, Q, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    /// Return an error if `id` is not a valid ID for insertion or deletion.
    fn check_id(&self, id: I) -> ANNResult<()> {
        if id.as_index() >= self.max_points() {
            return Err(ANNError::message(format!(
                "id {id:?} is out of range or reserved for a start point (max points: {})",
                self.max_points(),
            )));
        }
        Ok(())
    }

    /// Return a vector of starting points.
    pub fn starting_points(&self) -> ANNResult<Vec<I>> {
        self.full_vectors.starting_points()
    }

    /// An iterator over all ids including start points (even if they are deleted).
    pub fn iter(&self) -> crate::id::IdRange<I> {
        I::id_range(self.full_vectors.total())
    }

    pub fn num_start_points(&self) -> usize {
        self.full_vectors.num_start_points
    }

    /// Return the maximum number of points (excluding frozen/start points)
    pub fn max_points(&self) -> usize {
        self.full_vectors.max_vectors
    }

    /// Return the vector dimension
    pub fn dim(&self) -> usize {
        self.full_vectors.dim()
    }

    /// Return the distance metric
    pub fn metric(&self) -> Metric {
        self.metric
    }

    /// Return the maximum degree from the neighbor provider
    pub fn max_degree(&self) -> u32 {
        self.neighbor_provider.max_degree()
    }

    /// Return the configuration used for graph algorithms.
    pub fn config(&self) -> &GraphConfig {
        &self.graph
    }

    pub fn neighbors(&self) -> &NeighborProvider<I> {
        &self.neighbor_provider
    }
}

impl<T, I> Index<T, QuantVectorProvider, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    /// Return the number of vector reads for full-precision and quant-vectors respectively
    ///
    pub fn counts_for_get_vector(&self) -> (usize, usize) {
        (
            self.full_vectors.num_get_calls.get(),
            self.quant_vectors.num_get_calls.get(),
        )
    }
}

impl<T, I> Index<T, NoStore, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    /// Return the number of vector reads for full-precision and quant-vectors respectively
    ///
    pub fn counts_for_get_vector(&self) -> (usize, usize) {
        (self.full_vectors.num_get_calls.get(), 0)
    }
}

impl<T, Q, I> HasId for Index<T, Q, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    type Id = I;
}

/// Allow `&Index` to implement `IntoIter`
///
impl<T, Q, I> IntoIterator for &Index<T, Q, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    type Item = I;
    type IntoIter = crate::id::IdRange<I>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// A helper trait to select the quant vector store.
///
/// This is also implemented for [`NoStore`], which disables quantization.
///
pub trait CreateQuantProvider {
    // The type of the created quant provider.
    //
    type Target;

    // Create a quant provider capable of tracking `max_points` with and additional
    // `frozen_points` at the end.
    //
    fn create(self, bf_tree_config: Config) -> ANNResult<Self::Target>;
}

impl CreateQuantProvider for NoStore {
    type Target = NoStore;
    fn create(self, _bf_tree_config: Config) -> ANNResult<Self::Target> {
        Ok(self)
    }
}

/// Allow a `FixedChunkPQTable` to be promoted to full quant vector store.
///
impl CreateQuantProvider for Poly<dyn Quantizer> {
    type Target = QuantVectorProvider;
    fn create(self, bf_tree_config: Config) -> ANNResult<Self::Target> {
        QuantVectorProvider::new_with_config(self, bf_tree_config)
    }
}

////////////////
// QuantStore //
////////////////

mod sealed {
    pub trait Sealed {}
}

impl sealed::Sealed for NoStore {}
impl sealed::Sealed for QuantVectorProvider {}

/// The quantized layer of an [`Index`], which selects the accessors used for graph
/// operations.
///
/// This trait is sealed and implemented for [`NoStore`] and [`QuantVectorProvider`].
pub trait QuantStore<T, I>: sealed::Sealed + AsyncFriendly + Sized
where
    T: VectorRepr,
    I: BfTreeId,
{
    /// The accessor used for search and for the search phase of insert.
    type Search<'a>: glue::SearchAccessor<Id = I> + DefaultPostProcessor<I> + Send
    where
        Self: 'a;

    /// The accessor used for pruning and graph mutation.
    type Prune<'a>: glue::PruneAccessor<Id = I> + Send
    where
        Self: 'a;

    /// Construct a search accessor for `query`.
    fn search_accessor<'a>(
        index: &'a Index<T, Self, I>,
        query: &'a [T],
    ) -> ANNResult<Self::Search<'a>>;

    /// Construct a prune accessor.
    fn prune_accessor(index: &Index<T, Self, I>) -> ANNResult<Self::Prune<'_>>;

    /// Store the quantized representation of `vector` for `id`.
    fn set_vector(&self, id: I, vector: &[T]) -> ANNResult<()>;

    /// Erase the quantized representation for `id`.
    fn delete_vector(&self, id: I);
}

impl<T, I> QuantStore<T, I> for NoStore
where
    T: VectorRepr,
    I: BfTreeId,
{
    type Search<'a> = FullAccessor<'a, T, NoStore, I>;
    type Prune<'a> = FullPruneAccessor<'a, T, NoStore, I>;

    fn search_accessor<'a>(
        index: &'a Index<T, Self, I>,
        query: &'a [T],
    ) -> ANNResult<Self::Search<'a>> {
        Ok(FullAccessor::new(index, query))
    }

    fn prune_accessor(index: &Index<T, Self, I>) -> ANNResult<Self::Prune<'_>> {
        let set =
            map::Builder::new(map::Capacity::Default).build(index.graph.max_occlusion_size().get());
        Ok(FullPruneAccessor::new(index, set))
    }

    fn set_vector(&self, _id: I, _vector: &[T]) -> ANNResult<()> {
        Ok(())
    }

    fn delete_vector(&self, _id: I) {}
}

impl<T, I> QuantStore<T, I> for QuantVectorProvider
where
    T: VectorRepr,
    I: BfTreeId,
{
    type Search<'a> = QuantAccessor<'a, T, I>;
    type Prune<'a> = QuantPruneAccessor<'a, T, I>;

    fn search_accessor<'a>(
        index: &'a Index<T, Self, I>,
        query: &'a [T],
    ) -> ANNResult<Self::Search<'a>> {
        QuantAccessor::new(index, query)
    }

    fn prune_accessor(index: &Index<T, Self, I>) -> ANNResult<Self::Prune<'_>> {
        QuantPruneAccessor::new(index, index.graph.max_occlusion_size().get())
    }

    fn set_vector(&self, id: I, vector: &[T]) -> ANNResult<()> {
        self.set_vector_sync(id.as_index(), vector)
    }

    fn delete_vector(&self, id: I) {
        QuantVectorProvider::delete_vector(self, id.as_index());
    }
}

//////////////////
// FullAccessor //
//////////////////

/// An accessor for retrieving full-precision vectors from the `Index`.
///
/// This type implements [`glue::SearchAccessor`] for the [`Index`].
pub struct FullAccessor<'a, T, Q, I>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    /// The host provider.
    provider: &'a Index<T, Q, I>,
    /// The fused query-distance computer.
    computer: T::QueryDistance,
    /// A buffer to store retrieved elements.
    element: Box<[T]>,
}

impl<'a, T, Q, I> FullAccessor<'a, T, Q, I>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    pub(crate) fn new(provider: &'a Index<T, Q, I>, query: &[T]) -> Self {
        Self {
            provider,
            computer: T::query_distance(query, provider.metric),
            element: (0..provider.full_vectors.dim())
                .map(|_| T::default())
                .collect(),
        }
    }

    fn get_distance(&mut self, id: I) -> Result<f32, AccessError> {
        self.provider
            .full_vectors
            .get_vector_into(id.as_index(), &mut self.element)
            .map(|_: ()| self.computer.evaluate_similarity(&self.element))
    }
}

impl<T, Q, I> HasId for FullAccessor<'_, T, Q, I>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    type Id = I;
}

impl<T, Q, I> glue::SearchAccessor for FullAccessor<'_, T, Q, I>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    fn starting_points(&mut self) -> impl Future<Output = ANNResult<Vec<I>>> {
        std::future::ready(self.provider.starting_points())
    }

    async fn start_point_distances<F>(&mut self, mut f: F) -> ANNResult<()>
    where
        F: FnMut(Self::Id, f32) + Send,
    {
        for i in self.provider.starting_points()? {
            f(
                i,
                self.get_distance(i)
                    .escalate("starting point retrieval must succeed")?,
            )
        }
        Ok(())
    }

    async fn expand_beam<Itr, P, F>(
        &mut self,
        ids: Itr,
        mut pred: P,
        mut on_neighbors: F,
    ) -> ANNResult<()>
    where
        Itr: Iterator<Item = Self::Id> + Send,
        P: glue::HybridPredicate<Self::Id> + Send + Sync,
        F: FnMut(Self::Id, f32) + Send,
    {
        let mut neighbors = AdjacencyList::new();
        for n in ids {
            self.provider.neighbors().get_neighbors(n, &mut neighbors)?;
            for &id in neighbors.iter().filter(|i| pred.eval_mut(i)) {
                if let Some(distance) = self
                    .get_distance(id)
                    .allow_transient("skipping deleted vectors")?
                {
                    on_neighbors(id, distance)
                }
            }
        }
        Ok(())
    }
}

///////////////////
// QuantAccessor //
///////////////////

/// An accessor that retrieves the quantized portion of the [`Index`].
///
/// This type implements [`glue::SearchAccessor`] for the [`Index`].
pub struct QuantAccessor<'a, T, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    provider: &'a Index<T, QuantVectorProvider, I>,
    /// The fused query-distance computer.
    computer: super::quant::QuantQueryComputer,
    /// A buffer to store retrieved elements.
    element: Box<[u8]>,
    /// The original query.
    query: &'a [T],
}

impl<'a, T, I> QuantAccessor<'a, T, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    pub(crate) fn new(
        provider: &'a Index<T, QuantVectorProvider, I>,
        query: &'a [T],
    ) -> ANNResult<Self> {
        let computer = provider.quant_vectors.query_computer(query)?;
        Ok(Self {
            provider,
            computer,
            element: (0..provider.quant_vectors.quantizer.bytes())
                .map(|_| u8::default())
                .collect(),
            query,
        })
    }

    fn get_distance(&mut self, id: I) -> Result<f32, AccessError> {
        match self
            .provider
            .quant_vectors
            .get_vector_into(id.as_index(), &mut self.element)
        {
            Ok(()) => self
                .computer
                .evaluate(&self.element)
                .map_err(RankedError::Error),
            Err(err) => Err(err),
        }
    }
}

impl<T, I> HasId for QuantAccessor<'_, T, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    type Id = I;
}

impl<T, I> glue::SearchAccessor for QuantAccessor<'_, T, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    fn starting_points(&mut self) -> impl Future<Output = ANNResult<Vec<I>>> {
        std::future::ready(self.provider.starting_points())
    }

    async fn start_point_distances<F>(&mut self, mut f: F) -> ANNResult<()>
    where
        F: FnMut(Self::Id, f32) + Send,
    {
        for i in self.provider.starting_points()? {
            f(
                i,
                self.get_distance(i)
                    .escalate("starting point retrieval must succeed")?,
            )
        }
        Ok(())
    }

    async fn expand_beam<Itr, P, F>(
        &mut self,
        ids: Itr,
        mut pred: P,
        mut on_neighbors: F,
    ) -> ANNResult<()>
    where
        Itr: Iterator<Item = Self::Id> + Send,
        P: glue::HybridPredicate<Self::Id> + Send + Sync,
        F: FnMut(Self::Id, f32) + Send,
    {
        let mut neighbors = AdjacencyList::new();
        for n in ids {
            self.provider.neighbors().get_neighbors(n, &mut neighbors)?;
            for &id in neighbors.iter().filter(|i| pred.eval_mut(i)) {
                if let Some(distance) = self
                    .get_distance(id)
                    .allow_transient("skipping deleted vectors")?
                {
                    on_neighbors(id, distance)
                }
            }
        }
        Ok(())
    }
}

///////////////////////
// FullPruneAccessor //
///////////////////////

/// A [`glue::PruneAccessor`] for full-precision vectors in the `Index`.
pub struct FullPruneAccessor<'a, T, Q, I>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    provider: &'a Index<T, Q, I>,
    neighbors: NeighborAccessor<'a, I>,
    set: map::Map<I, Box<[T]>, map::Ref<[T]>>,
    distance: T::Distance,
}

impl<'a, T, Q, I> FullPruneAccessor<'a, T, Q, I>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    fn new(provider: &'a Index<T, Q, I>, set: map::Map<I, Box<[T]>, map::Ref<[T]>>) -> Self {
        Self {
            provider,
            neighbors: provider.neighbor_provider.scratch(&provider.locks),
            set,
            distance: T::distance(provider.metric, Some(provider.full_vectors.dim())),
        }
    }
}

impl<T, Q, I> HasId for FullPruneAccessor<'_, T, Q, I>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    type Id = I;
}

impl<'q, T, Q, I> glue::PruneAccessor for FullPruneAccessor<'q, T, Q, I>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    type ElementRef<'a> = &'a [T];

    type View<'a>
        = map::View<'a, I, Box<[T]>, map::Ref<[T]>>
    where
        Self: 'a;

    type Distance<'a>
        = &'a T::Distance
    where
        Self: 'a;

    type Neighbors<'a>
        = NeighborAccessor<'q, I>
    where
        Self: 'a;

    fn fill<Itr>(
        &mut self,
        itr: Itr,
    ) -> impl SendFuture<ANNResult<(Self::View<'_>, Self::Distance<'_>)>>
    where
        Itr: ExactSizeIterator<Item = Self::Id> + Clone + Send + Sync,
    {
        let mut buf: Option<Box<[T]>> = None;

        let view = self.set.fill(itr, |i: I| -> ANNResult<_> {
            let mut b = match buf.take() {
                Some(b) => b,
                None => std::iter::repeat_n(T::default(), self.provider.dim()).collect(),
            };

            match self
                .provider
                .full_vectors
                .get_vector_into(i.as_index(), &mut b)
                .allow_transient("transient errors allowed during fill")?
            {
                Some(()) => Ok(Some(b)),
                None => {
                    buf = Some(b);
                    Ok(None)
                }
            }
        });

        let result = view.map(|v| (v, &self.distance));
        std::future::ready(result)
    }

    fn neighbors(&mut self) -> impl std::borrow::BorrowMut<Self::Neighbors<'_>> + Send {
        &mut self.neighbors
    }
}

////////////////////////
// QuantPruneAccessor //
////////////////////////

/// A [`glue::PruneAccessor`] for quantized vectors in the `Index`.
pub struct QuantPruneAccessor<'a, T, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    provider: &'a Index<T, QuantVectorProvider, I>,
    neighbors: NeighborAccessor<'a, I>,
    set: map::Map<I, Owned>,
    distance: spherical_iface::DistanceComputer,
}

impl<'a, T, I> QuantPruneAccessor<'a, T, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    fn new(provider: &'a Index<T, QuantVectorProvider, I>, capacity: usize) -> ANNResult<Self> {
        let distance = provider.quant_vectors.distance_computer()?;

        let set = map::Builder::new(map::Capacity::Default).build(capacity);
        Ok(Self {
            provider,
            neighbors: provider.neighbor_provider.scratch(&provider.locks),
            set,
            distance,
        })
    }
}

impl<T, I> HasId for QuantPruneAccessor<'_, T, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    type Id = I;
}

impl<'q, T, I> glue::PruneAccessor for QuantPruneAccessor<'q, T, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    type ElementRef<'a> = Opaque<'a>;

    type View<'a>
        = map::View<'a, I, Owned>
    where
        Self: 'a;

    type Distance<'a>
        = DistanceComputer<'a>
    where
        Self: 'a;

    type Neighbors<'a>
        = NeighborAccessor<'q, I>
    where
        Self: 'a;

    fn fill<Itr>(
        &mut self,
        itr: Itr,
    ) -> impl SendFuture<ANNResult<(Self::View<'_>, Self::Distance<'_>)>>
    where
        Itr: ExactSizeIterator<Item = Self::Id> + Clone + Send + Sync,
    {
        let mut buf: Option<Box<[u8]>> = None;
        let bytes = self.provider.quant_vectors.quantizer.bytes();

        let view = self.set.fill(itr, |i: I| -> ANNResult<_> {
            let mut b = match buf.take() {
                Some(b) => b,
                None => std::iter::repeat_n(0, bytes).collect(),
            };

            match self
                .provider
                .quant_vectors
                .get_vector_into(i.as_index(), &mut b)
                .allow_transient("transient errors allowed during fill")?
            {
                Some(()) => Ok(Some(Owned(b))),
                None => {
                    buf = Some(b);
                    Ok(None)
                }
            }
        });

        let result = view.map(|v| (v, DistanceComputer(&self.distance)));
        std::future::ready(result)
    }

    fn neighbors(&mut self) -> impl std::borrow::BorrowMut<Self::Neighbors<'_>> + Send {
        &mut self.neighbors
    }
}

#[derive(Debug)]
pub struct DistanceComputer<'a>(&'a spherical_iface::DistanceComputer);

impl DistanceFunction<Opaque<'_>, Opaque<'_>> for DistanceComputer<'_> {
    #[expect(
        clippy::unwrap_used,
        reason = "distance functions in prune cannot yet be fallible"
    )]
    fn evaluate_similarity(&self, x: Opaque<'_>, y: Opaque<'_>) -> f32 {
        self.0.evaluate_similarity(x, y).unwrap()
    }
}

/// An owned quantized vector that reborrows to [`Opaque`].
///
/// Unlike inmem providers (which hand back zero-copy references into a contiguous backing
/// array), bf_tree copies vector data out of the tree on every access. The
/// [`diskann::graph::workingset::View`] trait requires `get` to return something that implements
/// `Reborrow<'short, Target = Opaque<'short>>`, so we need an owned type that bridges
/// bf_tree's copy-out model with the working set's reborrow expectation.
pub struct Owned(Box<[u8]>);

impl<'short> diskann_utils::Reborrow<'short> for Owned {
    type Target = Opaque<'short>;
    fn reborrow(&'short self) -> Self::Target {
        Opaque::new(&self.0)
    }
}

/////////////////////
// Post Processing //
/////////////////////

impl<T, Q, I> DefaultPostProcessor<I> for FullAccessor<'_, T, Q, I>
where
    T: VectorRepr,
    Q: AsyncFriendly,
    I: BfTreeId,
{
    default_post_processor!(glue::Pipeline<glue::FilterStartPoints, CopyIds>);
}

impl<T, I> DefaultPostProcessor<I> for QuantAccessor<'_, T, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    default_post_processor!(glue::Pipeline<glue::FilterStartPoints, Rerank>);
}

/// Post-processor that reranks quantized search results using full-precision distances.
#[derive(Debug, Default, Clone, Copy)]
pub struct Rerank;

impl<'a, T, I> glue::SearchPostProcess<QuantAccessor<'a, T, I>> for Rerank
where
    T: VectorRepr,
    I: BfTreeId,
{
    type Error = ANNError;

    fn post_process<Itr, B>(
        &self,
        accessor: &mut QuantAccessor<'a, T, I>,
        candidates: Itr,
        output: &mut B,
    ) -> impl Future<Output = Result<usize, Self::Error>> + Send
    where
        Itr: Iterator<Item = Neighbor<I>> + Send,
        B: SearchOutputBuffer<I> + Send + ?Sized,
    {
        use diskann::error::ErrorExt;
        let provider = accessor.provider;
        let f = T::distance(provider.metric, Some(provider.full_vectors.dim()));

        let mut reranked = Vec::new();
        for n in candidates {
            match provider
                .full_vectors
                .get_vector_sync(n.id().as_index())
                .allow_transient("stale candidate during rerank")
            {
                Ok(Some(vec)) => {
                    reranked.push(Neighbor::new(
                        *n.id(),
                        f.evaluate_similarity(accessor.query, &vec),
                    ));
                }
                Ok(None) => {
                    // Transient (deleted/missing) — skip this candidate.
                }
                Err(e) => return std::future::ready(Err(e)),
            }
        }

        reranked.sort_unstable_by(neighbor::ord::fast_distance);
        std::future::ready(Ok(output.extend(reranked)))
    }
}

#[derive(Serialize, Deserialize, Clone)]
pub struct BfTreeParams {
    pub bytes: usize,
    pub max_record_size: usize,
    pub leaf_page_size: usize,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct QuantParams {
    pub params_quant: BfTreeParams,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct SavedParams {
    pub max_points: usize,
    pub frozen_points: NonZeroUsize,
    pub dim: usize,
    pub metric: String,
    pub max_degree: u32,
    pub prefix: String,
    pub params_vector: BfTreeParams,
    pub params_neighbor: BfTreeParams,
    pub quant_params: Option<QuantParams>,
    pub graph_params: Option<GraphParams>,
    /// Whether the original model was in-memory (`true`) or on-disk (`false`).
    pub is_memory: bool,
    /// Whether CPR snapshot support was enabled.
    #[serde(default)]
    pub use_snapshot: bool,
    /// Width in bytes of the vertex id type the index was built with
    /// (`size_of::<I>()`). Defaults to 4 (`u32`) for indexes saved before this
    /// field existed, all of which used `u32` ids.
    #[serde(default = "default_id_width")]
    pub id_width: usize,
}

/// Default [`SavedParams::id_width`] for legacy indexes (all of which were `u32`).
fn default_id_width() -> usize {
    std::mem::size_of::<u32>()
}

/// Validate, on load, that the persisted id metadata is compatible with the id type
/// `I` the caller is loading as: the width must match what the index was built with,
/// and the capacity must fit in `I`.
fn validate_loaded_id_params<I: BfTreeId>(saved_params: &SavedParams) -> ANNResult<()> {
    let expected = std::mem::size_of::<I>();
    if saved_params.id_width != expected {
        return Err(ANNError::message(format!(
            "index was built with {}-byte vertex ids but is being loaded with a {expected}-byte \
             id type; load it with the matching id type",
            saved_params.id_width,
        )));
    }
    let id_capacity = saved_params
        .max_points
        .checked_add(saved_params.frozen_points.get())
        .ok_or_else(|| {
            ANNError::message("max_points + frozen_points overflows usize".to_string())
        })?;
    crate::id::validate_id_capacity::<I>(id_capacity)
}

/// The element type of the full-precision vectors stored in the index.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum VectorDtype {
    F32,
    F16,
    U8,
    I8,
}

/// A trait for mapping concrete vector element types to their [`VectorDtype`]
/// discriminant at compile time.
pub trait AsVectorDtype {
    const DATA_TYPE: VectorDtype;
}

impl AsVectorDtype for f32 {
    const DATA_TYPE: VectorDtype = VectorDtype::F32;
}

impl AsVectorDtype for half::f16 {
    const DATA_TYPE: VectorDtype = VectorDtype::F16;
}

impl AsVectorDtype for i8 {
    const DATA_TYPE: VectorDtype = VectorDtype::I8;
}

impl AsVectorDtype for u8 {
    const DATA_TYPE: VectorDtype = VectorDtype::U8;
}

/// Graph configuration parameters persisted alongside the index.
/// These may be used by callers to reconstruct the graph configuration on load.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct GraphParams {
    /// l_build is the search list size used during index construction.
    /// When inserting a new vector into the DiskANN graph, the algorithm
    /// performs a greedy search to find the best neighbors to connect to.
    /// l_build controls how many candidate nodes are tracked during that search.
    pub l_build: usize,
    /// alpha is the pruning aggressiveness parameter used during graph
    /// construction. During pruning, when deciding whether to keep a candidate
    /// neighbor k for node i, the algorithm checks if there's already a
    /// closer neighbor j that "occludes" k. The occlusion test is is governed by alpha.
    pub alpha: f32,
    /// backedge_ratio controls how many reverse (back) edges are added after
    /// pruning during graph construction.
    pub backedge_ratio: f32,
    /// vector_dtype indicates the data type of the vectors stored in the index, which is necessary for correctly interpreting the raw bytes of the vectors when loading the index from disk.
    pub vector_dtype: VectorDtype,
}

/// Helper struct for generating consistent file paths for Index persistence.
/// Centralizes all path patterns to avoid hardcoded strings throughout the codebase.
pub struct BfTreePaths;

impl BfTreePaths {
    /// Returns the path for the parameters JSON file
    pub fn params_json(prefix: &str) -> String {
        format!("{}_params.json", prefix)
    }

    /// Returns the path for the vectors BfTree file
    pub fn vectors_bftree(prefix: &str) -> std::path::PathBuf {
        std::path::PathBuf::from(format!("{}_vectors.bftree", prefix))
    }

    /// Returns the path for the neighbors BfTree file
    pub fn neighbors_bftree(prefix: &str) -> std::path::PathBuf {
        std::path::PathBuf::from(format!("{}_neighbors.bftree", prefix))
    }

    /// Returns the path for the quantized vectors BfTree file
    pub fn quant_bftree(prefix: &str) -> std::path::PathBuf {
        std::path::PathBuf::from(format!("{}_quant.bftree", prefix))
    }

    /// Returns the path for the delete bitmap file
    pub fn delete_bin(prefix: &str) -> String {
        format!("{}_delete.bin", prefix)
    }

    /// Returns the path for the spherical quantizer data file
    pub fn quant_data_bin(prefix: &str) -> String {
        format!("{}_quant_data.bin", prefix)
    }
}

/// Save a BfTree to disk via CPR snapshot.
///
/// # Errors
///
/// Returns an error if `use_snapshot` is false, indicating the tree was not
/// configured with snapshot support.
fn save_bftree(
    tree: &BfTree,
    target_path: std::path::PathBuf,
    use_snapshot: bool,
) -> ANNResult<()> {
    if !use_snapshot {
        return Err(ANNError::message(
            "cannot snapshot a BfTree that was not configured with use_snapshot(true)",
        ));
    }
    tree.cpr_snapshot(&target_path);
    Ok(())
}

/// Load a BfTree from a CPR snapshot file.
///
/// The 0.5.x loader reconstructs config from the snapshot file header, so
/// no external `BfTreeParams` are needed.
fn load_bftree(snapshot_path: std::path::PathBuf, use_snapshot: bool) -> Result<BfTree, ANNError> {
    BfTree::new_from_cpr_snapshot(snapshot_path, use_snapshot, None, None, None)
        .map_err(|e| ANNError::from(super::ConfigError(e)))
}

//////////////////////
// Serialization    //
//////////////////////

impl<T, I> SaveWith<String> for Index<T, NoStore, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    type Ok = usize;
    type Error = ANNError;

    async fn save_with<P>(&self, storage: &P, prefix: &String) -> Result<Self::Ok, Self::Error>
    where
        P: StorageWriteProvider,
    {
        let saved_params = SavedParams {
            max_points: self.max_points(),
            frozen_points: NonZeroUsize::new(self.num_start_points())
                .ok_or_else(|| ANNError::message("num_start_points is zero"))?,
            dim: self.dim(),
            metric: self.metric().as_str().to_string(),
            max_degree: self.max_degree(),
            prefix: prefix.clone(),
            params_vector: BfTreeParams {
                bytes: self.full_vectors.config().get_cb_size_byte(),
                max_record_size: self.full_vectors.config().get_cb_max_record_size(),
                leaf_page_size: self.full_vectors.config().get_leaf_page_size(),
            },
            params_neighbor: BfTreeParams {
                bytes: self.neighbor_provider.config().get_cb_size_byte(),
                max_record_size: self.neighbor_provider.config().get_cb_max_record_size(),
                leaf_page_size: self.neighbor_provider.config().get_leaf_page_size(),
            },
            quant_params: None,
            graph_params: self.graph_params.clone(),
            is_memory: self.full_vectors.config().is_memory_backend(),
            use_snapshot: self.use_snapshot,
            id_width: std::mem::size_of::<I>(),
        };

        debug_assert_eq!(
            self.full_vectors.config().is_memory_backend(),
            self.neighbor_provider.config().is_memory_backend(),
            "Vector and neighbor stores have mismatched storage backends"
        );

        {
            let params_filename = BfTreePaths::params_json(&saved_params.prefix);
            let params_json = serde_json::to_string(&saved_params).map_err(|e| {
                ANNError::message(lazy_format!(move, "Failed to serialize params: {}", e))
            })?;
            let mut params_writer = storage.create_for_write(&params_filename)?;
            params_writer.write_all(params_json.as_bytes())?;
        }

        save_bftree(
            self.full_vectors.bftree(),
            BfTreePaths::vectors_bftree(&saved_params.prefix),
            self.use_snapshot,
        )?;
        save_bftree(
            self.neighbor_provider.bftree(),
            BfTreePaths::neighbors_bftree(&saved_params.prefix),
            self.use_snapshot,
        )?;

        Ok(0)
    }
}

/// Load an index saved with [`SaveWith`]. The auxiliary argument is the save prefix
/// and the graph configuration to use for the loaded index.
impl<T, I> LoadWith<(String, GraphConfig)> for Index<T, NoStore, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    type Error = ANNError;

    async fn load_with<P>(
        storage: &P,
        (prefix, graph): &(String, GraphConfig),
    ) -> Result<Self, Self::Error>
    where
        P: StorageReadProvider,
    {
        let saved_params: SavedParams = {
            let params_filename = BfTreePaths::params_json(prefix);
            let mut params_reader = storage.open_reader(&params_filename)?;
            let mut params_json = String::new();
            params_reader.read_to_string(&mut params_json)?;
            serde_json::from_str(&params_json).map_err(|e| {
                ANNError::message(lazy_format!(move, "Failed to deserialize params: {}", e))
            })?
        };

        validate_loaded_id_params::<I>(&saved_params)?;
        validate_graph_config(graph, saved_params.max_degree)?;

        let metric = Metric::from_str(&saved_params.metric)
            .map_err(|e| ANNError::message(lazy_format!(move, "Failed to parse metric: {}", e)))?;

        let vector_index = load_bftree(
            BfTreePaths::vectors_bftree(&saved_params.prefix),
            saved_params.use_snapshot,
        )?;
        let full_vectors = VectorProvider::<T>::new_from_bftree(
            saved_params.max_points,
            saved_params.dim,
            saved_params.frozen_points.get(),
            vector_index,
        );

        let adjacency_list_index = load_bftree(
            BfTreePaths::neighbors_bftree(&saved_params.prefix),
            saved_params.use_snapshot,
        )?;
        let neighbor_provider =
            NeighborProvider::<I>::new_from_bftree(saved_params.max_degree, adjacency_list_index)?;

        Ok(Self {
            quant_vectors: NoStore,
            full_vectors,
            neighbor_provider,
            metric,
            graph: graph.clone(),
            graph_params: saved_params.graph_params,
            use_snapshot: saved_params.use_snapshot,
            locks: StripedLocks::new(),
        })
    }
}

impl<T, I> SaveWith<String> for Index<T, QuantVectorProvider, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    type Ok = usize;
    type Error = ANNError;

    async fn save_with<P>(&self, storage: &P, prefix: &String) -> Result<Self::Ok, Self::Error>
    where
        P: StorageWriteProvider,
    {
        let saved_params = SavedParams {
            max_points: self.max_points(),
            frozen_points: NonZeroUsize::new(self.num_start_points())
                .ok_or_else(|| ANNError::message("num_start_points is zero"))?,
            dim: self.dim(),
            metric: self.metric().as_str().to_string(),
            max_degree: self.max_degree(),
            prefix: prefix.clone(),
            params_vector: BfTreeParams {
                bytes: self.full_vectors.config().get_cb_size_byte(),
                max_record_size: self.full_vectors.config().get_cb_max_record_size(),
                leaf_page_size: self.full_vectors.config().get_leaf_page_size(),
            },
            params_neighbor: BfTreeParams {
                bytes: self.neighbor_provider.config().get_cb_size_byte(),
                max_record_size: self.neighbor_provider.config().get_cb_max_record_size(),
                leaf_page_size: self.neighbor_provider.config().get_leaf_page_size(),
            },
            quant_params: Some(QuantParams {
                params_quant: BfTreeParams {
                    bytes: self.quant_vectors.config().get_cb_size_byte(),
                    max_record_size: self.quant_vectors.config().get_cb_max_record_size(),
                    leaf_page_size: self.quant_vectors.config().get_leaf_page_size(),
                },
            }),
            graph_params: self.graph_params.clone(),
            is_memory: self.full_vectors.config().is_memory_backend(),
            use_snapshot: self.use_snapshot,
            id_width: std::mem::size_of::<I>(),
        };

        debug_assert_eq!(
            self.full_vectors.config().is_memory_backend(),
            self.neighbor_provider.config().is_memory_backend(),
            "Vector and neighbor stores have mismatched storage backends"
        );
        debug_assert_eq!(
            self.full_vectors.config().is_memory_backend(),
            self.quant_vectors.config().is_memory_backend(),
            "Vector and quant stores have mismatched storage backends"
        );

        {
            let params_filename = BfTreePaths::params_json(&saved_params.prefix);
            let params_json = serde_json::to_string(&saved_params).map_err(|e| {
                ANNError::message(lazy_format!(move, "Failed to serialize params: {}", e))
            })?;
            let mut params_writer = storage.create_for_write(&params_filename)?;
            params_writer.write_all(params_json.as_bytes())?;
        }

        save_bftree(
            self.full_vectors.bftree(),
            BfTreePaths::vectors_bftree(&saved_params.prefix),
            self.use_snapshot,
        )?;
        save_bftree(
            self.neighbor_provider.bftree(),
            BfTreePaths::neighbors_bftree(&saved_params.prefix),
            self.use_snapshot,
        )?;
        save_bftree(
            self.quant_vectors.bftree(),
            BfTreePaths::quant_bftree(&saved_params.prefix),
            self.use_snapshot,
        )?;

        let filename = BfTreePaths::quant_data_bin(&saved_params.prefix);
        let serialized = self
            .quant_vectors
            .quantizer
            .serialize(GlobalAllocator)
            .map_err(|e| ANNError::message(lazy_format!(move, "{e}")))?;
        let mut writer = storage.create_for_write(&filename)?;
        writer.write_all(&serialized)?;

        Ok(0)
    }
}

/// Load an index saved with [`SaveWith`]. The auxiliary argument is the save prefix
/// and the graph configuration to use for the loaded index.
impl<T, I> LoadWith<(String, GraphConfig)> for Index<T, QuantVectorProvider, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    type Error = ANNError;

    async fn load_with<P>(
        storage: &P,
        (prefix, graph): &(String, GraphConfig),
    ) -> Result<Self, Self::Error>
    where
        P: StorageReadProvider,
    {
        let saved_params: SavedParams = {
            let params_filename = BfTreePaths::params_json(prefix);
            let mut params_reader = storage.open_reader(&params_filename)?;
            let mut params_json = String::new();
            params_reader.read_to_string(&mut params_json)?;
            serde_json::from_str(&params_json).map_err(|e| {
                ANNError::message(lazy_format!(move, "Failed to deserialize params: {}", e))
            })?
        };

        validate_loaded_id_params::<I>(&saved_params)?;
        validate_graph_config(graph, saved_params.max_degree)?;

        let _quant_params = saved_params.quant_params.ok_or_else(|| {
            ANNError::message("Missing quant_params in saved params for quantized provider")
        })?;

        let metric = Metric::from_str(&saved_params.metric)
            .map_err(|e| ANNError::message(lazy_format!(move, "Failed to parse metric: {}", e)))?;

        let vector_index = load_bftree(
            BfTreePaths::vectors_bftree(&saved_params.prefix),
            saved_params.use_snapshot,
        )?;
        let full_vectors = VectorProvider::<T>::new_from_bftree(
            saved_params.max_points,
            saved_params.dim,
            saved_params.frozen_points.get(),
            vector_index,
        );

        let adjacency_list_index = load_bftree(
            BfTreePaths::neighbors_bftree(&saved_params.prefix),
            saved_params.use_snapshot,
        )?;
        let neighbor_provider =
            NeighborProvider::<I>::new_from_bftree(saved_params.max_degree, adjacency_list_index)?;

        let filename = BfTreePaths::quant_data_bin(&saved_params.prefix);
        let mut reader = storage.open_reader(&filename)?;
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes)?;
        let quantizer: Poly<dyn Quantizer> = try_deserialize(&bytes, GlobalAllocator)
            .map_err(|e| ANNError::message(lazy_format!(move, "{e}")))?;

        let quant_vector_index = load_bftree(
            BfTreePaths::quant_bftree(&saved_params.prefix),
            saved_params.use_snapshot,
        )?;
        let quant_vectors = QuantVectorProvider::new_from_bftree(quantizer, quant_vector_index);

        Ok(Self {
            quant_vectors,
            full_vectors,
            neighbor_provider,
            metric,
            graph: graph.clone(),
            graph_params: saved_params.graph_params,
            use_snapshot: saved_params.use_snapshot,
            locks: StripedLocks::new(),
        })
    }
}

///////////
// Tests //
///////////

/// These unit tests target the correctness and functionality of the Bf-Tree index.
/// Functionality tests exercise edge cases and are verified with hard-coded ground truth,
/// while correctness tests run common workflows such as insert, search, and delete.
///
#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::neighbors::NeighborProvider;
    use crate::quant::create_test_quantizer;
    use crate::vectors::VectorProvider;
    use diskann::{
        graph::{
            self,
            algorithms::inplace_delete::{OneHop, TwoHopAndOneHop, VisitedAndTopK},
        },
        neighbor::BackInserter,
    };
    use diskann_providers::storage::FileStorageProvider;
    use diskann_utils::views::rowmajor::RowCol;
    use rstest::rstest;

    /// Construct a graph config with a logical max degree of `pruned_degree`.
    fn graph_config(pruned_degree: usize, max_degree: u32, l_build: usize) -> GraphConfig {
        graph::config::Builder::new_with(
            pruned_degree,
            graph::config::MaxDegree::new(max_degree as usize),
            l_build,
            Metric::L2.into(),
            |_| {},
        )
        .build()
        .unwrap()
    }

    fn one_hop() -> InplaceDeleteMethod {
        OneHop {
            replacements: NonZeroUsize::new(2).unwrap(),
        }
        .into()
    }

    /// The inplace delete methods to test.
    #[derive(Debug, Clone, Copy)]
    enum Method {
        OneHop,
        TwoHop,
        TopK,
    }

    impl Method {
        fn get(self) -> InplaceDeleteMethod {
            let replacements = NonZeroUsize::new(2).unwrap();
            match self {
                Self::OneHop => OneHop { replacements }.into(),
                Self::TwoHop => TwoHopAndOneHop { replacements }.into(),
                Self::TopK => VisitedAndTopK {
                    replacements,
                    l_value: NonZeroUsize::new(10).unwrap(),
                    k_value: NonZeroUsize::new(5).unwrap(),
                }
                .into(),
            }
        }
    }

    /// Return whether the full-precision vector for `id` is present.
    fn is_present<T, Q, I>(index: &Index<T, Q, I>, id: I) -> bool
    where
        T: VectorRepr,
        I: BfTreeId,
    {
        index.full_vectors.get_vector_sync(id.as_index()).is_ok()
    }

    fn create_quant_index() -> Arc<Index<f32, QuantVectorProvider>> {
        let start_point = rowmajor::Owned::from_element(1, 5, 0.0f32);
        let dim = 5;
        let logical_max_degree = 6;
        let physical_max_degree = (logical_max_degree as f32 * 1.3) as u32;
        let metric = Metric::L2;

        let index_config = graph::config::Builder::new_with(
            logical_max_degree as usize,
            graph::config::MaxDegree::new(physical_max_degree as usize),
            10,
            metric.into(),
            |_| {},
        )
        .build()
        .unwrap();

        Arc::new(
            Index::new(
                IndexParameters {
                    max_points: 20,
                    num_start_points: NonZeroUsize::new(1).unwrap(),
                    dim,
                    metric,
                    max_degree: physical_max_degree,
                    vector_provider_config: Config::default(),
                    quant_vector_provider_config: Config::default(),
                    neighbor_list_provider_config: Config::default(),
                    graph_params: None,
                    use_snapshot: false,
                },
                index_config,
                start_point.as_view(),
                create_test_quantizer(5),
            )
            .unwrap(),
        )
    }

    #[test]
    fn test_quantized_index_search() {
        let index = create_quant_index();

        for i in 0..15 {
            let point = vec![i as f32; 5];
            index.insert(i, point.as_slice()).unwrap();
        }

        let query = vec![3.0; 5];
        let params = Knn::new(10, None).unwrap();

        let k = 5;
        let mut neighbors = vec![Neighbor::<u32>::default(); k];
        let res = index
            .search(
                query.as_slice(),
                params,
                &mut BackInserter::new(neighbors.as_mut_slice()),
            )
            .unwrap();

        assert_eq!(
            res.result_count, k as u32,
            "there are 15 points and we're asking for {}, we expect {}",
            5, k
        );
        assert_eq!(*neighbors[0].id(), 3);
    }

    /// Build and search a quantized index whose vertex ids are `u64` rather than the
    /// default `u32`. This exercises the full generic pipeline end-to-end (insert,
    /// `u64`-keyed neighbor storage via `bytemuck`, greedy search, and rerank) to prove
    /// that the `Index<_, _, u64>` path is functional and not merely compilable.
    #[test]
    fn test_quantized_index_search_u64_ids() {
        let start_point = rowmajor::Owned::from_element(1, 5, 0.0f32);
        let dim = 5;
        let logical_max_degree = 6;
        let physical_max_degree = (logical_max_degree as f32 * 1.3) as u32;
        let metric = Metric::L2;

        let index_config = graph::config::Builder::new_with(
            logical_max_degree as usize,
            graph::config::MaxDegree::new(physical_max_degree as usize),
            10,
            metric.into(),
            |_| {},
        )
        .build()
        .unwrap();

        let index: Arc<Index<f32, QuantVectorProvider, u64>> = Arc::new(
            Index::new(
                IndexParameters {
                    max_points: 20,
                    num_start_points: NonZeroUsize::new(1).unwrap(),
                    dim,
                    metric,
                    max_degree: physical_max_degree,
                    vector_provider_config: Config::default(),
                    quant_vector_provider_config: Config::default(),
                    neighbor_list_provider_config: Config::default(),
                    graph_params: None,
                    use_snapshot: false,
                },
                index_config,
                start_point.as_view(),
                create_test_quantizer(5),
            )
            .unwrap(),
        );

        for i in 0u64..15 {
            let point = vec![i as f32; 5];
            index.insert(i, point.as_slice()).unwrap();
        }

        let query = vec![3.0; 5];
        let params = Knn::new(10, None).unwrap();

        let mut neighbors = vec![Neighbor::<u64>::default(); 5];
        let res = index
            .search(
                query.as_slice(),
                params,
                &mut BackInserter::new(neighbors.as_mut_slice()),
            )
            .unwrap();

        assert_eq!(
            res.result_count, 5,
            "there are 15 points and we're asking for 5, we expect 5"
        );
        assert_eq!(*neighbors[0].id(), 3u64);
    }

    /// End-to-end insert + search where the vertex ids themselves live in the
    /// `u64` range beyond `u32::MAX`.
    ///
    /// The other `u64` tests exercise the `u64` id *type* but only ever use id
    /// *values* in `0..N`, which still fit in a `u32`; they would pass even if
    /// the provider silently truncated keys to 32 bits. Because the provider
    /// mints ids densely from `0..max_points + num_start_points` and stores them
    /// in sparse bf-trees (construction is `O(num_start_points)`, not
    /// `O(max_points)`), we can set `max_points` above `u32::MAX` and insert a
    /// handful of points at real u64-range ids without a billion-scale dataset.
    /// A truncating key path would alias these ids down into the `u32` range and
    /// corrupt the graph, so a correct nearest-neighbor result here proves the
    /// full data/quant/neighbor/search stack keys on the complete 8-byte id.
    #[test]
    fn test_quantized_index_search_u64_high_ids() {
        let start_point = rowmajor::Owned::from_element(1, 5, 0.0f32);
        let dim = 5;
        let logical_max_degree = 6;
        let physical_max_degree = (logical_max_degree as f32 * 1.3) as u32;
        let metric = Metric::L2;

        // Base id above u32::MAX so every inserted vertex id (and the start
        // point at `max_points`) sits in the u64-only range. `max_points` stays
        // sparse, so this does not allocate ~4.3B slots.
        let base: u64 = (u32::MAX as u64) + 1;
        let num_points: u64 = 15;

        let index_config = graph::config::Builder::new_with(
            logical_max_degree as usize,
            graph::config::MaxDegree::new(physical_max_degree as usize),
            10,
            metric.into(),
            |_| {},
        )
        .build()
        .unwrap();

        let index: Arc<Index<f32, QuantVectorProvider, u64>> = Arc::new(
            Index::new(
                IndexParameters {
                    max_points: base as usize + num_points as usize + 1,
                    num_start_points: NonZeroUsize::new(1).unwrap(),
                    dim,
                    metric,
                    max_degree: physical_max_degree,
                    vector_provider_config: Config::default(),
                    quant_vector_provider_config: Config::default(),
                    neighbor_list_provider_config: Config::default(),
                    graph_params: None,
                    use_snapshot: false,
                },
                index_config,
                start_point.as_view(),
                create_test_quantizer(5),
            )
            .unwrap(),
        );
        // Every start point id must be beyond the u32 range for this test to
        // mean anything.
        for id in index.starting_points().unwrap() {
            assert!(
                id > u32::MAX as u64,
                "start point id {id} should be in the u64-only range"
            );
        }

        // Insert point k (vector `[k; 5]`) at id `base + k`, so the id carries
        // its high bits while the vector value stays comparable to the query.
        for k in 0u64..num_points {
            let id = base + k;
            let point = vec![k as f32; 5];
            index.insert(id, point.as_slice()).unwrap();
        }

        let query = vec![3.0; 5];
        let params = Knn::new(10, None).unwrap();

        let mut neighbors = vec![Neighbor::<u64>::default(); 5];
        let res = index
            .search(
                query.as_slice(),
                params,
                &mut BackInserter::new(neighbors.as_mut_slice()),
            )
            .unwrap();

        assert_eq!(
            res.result_count, 5,
            "there are 15 points and we're asking for 5, we expect 5"
        );
        // The nearest neighbor to `[3.0; 5]` is the point with value 3, stored at
        // id `base + 3`. Getting the full u64 id back (not a truncated variant)
        // confirms the id survives the round trip through the whole stack.
        assert_eq!(*neighbors[0].id(), base + 3);
        assert!(
            *neighbors[0].id() > u32::MAX as u64,
            "returned id {} must be in the u64-only range",
            neighbors[0].id()
        );
    }

    #[tokio::test]
    async fn test_quantized_index_batch_insert_search() {
        let index = create_quant_index();

        let data = rowmajor::Owned::from_fn(15, 5, |RowCol { row, .. }| row as f32);
        let ids: Vec<u32> = (0u32..15).collect();
        index
            .batch_insert(&tokio::runtime::Handle::current(), data, &ids)
            .await
            .unwrap();

        let query = vec![3.0; 5];
        let params = Knn::new(10, None).unwrap();

        let k = 5;
        let mut neighbors = vec![Neighbor::<u32>::default(); k];
        let res = index
            .search(
                query.as_slice(),
                params,
                &mut BackInserter::new(neighbors.as_mut_slice()),
            )
            .unwrap();

        assert_eq!(
            res.result_count, k as u32,
            "there are 15 points and we're asking for {}, we expect {}",
            5, k
        );
        let neighbor_ids: Vec<u32> = neighbors.iter().map(|n| *n.id()).collect();
        for expected in 1u32..=5 {
            assert!(
                neighbor_ids.contains(&expected),
                "expected id {expected} in results, got {neighbor_ids:?}"
            );
        }
    }

    #[rstest]
    fn test_quantized_delete_and_search(
        #[values(Method::OneHop, Method::TwoHop, Method::TopK)] method: Method,
    ) {
        let index = create_quant_index();

        for i in 0..15 {
            let point = vec![i as f32; 5];
            index.insert(i, point.as_slice()).unwrap();
        }

        index.delete(2u32, &method.get()).unwrap();
        index.delete(4u32, &method.get()).unwrap();

        for id in [2u32, 4] {
            assert!(!is_present(&index, id), "vector {id} should be erased");
            let mut list = AdjacencyList::new();
            index.neighbors().get_neighbors(id, &mut list).unwrap();
            assert!(list.is_empty(), "adjacency list of {id} should be cleared");
        }

        // Deleting again fails since the id is no longer present.
        assert!(index.delete(2, &method.get()).is_err());

        let query = vec![3.0; 5];
        let params = Knn::new(10, None).unwrap();

        let k = 5;
        let mut neighbors = vec![Neighbor::<u32>::default(); k];
        let res = index
            .search(
                query.as_slice(),
                params,
                &mut BackInserter::new(neighbors.as_mut_slice()),
            )
            .unwrap();

        assert_eq!(res.result_count, k as u32);
        let neighbor_ids: Vec<u32> = neighbors.iter().map(|n| *n.id()).collect();
        assert!(!neighbor_ids.contains(&2u32));
        assert!(!neighbor_ids.contains(&4u32));
    }

    fn create_full_precision_index() -> Arc<Index<f32, NoStore>> {
        let start_point = rowmajor::Owned::from_element(1, 5, 0.0f32);
        let logical_max_degree = 6;
        let physical_max_degree = (logical_max_degree as f32 * 1.3) as u32;
        let metric = Metric::L2;

        let index_config = graph::config::Builder::new_with(
            logical_max_degree as usize,
            graph::config::MaxDegree::new(physical_max_degree as usize),
            10,
            metric.into(),
            |_| {},
        )
        .build()
        .unwrap();

        Arc::new(
            Index::new(
                IndexParameters {
                    max_points: 20,
                    num_start_points: NonZeroUsize::new(1).unwrap(),
                    dim: 5,
                    metric,
                    max_degree: physical_max_degree,
                    vector_provider_config: Config::default(),
                    quant_vector_provider_config: Config::default(),
                    neighbor_list_provider_config: Config::default(),
                    graph_params: None,
                    use_snapshot: false,
                },
                index_config,
                start_point.as_view(),
                NoStore,
            )
            .unwrap(),
        )
    }

    #[test]
    fn test_full_precision_index_search() {
        let index = create_full_precision_index();

        for i in 0u32..15 {
            let point = vec![i as f32; 5];
            index.insert(i, point.as_slice()).unwrap();
        }

        let query = vec![3.0; 5];
        let params = Knn::new(10, None).unwrap();

        let k = 5;
        let mut neighbors = vec![Neighbor::<u32>::default(); k];
        let res = index
            .search(
                query.as_slice(),
                params,
                &mut BackInserter::new(neighbors.as_mut_slice()),
            )
            .unwrap();

        assert_eq!(
            res.result_count, k as u32,
            "there are 15 points and we're asking for {}, we expect {}",
            5, k
        );
        assert_eq!(*neighbors[0].id(), 3);
    }

    /// Recall-parity validation for `u64` ids using a realistically-shaped
    /// (but self-contained) dataset.
    ///
    /// Real ANN datasets ship dense `0..N` ids that all fit in a `u32`, so
    /// nothing naturally exercises id values above `u32::MAX`, and building a
    /// billion-scale dataset in a unit test is infeasible. Instead we *transpose*
    /// a modest random dataset's ids up into the u64-only range by an order-
    /// preserving offset (`row -> base + row`, `base = u32::MAX + 1`). Because the
    /// offset is a bijection that preserves id ordering, it changes only the key
    /// *values*, not the graph the algorithm builds: a correct 8-byte key path
    /// must return the exact same neighbors (by row) as the `u32` identity-mapped
    /// baseline. A path that truncated keys to 32 bits would alias the offset ids
    /// back down, corrupt the graph, and diverge from the baseline.
    ///
    /// The test therefore asserts three things:
    /// 1. every id returned by the `u64` run is above `u32::MAX` (the transpose
    ///    actually happened),
    /// 2. the `u64` and `u32` runs return identical neighbor sets per query
    ///    (recall parity — the key width is transparent to results), and
    /// 3. both runs achieve a sane recall floor against brute-force ground truth
    ///    (so the parity is between two *working* indexes, not two broken ones).
    #[test]
    fn test_u64_id_recall_parity_on_transposed_dataset() {
        const N: usize = 1500;
        const DIM: usize = 16;
        const NUM_QUERIES: usize = 30;
        const K: usize = 10;
        const L: usize = 64;

        // Deterministic splitmix64 generator so the dataset (and thus recall) is
        // reproducible across runs and platforms without a dependency on `rand`.
        struct SplitMix64(u64);
        impl SplitMix64 {
            fn next_u64(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            }
            fn next_f32(&mut self) -> f32 {
                // Top 24 bits give a uniform value in [0, 1).
                (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
            }
        }

        let mut rng = SplitMix64(0x0DDB_1A5E_5EED_1234);
        let gen_vec = |rng: &mut SplitMix64| (0..DIM).map(|_| rng.next_f32()).collect::<Vec<f32>>();

        let data: Vec<Vec<f32>> = (0..N).map(|_| gen_vec(&mut rng)).collect();
        let queries: Vec<Vec<f32>> = (0..NUM_QUERIES).map(|_| gen_vec(&mut rng)).collect();

        // Exact brute-force top-K ground truth (row indices), ties broken by row.
        let l2 = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>()
        };
        let ground_truth: Vec<Vec<usize>> = queries
            .iter()
            .map(|q| {
                let mut scored: Vec<(f32, usize)> = data
                    .iter()
                    .enumerate()
                    .map(|(i, v)| (l2(q, v), i))
                    .collect();
                scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
                scored.into_iter().take(K).map(|(_, i)| i).collect()
            })
            .collect();

        // Build a full-precision bf-tree index over id type `I`, insert every row
        // at `id_of(row)`, and return the per-query neighbor ids.
        fn build_and_search<I, F>(
            data: &[Vec<f32>],
            queries: &[Vec<f32>],
            max_points: usize,
            id_of: F,
        ) -> Vec<Vec<I>>
        where
            I: BfTreeId,
            F: Fn(usize) -> I,
        {
            let logical_max_degree = 32usize;
            let physical_max_degree = (logical_max_degree as f32 * 1.3) as u32;
            let metric = Metric::L2;
            let start_point = rowmajor::Owned::from_element(1, DIM, 0.0f32);

            let index_config = graph::config::Builder::new_with(
                logical_max_degree,
                graph::config::MaxDegree::new(physical_max_degree as usize),
                L,
                metric.into(),
                |_| {},
            )
            .build()
            .unwrap();

            let index: Arc<Index<f32, NoStore, I>> = Arc::new(
                Index::new(
                    IndexParameters {
                        max_points,
                        num_start_points: NonZeroUsize::new(1).unwrap(),
                        dim: DIM,
                        metric,
                        max_degree: physical_max_degree,
                        vector_provider_config: Config::default(),
                        quant_vector_provider_config: Config::default(),
                        neighbor_list_provider_config: Config::default(),
                        graph_params: None,
                        use_snapshot: false,
                    },
                    index_config,
                    start_point.as_view(),
                    NoStore,
                )
                .unwrap(),
            );

            for (row, vector) in data.iter().enumerate() {
                index.insert(id_of(row), vector.as_slice()).unwrap();
            }

            let mut results = Vec::with_capacity(queries.len());
            for query in queries {
                let params = Knn::new(L, None).unwrap();
                let mut neighbors = vec![Neighbor::<I>::default(); K];
                let res = index
                    .search(
                        query.as_slice(),
                        params,
                        &mut BackInserter::new(neighbors.as_mut_slice()),
                    )
                    .unwrap();
                results.push(
                    neighbors[..res.result_count as usize]
                        .iter()
                        .map(|n| *n.id())
                        .collect(),
                );
            }
            results
        }

        // Baseline: identity mapping, dense u32 ids in 0..N.
        let u32_results = build_and_search::<u32, _>(&data, &queries, N, |row| row as u32);

        // Transposed: u64 ids shifted entirely above the u32 range.
        let base: u64 = (u32::MAX as u64) + 1;
        let u64_results =
            build_and_search::<u64, _>(&data, &queries, base as usize + N, |row| base + row as u64);

        let mut recall_hits_u32 = 0usize;
        let mut recall_hits_u64 = 0usize;
        let total = NUM_QUERIES * K;

        for qi in 0..NUM_QUERIES {
            // Map both id spaces back to row indices.
            let mut rows_u32: Vec<usize> = u32_results[qi].iter().map(|&id| id as usize).collect();
            let mut rows_u64: Vec<usize> = Vec::with_capacity(u64_results[qi].len());
            for &id in &u64_results[qi] {
                assert!(
                    id > u32::MAX as u64,
                    "query {qi}: transposed id {id} must live in the u64-only range"
                );
                rows_u64.push((id - base) as usize);
            }

            // Recall parity: the key width must be transparent to the results.
            let mut sorted_u32 = rows_u32.clone();
            let mut sorted_u64 = rows_u64.clone();
            sorted_u32.sort_unstable();
            sorted_u64.sort_unstable();
            assert_eq!(
                sorted_u32, sorted_u64,
                "query {qi}: u64-transposed run returned a different neighbor set than the u32 baseline"
            );

            // Recall against brute-force ground truth for both runs.
            let gt: std::collections::HashSet<usize> = ground_truth[qi].iter().copied().collect();
            rows_u32.retain(|r| gt.contains(r));
            rows_u64.retain(|r| gt.contains(r));
            recall_hits_u32 += rows_u32.len();
            recall_hits_u64 += rows_u64.len();
        }

        let recall_u32 = recall_hits_u32 as f64 / total as f64;
        let recall_u64 = recall_hits_u64 as f64 / total as f64;

        assert_eq!(
            recall_hits_u32, recall_hits_u64,
            "recall must be identical between the u32 baseline and the u64-transposed run"
        );
        assert!(
            recall_u64 > 0.8,
            "recall floor not met (u32={recall_u32:.4}, u64={recall_u64:.4}); \
             parity is only meaningful between two working indexes"
        );
    }

    #[rstest]
    fn test_full_precision_delete_and_search(
        #[values(Method::OneHop, Method::TwoHop, Method::TopK)] method: Method,
    ) {
        let index = create_full_precision_index();

        for i in 0u32..15 {
            let point = vec![i as f32; 5];
            index.insert(i, point.as_slice()).unwrap();
        }

        index.delete(2u32, &method.get()).unwrap();
        index.delete(4u32, &method.get()).unwrap();

        for id in [2u32, 4] {
            assert!(!is_present(&index, id), "vector {id} should be erased");
            let mut list = AdjacencyList::new();
            index.neighbors().get_neighbors(id, &mut list).unwrap();
            assert!(list.is_empty(), "adjacency list of {id} should be cleared");
        }

        // Deleting again fails since the id is no longer present.
        assert!(index.delete(2, &method.get()).is_err());

        let query = vec![3.0; 5];
        let params = Knn::new(10, None).unwrap();

        let k = 5;
        let mut neighbors = vec![Neighbor::<u32>::default(); k];
        let res = index
            .search(
                query.as_slice(),
                params,
                &mut BackInserter::new(neighbors.as_mut_slice()),
            )
            .unwrap();

        assert_eq!(res.result_count, k as u32);
        let neighbor_ids: Vec<u32> = neighbors.iter().map(|n| *n.id()).collect();
        assert!(!neighbor_ids.contains(&2u32));
        assert!(!neighbor_ids.contains(&4u32));
    }

    #[test]
    fn test_insert_and_delete_interface() {
        let num_start_points = 2;
        let dim = 5;
        let start_points = rowmajor::Owned::try_from_data(
            vec![0.0f32; dim]
                .into_iter()
                .chain(vec![0.5f32; dim])
                .collect::<Box<[_]>>(),
            num_start_points,
            dim,
        )
        .unwrap();

        let params = IndexParameters {
            max_points: 10,
            num_start_points: NonZeroUsize::new(num_start_points).unwrap(),
            dim,
            metric: Metric::L2,
            max_degree: 64,
            vector_provider_config: Config::default(),
            quant_vector_provider_config: Config::default(),
            neighbor_list_provider_config: Config::default(),
            graph_params: None,
            use_snapshot: false,
        };

        // The graph max degree must fit within the index max degree.
        let err = Index::<f32, NoStore>::new(
            params.clone(),
            graph_config(64, 65, 10),
            start_points.as_view(),
            NoStore,
        )
        .err()
        .expect("an oversized graph max degree should be rejected")
        .to_string();
        assert!(err.contains("exceeds the index max degree"), "{err}");

        let index = Index::new(
            params,
            graph_config(32, 64, 10),
            start_points.as_view(),
            NoStore,
        )
        .unwrap();

        // Iterator
        //
        assert!((&index).into_iter().eq(0u32..(10 + 2)));

        // Start points cannot be inserted or deleted.
        for id in index.starting_points().unwrap() {
            assert!(is_present(&index, id));
            assert!(index.insert(id, &[1.0; 5]).is_err());
            assert!(index.delete(id, &one_hop()).is_err());
            assert!(is_present(&index, id));
        }

        // Out of bounds inserts fail.
        assert!(index.insert(100, &[1.0; 5]).is_err());

        // Deleting a missing ID fails.
        assert!(index.delete(0, &one_hop()).is_err());

        for i in 0..10u32 {
            let vector: Vec<f32> = (0..5).map(|j| (i * 5 + j) as f32).collect();
            index.insert(i, &vector).unwrap();
            assert!(is_present(&index, i));
        }

        for i in 0..10u32 {
            index.delete(i, &one_hop()).unwrap();
            assert!(!is_present(&index, i));
        }
    }

    /// This functionality test targets scenarios of empty neighbor lists and ensures:
    /// 1. A new vector's neighbor list is empty
    /// 2. A vector's neighbor list could be set to empty
    /// 3. A non-existant vector's neighbor list is empty
    ///
    #[test]
    fn test_empty_neighbor_list() {
        let num_points = 100u32;

        let num_start_points = 2;
        let dim = 3;
        let start_points = rowmajor::Owned::from_element(num_start_points, dim, 0.0f32);
        let config = graph_config(32, 64, 10);

        let provider = Index::<f32, _>::new(
            IndexParameters {
                max_points: num_points as usize,
                num_start_points: NonZeroUsize::new(num_start_points).unwrap(),
                dim,
                metric: Metric::L2,
                max_degree: 64,
                vector_provider_config: Config::default(),
                quant_vector_provider_config: Config::default(),
                neighbor_list_provider_config: Config::default(),
                graph_params: None,
                use_snapshot: false,
            },
            config.clone(),
            start_points.as_view(),
            NoStore,
        )
        .unwrap();

        let mut scratch = provider.neighbor_provider.scratch(&provider.locks);

        // Insert new vectors without neighbors and empty neighbor list is
        // expected for each newly inserted vector
        //
        for i in 0..num_points {
            let vector = vec![i as f32, (i + 1) as f32, (i + 2) as f32];
            provider.set(i, &vector).unwrap();

            // First attempt should return empty
            let mut out = AdjacencyList::new();
            provider
                .neighbor_provider
                .get_neighbors(i, &mut out)
                .unwrap();
            assert!(out.is_empty());

            // After we set the empty neighbor list, our attempt should succeed
            scratch.write_neighbors(i, &[]).unwrap();
            provider
                .neighbor_provider
                .get_neighbors(i, &mut out)
                .unwrap();

            assert!(out.is_empty());
        }

        // Add a non-empty neighbor list for a vector and then set it to empty
        // In the end, an empty neighbor list is expected for the vector
        //
        for i in 0..num_points {
            let mut out = AdjacencyList::new();
            let neighbors = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
            scratch.write_neighbors(i, &neighbors).unwrap();

            provider
                .neighbor_provider
                .get_neighbors(i, &mut out)
                .unwrap();

            assert_eq!(&*out, &[10, 20, 30, 40, 50, 60, 70, 80, 90, 100]); // len = 10

            scratch.write_neighbors(i, &[]).unwrap();
            provider
                .neighbor_provider
                .get_neighbors(i, &mut out)
                .unwrap();

            assert!(out.is_empty());
        }

        // Non-existant vectors have empty neighbor lists
        //
        let mut out = AdjacencyList::from_iter_untrusted([10, 20, 30, 40, 50, 60, 70, 80, 90, 100]); // len = 10

        // Accessing a vector with no stored neighbor list yet succeeds and
        // yields an empty list (lazy initialization via bf-tree `NotFound`).
        provider
            .neighbor_provider
            .get_neighbors(200, &mut out)
            .unwrap();
        assert!(out.is_empty());
    }

    ///////////////////////////////////////////////
    // SaveWith/LoadWith Tests for BfTree-based //
    ///////////////////////////////////////////////

    use tempfile::tempdir;

    /// Test saving and loading of Index without quantization, including deleted vertices
    #[tokio::test]
    async fn test_bf_tree_provider_save_load_no_quant() {
        let num_points = 50usize;
        let dim = 4usize;
        let max_degree = 32u32;
        let config = graph_config(max_degree as usize, max_degree, 10);
        let num_start_points = NonZeroUsize::new(2).unwrap();

        // Create a temporary directory for test files
        let temp_dir = tempdir().unwrap();
        let temp_path = temp_dir.path();

        let prefix = temp_path
            .join("test_bf_tree_provider")
            .to_string_lossy()
            .to_string();
        // Create configs with storage backends
        let vector_path = BfTreePaths::vectors_bftree(&prefix);
        let neighbor_path = BfTreePaths::neighbors_bftree(&prefix);

        let bytes_vector = 1024 * 1024;
        let mut vector_config = Config::new(&vector_path, bytes_vector);
        vector_config.leaf_page_size(8192);
        vector_config.cb_max_record_size(1024);
        vector_config.storage_backend(bf_tree::StorageBackend::Std);
        vector_config.use_snapshot(true);

        let bytes_neighbor = 1024 * 1024;
        let mut neighbor_config = Config::new(&neighbor_path, bytes_neighbor);
        neighbor_config.storage_backend(bf_tree::StorageBackend::Std);
        neighbor_config.use_snapshot(true);

        // Create provider parameters
        let params = IndexParameters {
            max_points: num_points,
            num_start_points,
            dim,
            metric: Metric::L2,
            max_degree,
            vector_provider_config: vector_config.clone(),
            quant_vector_provider_config: Config::default(),
            neighbor_list_provider_config: neighbor_config.clone(),
            graph_params: None,
            use_snapshot: true,
        };

        let start_points = rowmajor::Owned::from_element(num_start_points.into(), dim, 0.0f32);

        // Create provider
        let provider = Index::<f32, NoStore>::new(
            params.clone(),
            config.clone(),
            start_points.as_view(),
            NoStore,
        )
        .unwrap();

        // Populate provider with vectors
        for i in 0..num_points {
            let vector: Vec<f32> = (0..dim).map(|j| (i * dim + j) as f32 * 0.1).collect();
            provider.set(i as u32, &vector).unwrap();
        }

        // Populate provider with neighbor lists
        let mut scratch = provider.neighbor_provider.scratch(&provider.locks);
        for i in 0..num_points as u32 {
            let neighbors: Vec<u32> = (0..std::cmp::min(i, max_degree))
                .map(|j| (i + j) % num_points as u32)
                .collect();
            scratch.write_neighbors(i, &neighbors).unwrap();
        }

        assert_eq!(vector_config.get_leaf_page_size(), 8192);
        assert_eq!(vector_config.get_cb_max_record_size(), 1024);

        let storage = FileStorageProvider;

        // Save to a different prefix to exercise the snapshot copy logic
        let save_dir = tempdir().unwrap();
        let save_prefix = save_dir
            .path()
            .join("saved_bf_tree_provider")
            .to_string_lossy()
            .to_string();
        provider.save_with(&storage, &save_prefix).await.unwrap();

        // Load using trait method (includes delete bitmap)
        let loaded_provider =
            Index::<f32, NoStore>::load_with(&storage, &(save_prefix.clone(), config.clone()))
                .await
                .unwrap();

        // Verify vectors
        for i in 0..num_points as u32 {
            let original = provider.full_vectors.get_vector_sync(i as usize).unwrap();
            let loaded = loaded_provider
                .full_vectors
                .get_vector_sync(i as usize)
                .unwrap();
            assert_eq!(original, loaded, "Vector mismatch at index {}", i);
        }

        // Verify neighbor lists
        for i in 0..num_points as u32 {
            let mut original_list = AdjacencyList::new();
            let mut loaded_list = AdjacencyList::new();

            provider
                .neighbor_provider
                .get_neighbors(i, &mut original_list)
                .unwrap();
            loaded_provider
                .neighbor_provider
                .get_neighbors(i, &mut loaded_list)
                .unwrap();

            assert_eq!(
                &*original_list, &*loaded_list,
                "Neighbor list mismatch at index {}",
                i
            );
        }

        // Cleanup is automatic when temp_dir goes out of scope
    }

    /// Test saving and loading of Index with quantization, including deleted vertices
    #[tokio::test]
    async fn test_bf_tree_provider_save_load_quant() {
        let num_points = 50usize;
        let dim = 8usize;
        let max_degree = 32u32;
        let config = graph_config(max_degree as usize, max_degree, 10);
        let num_start_points = NonZeroUsize::new(2).unwrap();

        // Create a temporary directory for test files
        let temp_dir = tempdir().unwrap();
        let temp_path = temp_dir.path();

        let prefix = temp_path
            .join("test_bf_tree_provider_quant")
            .to_string_lossy()
            .to_string();
        // Create configs with storage backends
        let vector_path = BfTreePaths::vectors_bftree(&prefix);
        let neighbor_path = BfTreePaths::neighbors_bftree(&prefix);
        let quant_path = BfTreePaths::quant_bftree(&prefix);

        let bytes_vector = 1024 * 1024;
        let mut vector_config = Config::new(&vector_path, bytes_vector);
        vector_config.storage_backend(bf_tree::StorageBackend::Std);
        vector_config.use_snapshot(true);

        let bytes_neighbor = 1024 * 1024;
        let mut neighbor_config = Config::new(&neighbor_path, bytes_neighbor);
        neighbor_config.storage_backend(bf_tree::StorageBackend::Std);
        neighbor_config.use_snapshot(true);

        let bytes_quant = 1024 * 1024;
        let mut quant_config = Config::new(&quant_path, bytes_quant);
        quant_config.storage_backend(bf_tree::StorageBackend::Std);
        quant_config.use_snapshot(true);

        // Create spherical quantizer
        let quantizer = create_test_quantizer(dim);

        // Create provider parameters
        let params = IndexParameters {
            max_points: num_points,
            num_start_points,
            dim,
            metric: Metric::L2,
            max_degree,
            vector_provider_config: vector_config.clone(),
            quant_vector_provider_config: quant_config.clone(),
            neighbor_list_provider_config: neighbor_config.clone(),
            graph_params: None,
            use_snapshot: true,
        };

        let start_points = rowmajor::Owned::from_element(num_start_points.into(), dim, 0.0f32);
        // Create provider with quantization
        let provider = Index::<f32, QuantVectorProvider>::new(
            params.clone(),
            config.clone(),
            start_points.as_view(),
            quantizer,
        )
        .unwrap();

        // Populate provider with vectors
        for i in 0..num_points {
            let vector: Vec<f32> = (0..dim).map(|j| (i * dim + j) as f32 * 0.1).collect();
            provider.set(i as u32, &vector).unwrap();
        }

        // Populate provider with neighbor lists
        let mut scratch = provider.neighbor_provider.scratch(&provider.locks);
        for i in 0..num_points as u32 {
            let neighbors: Vec<u32> = (0..std::cmp::min(i, max_degree))
                .map(|j| (i + j) % num_points as u32)
                .collect();
            scratch.write_neighbors(i, &neighbors).unwrap();
        }

        let storage = FileStorageProvider;

        // Save to a different prefix to exercise the snapshot copy logic
        let save_dir = tempdir().unwrap();
        let save_prefix = save_dir
            .path()
            .join("saved_bf_tree_provider_quant")
            .to_string_lossy()
            .to_string();
        provider.save_with(&storage, &save_prefix).await.unwrap();

        // Load using trait method (includes delete bitmap and quantization)
        let loaded_provider = Index::<f32, QuantVectorProvider>::load_with(
            &storage,
            &(save_prefix.clone(), config.clone()),
        )
        .await
        .unwrap();

        // Verify quantizer properties match after round-trip
        assert_eq!(
            provider.quant_vectors.quantizer.full_dim(),
            loaded_provider.quant_vectors.quantizer.full_dim(),
            "Quantizer full_dim mismatch"
        );
        assert_eq!(
            provider.quant_vectors.quantizer.bytes(),
            loaded_provider.quant_vectors.quantizer.bytes(),
            "Quantizer bytes mismatch"
        );
        assert_eq!(
            provider.quant_vectors.quantizer.nbits(),
            loaded_provider.quant_vectors.quantizer.nbits(),
            "Quantizer nbits mismatch"
        );

        // Verify vectors
        for i in 0..num_points as u32 {
            let original = provider.full_vectors.get_vector_sync(i as usize).unwrap();
            let loaded = loaded_provider
                .full_vectors
                .get_vector_sync(i as usize)
                .unwrap();
            assert_eq!(original, loaded, "Vector mismatch at index {}", i);
        }

        // Verify quantized vectors
        for i in 0..num_points as u32 {
            let original = provider.quant_vectors.get_vector_sync(i as usize).unwrap();
            let loaded = loaded_provider
                .quant_vectors
                .get_vector_sync(i as usize)
                .unwrap();
            assert_eq!(original, loaded, "Quant vector mismatch at index {}", i);
        }

        // Verify neighbor lists
        for i in 0..num_points as u32 {
            let mut original_list = AdjacencyList::new();
            let mut loaded_list = AdjacencyList::new();

            provider
                .neighbor_provider
                .get_neighbors(i, &mut original_list)
                .unwrap();
            loaded_provider
                .neighbor_provider
                .get_neighbors(i, &mut loaded_list)
                .unwrap();

            assert_eq!(
                &*original_list, &*loaded_list,
                "Neighbor list mismatch at index {}",
                i
            );
        }

        // Cleanup is automatic when temp_dir goes out of scope
    }

    /// Test saving an in-memory (no disk) Index without quantization and loading it back.
    #[tokio::test]
    async fn test_bf_tree_provider_memory_save_load_no_quant() {
        let num_points = 20usize;
        let dim = 4usize;
        let max_degree = 16u32;
        let config = graph_config(max_degree as usize, max_degree, 10);
        let num_start_points = NonZeroUsize::new(1).unwrap();

        let mut vector_config = Config::default();
        vector_config.use_snapshot(true);
        let mut neighbor_config = Config::default();
        neighbor_config.use_snapshot(true);

        let start_points = rowmajor::Owned::from_element(num_start_points.into(), dim, 0.0f32);
        // In-memory config (no file path needed)
        let provider = Index::<f32, NoStore>::new(
            IndexParameters {
                max_points: num_points,
                num_start_points,
                dim,
                metric: Metric::L2,
                max_degree,
                vector_provider_config: vector_config,
                quant_vector_provider_config: Config::default(),
                neighbor_list_provider_config: neighbor_config,
                graph_params: None,
                use_snapshot: true,
            },
            config.clone(),
            start_points.as_view(),
            NoStore,
        )
        .unwrap();

        // Populate vectors and neighbors
        for i in 0..num_points {
            let vector: Vec<f32> = (0..dim).map(|j| (i * dim + j) as f32 * 0.1).collect();
            provider.set(i as u32, &vector).unwrap();
        }
        let mut scratch = provider.neighbor_provider.scratch(&provider.locks);
        for i in 0..num_points as u32 {
            let neighbors: Vec<u32> = (0..std::cmp::min(i, max_degree))
                .map(|j| (i + j) % num_points as u32)
                .collect();
            scratch.write_neighbors(i, &neighbors).unwrap();
        }

        // Delete a couple of vectors
        provider.delete(3u32, &one_hop()).unwrap();
        provider.delete(7u32, &one_hop()).unwrap();

        // Save to disk from in-memory
        let save_dir = tempdir().unwrap();
        let save_prefix = save_dir
            .path()
            .join("mem_no_quant")
            .to_string_lossy()
            .to_string();
        let storage = FileStorageProvider;
        provider.save_with(&storage, &save_prefix).await.unwrap();

        // Load back
        let loaded =
            Index::<f32, NoStore>::load_with(&storage, &(save_prefix.clone(), config.clone()))
                .await
                .unwrap();

        // Verify vectors
        for i in 0..num_points as u32 {
            if i == 3 || i == 7 {
                continue;
            }
            assert_eq!(
                provider.full_vectors.get_vector_sync(i as usize).unwrap(),
                loaded.full_vectors.get_vector_sync(i as usize).unwrap(),
                "Vector mismatch at {}",
                i
            );
        }

        // Verify neighbors
        for i in 0..num_points as u32 {
            let mut orig = AdjacencyList::new();
            let mut load = AdjacencyList::new();
            provider
                .neighbor_provider
                .get_neighbors(i, &mut orig)
                .unwrap();
            loaded
                .neighbor_provider
                .get_neighbors(i, &mut load)
                .unwrap();
            assert_eq!(&*orig, &*load, "Neighbor mismatch at {}", i);
        }

        // Verify deletes
        assert!(!is_present(&loaded, 3));
        assert!(!is_present(&loaded, 7));
        assert!(is_present(&loaded, 0));
    }

    /// Test saving an in-memory Index with PQ quantization and loading it back.
    #[tokio::test]
    async fn test_bf_tree_provider_memory_save_load_quant() {
        let num_points = 20usize;
        let dim = 8usize;
        let max_degree = 16u32;
        let config = graph_config(max_degree as usize, max_degree, 10);
        let num_start_points = NonZeroUsize::new(1).unwrap();

        let quantizer = create_test_quantizer(dim);
        let mut vector_config = Config::default();
        vector_config.use_snapshot(true);
        let mut neighbor_config = Config::default();
        neighbor_config.use_snapshot(true);
        let mut quant_config = Config::default();
        quant_config.use_snapshot(true);

        let start_points = rowmajor::Owned::from_element(num_start_points.into(), dim, 0.0f32);
        let provider = Index::<f32, QuantVectorProvider>::new(
            IndexParameters {
                max_points: num_points,
                num_start_points,
                dim,
                metric: Metric::L2,
                max_degree,
                vector_provider_config: vector_config,
                quant_vector_provider_config: quant_config,
                neighbor_list_provider_config: neighbor_config,
                graph_params: None,
                use_snapshot: true,
            },
            config.clone(),
            start_points.as_view(),
            quantizer,
        )
        .unwrap();

        // Populate vectors and neighbors
        for i in 0..num_points {
            let vector: Vec<f32> = (0..dim).map(|j| (i * dim + j) as f32 * 0.1).collect();
            provider.set(i as u32, &vector).unwrap();
        }
        let mut scratch = provider.neighbor_provider.scratch(&provider.locks);
        for i in 0..num_points as u32 {
            let neighbors: Vec<u32> = (0..std::cmp::min(i, max_degree))
                .map(|j| (i + j) % num_points as u32)
                .collect();
            scratch.write_neighbors(i, &neighbors).unwrap();
        }

        provider.delete(2u32, &one_hop()).unwrap();

        // Save to disk from in-memory
        let save_dir = tempdir().unwrap();
        let save_prefix = save_dir
            .path()
            .join("mem_quant")
            .to_string_lossy()
            .to_string();
        let storage = FileStorageProvider;
        provider.save_with(&storage, &save_prefix).await.unwrap();

        // Load back
        let loaded = Index::<f32, QuantVectorProvider>::load_with(
            &storage,
            &(save_prefix.clone(), config.clone()),
        )
        .await
        .unwrap();

        // Verify full vectors (skip deleted id 2)
        for i in 0..num_points as u32 {
            if i == 2 {
                continue;
            }
            assert_eq!(
                provider.full_vectors.get_vector_sync(i as usize).unwrap(),
                loaded.full_vectors.get_vector_sync(i as usize).unwrap(),
                "Vector mismatch at {}",
                i
            );
        }

        // Verify quant vectors (skip deleted id 2)
        for i in 0..num_points as u32 {
            if i == 2 {
                continue;
            }
            assert_eq!(
                provider.quant_vectors.get_vector_sync(i as usize).unwrap(),
                loaded.quant_vectors.get_vector_sync(i as usize).unwrap(),
                "Quant vector mismatch at {}",
                i
            );
        }

        // Verify neighbors (skip deleted id 2)
        for i in 0..num_points as u32 {
            if i == 2 {
                continue;
            }
            let mut orig = AdjacencyList::new();
            let mut load = AdjacencyList::new();
            provider
                .neighbor_provider
                .get_neighbors(i, &mut orig)
                .unwrap();
            loaded
                .neighbor_provider
                .get_neighbors(i, &mut load)
                .unwrap();
            assert_eq!(&*orig, &*load, "Neighbor mismatch at {}", i);
        }

        // Verify delete
        assert!(!is_present(&loaded, 2));
        assert!(is_present(&loaded, 0));
    }

    #[test]
    fn test_validate_rejects_undersized_vector_config() {
        // 1536 * 4 = 6144 bytes + 8-byte key = 6152 bytes needed
        let result = VectorProvider::<f32>::new_with_config(
            100,
            1536,
            1,
            Config::default(), // cb_max_record_size = 1952
        );
        let err = result.err().expect("should fail").to_string();
        assert!(
            err.contains("vector_provider"),
            "should name the failing config; got: {err}"
        );
        assert!(
            err.contains("6152"),
            "should state the required size; got: {err}"
        );
    }

    #[test]
    fn test_validate_rejects_undersized_neighbor_config() {
        // max_degree=500 → value = (500+1)*4 = 2004 bytes + 4-byte key = 2008 bytes
        let mut neighbor_config = Config::default();
        neighbor_config.cb_max_record_size(1952);

        let result = NeighborProvider::<u32>::new_with_config(500, neighbor_config);
        let err = result.err().expect("should fail").to_string();
        assert!(
            err.contains("neighbor_provider"),
            "should name the failing config; got: {err}"
        );
    }

    #[test]
    fn test_validate_accepts_valid_config() {
        // dim=128, f32 → key=8 + value=512 = 520 bytes, fits default 1952
        if let Err(e) = VectorProvider::<f32>::new_with_config(100, 128, 1, Config::default()) {
            panic!("VectorProvider should succeed: {e}");
        }
        // max_degree=64 → key=4 + value=(64+1)*4 = 264 bytes, fits default 1952
        if let Err(e) = NeighborProvider::<u32>::new_with_config(64, Config::default()) {
            panic!("NeighborProvider should succeed: {e}");
        }
    }

    /// A `u64`-id provider must round-trip through save/load with the wider on-disk
    /// neighbor format, and loading the same bytes with a mismatched id width must fail.
    #[tokio::test]
    async fn test_bf_tree_provider_save_load_u64_ids() {
        let num_points = 16usize;
        let dim = 4usize;
        let max_degree = 16u32;
        let config = graph_config(max_degree as usize, max_degree, 10);
        let num_start_points = NonZeroUsize::new(2).unwrap();

        let temp_dir = tempdir().unwrap();
        let prefix = temp_dir
            .path()
            .join("u64_provider")
            .to_string_lossy()
            .to_string();

        let mut vector_config = Config::new(BfTreePaths::vectors_bftree(&prefix), 1024 * 1024);
        vector_config.storage_backend(bf_tree::StorageBackend::Std);
        vector_config.use_snapshot(true);

        let mut neighbor_config = Config::new(BfTreePaths::neighbors_bftree(&prefix), 1024 * 1024);
        neighbor_config.storage_backend(bf_tree::StorageBackend::Std);
        neighbor_config.use_snapshot(true);

        let params = IndexParameters {
            max_points: num_points,
            num_start_points,
            dim,
            metric: Metric::L2,
            max_degree,
            vector_provider_config: vector_config,
            quant_vector_provider_config: Config::default(),
            neighbor_list_provider_config: neighbor_config,
            graph_params: None,
            use_snapshot: true,
        };

        let start_points = rowmajor::Owned::from_element(num_start_points.into(), dim, 0.0f32);
        let provider = Index::<f32, NoStore, u64>::new(
            params,
            config.clone(),
            start_points.as_view(),
            NoStore,
        )
        .unwrap();

        for i in 0..num_points {
            let vector: Vec<f32> = (0..dim).map(|j| (i * dim + j) as f32 * 0.1).collect();
            provider.set(i as u64, &vector).unwrap();
        }

        let mut scratch = provider.neighbor_provider.scratch(&provider.locks);
        for i in 0..num_points as u64 {
            let neighbors: Vec<u64> = (0..std::cmp::min(i, max_degree as u64))
                .map(|j| (i + j) % num_points as u64)
                .collect();
            scratch.write_neighbors(i, &neighbors).unwrap();
        }
        drop(scratch);

        let storage = FileStorageProvider;
        let save_dir = tempdir().unwrap();
        let save_prefix = save_dir
            .path()
            .join("saved_u64_provider")
            .to_string_lossy()
            .to_string();
        provider.save_with(&storage, &save_prefix).await.unwrap();

        let loaded =
            Index::<f32, NoStore, u64>::load_with(&storage, &(save_prefix.clone(), config.clone()))
                .await
                .unwrap();

        for i in 0..num_points as u64 {
            let mut original_list = AdjacencyList::new();
            let mut loaded_list = AdjacencyList::new();
            provider
                .neighbor_provider
                .get_neighbors(i, &mut original_list)
                .unwrap();
            loaded
                .neighbor_provider
                .get_neighbors(i, &mut loaded_list)
                .unwrap();
            assert_eq!(&*original_list, &*loaded_list, "neighbor mismatch at {i}");
        }

        // Loading a u64-saved index as u32 must be rejected, not silently misinterpreted.
        let mismatch =
            Index::<f32, NoStore, u32>::load_with(&storage, &(save_prefix.clone(), config.clone()))
                .await;
        assert!(
            mismatch.is_err(),
            "loading a u64 index with a u32 id type must fail"
        );
    }

    /// Constructing a provider whose vertex count cannot be represented by the id type
    /// must fail eagerly rather than silently truncate ids.
    #[test]
    fn test_new_rejects_capacity_exceeding_id_type() {
        let dim = 4usize;
        let num_start_points = NonZeroUsize::new(1).unwrap();
        let start_points = rowmajor::Owned::from_element(num_start_points.into(), dim, 0.0f32);

        let config = graph_config(8, 8, 10);
        let params = IndexParameters {
            // Largest index would be u32::MAX + 1, which a u32 id cannot hold.
            max_points: u32::MAX as usize + 2,
            num_start_points,
            dim,
            metric: Metric::L2,
            max_degree: 8,
            vector_provider_config: Config::default(),
            quant_vector_provider_config: Config::default(),
            neighbor_list_provider_config: Config::default(),
            graph_params: None,
            use_snapshot: false,
        };

        let result = Index::<f32, NoStore, u32>::new(
            params,
            config.clone(),
            start_points.as_view(),
            NoStore,
        );
        assert!(
            result.is_err(),
            "u32 provider must reject a capacity exceeding u32::MAX"
        );
    }
}
