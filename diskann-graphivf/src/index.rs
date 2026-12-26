/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! The user-facing [`GraphIvfIndex`] and its per-thread [`Searcher`].

use std::{
    ffi::OsString,
    fs::File,
    marker::PhantomData,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use diskann::{utils::VectorRepr, ANNError};
use diskann_providers::utils::{create_thread_pool, RayonThreadPool};
use diskann_utils::{
    io::read_bin,
    views::{Matrix, MatrixView},
};
use diskann_vector::{distance::Metric as VMetric, PreprocessedDistanceFunction};
use rand::{rngs::StdRng, SeedableRng};
use tokio::runtime::Runtime;

use crate::{
    blob_io::{BlobReader, BlobStore},
    centroids::CentroidSource,
    cluster, emeans, hbc,
    params::{
        AssignMethod, BalancedEmeansParams, BuildParams, CentroidRouting, CentroidSearch,
        HbcParams, ListStorage, Metric, SearchParams,
    },
    profile::{BuildProfile, SearchProfile},
    storage::{self, ClusterSlice, Layout, PlannedRead, ProbeEntry},
    GraphIvfError, Result,
};

pub(crate) const LISTS_SUFFIX: &str = ".graphivf_lists";
pub(crate) const META_SUFFIX: &str = ".graphivf_meta";
pub(crate) const CENTROIDS_SUFFIX: &str = ".graphivf_centroids.fbin";
pub(crate) const GRAPH_SUFFIX: &str = ".graphivf_graph";

/// A hybrid graph + clustered-IVF index.
///
/// Holds the in-memory centroid lookup structure and open direct-I/O handles
/// to the on-disk inverted-list blob(s). Use [`GraphIvfIndex::searcher`] to
/// obtain a [`Searcher`] for querying; create one searcher per thread for
/// parallel search.
///
/// The type parameter `T` is the element type of the stored inverted-list
/// vectors (e.g. `f32` or [`diskann_vector::Half`]); any [`VectorRepr`] type is
/// supported. Centroids are always full-precision `f32`; only the on-disk corpus
/// vectors use `T`.
pub struct GraphIvfIndex<T: VectorRepr = f32> {
    centroids: CentroidSource,
    layout: Arc<Layout>,
    blobs: Arc<BlobStore>,
    lists_path: PathBuf,
    metric: Metric,
    dim: usize,
    _marker: PhantomData<fn() -> T>,
}

impl<T: VectorRepr> std::fmt::Debug for GraphIvfIndex<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GraphIvfIndex")
            .field("metric", &self.metric)
            .field("element_type", &std::any::type_name::<T>())
            .field("dim", &self.dim)
            .field("num_clusters", &self.layout.num_clusters())
            .field("lists_path", &self.lists_path)
            .finish_non_exhaustive()
    }
}

/// Strategy for choosing the **initial** cluster centroids that seed the IVF
/// partition.
///
/// This controls only how the initial `num_clusters x dim` centers are
/// obtained. Lloyd refinement is applied separately per
/// [`BuildParams::kmeans_iters`] (zero iterations reuses the initial centers
/// unchanged). The graph and inverted lists are built identically regardless of
/// how the centroids are obtained, so new clustering strategies compose by
/// adding a variant here and reusing the rest of the pipeline verbatim.
#[derive(Debug, Clone, Copy)]
pub enum CentroidInit<'a> {
    /// K-means Forgy initialization: draw `samples` rows from the corpus (RNG
    /// seeded by [`BuildParams::seed`]), take the first
    /// [`BuildParams::num_clusters`] of them as the initial centers, then apply
    /// [`BuildParams::kmeans_iters`] Lloyd iterations over the sample.
    Forgy {
        /// Number of corpus rows to sample for k-means.
        samples: usize,
    },
    /// Random partition: draw exactly [`BuildParams::num_clusters`] rows from
    /// the corpus uniformly at random (RNG seeded by [`BuildParams::seed`]) and
    /// use them as the initial centers, refining over the **full** corpus for
    /// [`BuildParams::kmeans_iters`] Lloyd iterations. With `kmeans_iters == 0`
    /// this yields an unrefined random clustering (each point assigned to its
    /// nearest random center).
    RandomUniform,
    /// Load precomputed centroids from `path` (a `*.graphivf_centroids.fbin`
    /// written by a previous build) and refine them with
    /// [`BuildParams::kmeans_iters`] Lloyd iterations over the **full** corpus.
    /// Zero iterations reuses the loaded centroids unchanged.
    Precomputed {
        /// Path to the centroid `fbin` to load.
        path: &'a Path,
    },
    /// SPANN-style Hierarchical Balanced Clustering (HBC) in DFS leaf order.
    Hbc(HbcParams),
    /// e-means-balanced ANN training over the full corpus. Biases are discarded
    /// before indexing, and `kmeans_iters` must be zero to avoid undoing training.
    BalancedEmeans(BalancedEmeansParams),
}

impl CentroidInit<'_> {
    /// Produce the centroids for `work` (the f32 corpus used for clustering),
    /// recording the sample/k-means timings into `profile`.
    ///
    /// e-means trains directly; the other strategies optionally finish with
    /// [`refine_centroids`] (Lloyd iterations).
    fn centroids(
        self,
        work: MatrixView<'_, f32>,
        params: &BuildParams,
        pool: &RayonThreadPool,
        profile: &mut BuildProfile,
    ) -> Result<Matrix<f32>> {
        let dim = work.ncols();
        let num_clusters = params.num_clusters;
        match self {
            CentroidInit::BalancedEmeans(cfg) => {
                let start = Instant::now();
                let centers = emeans::train(work, cfg, params, pool)?;
                profile.kmeans = start.elapsed();
                Ok(centers)
            }
            // Cluster a corpus sample: draw `samples` rows (RNG seeded by
            // `params.seed`), take the first `num_clusters` as the initial
            // centers (Forgy initialization), and refine over the sample.
            CentroidInit::Forgy { samples } => {
                let sample_start = Instant::now();
                let mut rng = StdRng::seed_from_u64(params.seed);
                let idx = rand::seq::index::sample(&mut rng, work.nrows(), samples).into_vec();
                let mut buf = vec![0.0f32; samples * dim];
                for (dst, &p) in buf.chunks_mut(dim).zip(idx.iter()) {
                    dst.copy_from_slice(work.row(p));
                }
                profile.sample = sample_start.elapsed();
                let sample = Matrix::try_from(buf.into_boxed_slice(), samples, dim)
                    .map_err(|_| GraphIvfError::invalid("sample matrix shape mismatch"))?;
                // The prefix of a uniform random sample is itself a uniform
                // random subset (validation guarantees `samples >= num_clusters`).
                let init = &sample.as_slice()[..num_clusters * dim];
                refine_centroids(sample.as_view(), init, num_clusters, params, pool, profile)
            }
            CentroidInit::RandomUniform => {
                let sample_start = Instant::now();
                let mut rng = StdRng::seed_from_u64(params.seed);
                let idx = rand::seq::index::sample(&mut rng, work.nrows(), num_clusters).into_vec();
                let mut buf = vec![0.0f32; num_clusters * dim];
                for (dst, &p) in buf.chunks_mut(dim).zip(idx.iter()) {
                    dst.copy_from_slice(work.row(p));
                }
                profile.sample = sample_start.elapsed();
                refine_centroids(work, &buf, num_clusters, params, pool, profile)
            }
            CentroidInit::Precomputed { path } => {
                let mut file = File::open(path)?;
                let centroids: Matrix<f32> =
                    read_bin(&mut file).map_err(|e| GraphIvfError::malformed(e.to_string()))?;
                if centroids.nrows() != num_clusters || centroids.ncols() != dim {
                    return Err(GraphIvfError::invalid(format!(
                        "seed centroids shape {}x{} does not match num_clusters {num_clusters} x dim {dim}",
                        centroids.nrows(),
                        centroids.ncols(),
                    )));
                }
                refine_centroids(
                    work,
                    centroids.as_slice(),
                    num_clusters,
                    params,
                    pool,
                    profile,
                )
            }
            CentroidInit::Hbc(hbc_params) => {
                let hbc_start = Instant::now();
                let centroids = hbc::hierarchical_balanced_clustering(
                    work,
                    &hbc_params,
                    params.normalize_centroids,
                    params.seed,
                    pool,
                )?;
                let hbc_elapsed = hbc_start.elapsed();
                if params.kmeans_iters == 0 {
                    profile.kmeans = hbc_elapsed;
                    Ok(centroids)
                } else {
                    let k = centroids.nrows();
                    let refined =
                        refine_centroids(work, centroids.as_slice(), k, params, pool, profile)?;
                    profile.kmeans += hbc_elapsed;
                    Ok(refined)
                }
            }
        }
    }
}

impl<T: VectorRepr> GraphIvfIndex<T> {
    /// Build an index from `data` (one row per corpus vector) and write the
    /// on-disk artifacts using `prefix` (e.g. `/data/index` produces
    /// `/data/index.graphivf_lists`, `.graphivf_meta`, `.graphivf_centroids.fbin`).
    ///
    /// The inverted-list vectors are encoded as `T`; the input is always `f32`.
    pub fn build(data: MatrixView<'_, f32>, params: &BuildParams, prefix: &Path) -> Result<Self> {
        Self::build_profiled(data, params, prefix).map(|(index, _)| index)
    }

    /// Like [`build`](Self::build), but also returns a [`BuildProfile`]
    /// attributing the build wall-clock to its individual stages.
    ///
    /// Centroids are produced from a corpus *sample* via Forgy init
    /// ([`CentroidInit::Forgy`]); for other centroid-initialization strategies
    /// use [`build_seeded_profiled`](Self::build_seeded_profiled).
    pub fn build_profiled(
        data: MatrixView<'_, f32>,
        params: &BuildParams,
        prefix: &Path,
    ) -> Result<(Self, BuildProfile)> {
        let samples = params.effective_sample_size(data.nrows());
        Self::build_core(
            Corpus::Plain(data),
            CentroidInit::Forgy { samples },
            params,
            prefix,
        )
    }

    /// Build an index from a full-precision corpus, producing centroids per the
    /// given [`CentroidInit`] strategy.
    ///
    /// With [`CentroidInit::Forgy`] this is equivalent to
    /// [`build_profiled`](Self::build_profiled); with
    /// [`CentroidInit::Precomputed`] the centroids are loaded from disk and
    /// refined with `params.kmeans_iters` Lloyd iterations over the entire
    /// `data` (no sampling).
    pub fn build_seeded_profiled(
        data: MatrixView<'_, f32>,
        seed: CentroidInit<'_>,
        params: &BuildParams,
        prefix: &Path,
    ) -> Result<(Self, BuildProfile)> {
        Self::build_core(Corpus::Plain(data), seed, params, prefix)
    }

    /// Build an index from a corpus that is **already stored** in the target
    /// representation `T` (e.g. 8-bit MinMax quantized rows), producing
    /// centroids per the given [`CentroidInit`] strategy.
    ///
    /// Each row of `corpus` is one canonical `T` vector; it is decompressed to
    /// `f32` (via [`VectorRepr::as_f32_into`]) only for clustering and graph
    /// construction, while the inverted lists store the original `T` rows
    /// verbatim. With [`CentroidInit::Precomputed`] and `params.kmeans_iters ==
    /// 0` the loaded centroids are reused unchanged, yielding an index directly
    /// comparable to a full-precision build sharing the same centroids.
    ///
    /// For cosine, stored rows are written verbatim, so the corpus must be
    /// pre-normalized before compression.
    pub fn build_compressed_profiled(
        corpus: MatrixView<'_, T>,
        seed: CentroidInit<'_>,
        params: &BuildParams,
        prefix: &Path,
    ) -> Result<(Self, BuildProfile)> {
        Self::build_core(Corpus::Compressed(corpus), seed, params, prefix)
    }

    /// Shared build pipeline: prepare the clustering corpus, produce centroids
    /// per `seed`, then build the graph and inverted lists. Every public build
    /// entry point is a thin wrapper over this core.
    fn build_core(
        corpus: Corpus<'_, T>,
        seed: CentroidInit<'_>,
        params: &BuildParams,
        prefix: &Path,
    ) -> Result<(Self, BuildProfile)> {
        let mut profile = BuildProfile::default();
        let total_start = Instant::now();

        // 1. Decode / normalize the corpus into the f32 rows used for k-means
        //    and assignment, plus the optional already-`T` rows to store.
        let prepared = corpus.prepare(params, &mut profile)?;
        let work = prepared.work();
        let num_points = work.nrows();
        let dim = work.ncols();
        match seed {
            CentroidInit::BalancedEmeans(cfg) => {
                params.validate_common(num_points, dim)?;
                cfg.validate()?;
                if params.num_clusters == 0 || params.num_clusters > num_points {
                    return Err(GraphIvfError::invalid(
                        "e-means num_clusters must be in 1..=num_points",
                    ));
                }
                if params.kmeans_iters != 0 {
                    return Err(GraphIvfError::invalid("e-means requires kmeans_iters = 0"));
                }
            }
            CentroidInit::Hbc(hbc_params) => {
                params.validate_common(num_points, dim)?;
                hbc_params.validate()?;
            }
            _ => params.validate(num_points, dim)?,
        }

        let pool = create_thread_pool(params.num_threads)?;

        // 2. Produce the centroids per the seeding strategy.
        let centroids_mat = seed.centroids(work, params, &pool, &mut profile)?;

        // 3. Persist centroids, build the graph, assign points, write lists.
        let index = Self::finalize_build(
            work,
            prepared.stored(),
            centroids_mat,
            params,
            prefix,
            &pool,
            &mut profile,
        )?;
        profile.total = total_start.elapsed();
        Ok((index, profile))
    }

    /// Finalize a build once centroids are known: persist the centroids, build
    /// the in-memory graph, assign every corpus point, and write the inverted
    /// lists and metadata. Shared by every public build entry point via
    /// [`build_core`](Self::build_core).
    ///
    /// `work` is always the full-precision corpus used for centroid assignment.
    /// When `stored` is `Some`, those already-`T` rows are copied verbatim into
    /// the inverted lists (the corpus was supplied pre-compressed) and the
    /// stored vector width is `stored.ncols()`; otherwise each `work` row is
    /// encoded element-wise to `T` and the stored width is `work.ncols()`.
    fn finalize_build(
        work: MatrixView<'_, f32>,
        stored: Option<MatrixView<'_, T>>,
        centroids_mat: Matrix<f32>,
        params: &BuildParams,
        prefix: &Path,
        pool: &RayonThreadPool,
        profile: &mut BuildProfile,
    ) -> Result<Self> {
        let num_points = work.nrows();
        let dim = work.ncols();
        // Stored vector width: the canonical `T` width for pre-compressed
        // corpora, otherwise the logical dimension of `work`.
        let stored_dim = stored.map(|m| m.ncols()).unwrap_or(dim);
        // Persist centroids: the graph is saved alongside them, but a load that
        // cannot reuse it rebuilds from these.
        let write_centroids_start = Instant::now();
        let centroids_path = with_suffix(prefix, CENTROIDS_SUFFIX);
        storage::write_centroids(&centroids_path, centroids_mat.as_view())?;
        profile.write_centroids = write_centroids_start.elapsed();

        // 2. Prepare the centroid lookup. It is used for the L2 centroid
        //    assignment that follows, so it always ranks by squared-L2
        //    (clustering/assignment is L2 for every metric, including the hybrid
        //    `InnerProduct`). The search-time structure is rebuilt with the
        //    search metric on load.
        let build_graph_start = Instant::now();
        let num_clusters = centroids_mat.nrows();
        let centroids = CentroidSource::new(
            params.routing,
            &centroids_mat,
            params.num_threads,
            VMetric::L2,
        )?;
        profile.build_graph = build_graph_start.elapsed();

        // Persist the graph so a load can replay it rather than rebuild it.
        let write_graph_start = Instant::now();
        let snapshot = centroids.snapshot_graph(num_clusters, centroids_mat.row(0))?;
        if let Some(snapshot) = &snapshot {
            storage::write_graph(&with_suffix(prefix, GRAPH_SUFFIX), snapshot)?;
        }
        profile.write_graph = write_graph_start.elapsed();

        // 3. Assign points (single or SPANN closure + RNG + cap) into buckets.
        let assign_start = Instant::now();
        let buckets: Vec<Vec<u32>> =
            if let Some(closure) = params.closure.filter(|c| c.is_multi_replica()) {
                let (b, _max_rep) =
                    centroids.assign_closure(work, centroids_mat.as_view(), &closure, pool)?;
                b
            } else {
                let assignments = centroids.assign(work, pool)?;
                let mut b: Vec<Vec<u32>> = vec![Vec::new(); num_clusters];
                for (pid, &c) in assignments.iter().enumerate() {
                    b[c as usize].push(pid as u32);
                }
                b
            };
        profile.assign = assign_start.elapsed();

        // 4. Write the inverted lists under `params.list_storage` (with
        //    centroid-graph spatial ordering for `MergedBlobs`, matching online).
        let spatial_order = match (params.list_storage, &snapshot) {
            (ListStorage::MergedBlobs { .. }, Some(snap)) => Some(
                storage::spatial_order_from_graph(centroids_mat.as_view(), snap),
            ),
            _ => None,
        };
        let write_lists_start = Instant::now();
        let lists_path = with_suffix(prefix, LISTS_SUFFIX);
        let written = match stored {
            Some(stored_rows) => storage::write_lists_stored_from_buckets_with_storage::<T>(
                prefix,
                stored_rows,
                &buckets,
                params.list_storage,
                spatial_order.as_deref(),
            )?,
            None => storage::write_lists_from_buckets_with_storage::<T>(
                prefix,
                work,
                &buckets,
                params.list_storage,
                spatial_order.as_deref(),
            )?,
        };
        profile.write_lists = write_lists_start.elapsed();

        let layout = Layout {
            dim: stored_dim,
            metric: params.metric,
            element_size: std::mem::size_of::<T>(),
            num_points: num_points as u64,
            graph: params.routing.stored_graph_params(),
            has_graph: snapshot.is_some(),
            storage: params.list_storage,
            num_blobs: written.num_blobs,
            counts: written.counts,
            blob_ids: written.blob_ids,
            offsets: written.offsets,
        };
        let write_metadata_start = Instant::now();
        storage::write_metadata(&with_suffix(prefix, META_SUFFIX), &layout)?;
        profile.write_metadata = write_metadata_start.elapsed();

        let blobs = BlobStore::open(&storage::blob_paths(prefix, &layout))?;

        Ok(Self {
            centroids,
            layout: Arc::new(layout),
            blobs,
            lists_path,
            metric: params.metric,
            dim: stored_dim,
            _marker: PhantomData,
        })
    }

    /// Load a previously built index.
    ///
    /// `centroid_search` selects how clusters are located at query time and is a
    /// property of this handle, not of the persisted index — the same files can
    /// be loaded either way, which is what makes an exact scan usable as a
    /// ground-truth reference for a graph-navigated index.
    ///
    /// In graph mode the centroid graph saved with the index is replayed rather
    /// than rebuilt, and is then navigated by whatever distance this index
    /// searches with. It is rebuilt from the persisted centroids, using
    /// `num_threads` workers, only when there is no saved graph to replay: the
    /// index was written before graph persistence existed, or it was built with
    /// exact routing and so has no graph. Exact mode never reads the graph at
    /// all.
    ///
    /// # Errors
    ///
    /// Returns an error if the persisted element size does not match `T`. This
    /// is a size check (e.g. it distinguishes `f32` from [`diskann_vector::Half`]),
    /// not a full type check.
    ///
    /// Also returns an error if the metadata records a persisted centroid graph
    /// that is missing, unreadable, or inconsistent with the centroids. Such an
    /// index is damaged, and rebuilding the graph instead would hide that.
    pub fn load(
        prefix: &Path,
        num_threads: usize,
        centroid_search: CentroidSearch,
    ) -> Result<Self> {
        let azure_url = std::env::var("GRAPHIVF_AZURE_BLOB_URL")
            .ok()
            .filter(|s| !s.trim().is_empty());
        Self::load_internal(prefix, azure_url.as_deref(), num_threads, centroid_search)
    }

    /// Load an index whose metadata, centroids, and centroid graph live at
    /// `local_prefix` while all posting-list blobs are served directly from
    /// Azure Blob Storage at `azure_blob_url` via uncached HTTP Range GETs.
    pub fn load_with_azure_blobs(
        local_prefix: &Path,
        azure_blob_url: &str,
        num_threads: usize,
        centroid_search: CentroidSearch,
    ) -> Result<Self> {
        Self::load_internal(
            local_prefix,
            Some(azure_blob_url),
            num_threads,
            centroid_search,
        )
    }

    fn load_internal(
        prefix: &Path,
        azure_blob_url: Option<&str>,
        num_threads: usize,
        centroid_search: CentroidSearch,
    ) -> Result<Self> {
        let layout = storage::read_metadata(&with_suffix(prefix, META_SUFFIX))?;
        let want = std::mem::size_of::<T>();
        if layout.element_size != want {
            return Err(GraphIvfError::invalid(format!(
                "index was written with {}-byte elements but {}-byte ({}) was requested",
                layout.element_size,
                want,
                std::any::type_name::<T>(),
            )));
        }
        let metric = layout.metric;
        let dim = layout.dim;

        let mut centroids_file = File::open(with_suffix(prefix, CENTROIDS_SUFFIX))?;
        let centroids_mat: Matrix<f32> =
            read_bin(&mut centroids_file).map_err(|e| GraphIvfError::malformed(e.to_string()))?;
        // Rank centroids by the *search* metric: a hybrid `InnerProduct` index
        // navigates the centroids by inner product (the f32 IP distance is
        // negated, so the maximum-IP centroids still come first); `L2`/`Cosine`
        // navigate by squared-L2.
        let search_metric = metric.search_metric();
        let routing = CentroidRouting::for_load(centroid_search, layout.graph);
        // Reuse the persisted graph whenever this handle will navigate one. The
        // saved edges *are* the index's centroid graph, so they are replayed as
        // written; `search_metric` decides only how that graph is walked, not
        // which graph it is. Both facts are settled from the metadata, so an
        // exact load never touches the graph file and stays as cheap as it has
        // always been.
        let persisted = match (routing, layout.has_graph) {
            (CentroidRouting::Graph { .. }, true) => {
                Some(storage::read_graph(&with_suffix(prefix, GRAPH_SUFFIX))?)
            }
            _ => None,
        };
        let centroids = CentroidSource::load(
            routing,
            centroids_mat,
            num_threads,
            search_metric,
            persisted.as_ref(),
        )?;

        let lists_path = with_suffix(prefix, LISTS_SUFFIX);
        let blobs = match azure_blob_url {
            Some(url) => BlobStore::open_azure(url, storage::blob_file_names(prefix, &layout))?,
            None => BlobStore::open(&storage::blob_paths(prefix, &layout))?,
        };

        Ok(Self {
            centroids,
            layout: Arc::new(layout),
            blobs,
            lists_path,
            metric,
            dim,
            _marker: PhantomData,
        })
    }

    /// Number of clusters in the index.
    pub fn num_clusters(&self) -> usize {
        self.layout.num_clusters()
    }

    /// Number of backing blob files on disk.
    pub fn num_blobs(&self) -> u32 {
        self.layout.num_blobs
    }

    /// On-disk list storage layout.
    pub fn list_storage(&self) -> crate::ListStorage {
        self.layout.storage
    }

    /// Vector dimensionality.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Total number of `(id, vector)` entries stored across all inverted lists.
    pub fn total_entries(&self) -> u64 {
        self.layout.total_entries()
    }

    /// Create a [`Searcher`]. Each searcher owns its own `io_uring` direct I/O
    /// reader, fixed DMA buffer, and small runtime, so allocate one per thread
    /// when searching in parallel.
    pub fn searcher(&self) -> Result<Searcher<T>> {
        let reader = self.blobs.reader()?;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .map_err(ANNError::from)?;
        Ok(Searcher {
            reader,
            runtime,
            centroids: self.centroids.clone(),
            layout: Arc::clone(&self.layout),
            metric: self.metric,
            dim: self.dim,
            cids: Vec::new(),
            cdist: Vec::new(),
            planned_reads: Vec::new(),
            planned_slices: Vec::new(),
            probe_entries: Vec::new(),
            candidates: Vec::new(),
            seen: SeenIds::default(),
            _marker: PhantomData,
        })
    }
}

/// A build's input corpus, before preparation.
enum Corpus<'a, T: VectorRepr> {
    /// A full-precision corpus; encoded to `T` element-wise when written.
    Plain(MatrixView<'a, f32>),
    /// A corpus already stored as `T`; decompressed to f32 for clustering and
    /// written to the inverted lists verbatim.
    Compressed(MatrixView<'a, T>),
}

impl<'a, T: VectorRepr> Corpus<'a, T> {
    /// Decode and (for normalizing metrics) L2-normalize the corpus into the
    /// f32 rows used for clustering, plus the optional already-`T` rows to store
    /// verbatim. Records the elapsed time into `profile.normalize`.
    fn prepare(
        self,
        params: &BuildParams,
        profile: &mut BuildProfile,
    ) -> Result<PreparedCorpus<'a, T>> {
        let start = Instant::now();
        let prepared = match self {
            // A full-precision corpus is borrowed as-is, or normalized into an
            // owned copy for cosine; nothing is stored verbatim.
            Corpus::Plain(data) if params.metric.normalizes() => {
                let dim = data.ncols();
                let mut buf = data.as_slice().to_vec();
                for row in buf.chunks_mut(dim) {
                    cluster::normalize(row);
                }
                let owned = Matrix::try_from(buf.into_boxed_slice(), data.nrows(), dim)
                    .map_err(|_| GraphIvfError::invalid("normalized matrix shape mismatch"))?;
                PreparedCorpus {
                    owned: Some(owned),
                    borrowed: None,
                    stored: None,
                }
            }
            Corpus::Plain(data) => PreparedCorpus {
                owned: None,
                borrowed: Some(data),
                stored: None,
            },
            // A pre-compressed corpus is decompressed to an owned f32 copy for
            // clustering; the original `T` rows are stored verbatim. Stored rows
            // are copied as-is, so cosine corpora must be pre-normalized before
            // compression; only the clustering copy is normalized here.
            Corpus::Compressed(corpus) => {
                let num_points = corpus.nrows();
                if num_points == 0 {
                    return Err(GraphIvfError::invalid("empty corpus"));
                }
                let dim = T::full_dimension(corpus.row(0)).map_err(|e| {
                    GraphIvfError::invalid(format!("cannot read stored dimension: {e}"))
                })?;
                let mut buf = vec![0.0f32; num_points * dim];
                for (row, dst) in corpus
                    .as_slice()
                    .chunks(corpus.ncols())
                    .zip(buf.chunks_mut(dim))
                {
                    T::as_f32_into(row, dst).map_err(|e| {
                        GraphIvfError::invalid(format!("cannot decompress vector: {e}"))
                    })?;
                }
                if params.metric.normalizes() {
                    for row in buf.chunks_mut(dim) {
                        cluster::normalize(row);
                    }
                }
                let work = Matrix::try_from(buf.into_boxed_slice(), num_points, dim)
                    .map_err(|_| GraphIvfError::invalid("decompressed matrix shape mismatch"))?;
                PreparedCorpus {
                    owned: Some(work),
                    borrowed: None,
                    stored: Some(corpus),
                }
            }
        };
        profile.normalize = start.elapsed();
        Ok(prepared)
    }
}

/// The corpus prepared for clustering: the f32 rows used for k-means and
/// assignment, plus the optional already-`T` rows written to the lists verbatim.
struct PreparedCorpus<'a, T: VectorRepr> {
    /// Owned f32 corpus, when normalization or decompression produced a copy.
    owned: Option<Matrix<f32>>,
    /// Borrowed f32 corpus, when no copy was needed.
    borrowed: Option<MatrixView<'a, f32>>,
    /// Original `T` rows to store verbatim (pre-compressed corpus only).
    stored: Option<MatrixView<'a, T>>,
}

impl<T: VectorRepr> PreparedCorpus<'_, T> {
    /// The f32 corpus used for k-means and centroid assignment.
    fn work(&self) -> MatrixView<'_, f32> {
        match (&self.owned, self.borrowed) {
            (Some(m), _) => m.as_view(),
            (None, Some(v)) => v,
            (None, None) => unreachable!("prepared corpus has no work rows"),
        }
    }

    /// The already-`T` rows to store verbatim, if the corpus was pre-compressed.
    fn stored(&self) -> Option<MatrixView<'_, T>> {
        self.stored
    }
}

/// Refine `seed` (a `num_clusters x dim` row-major buffer) with
/// `params.kmeans_iters` Lloyd iterations over `data` (no k-means++ pivot
/// selection). Records `profile.kmeans`. `data` is the corpus sample for
/// [`CentroidInit::Forgy`] and the full corpus for [`CentroidInit::RandomUniform`]
/// and [`CentroidInit::Precomputed`].
fn refine_centroids(
    data: MatrixView<'_, f32>,
    seed: &[f32],
    num_clusters: usize,
    params: &BuildParams,
    pool: &RayonThreadPool,
    profile: &mut BuildProfile,
) -> Result<Matrix<f32>> {
    let dim = data.ncols();
    let kmeans_start = Instant::now();
    let mut centroids = Matrix::try_from(seed.to_vec().into_boxed_slice(), num_clusters, dim)
        .map_err(|_| GraphIvfError::invalid("centroid matrix shape mismatch"))?;

    let mut assigner: Box<dyn cluster::Assigner> = match params.assign_method {
        AssignMethod::Exact => Box::new(cluster::ExactAssigner::default()),
        AssignMethod::Graph {
            rebuild_every,
            rerank,
            graph,
            assign_l,
        } => Box::new(cluster::GraphAssigner::new(
            graph,
            assign_l,
            rebuild_every,
            rerank,
            params.num_threads,
        )),
    };

    let outcome = cluster::lloyd(
        data,
        &mut centroids,
        assigner.as_mut(),
        params.kmeans_iters,
        params.empty_clusters,
        params.normalize_centroids,
        pool,
    )?;
    debug_assert_eq!(outcome.assignments.len(), data.nrows());
    debug_assert!(outcome.iters_run <= params.kmeans_iters);
    debug_assert!(outcome.residual.is_finite());
    profile.kmeans = kmeans_start.elapsed();
    Ok(centroids)
}

/// Reusable open-addressed `u32` set with O(1) epoch reset for deduplicating
/// vector IDs across replicated posting lists during a single query.
#[derive(Default)]
struct SeenIds {
    slots: Vec<(u32, u32)>,
    epoch: u32,
}

impl SeenIds {
    fn reset(&mut self, expected: usize) {
        let needed = expected.saturating_mul(2).next_power_of_two().max(64);
        if self.slots.len() < needed {
            self.slots.resize(needed, (0, 0));
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.slots.fill((0, 0));
            self.epoch = 1;
        }
    }

    #[inline]
    fn insert(&mut self, id: u32) -> bool {
        let mask = self.slots.len() - 1;
        let mut idx = (id.wrapping_mul(0x9E37_79B9) as usize) & mask;
        loop {
            let slot = &mut self.slots[idx];
            if slot.1 != self.epoch {
                *slot = (id, self.epoch);
                return true;
            }
            if slot.0 == id {
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }
}

/// A single-threaded query handle into a [`GraphIvfIndex`].
///
/// Holds a disk reader, a current-thread runtime to drive the (in-memory) graph
/// search, and reusable scratch buffers. Not shareable across threads — clone
/// more searchers from the index for parallelism. `T` is the stored
/// inverted-list element type.
pub struct Searcher<T: VectorRepr = f32> {
    reader: BlobReader,
    runtime: Runtime,
    centroids: CentroidSource,
    layout: Arc<Layout>,
    metric: Metric,
    dim: usize,
    cids: Vec<u32>,
    cdist: Vec<f32>,
    /// Reusable planned coalesced disk reads for the current query.
    planned_reads: Vec<PlannedRead>,
    /// Reusable flat list of probed cluster slices referenced by `planned_reads`.
    planned_slices: Vec<ClusterSlice>,
    /// Reusable scratch buffer for sorting probed clusters by `(blob_id, offset)`.
    probe_entries: Vec<ProbeEntry>,
    /// Reusable candidate `(id, score)` buffer — avoids per-query heap reallocation.
    candidates: Vec<(u32, f32)>,
    /// Per-query ID deduplication table used when closure replication is present.
    seen: SeenIds,
    _marker: PhantomData<fn() -> T>,
}

impl<T: VectorRepr> std::fmt::Debug for Searcher<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Searcher")
            .field("metric", &self.metric)
            .field("element_type", &std::any::type_name::<T>())
            .field("dim", &self.dim)
            .field("num_clusters", &self.layout.num_clusters())
            .finish_non_exhaustive()
    }
}

impl<T: VectorRepr> Searcher<T> {
    /// Return the `k` approximate nearest neighbors of `query` as `(id,
    /// distance)` pairs, sorted by ascending distance. `id` is the row index of
    /// the vector in the original corpus; `distance` is squared-L2.
    ///
    /// `query` is in the stored element type `T` and is scored directly against
    /// the `T` corpus. For cosine, normalize `query` before calling — the index
    /// does not normalize it (the corpus is normalized at build time).
    pub fn search(
        &mut self,
        query: &[T],
        k: usize,
        params: &SearchParams,
    ) -> Result<Vec<(u32, f32)>> {
        self.search_profiled(query, k, params)
            .map(|(results, _)| results)
    }

    /// Like [`search`](Self::search), but also returns a [`SearchProfile`]
    /// attributing the query wall-clock to its individual stages.
    pub fn search_profiled(
        &mut self,
        query: &[T],
        k: usize,
        params: &SearchParams,
    ) -> Result<(Vec<(u32, f32)>, SearchProfile)> {
        let mut out = Vec::with_capacity(k);
        let profile = self.search_profiled_into(query, k, params, &mut out)?;
        Ok((out, profile))
    }

    /// Zero-allocation steady-state variant of [`search_profiled`](Self::search_profiled):
    /// writes the sorted top-`k` `(id, score)` pairs into `out` (reusing its
    /// capacity across calls) and returns the detailed [`SearchProfile`].
    pub fn search_profiled_into(
        &mut self,
        query: &[T],
        k: usize,
        params: &SearchParams,
        out: &mut Vec<(u32, f32)>,
    ) -> Result<SearchProfile> {
        params.validate(self.layout.num_clusters())?;
        if k == 0 {
            return Err(GraphIvfError::invalid("k must be non-zero"));
        }
        if query.len() != self.dim {
            return Err(GraphIvfError::invalid(format!(
                "query has dim {} but index has dim {}",
                query.len(),
                self.dim
            )));
        }

        let mut profile = SearchProfile::default();
        let total_start = Instant::now();

        // Preprocess the query once into a `T`-space scorer reused across every
        // candidate. Query and corpus are both `T`, so scoring runs directly
        // over `T` via `T::QueryDistance` with no per-candidate decode.
        //
        // * `L2`/`Cosine`: score by squared-L2 (cosine relies on the caller
        //   normalizing the query, matching the corpus normalized at build
        //   time).
        // * `InnerProduct`: score by inner product. The distance function
        //   returns the *negated* inner product, so — like L2 — smaller is
        //   better and the top-k selection sorts ascending.
        let preprocess_start = Instant::now();
        let scorer = T::query_distance(query, self.metric.search_metric());

        // The centroid graph is full-precision `f32`, so decode the query to
        // `f32` once for the centroid KNN (a no-op when `T == f32`).
        let q_f32 = T::as_f32(query).map_err(|e| GraphIvfError::Ann(e.into()))?;
        profile.preprocess = preprocess_start.elapsed();

        // 1. Find the nearest `nlist` centroids.
        let centroid_search_start = Instant::now();
        let nlist = params.nlist;
        let l = params.effective_l();
        self.cids.clear();
        self.cids.resize(nlist, 0);
        self.cdist.clear();
        self.cdist.resize(nlist, 0.0);
        let n = self
            .centroids
            .search(&self.runtime, &q_f32, l, &mut self.cids, &mut self.cdist)?;
        profile.centroid_search = centroid_search_start.elapsed();

        // 2. Plan direct reads across the probed clusters (4096-byte aligned
        //    for local/NFS O_DIRECT, 4-byte aligned for Azure Blob Range GET),
        //    coalescing adjacent lists within the same blob when their gap is
        //    at most `params.coalesce_gap_bytes`.
        let coalesce_start = Instant::now();
        let dim = self.dim;
        let read_align = self.reader.read_align();
        let max_coalesced_bytes = self.reader.max_coalesced_bytes();
        let summary = storage::plan_reads_aligned(
            &self.layout,
            &self.cids[..n],
            params.coalesce_gap_bytes,
            read_align,
            max_coalesced_bytes,
            &mut self.planned_reads,
            &mut self.planned_slices,
            &mut self.probe_entries,
        );
        let plan_coalesce = coalesce_start.elapsed();

        let total_candidates: usize = self.planned_slices.iter().map(|s| s.count).sum();
        self.candidates.clear();
        if self.candidates.capacity() < total_candidates {
            self.candidates
                .reserve(total_candidates - self.candidates.len());
        }

        // 3 & 4. Stream direct I/O reads through the sliding-window `io_uring`
        //        pipeline and score each completed read immediately on CPU so
        //        scoring overlaps with remaining SSD reads.
        let planned_reads = &self.planned_reads;
        let planned_slices = &self.planned_slices;
        let candidates = &mut self.candidates;
        let dedup = self.layout.has_duplicates();
        let seen = &mut self.seen;
        if dedup {
            seen.reset(total_candidates);
        }
        let io_stats = self.reader.read_streaming(planned_reads, |read_idx, buf| {
            let req = &planned_reads[read_idx];
            let slices = &planned_slices[req.slice_start..req.slice_start + req.slice_count];
            for slice in slices {
                let (ids, vectors) = storage::parse_cluster_slice::<T>(buf, slice, dim);
                for (vec, &id) in vectors.chunks_exact(dim).zip(ids.iter()) {
                    if dedup && !seen.insert(id) {
                        continue;
                    }
                    candidates.push((id, scorer.evaluate_similarity(vec)));
                }
            }
        })?;

        profile.plan_coalesce = plan_coalesce;
        profile.alloc_buf = io_stats.alloc_buf;
        profile.plan_io = plan_coalesce + io_stats.alloc_buf;

        profile.io_submit = io_stats.io_submit;
        profile.io_wait = io_stats.io_wait;
        profile.io_complete = io_stats.io_complete;
        profile.disk_read = io_stats.io_submit + io_stats.io_wait + io_stats.io_complete;
        profile.io_wall = io_stats.io_wall;
        profile.io_batches = io_stats.io_batches;

        profile.bytes_read = io_stats.bytes_read;
        profile.useful_bytes = summary.useful_bytes;
        profile.gap_bytes = summary.gap_bytes;
        profile.lists_read = summary.lists_read;
        profile.io_count = self.planned_reads.len() as u64;

        profile.score = io_stats.score;
        profile.candidates_scored = self.candidates.len() as u64;

        let topk_start = Instant::now();
        // All supported metrics use the "smaller is better" convention: L2 and
        // cosine are squared-L2, and the inner-product distance is negated. So
        // the best candidates are the ones with the smallest score.
        if self.candidates.len() > k {
            self.candidates
                .select_nth_unstable_by(k - 1, |a, b| a.1.total_cmp(&b.1));
            self.candidates.truncate(k);
        }
        self.candidates.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
        out.clear();
        out.extend_from_slice(&self.candidates);
        profile.topk = topk_start.elapsed();

        profile.total = total_start.elapsed();
        Ok(profile)
    }
}

/// Append `suffix` to a path prefix, e.g. `/a/idx` + `.graphivf_meta`.
pub(crate) fn with_suffix(prefix: &Path, suffix: &str) -> PathBuf {
    let mut s: OsString = prefix.as_os_str().to_owned();
    s.push(suffix);
    PathBuf::from(s)
}
