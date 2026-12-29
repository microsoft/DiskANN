/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Shared disk pipeline and configuration-selected graph construction.

use std::marker::PhantomData;

use diskann::{ANNResult, utils::VectorRepr};
use diskann_providers::{
    model::{MAX_PQ_TRAINING_SET_SIZE, NUM_KMEANS_REPS_PQ, NUM_PQ_CENTROIDS},
    storage::{
        PQStorage, StorageReadProvider, StorageWriteProvider, get_compressed_pq_file,
        get_pq_pivot_file,
    },
    utils::{
        MAX_MEDOID_SAMPLE_SIZE, RayonThreadPoolRef, create_rnd_from_optional_seed,
        create_thread_pool, find_medoid_with_sampling, load_metadata_from_file,
    },
};
use diskann_utils::io::Metadata;
use tracing::info;

#[cfg(feature = "pipnn")]
use super::pipnn;
use super::{backend, core, inmem_builder::InmemRunner};
use crate::{
    build::{BuildConfig, FullPrecision, Quantization, VamanaBuildConfig, VamanaRepresentation},
    storage::{
        DiskIndexWriter,
        quant::{
            PQGeneration, PQGenerationContext, QuantDataGenerator, validate_data_generation_input,
        },
    },
    utils::instrumentation::{DiskIndexBuildCheckpoint, PerfLogger},
};

/// A single disk index build for a dataset with stored element type `T`.
#[derive(Clone, Debug)]
pub struct DiskIndexBuilder<T> {
    data_path: String,
    output_prefix: String,
    associated_data: Option<(String, usize)>,
    config: BuildConfig,
    _elem: PhantomData<T>,
}

struct BuildContext<'a, P> {
    storage: &'a P,
    writer: DiskIndexWriter,
    associated_data_element_size: usize,
    metadata: Metadata,
    config: BuildConfig,
}

impl<T: VectorRepr> DiskIndexBuilder<T> {
    /// Bind the input and output paths without opening any files.
    pub fn new(
        data_path: impl Into<String>,
        output_prefix: impl Into<String>,
        config: BuildConfig,
    ) -> Self {
        Self {
            data_path: data_path.into(),
            output_prefix: output_prefix.into(),
            associated_data: None,
            config,
            _elem: PhantomData,
        }
    }

    /// Attach a binary file with one row per vector. Elements are copied as raw bytes.
    ///
    /// Zero-sized elements are rejected at compile time:
    ///
    /// ```compile_fail,E0080
    /// # use diskann_disk::build::{BuildConfig, DISK_SECTOR_LEN, DiskIndexBuilder};
    /// # use diskann_vector::distance::Metric;
    /// # let config = BuildConfig::new(Metric::L2, 1, std::num::NonZeroUsize::MIN, DISK_SECTOR_LEN);
    /// DiskIndexBuilder::<f32>::new("vectors.fbin", "index", config)
    ///     .with_associated_data::<()>("data.bin");
    /// ```
    pub fn with_associated_data<A>(mut self, path: impl Into<String>) -> Self {
        const {
            assert!(
                std::mem::size_of::<A>() > 0,
                "associated data type must be non-zero-sized"
            );
        }
        self.associated_data = Some((path.into(), size_of::<A>()));
        self
    }

    fn open<P: StorageReadProvider>(self, storage: &P) -> ANNResult<BuildContext<'_, P>> {
        let (path, associated_data_element_size) = match self.associated_data {
            Some((path, size)) => (Some(path), size),
            None => (None, 0),
        };
        let writer = DiskIndexWriter::new(
            self.data_path,
            self.output_prefix,
            path,
            self.config.sector_size,
        )?;
        let metadata = load_metadata_from_file(storage, writer.dataset_file())?;
        Ok(BuildContext {
            storage,
            writer,
            associated_data_element_size,
            metadata,
            config: self.config,
        })
    }

    fn build_with<P>(
        ctx: &BuildContext<'_, P>,
        build_graph: impl FnOnce(RayonThreadPoolRef<'_>) -> ANNResult<()>,
    ) -> ANNResult<()>
    where
        P: StorageReadProvider<Reader: Send> + StorageWriteProvider,
    {
        let mut logger = PerfLogger::new_disk_index_build_logger();
        let pool = create_thread_pool(ctx.config.num_threads)?;
        Self::generate_compressed_data(ctx, pool.as_ref())?;
        logger.log_checkpoint(DiskIndexBuildCheckpoint::PqConstruction);
        build_graph(pool.as_ref())?;
        logger.log_checkpoint(DiskIndexBuildCheckpoint::InmemIndexBuild);
        ctx.writer
            .create_disk_layout::<T, P>(ctx.storage, ctx.associated_data_element_size)?;
        ctx.writer.index_build_cleanup(ctx.storage)?;
        logger.log_checkpoint(DiskIndexBuildCheckpoint::DiskLayout);
        Ok(())
    }

    fn generate_compressed_data<P>(
        ctx: &BuildContext<'_, P>,
        pool: RayonThreadPoolRef<'_>,
    ) -> ANNResult<()>
    where
        P: StorageReadProvider<Reader: Send> + StorageWriteProvider,
    {
        let parameters = &ctx.config;
        let data_path = ctx.writer.dataset_file();
        let prefix = ctx.writer.index_path_prefix();
        let max_block_size = parameters.compression_chunk_vector_count;
        validate_data_generation_input(ctx.storage, data_path, max_block_size)?;
        let num_chunks = parameters.search_pq_chunks;
        let pq_storage = PQStorage::new(
            &get_pq_pivot_file(prefix),
            &get_compressed_pq_file(prefix),
            Some(data_path),
        );
        let quantizer_context = PQGenerationContext {
            pq_storage: pq_storage.clone(),
            num_chunks: num_chunks.get(),
            max_kmeans_reps: NUM_KMEANS_REPS_PQ,
            num_centers: NUM_PQ_CENTROIDS,
            seed: parameters.seed,
            p_val: MAX_PQ_TRAINING_SET_SIZE / (ctx.metadata.npoints() as f64),
            storage_provider: ctx.storage,
            pool,
            dim: ctx.metadata.ndims(),
            metric: parameters.metric,
        };
        info!(
            "Training search-PQ quantizer with {} chunks",
            num_chunks.get()
        );
        let generator = QuantDataGenerator::<T, PQGeneration<T, P>>::new(
            data_path.into(),
            pq_storage.get_compressed_data_path().into(),
            &quantizer_context,
        )?;
        info!(
            "Compressing data into {} bytes per vector for disk search",
            num_chunks.get()
        );
        generator.generate_data(ctx.storage, pool, max_block_size)
    }

    /// Train a build quantizer and construct a Vamana graph over the quantized vectors.
    pub fn build_vamana_quantized<P>(
        self,
        storage: &P,
        vamana: &VamanaBuildConfig,
        quantization: Quantization,
    ) -> ANNResult<()>
    where
        P: StorageReadProvider<Reader: Send> + StorageWriteProvider,
    {
        let ctx = self.open(storage)?;
        info!("Training quantizer for {} quantized builds.", quantization);
        let quantizer = backend::TrainedQuantizer::train::<T, _>(
            quantization,
            &ctx.config,
            ctx.metadata.npoints(),
            ctx.writer.dataset_file(),
            ctx.writer.index_path_prefix(),
            ctx.storage,
        )?;
        build_vamana::<T, _>(
            &ctx,
            vamana,
            Some(quantization),
            |runner, graph, n, data, save| {
                runner.build_quantized::<T>(&quantizer, graph, n, data, save)
            },
        )
    }
}

impl<T: VectorRepr + FullPrecision> DiskIndexBuilder<T> {
    /// Construct a full-precision Vamana graph. Disk search still uses PQ.
    pub fn build_vamana_full<P>(self, storage: &P, vamana: &VamanaBuildConfig) -> ANNResult<()>
    where
        P: StorageReadProvider<Reader: Send> + StorageWriteProvider,
    {
        let ctx = self.open(storage)?;
        build_vamana::<T, _>(&ctx, vamana, None, |runner, graph, n, data, save| {
            runner.build_full::<T>(graph, n, data, save)
        })
    }

    /// Select the Vamana graph representation at runtime.
    pub fn build_vamana<P>(
        self,
        storage: &P,
        vamana: &VamanaBuildConfig,
        representation: VamanaRepresentation,
    ) -> ANNResult<()>
    where
        P: StorageReadProvider<Reader: Send> + StorageWriteProvider,
    {
        match representation {
            VamanaRepresentation::Full => self.build_vamana_full(storage, vamana),
            VamanaRepresentation::Quantized(q) => self.build_vamana_quantized(storage, vamana, q),
        }
    }
}

fn build_vamana<T, P>(
    ctx: &BuildContext<'_, P>,
    vamana: &VamanaBuildConfig,
    quantization: Option<Quantization>,
    build_one: impl Fn(&InmemRunner<'_, P>, diskann::graph::Config, usize, &str, &str) -> ANNResult<()>,
) -> ANNResult<()>
where
    T: VectorRepr,
    P: StorageReadProvider<Reader: Send> + StorageWriteProvider,
{
    info!(
        "Starting index build: R={} L={} Indexing RAM budget={} T={}",
        vamana.graph.pruned_degree(),
        vamana.graph.l_build(),
        vamana.memory_budget.in_bytes(),
        ctx.config.num_threads,
    );
    DiskIndexBuilder::<T>::build_with(ctx, |pool| {
        let runner = InmemRunner::new(&ctx.config, vamana.prefetch_lookahead, ctx.storage, pool)?;
        let build_shard = |graph, num_points, data_path: &str, save_path: &str| {
            build_one(&runner, graph, num_points, data_path, save_path)
        };
        match core::determine_build_strategy::<T>(ctx.metadata, vamana, quantization.as_ref()) {
            core::IndexBuildStrategy::OneShot => build_shard(
                vamana.graph.clone(),
                ctx.metadata.npoints(),
                ctx.writer.dataset_file(),
                &ctx.writer.get_mem_index_file(),
            ),
            core::IndexBuildStrategy::Merged => core::MergedVamanaIndexBuilder::<T, P>::new(
                &ctx.config,
                &ctx.writer,
                quantization,
                ctx.storage,
            )
            .build(vamana, ctx.metadata, pool, build_shard),
        }
    })
}

#[cfg(feature = "pipnn")]
impl<T: pipnn::PipnnBuildElement> DiskIndexBuilder<T> {
    /// Construct an in-memory PiPNN graph and write it in disk index format.
    pub fn build_pipnn<P>(
        self,
        storage: &P,
        config: &diskann::graph::pipnn::Config,
    ) -> ANNResult<()>
    where
        P: StorageReadProvider<Reader: Send> + StorageWriteProvider,
    {
        let ctx = self.open(storage)?;
        info!(
            "Starting index build: algorithm=PiPNN R={} c_max={} leaf_k={} T={}",
            config.degree(),
            config.c_max(),
            config.leaf_k(),
            ctx.config.num_threads
        );
        Self::build_with(&ctx, |pool| {
            let data_path = ctx.writer.dataset_file();
            let (_, start_id) =
                start_point_from_medoid::<T, _>(data_path, ctx.config.seed, ctx.storage)?;
            pipnn::build_inmem_index::<T, _>(
                ctx.config.metric,
                start_id,
                config,
                data_path,
                &ctx.writer.get_mem_index_file(),
                ctx.storage,
                pool,
            )
        })
    }
}

pub(super) fn start_point_from_medoid<T, P>(
    path: &str,
    random_seed: Option<u64>,
    reader: &P,
) -> ANNResult<(Vec<T>, u32)>
where
    T: VectorRepr,
    P: StorageReadProvider,
{
    let mut rng = create_rnd_from_optional_seed(random_seed);
    let (medoid, medoid_id) =
        find_medoid_with_sampling::<T, _>(path, reader, MAX_MEDOID_SAMPLE_SIZE, &mut rng)?;

    Ok((medoid, u32::try_from(medoid_id)?))
}
