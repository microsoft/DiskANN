/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Shared disk pipeline and configuration-selected graph construction.
use std::marker::PhantomData;

use crate::data_model::GraphDataType;
use diskann::{ANNResult, utils::VectorRepr};
use diskann_providers::storage::{StorageReadProvider, StorageWriteProvider};
use diskann_providers::{
    model::{MAX_PQ_TRAINING_SET_SIZE, NUM_KMEANS_REPS_PQ, NUM_PQ_CENTROIDS},
    storage::PQStorage,
    utils::{
        MAX_MEDOID_SAMPLE_SIZE, RayonThreadPoolRef, create_thread_pool, find_medoid_with_sampling,
        load_metadata_from_file,
    },
};
use diskann_utils::io::Metadata;
use tracing::info;

use crate::{
    build::builder::{
        backend::{self, BuildElement, Sealed},
        core::{IndexBuildStrategy, MergedVamanaIndexBuilder, determine_build_strategy},
        inmem_builder::InmemRunner,
    },
    build::configuration::{DiskIndexBuildConfig, VamanaBuildConfig},
    storage::{
        DiskIndexWriter,
        quant::{
            PQGeneration, PQGenerationContext, QuantDataGenerator, validate_data_generation_input,
        },
    },
    utils::instrumentation::{DiskIndexBuildCheckpoint, PerfLogger},
};

/// Shared search-PQ, graph, disk-layout and cleanup pipeline.
pub struct DiskIndexBuilder<'a, Data, StorageProvider, GraphConfig = VamanaBuildConfig>
where
    Data: GraphDataType<VectorIdType = u32>,
    StorageProvider: StorageReadProvider + StorageWriteProvider,
{
    index_writer: DiskIndexWriter,
    pq_storage: PQStorage,
    storage_provider: &'a StorageProvider,
    config: DiskIndexBuildConfig<GraphConfig>,
    _phantom: PhantomData<Data>,
}

impl<'a, Data, StorageProvider, GraphConfig>
    DiskIndexBuilder<'a, Data, StorageProvider, GraphConfig>
where
    Data: GraphDataType<VectorIdType = u32>,
    StorageProvider: StorageReadProvider<Reader: Send> + StorageWriteProvider + 'static,
{
    /// Stores the configuration; all input processing happens in `build`.
    pub fn new(
        storage_provider: &'a StorageProvider,
        config: DiskIndexBuildConfig<GraphConfig>,
        index_writer: DiskIndexWriter,
    ) -> Self {
        let pq_storage = PQStorage::new(
            &(index_writer.get_index_path_prefix() + "_pq_pivots.bin"),
            &(index_writer.get_index_path_prefix() + "_pq_compressed.bin"),
            Some(&index_writer.get_dataset_file()),
        );
        Self {
            index_writer,
            pq_storage,
            storage_provider,
            config,
            _phantom: PhantomData,
        }
    }

    fn build_with(
        &self,
        metadata: Metadata,
        build_graph: impl FnOnce(RayonThreadPoolRef<'_>) -> ANNResult<()>,
    ) -> ANNResult<()> {
        let mut logger = PerfLogger::new_disk_index_build_logger();
        let pool = create_thread_pool(self.config.common.num_threads)?;
        self.generate_compressed_data(metadata, pool.as_ref())?;
        logger.log_checkpoint(DiskIndexBuildCheckpoint::PqConstruction);
        build_graph(pool.as_ref())?;
        logger.log_checkpoint(DiskIndexBuildCheckpoint::InmemIndexBuild);
        self.index_writer
            .create_disk_layout::<Data, StorageProvider>(self.storage_provider)?;
        self.index_writer
            .index_build_cleanup(self.storage_provider)?;
        logger.log_checkpoint(DiskIndexBuildCheckpoint::DiskLayout);
        Ok(())
    }

    fn generate_compressed_data(
        &self,
        metadata: Metadata,
        pool: RayonThreadPoolRef<'_>,
    ) -> ANNResult<()> {
        let parameters = &self.config.common;
        let data_path = self.index_writer.get_dataset_file();
        let max_block_size = parameters.compression_chunk_vector_count;
        validate_data_generation_input(self.storage_provider, &data_path, max_block_size)?;
        let num_chunks = parameters.search_pq_chunks;
        let quantizer_context = PQGenerationContext {
            pq_storage: self.pq_storage.clone(),
            num_chunks: num_chunks.get(),
            max_kmeans_reps: NUM_KMEANS_REPS_PQ,
            num_centers: NUM_PQ_CENTROIDS,
            seed: parameters.seed,
            p_val: MAX_PQ_TRAINING_SET_SIZE / (metadata.npoints() as f64),
            storage_provider: self.storage_provider,
            pool,
            dim: metadata.ndims(),
            metric: parameters.metric,
        };
        info!(
            "Training search-PQ quantizer with {} chunks",
            num_chunks.get()
        );
        let generator = QuantDataGenerator::<
            Data::VectorDataType,
            PQGeneration<Data::VectorDataType, StorageProvider>,
        >::new(
            data_path,
            self.pq_storage.get_compressed_data_path().into(),
            &quantizer_context,
        )?;
        info!(
            "Compressing data into {} bytes per vector for disk search",
            num_chunks.get()
        );
        generator.generate_data(self.storage_provider, pool, max_block_size)
    }
}

impl<Data, StorageProvider> DiskIndexBuilder<'_, Data, StorageProvider, VamanaBuildConfig>
where
    Data: GraphDataType<VectorIdType = u32, VectorDataType: BuildElement>,
    StorageProvider: StorageReadProvider<Reader: Send> + StorageWriteProvider + 'static,
{
    /// Builds search-PQ, the Vamana graph, and the disk layout.
    ///
    /// # Errors
    /// Returns compression, graph-construction, or storage errors.
    pub fn build(&mut self) -> ANNResult<()> {
        let data_path = self.index_writer.get_dataset_file();
        let metadata = load_metadata_from_file(self.storage_provider, &data_path)?;
        let vamana = &self.config.graph;
        info!(
            "Training quantizer for {} quantized builds.",
            vamana.build_quantization.to_string()
        );
        let quantizer = backend::train_quantizer::<Data::VectorDataType, _>(
            &vamana.build_quantization,
            &self.config.common,
            metadata.npoints(),
            &data_path,
            &self.index_writer.get_index_path_prefix(),
            self.storage_provider,
        )?;
        let backend = Data::VectorDataType::backend(quantizer, self.config.common.metric)?;
        info!(
            "Starting index build: R={} L={} Indexing RAM budget={} T={}",
            vamana.graph.pruned_degree(),
            vamana.graph.l_build(),
            vamana.memory_budget.in_bytes(),
            self.config.common.num_threads
        );
        self.build_with(metadata, |pool| {
            let runner = InmemRunner::<Data::VectorDataType, _> {
                backend: &backend,
                num_threads: self.config.common.num_threads,
                prefetch_lookahead: vamana.prefetch_lookahead,
                seed: self.config.common.seed,
                storage_provider: self.storage_provider,
                pool,
            };
            match determine_build_strategy::<Data>(metadata, vamana) {
                IndexBuildStrategy::Merged => MergedVamanaIndexBuilder::<Data, _>::new(
                    &self.config.common,
                    &self.index_writer,
                    self.storage_provider,
                )
                .build(
                    vamana,
                    metadata,
                    pool,
                    |graph, num_points, data_path, save_path| {
                        runner.build(graph, num_points, data_path, save_path)
                    },
                ),
                IndexBuildStrategy::OneShot => runner.build(
                    vamana.graph.clone(),
                    metadata.npoints(),
                    &data_path,
                    &self.index_writer.get_mem_index_file(),
                ),
            }
        })
    }
}

#[cfg(feature = "pipnn")]
impl<Data, StorageProvider>
    DiskIndexBuilder<'_, Data, StorageProvider, diskann::graph::pipnn::Config>
where
    Data: GraphDataType<VectorIdType = u32, VectorDataType: super::pipnn::PipnnBuildElement>,
    StorageProvider: StorageReadProvider<Reader: Send> + StorageWriteProvider + 'static,
{
    /// Builds search-PQ, the PiPNN graph, and the disk layout.
    ///
    /// # Errors
    /// Returns compression, graph-construction, or storage errors.
    pub fn build(&mut self) -> ANNResult<()> {
        let data_path = self.index_writer.get_dataset_file();
        let metadata = load_metadata_from_file(self.storage_provider, &data_path)?;
        let graph = &self.config.graph;
        info!(
            "Starting index build: algorithm=PiPNN R={} c_max={} leaf_k={} T={}",
            graph.degree(),
            graph.c_max(),
            graph.leaf_k(),
            self.config.common.num_threads
        );
        self.build_with(metadata, |pool| {
            let (_, start_id) = start_point_from_medoid::<Data::VectorDataType, _>(
                &data_path,
                self.config.common.seed,
                self.storage_provider,
            )?;
            super::pipnn::build_inmem_index::<Data::VectorDataType, _>(
                self.config.common.metric,
                start_id,
                graph,
                &data_path,
                &self.index_writer.get_mem_index_file(),
                self.storage_provider,
                pool,
            )
        })
    }
}

pub(super) fn start_point_from_medoid<T, StorageReader>(
    path: &str,
    random_seed: Option<u64>,
    reader: &StorageReader,
) -> ANNResult<(Vec<T>, u32)>
where
    T: VectorRepr,
    StorageReader: StorageReadProvider,
{
    let mut rng = diskann_providers::utils::create_rnd_from_optional_seed(random_seed);
    let (medoid, medoid_id) =
        find_medoid_with_sampling::<T, _>(path, reader, MAX_MEDOID_SAMPLE_SIZE, &mut rng)?;

    Ok((medoid, u32::try_from(medoid_id)?))
}
