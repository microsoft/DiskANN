/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */
use std::{
    io::{BufWriter, Read, Seek, Write},
    marker::PhantomData,
    mem::{self, size_of},
};

use byteorder::{LittleEndian, ReadBytesExt};
use diskann::{ANNResult, utils::VectorRepr};
use diskann_providers::storage::{StorageReadProvider, StorageWriteProvider};
use diskann_providers::{
    model::{GRAPH_SLACK_FACTOR, MAX_PQ_TRAINING_SET_SIZE},
    utils::{
        READ_WRITE_BLOCK_SIZE, RayonThreadPoolRef, SampleVectorReader, SamplingDensity,
        load_metadata_from_file,
    },
};
use diskann_quantization::spherical::DataRef;
use diskann_utils::{
    io::{Metadata, read_bin},
    views::rowmajor::Matrix,
};
use rand::seq::SliceRandom;
use tracing::info;

use crate::{
    build::{BuildConfig, Quantization, SphericalBits, VamanaBuildConfig},
    disk_index_build_parameter::BYTES_IN_GB,
    storage::DiskIndexWriter,
    utils::instrumentation::{BuildMergedVamanaIndexCheckpoint, PerfLogger},
    utils::partition_with_ram_budget,
};

/// Overhead factor for RAM estimation during index build (10% buffer).
const OVERHEAD_FACTOR: f64 = 1.1f64;

/// Number of nearest shards each vector is assigned to during partitioning.
const PARTITION_ASSIGNMENTS_PER_VECTOR: usize = 2;

/// Estimate RAM usage in bytes for building an index.
#[inline]
fn estimate_build_index_ram_usage(
    num_points: u64,
    dim: u64,
    datasize: u64,
    graph_degree: u64,
    build_quantization: Option<&Quantization>,
) -> f64 {
    let graph_size =
        (num_points * graph_degree * mem::size_of::<u32>() as u64) as f64 * GRAPH_SLACK_FACTOR;

    let single_vec_size = match build_quantization {
        None => dim.next_multiple_of(8u64) * datasize,
        // We can skip PQ pivots data as it is very small(~3MB) for even large datasets like OAI-3072.
        Some(Quantization::PQ { num_chunks }) => num_chunks.get() as u64,
        // `+ std::mem::size_of::<f32>()` for f32 compensation metadata for the scalar quantizer.
        Some(Quantization::SQ { nbits, .. }) => {
            (*nbits as u64 * dim).div_ceil(8) + std::mem::size_of::<f32>() as u64
        }
        Some(Quantization::Spherical(SphericalBits::One)) => {
            DataRef::<1>::canonical_bytes(dim as usize) as u64
        }
    };

    OVERHEAD_FACTOR * (graph_size + (single_vec_size * num_points) as f64)
}

/// Builds a merged Vamana index from overlapping dataset shards.
pub(super) struct MergedVamanaIndexBuilder<'a, T, StorageProvider>
where
    T: VectorRepr,
    StorageProvider: StorageReadProvider + StorageWriteProvider,
{
    config: &'a BuildConfig,
    index_writer: &'a DiskIndexWriter,
    quantization: Option<Quantization>,
    storage_provider: &'a StorageProvider,
    rng: diskann_providers::utils::StandardRng,
    _phantom: PhantomData<T>,
}

impl<'a, T, StorageProvider> MergedVamanaIndexBuilder<'a, T, StorageProvider>
where
    T: VectorRepr,
    StorageProvider: StorageReadProvider<Reader: Send> + StorageWriteProvider,
{
    pub(super) fn new(
        config: &'a BuildConfig,
        index_writer: &'a DiskIndexWriter,
        quantization: Option<Quantization>,
        storage_provider: &'a StorageProvider,
    ) -> Self {
        Self {
            config,
            index_writer,
            quantization,
            storage_provider,
            rng: diskann_providers::utils::create_rnd_from_optional_seed(config.seed),
            _phantom: PhantomData,
        }
    }

    pub(super) fn build(
        mut self,
        vamana: &VamanaBuildConfig,
        metadata: Metadata,
        pool: RayonThreadPoolRef<'_>,
        build_shard: impl Fn(diskann::graph::Config, usize, &str, &str) -> ANNResult<()>,
    ) -> ANNResult<()> {
        let mut logger = PerfLogger::new_disk_index_build_logger();
        let dataset_file = self.index_writer.dataset_file();
        let merged_index_prefix = self.index_writer.get_merged_index_prefix();
        let output_vamana = self.index_writer.get_mem_index_file();
        let max_degree = vamana.graph.pruned_degree_u32().get();

        let num_parts = self.partition_data(vamana, metadata, &merged_index_prefix, pool)?;
        logger.log_checkpoint(BuildMergedVamanaIndexCheckpoint::PartitionData);

        for shard_id in 0..num_parts {
            self.build_shard_index(
                vamana,
                dataset_file,
                &merged_index_prefix,
                shard_id,
                &build_shard,
            )?;
        }
        logger.log_checkpoint(BuildMergedVamanaIndexCheckpoint::BuildIndicesOnShards);

        self.merge_and_cleanup(&merged_index_prefix, num_parts, max_degree, output_vamana)?;
        logger.log_checkpoint(BuildMergedVamanaIndexCheckpoint::MergeIndices);

        Ok(())
    }

    fn retrieve_shard_data_from_ids(
        &self,
        dataset_file: &str,
        shard_ids_file: &str,
        shard_base_file: &str,
    ) -> ANNResult<()> {
        let storage_provider = self.storage_provider;
        let shard_ids = read_bin::<u32>(&mut storage_provider.open_reader(shard_ids_file)?)?;
        let shard_size = shard_ids.nrows();
        info!("Loaded {} shard ids from {}", shard_size, shard_ids_file);
        let max_id = shard_ids.as_slice().iter().max().copied().unwrap_or(0);
        let sampling_rate = shard_ids.as_slice().len() as f64 / (max_id + 1) as f64;

        let mut dataset_reader: SampleVectorReader<T, _> = SampleVectorReader::new(
            dataset_file,
            SamplingDensity::from_sample_rate(sampling_rate),
            storage_provider,
        )?;

        let (_npts, dim) = dataset_reader.get_dataset_headers();

        let mut shard_base_cached_writer = BufWriter::with_capacity(
            READ_WRITE_BLOCK_SIZE,
            storage_provider.create_for_write(shard_base_file)?,
        );

        let dummy_size: u32 = 0;
        shard_base_cached_writer.write_all(&dummy_size.to_le_bytes())?;
        shard_base_cached_writer.write_all(&dim.to_le_bytes())?;

        let mut num_written: u32 = 0;
        dataset_reader.read_vectors(shard_ids.as_slice().iter().copied(), |vector_t| {
            // Casting Pod type to bytes always succeeds (u8 has alignment of 1)
            let vector_bytes: &[u8] = bytemuck::must_cast_slice(vector_t);
            shard_base_cached_writer.write_all(vector_bytes)?;
            num_written += 1;
            Ok(())
        })?;

        info!(
            "Written file: {} with {} points",
            shard_base_file, num_written
        );

        shard_base_cached_writer.rewind()?;
        shard_base_cached_writer.write_all(&num_written.to_le_bytes())?;
        shard_base_cached_writer.flush()?;

        Ok(())
    }

    fn build_shard_index(
        &self,
        vamana: &VamanaBuildConfig,
        dataset_file: &str,
        merged_index_prefix: &str,
        shard_id: usize,
        build_shard: impl FnOnce(diskann::graph::Config, usize, &str, &str) -> ANNResult<()>,
    ) -> ANNResult<()> {
        let shard_base_file =
            DiskIndexWriter::get_merged_index_subshard_data_file(merged_index_prefix, shard_id);
        let shard_ids_file =
            DiskIndexWriter::get_merged_index_subshard_id_map_file(merged_index_prefix, shard_id);
        self.retrieve_shard_data_from_ids(dataset_file, &shard_ids_file, &shard_base_file)?;
        info!("Generated data for shard {}", shard_id);

        let graph = diskann::graph::config::Builder::new(
            2 * vamana.graph.pruned_degree().get() / 3,
            diskann::graph::config::MaxDegree::default_slack(),
            vamana.graph.l_build().get(),
            self.config.metric.into(),
        )
        .build()?;
        let metadata = load_metadata_from_file(self.storage_provider, &shard_base_file)?;
        let shard_index_file = DiskIndexWriter::get_merged_index_subshard_mem_index_file(
            merged_index_prefix,
            shard_id,
        );

        build_shard(
            graph,
            metadata.npoints(),
            &shard_base_file,
            &shard_index_file,
        )
    }

    fn merge_shards(
        &mut self,
        merged_index_prefix: &str,
        num_parts: usize,
        max_degree: u32,
        output_vamana: String,
    ) -> ANNResult<()> {
        // Read ID maps
        let mut vamana_names = vec![String::new(); num_parts];
        let mut id_maps: Vec<Vec<u32>> = vec![Vec::new(); num_parts];
        for shard in 0..num_parts {
            vamana_names[shard] = DiskIndexWriter::get_merged_index_subshard_mem_index_file(
                merged_index_prefix,
                shard,
            );

            let id_maps_file =
                DiskIndexWriter::get_merged_index_subshard_id_map_file(merged_index_prefix, shard);
            id_maps[shard] = self.read_idmap(id_maps_file)?;
        }

        // find max node id
        let num_nodes: u32 = *id_maps.iter().flatten().max().unwrap_or(&0) + 1;
        let num_elements: u32 = id_maps.iter().map(|idmap| idmap.len() as u32).sum();
        info!("# nodes: {}, max degree: {}", num_nodes, max_degree);

        // compute inverse map: node -> shards
        let mut node_shard: Vec<(u32, u32)> = Vec::with_capacity(num_elements as usize);
        for (shard, id_map) in id_maps.iter().enumerate() {
            info!("Creating inverse map -- shard #{}", shard);
            node_shard.extend(id_map.iter().map(|node_id| (*node_id, shard as u32)));
        }
        node_shard.sort_unstable_by(|left, right| {
            left.0.cmp(&right.0).then_with(|| left.1.cmp(&right.1))
        });

        info!("Finished computing node -> shards map");

        // create cached vamana readers
        let mut vamana_readers = Vec::new();
        for name in &vamana_names {
            let reader = crate::storage::open_buf_reader(
                self.storage_provider,
                name,
                READ_WRITE_BLOCK_SIZE,
            )?;
            vamana_readers.push(reader);
        }

        // create cached vamana writers
        let mut merged_vamana_cached_writer = BufWriter::with_capacity(
            READ_WRITE_BLOCK_SIZE,
            self.storage_provider.create_for_write(&output_vamana)?,
        );

        // expected file size + max degree + medoid_id + frozen_point info
        let vamana_metadata_size =
            size_of::<u64>() + size_of::<u32>() + size_of::<u32>() + size_of::<u64>();

        // we initialize the size of the merged index to the metadata size
        // we will overwrite the index size at the end
        let mut merged_index_size: u64 = vamana_metadata_size as u64;
        merged_vamana_cached_writer.write_all(&merged_index_size.to_le_bytes())?;

        let mut read_buf_8_bytes = [0u8; 8];

        // get max input width
        let mut max_input_width = 0;
        // read width from each vamana to advance buffer by sizeof(uint32_t) bytes
        for reader in &mut vamana_readers {
            reader.read_exact(&mut read_buf_8_bytes)?;
            let _expected_file_size: u64 = u64::from_le_bytes(read_buf_8_bytes);
            let input_width = reader.read_u32::<LittleEndian>()?;
            max_input_width = input_width.max(max_input_width);
        }

        // write max_degree to merged_vamana_index
        let output_width: u32 = max_degree;
        info!(
            "Max input width: {}, output width: {}",
            max_input_width, output_width
        );

        merged_vamana_cached_writer.write_all(&output_width.to_le_bytes())?;

        // write medoid to merged_vamana_index
        for shard in 0..num_parts {
            // read medoid
            let mut medoid: u32 = vamana_readers[shard].read_u32::<LittleEndian>()?;
            vamana_readers[shard].read_exact(&mut read_buf_8_bytes)?;
            let vamana_index_frozen: u64 = u64::from_le_bytes(read_buf_8_bytes);
            debug_assert_eq!(vamana_index_frozen, 0);

            // rename medoid
            medoid = id_maps[shard][medoid as usize];

            // write renamed medoid
            if shard == (num_parts - 1) {
                // uncomment if running hierarchical
                merged_vamana_cached_writer.write_all(&medoid.to_le_bytes())?;
            }
        }

        let vamana_index_frozen: u64 = 0; // as of now the functionality to merge many overlapping vamana
        // indices is supported only for bulk indices without frozen point.
        // Hence the final index will also not have any frozen points.
        merged_vamana_cached_writer.write_all(&vamana_index_frozen.to_le_bytes())?;

        info!("Starting merge");

        let mut nbr_set = vec![false; num_nodes as usize];
        let mut final_nbrs: Vec<u32> = Vec::new();
        let mut cur_id = 0;
        for pair in &node_shard {
            let (node_id, shard_id) = *pair;
            if cur_id < node_id {
                final_nbrs.shuffle(&mut self.rng);

                let nnbrs: u32 = std::cmp::min(final_nbrs.len() as u32, max_degree);
                merged_vamana_cached_writer.write_all(&nnbrs.to_le_bytes())?;

                let bytes = final_nbrs
                    .iter()
                    .take(nnbrs as usize)
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<u8>>();
                merged_vamana_cached_writer.write_all(&bytes)?;

                merged_index_size += (size_of::<u32>() + nnbrs as usize * size_of::<u32>()) as u64;
                if cur_id % 499999 == 1 {
                    print!(".");
                }
                cur_id = node_id;

                final_nbrs.iter().for_each(|p| nbr_set[*p as usize] = false);
                final_nbrs.clear();
            }

            // read num of neighbors from vamana index
            let num_nbrs = vamana_readers[shard_id as usize].read_u32::<LittleEndian>()?;

            if num_nbrs == 0 {
                info!(
                    "WARNING: shard #{}, node_id {} has 0 nbrs",
                    shard_id, node_id
                );
            } else {
                let mut nbrs_bytes = vec![0u8; num_nbrs as usize * mem::size_of::<u32>()];
                vamana_readers[shard_id as usize].read_exact(&mut nbrs_bytes)?;
                let nbrs: &[u32] = bytemuck::cast_slice(&nbrs_bytes);

                // rename nodes
                for j in 0..num_nbrs {
                    let nbr = nbrs[j as usize];
                    let renamed_node = id_maps[shard_id as usize][nbr as usize];
                    if !nbr_set[renamed_node as usize] {
                        nbr_set[renamed_node as usize] = true;
                        final_nbrs.push(renamed_node);
                    }
                }
            }
        }

        // write the last node, to be refactored...
        final_nbrs.shuffle(&mut self.rng);

        let nnbrs: u32 = std::cmp::min(final_nbrs.len() as u32, max_degree);
        merged_vamana_cached_writer.write_all(&nnbrs.to_le_bytes())?;

        let bytes = final_nbrs
            .iter()
            .take(nnbrs as usize)
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<u8>>();
        merged_vamana_cached_writer.write_all(&bytes)?;

        merged_index_size += (size_of::<u32>() + nnbrs as usize * size_of::<u32>()) as u64;

        nbr_set.clear();
        final_nbrs.clear();

        info!("Expected size: {}", merged_index_size);
        merged_vamana_cached_writer.rewind()?;
        merged_vamana_cached_writer.write_all(&merged_index_size.to_le_bytes())?;
        merged_vamana_cached_writer.flush()?;

        info!("Finished merge");
        Ok(())
    }

    fn read_idmap(&self, idmaps_path: String) -> Result<Vec<u32>, diskann_utils::io::ReadBinError> {
        let data = read_bin::<u32>(&mut self.storage_provider.open_reader(&idmaps_path)?)?;
        Ok(data.into_inner().into_vec())
    }

    fn partition_data(
        &mut self,
        vamana: &VamanaBuildConfig,
        metadata: Metadata,
        merged_index_prefix: &str,
        pool: RayonThreadPoolRef<'_>,
    ) -> ANNResult<usize> {
        let sampling_rate = MAX_PQ_TRAINING_SET_SIZE / metadata.npoints() as f64;
        let ram_budget_in_bytes = vamana.memory_budget.in_bytes() as f64;
        let shard_degree = 2 * vamana.graph.pruned_degree_u32().get() / 3;

        partition_with_ram_budget::<T, _, _>(
            self.index_writer.dataset_file(),
            metadata.ndims(),
            sampling_rate,
            ram_budget_in_bytes,
            PARTITION_ASSIGNMENTS_PER_VECTOR,
            merged_index_prefix,
            self.storage_provider,
            &mut self.rng,
            pool,
            |num_points, dim| {
                let datasize = std::mem::size_of::<T>() as u64;
                estimate_build_index_ram_usage(
                    num_points,
                    dim,
                    datasize,
                    u64::from(shard_degree),
                    self.quantization.as_ref(),
                )
            },
        )
    }

    fn merge_and_cleanup(
        &mut self,
        merged_index_prefix: &str,
        num_parts: usize,
        max_degree: u32,
        output_vamana: String,
    ) -> ANNResult<()> {
        // merge all in-memory indices into one
        self.merge_shards(merged_index_prefix, num_parts, max_degree, output_vamana)?;

        // delete tempFiles
        for p in 0..num_parts {
            let shard_base_file =
                DiskIndexWriter::get_merged_index_subshard_data_file(merged_index_prefix, p);
            let shard_ids_file =
                DiskIndexWriter::get_merged_index_subshard_id_map_file(merged_index_prefix, p);
            let shard_index_file =
                DiskIndexWriter::get_merged_index_subshard_mem_index_file(merged_index_prefix, p);

            self.storage_provider.delete(&shard_base_file)?;
            self.storage_provider.delete(&shard_ids_file)?;
            self.storage_provider.delete(&shard_index_file)?;
        }

        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IndexBuildStrategy {
    OneShot,
    Merged,
}

pub(super) fn determine_build_strategy<T: VectorRepr>(
    metadata: Metadata,
    vamana: &VamanaBuildConfig,
    build_quantization: Option<&Quantization>,
) -> IndexBuildStrategy {
    let index_build_ram_limit_in_bytes = vamana.memory_budget.in_bytes() as f64;
    let estimated_index_ram_in_bytes = estimate_build_index_ram_usage(
        metadata.npoints() as u64,
        metadata.ndims() as u64,
        mem::size_of::<T>() as u64,
        vamana.graph.max_degree().get() as u64,
        build_quantization,
    );

    info!(
        "Estimated index RAM usage: {} GB, index_build_ram_limit={} GB",
        estimated_index_ram_in_bytes / BYTES_IN_GB,
        index_build_ram_limit_in_bytes / BYTES_IN_GB
    );

    if estimated_index_ram_in_bytes >= index_build_ram_limit_in_bytes {
        info!(
            "Insufficient memory budget for index build in one shot, index_build_ram_limit={} GB estimated_index_ram={} GB",
            index_build_ram_limit_in_bytes / BYTES_IN_GB,
            estimated_index_ram_in_bytes / BYTES_IN_GB,
        );
        IndexBuildStrategy::Merged
    } else {
        info!(
            "Full index fits in RAM budget, should consume at most {} GBs, so building in one shot",
            estimated_index_ram_in_bytes / BYTES_IN_GB
        );
        IndexBuildStrategy::OneShot
    }
}

#[cfg(test)]
pub(crate) mod disk_index_builder_tests {
    use std::{io::Read, num::NonZeroUsize, sync::Arc};

    use crate::test_utils::GraphDataF32VectorUnitData;
    use diskann::{ANNResult, utils::IntoUsize};
    use diskann_providers::storage::VirtualStorageProvider;
    use diskann_providers::storage::{
        get_compressed_pq_file, get_disk_index_file, get_pq_pivot_file,
    };

    use diskann_utils::test_data_root;
    use diskann_vector::{
        DistanceFunction,
        distance::Metric::{self, L2},
    };
    use rstest::rstest;
    use vfs::OverlayFS;

    use super::*;
    use crate::{
        build::{BuildConfig, DiskIndexBuilder, FullPrecision, MemoryBudget, VamanaRepresentation},
        data_model::{CachingStrategy, GraphDataType, GraphHeader},
        search::provider::{
            aligned_file_reader::VirtualAlignedReaderFactory, disk_provider::DiskIndexSearcher,
            disk_vertex_provider_factory::DiskVertexProviderFactory,
        },
        storage::disk_index_reader::DiskIndexReader,
    };
    const DEFAULT_DISK_SECTOR_LEN: usize = 4096;
    pub const TEST_DATA_FILE: &str = "/sift/siftsmall_learn_256pts.fbin";
    /// We can use the same index prefix for all tests since we use virtual storage provider
    const INDEX_PATH_PREFIX: &str = "/disk_index_build/sift_learn_test_disk_index_build";
    const TRUTH_INDEX_PATH_PREFIX_R4_L50: &str = "/disk_index_build/truth_sift_learn_R4_L50";

    pub struct TestParams {
        pub dim: usize,
        pub max_degree: u32,
        pub num_pq_chunks: usize,
        pub build_quantization_type: VamanaRepresentation,
        pub l_build: u32,
        pub data_path: String,
        pub index_path_prefix: String,
        pub associated_data_path: Option<String>,
        pub index_build_ram_gb: f64,
        pub data_compression_chunk_vector_count: Option<usize>,
        pub num_threads: usize,
        pub metric: Metric,
        pub block_size: usize,
    }

    impl Default for TestParams {
        fn default() -> Self {
            Self {
                dim: 128,      // D
                max_degree: 4, // R
                num_pq_chunks: 128,
                build_quantization_type: VamanaRepresentation::Full,
                l_build: 50,
                data_path: TEST_DATA_FILE.to_string(),
                index_path_prefix: INDEX_PATH_PREFIX.to_string(),
                associated_data_path: None,
                index_build_ram_gb: 1.0,
                data_compression_chunk_vector_count: None,
                num_threads: 1,
                metric: L2,
                block_size: DEFAULT_DISK_SECTOR_LEN,
            }
        }
    }

    impl TestParams {
        /// Returns the appropriate truth index path prefix for build comparison.
        fn truth_index_path_prefix(&self) -> &str {
            match (self.max_degree, self.l_build, self.index_build_ram_gb) {
                (4, 50, 1.0) => TRUTH_INDEX_PATH_PREFIX_R4_L50,
                (max_degree, l_build, index_build_ram_gb) => panic!(
                    "Truth index path not found for max_degree={}, l_build={}, index_build_ram_gb={}",
                    max_degree, l_build, index_build_ram_gb
                ),
            }
        }
        pub fn truth_pq_compressed_path(&self) -> String {
            let prefix = match self.num_pq_chunks {
                128 => TRUTH_INDEX_PATH_PREFIX_R4_L50,
                num_pq_chunks => panic!(
                    "Truth pq compressed path not found for num_pq_chunks={}",
                    num_pq_chunks,
                ),
            };
            get_compressed_pq_file(prefix)
        }

        pub fn pq_compressed_path(&self) -> String {
            get_compressed_pq_file(&self.index_path_prefix)
        }
    }

    pub fn new_vfs() -> VirtualStorageProvider<OverlayFS> {
        VirtualStorageProvider::new_overlay(test_data_root())
    }

    pub struct IndexBuildFixture<StorageProvider: StorageReadProvider + StorageWriteProvider> {
        pub storage_provider: Arc<StorageProvider>,
        pub params: TestParams,
    }

    impl<StorageProvider: StorageReadProvider + StorageWriteProvider>
        IndexBuildFixture<StorageProvider>
    {
        pub fn new(storage_provider: StorageProvider, params: TestParams) -> ANNResult<Self> {
            Ok(Self {
                storage_provider: Arc::new(storage_provider),
                params,
            })
        }

        pub fn vamana(&self) -> VamanaBuildConfig {
            let graph = diskann::graph::config::Builder::new_with(
                self.params.max_degree.into_usize(),
                diskann::graph::config::MaxDegree::default_slack(),
                self.params.l_build.into_usize(),
                self.params.metric.into(),
                |b| {
                    b.saturate_after_prune(true);
                },
            )
            .build()
            .unwrap();
            VamanaBuildConfig::new(
                graph,
                MemoryBudget::try_from_gb(self.params.index_build_ram_gb).unwrap(),
            )
        }

        pub fn builder<T: VectorRepr>(&self) -> DiskIndexBuilder<T> {
            let mut config = BuildConfig::new(
                self.params.metric,
                self.params.num_threads,
                NonZeroUsize::new(self.params.num_pq_chunks).unwrap(),
                self.params.block_size,
            )
            .with_seed(100);
            if let Some(count) = self.params.data_compression_chunk_vector_count {
                config = config.with_data_compression_chunk_vector_count(count);
            }
            let builder = DiskIndexBuilder::new(
                &self.params.data_path,
                &self.params.index_path_prefix,
                config,
            );
            match &self.params.associated_data_path {
                Some(path) => builder.with_associated_data::<u32>(path),
                None => builder,
            }
        }

        pub(in crate::build::builder) fn expected_strategy<T: VectorRepr>(
            &self,
        ) -> IndexBuildStrategy {
            let vamana = self.vamana();
            let metadata =
                load_metadata_from_file(self.storage_provider.as_ref(), &self.params.data_path)
                    .unwrap();
            assert_eq!(self.params.dim, metadata.ndims());
            let quantization = match &self.params.build_quantization_type {
                VamanaRepresentation::Full => None,
                VamanaRepresentation::Quantized(q) => Some(q),
            };
            determine_build_strategy::<T>(metadata, &vamana, quantization)
        }

        pub fn build<T>(&self) -> ANNResult<()>
        where
            T: VectorRepr + FullPrecision,
            StorageProvider::Reader: Send,
        {
            self.builder::<T>().build_vamana(
                self.storage_provider.as_ref(),
                &self.vamana(),
                self.params.build_quantization_type,
            )
        }

        pub fn compare_pq_compressed_files(&self) {
            self.compare_files(
                &self.params.pq_compressed_path(),
                &self.params.truth_pq_compressed_path(),
            );
        }

        pub fn assert_index_max_degree<T: GraphDataType>(&self) -> ANNResult<()> {
            let index_file_path = get_disk_index_file(&self.params.index_path_prefix);
            let file_data = load_file_to_vec(self.storage_provider.as_ref(), &index_file_path);
            let graph_header = GraphHeader::try_from(&file_data[8..])?;
            let max_degree = graph_header.max_degree::<T::VectorDataType>()?;
            assert_eq!(
                max_degree, self.params.max_degree as usize,
                "Max degree mismatch: expected {}, got {}",
                self.params.max_degree, max_degree
            );

            Ok(())
        }

        fn compare_disk_index_with_associated_data(
            &self,
            pivot_file_prefix_test: &str,
            pivot_file_prefix_expected: &str,
            index_file_suffix: &str,
        ) {
            let pq_pivot_path = pivot_file_prefix_test.to_string() + index_file_suffix;
            let pq_pivot_path_truth = pivot_file_prefix_expected.to_string() + index_file_suffix;
            let file1 = load_file_to_vec(self.storage_provider.as_ref(), &pq_pivot_path);
            let file2 = load_file_to_vec(self.storage_provider.as_ref(), &pq_pivot_path_truth);
            compare_disk_index_graphs(&file1, &file2)
        }

        pub fn compare_files(&self, file_path1: &str, file_path2: &str) {
            let file1 = load_file_to_vec(self.storage_provider.as_ref(), file_path1);
            let file2 = load_file_to_vec(self.storage_provider.as_ref(), file_path2);

            assert_eq!(file1.len(), file2.len());
            assert_eq!(file1, file2)
        }
    }

    /// Common helper function for one-shot index build tests
    fn run_one_shot_test<F>(index_path_prefix: String, params_customizer: F)
    where
        F: FnOnce(TestParams) -> TestParams,
    {
        let l_build = 64;
        let max_degree = 16;
        let top_k = 10;
        let search_l = 32;

        let base_params = TestParams {
            l_build,
            max_degree,
            index_path_prefix,
            ..TestParams::default()
        };

        let params = params_customizer(base_params);

        let fixture = IndexBuildFixture::new(new_vfs(), params).unwrap();
        fixture.build::<f32>().unwrap();

        // Validate search recall against ground truth for tests
        verify_search_result_with_ground_truth::<GraphDataF32VectorUnitData>(
            &fixture.params,
            top_k,
            search_l,
            &fixture.storage_provider,
        )
        .unwrap();

        fixture
            .assert_index_max_degree::<GraphDataF32VectorUnitData>()
            .unwrap();

        // Assert that all data was kept in memory and no files were written to the disk.
        let mem_index_file_path = format!("{}_mem.index.data", fixture.params.index_path_prefix);
        assert!(!fixture.storage_provider.exists(&mem_index_file_path));
    }

    #[rstest]
    fn test_build_from_iter_one_shot_with_metric(
        #[values(Metric::L2, Metric::InnerProduct, Metric::Cosine)] metric: Metric,
    ) {
        let index_path_prefix = format!("{}_metric_{:?}", INDEX_PATH_PREFIX, metric);

        run_one_shot_test(index_path_prefix, |params| TestParams { metric, ..params });
    }

    /// Forces the multi-sector-per-node layout: with a 512-byte block, a 128-d f32 vector
    /// (512 B) plus its neighbor list exceeds one sector, so each node spans multiple
    /// sectors (`node_len > block_size`). The default 4096-byte sector packs these small
    /// nodes many-per-sector, leaving the crossing path otherwise untested; 512 is one of
    /// the two block sizes the disk format supports.
    #[test]
    fn test_build_multi_sector_per_node() {
        let params = TestParams {
            block_size: 512,
            max_degree: 16,
            l_build: 64,
            index_path_prefix: format!("{}_multi_sector", INDEX_PATH_PREFIX),
            ..TestParams::default()
        };
        let fixture = IndexBuildFixture::new(new_vfs(), params).unwrap();
        fixture.build::<f32>().unwrap();
        verify_search_result_with_ground_truth::<GraphDataF32VectorUnitData>(
            &fixture.params,
            10,
            32,
            &fixture.storage_provider,
        )
        .unwrap();
    }

    #[test]
    fn test_build_from_iter_one_shot_with_associated_data() {
        // Set up test data
        let params = TestParams {
            associated_data_path: Some(
                "/sift/siftsmall_learn_256pts_u32_associated_data.fbin".to_string(),
            ),
            ..TestParams::default()
        };

        // Create fixture with virtual storage provider
        let fixture = IndexBuildFixture::new(new_vfs(), params).unwrap();

        // Build the index with the associated data
        fixture.build::<f32>().unwrap();

        // Assert that all data was kept in memory and no files were written to the disk.
        let mem_index_file_path = format!("{}_mem.index.data", fixture.params.index_path_prefix);
        let mem_index_associated_data_path = format!(
            "{}_mem.index.associated_data",
            fixture.params.index_path_prefix
        );
        assert!(!fixture.storage_provider.exists(&mem_index_file_path));
        assert!(
            !fixture
                .storage_provider
                .exists(&mem_index_associated_data_path)
        );

        // assert index files are expected.
        fixture.compare_disk_index_with_associated_data(
            &fixture.params.index_path_prefix,
            fixture.params.truth_index_path_prefix(),
            "_disk.index",
        );
    }

    #[test]
    fn test_build_from_iter_merged_index() {
        // Use the same parameters from [test_sift_build_and_search] in diskann_index
        let l_build = 64;
        let max_degree = 16;
        let top_k = 10;
        let search_l = 32;

        let index_path_prefix =
            "/disk_index_build/disk_index_sift_learn_test_disk_index_build_merged".to_string();
        let params = TestParams {
            l_build,
            max_degree,
            index_path_prefix,
            index_build_ram_gb: 0.0001, // small enough to trigger merged index build
            ..TestParams::default()
        };

        let fixture = IndexBuildFixture::new(new_vfs(), params).unwrap();

        assert_eq!(
            fixture.expected_strategy::<f32>(),
            IndexBuildStrategy::Merged
        );
        fixture.build::<f32>().unwrap();

        verify_search_result_with_ground_truth::<GraphDataF32VectorUnitData>(
            &fixture.params,
            top_k,
            search_l,
            &fixture.storage_provider,
        )
        .unwrap();

        fixture
            .assert_index_max_degree::<GraphDataF32VectorUnitData>()
            .unwrap();
    }

    #[test]
    fn unsupported_sq_width_fails_before_search_pq() {
        let params = TestParams {
            build_quantization_type: "SQ_2".parse().unwrap(),
            index_path_prefix: "/unsupported_sq".into(),
            ..TestParams::default()
        };
        let fixture = IndexBuildFixture::new(new_vfs(), params).unwrap();
        let err = fixture.build::<f32>().unwrap_err();
        assert!(
            err.to_string()
                .contains("SQ quantization is only supported for 1 bit")
        );
        assert!(
            !fixture
                .storage_provider
                .exists(&fixture.params.pq_compressed_path())
        );
    }

    fn load_file_to_vec<StorageType: StorageReadProvider>(
        storage_provider: &StorageType,
        file_path: &str,
    ) -> Vec<u8> {
        let mut file = storage_provider.open_reader(file_path).unwrap();
        let mut buffer = vec![];
        file.read_to_end(&mut buffer).unwrap();
        buffer
    }

    /// Verifies that search results exactly match the ground truth of nearest neighbors
    ///
    /// This function performs validation of search results by:
    /// 1. Running searches on the index using actual data points from the dataset as queries
    /// 2. Computing the exact ground truth results using direct distance calculations
    /// 3. Verifying that the search engine returns precisely the same results as the ground truth
    pub(crate) fn verify_search_result_with_ground_truth<
        G: GraphDataType<VectorIdType = u32, AssociatedDataType = ()>,
    >(
        params: &TestParams,
        top_k: usize,
        search_l: u32,
        storage_provider: &Arc<VirtualStorageProvider<OverlayFS>>,
    ) -> ANNResult<()> {
        let pq_pivot_path = get_pq_pivot_file(&params.index_path_prefix);
        let pq_compressed_path = get_compressed_pq_file(&params.index_path_prefix);
        let index_file_path = get_disk_index_file(&params.index_path_prefix);

        let index_reader =
            DiskIndexReader::new(pq_pivot_path, pq_compressed_path, storage_provider.as_ref())?;

        let vertex_provider_factory = DiskVertexProviderFactory::new(
            VirtualAlignedReaderFactory::new(index_file_path, Arc::clone(storage_provider)),
            CachingStrategy::None,
        )?;

        let search_engine = DiskIndexSearcher::<G, DiskVertexProviderFactory<G, _>>::new(
            u32::MAX as usize,
            &index_reader,
            vertex_provider_factory,
            params.metric,
        )?;

        let data =
            read_bin::<G::VectorDataType>(&mut storage_provider.open_reader(&params.data_path)?)?;
        let dim = data.ncols();
        let distance = <G::VectorDataType>::distance(params.metric, Some(dim));

        // Here, we use elements of the dataset to search the dataset itself.
        //
        // We do this for each query, computing the expected ground truth and verifying
        // that our simple graph search matches.
        //
        // Because this dataset is small, we can expect exact equality.
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        for (q, query_data) in data.rows().enumerate() {
            let gt =
                diskann_providers::test_utils::groundtruth(data.as_view(), query_data, |a, b| {
                    distance.evaluate_similarity(a, b)
                });

            let result = runtime.block_on(search_engine.search(
                query_data,
                u32::try_from(top_k)?,
                search_l,
                None, // beam_width
                crate::search::search_mode::SearchMode::graph(),
            ))?;
            let (indices, distances): (Vec<_>, Vec<_>) = result
                .results
                .iter()
                .map(|item| (item.vertex_id, item.distance))
                .unzip();

            diskann_providers::test_utils::assert_top_k_exactly_match(
                q, &gt, &indices, &distances, top_k,
            );
        }

        Ok(())
    }

    // Compare that the index built in test is the same as the truth index. The truth index doesn't have associated data, we are only comparing the vector and neighbor data.
    pub fn compare_disk_index_graphs(graph_data: &[u8], truth_graph_data: &[u8]) {
        let graph_header = GraphHeader::try_from(&graph_data[8..]).unwrap();
        let truth_graph_header = GraphHeader::try_from(&truth_graph_data[8..]).unwrap();

        let test_node_per_block = graph_header.metadata().num_nodes_per_block;
        let test_max_node_length = graph_header.metadata().node_len;

        let truth_node_per_block = truth_graph_header.metadata().num_nodes_per_block;
        let truth_max_node_length = truth_graph_header.metadata().node_len;

        assert_eq!(
            graph_header.metadata().num_pts,
            truth_graph_header.metadata().num_pts
        );

        assert_eq!(
            graph_header.metadata().dims,
            truth_graph_header.metadata().dims
        );

        let num_pts = graph_header.metadata().num_pts as usize;
        let dim = graph_header.metadata().dims;

        for idx in 0..num_pts {
            let test_node_id_offset = node_data_offset(
                idx,
                test_max_node_length as usize,
                test_node_per_block as usize,
                DEFAULT_DISK_SECTOR_LEN,
            );

            let truth_node_id_offset = node_data_offset(
                idx,
                truth_max_node_length as usize,
                truth_node_per_block as usize,
                DEFAULT_DISK_SECTOR_LEN,
            );

            // Assert that the vector data is the same between the test and truth graphs for this node.
            assert_eq!(
                &graph_data
                    [test_node_id_offset..test_node_id_offset + dim * std::mem::size_of::<f32>()],
                &truth_graph_data
                    [truth_node_id_offset..truth_node_id_offset + dim * std::mem::size_of::<f32>()]
            );

            // Assert that the neighbor count is the same between the test and truth graphs for this node.
            let test_nbr_cnt_offset = test_node_id_offset + dim * std::mem::size_of::<f32>();
            let truth_nbr_cnt_offset = truth_node_id_offset + dim * std::mem::size_of::<f32>();

            let test_nbr_count = u32::from_le_bytes([
                graph_data[test_nbr_cnt_offset],
                graph_data[test_nbr_cnt_offset + 1],
                graph_data[test_nbr_cnt_offset + 2],
                graph_data[test_nbr_cnt_offset + 3],
            ]);

            let truth_nbr_count = u32::from_le_bytes([
                truth_graph_data[truth_nbr_cnt_offset],
                truth_graph_data[truth_nbr_cnt_offset + 1],
                truth_graph_data[truth_nbr_cnt_offset + 2],
                truth_graph_data[truth_nbr_cnt_offset + 3],
            ]);

            assert_eq!(test_nbr_count, truth_nbr_count);

            // Assert the neighbors (u32) are the same between the test and truth graphs for this node.
            let test_nbr_offset = test_nbr_cnt_offset + 4;
            let truth_nbr_offset = truth_nbr_cnt_offset + 4;
            assert_eq!(
                graph_data[test_nbr_offset..test_nbr_offset + test_nbr_count as usize * 4],
                truth_graph_data[truth_nbr_offset..truth_nbr_offset + truth_nbr_count as usize * 4]
            );
        }
    }

    pub fn node_data_offset(
        node_id: usize,
        node_length: usize,
        nodes_per_block: usize,
        block_size: usize,
    ) -> usize {
        let block_id = node_id / nodes_per_block;
        let node_id_in_block = node_id % nodes_per_block;
        let offset = block_id * block_size + node_id_in_block * node_length;
        offset + block_size
    }
}

#[cfg(test)]
mod ram_estimation_tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case(None)]
    #[case(Some(Quantization::PQ {
        num_chunks: std::num::NonZeroUsize::new(15).unwrap(),
    }))]
    #[case(Some(Quantization::SQ {
        nbits: 1,
        standard_deviation: None,
    }))]
    #[case(Some(Quantization::Spherical(SphericalBits::One)))]
    fn test_estimate_build_index_ram_usage(#[case] build_quantization: Option<Quantization>) {
        let num_points = 1000;
        let dim = 128;
        let size_of_t = std::mem::size_of::<f32>() as u64;
        let graph_degree = 50;

        let single_vec_size = match build_quantization {
            None => dim * size_of_t,
            Some(Quantization::PQ { num_chunks }) => num_chunks.get() as u64,
            Some(Quantization::SQ { nbits, .. }) => {
                (nbits as u64 * dim).div_ceil(8) + std::mem::size_of::<f32>() as u64
            }
            Some(Quantization::Spherical(SphericalBits::One)) => {
                DataRef::<1>::canonical_bytes(dim as usize) as u64
            }
        };
        let mut expected_ram_usage = (num_points as f64)
            * (graph_degree as f64)
            * (std::mem::size_of::<u32>() as f64)
            * GRAPH_SLACK_FACTOR
            + (num_points * single_vec_size) as f64;
        expected_ram_usage *= OVERHEAD_FACTOR;

        let actual_ram_usage = estimate_build_index_ram_usage(
            num_points,
            dim,
            size_of_t,
            graph_degree,
            build_quantization.as_ref(),
        );

        assert_eq!(actual_ram_usage, expected_ram_usage);
    }
}
