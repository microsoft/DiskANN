/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::ptr;

use crate::data_model::GraphDataType;
use byteorder::{ByteOrder, LittleEndian};
use diskann::{ANNError, ANNResult};
use hashbrown::HashMap;

use crate::{
    data_model::GraphHeader,
    error::{ErrorKind, diskann_error},
    search::{
        provider::{
            aligned_file_reader::traits::AlignedFileReader, disk_sector_graph::DiskSectorGraph,
        },
        traits::{SubmitOutcome, VertexProvider},
    },
};

struct Offsets {
    vec_idx: usize,
    idx: usize,
}

pub struct DiskVertexProvider<Data, AlignedReaderType>
where
    Data: GraphDataType<VectorIdType = u32>,
    AlignedReaderType: AlignedFileReader,
{
    /// Centroid vertex id.
    pub centroid_vertex_id: u64,

    /// Dimensionality of each fp vector.
    dim: usize,

    /// the len of fp vector
    fp_vector_len: u64,

    // sector graph
    sector_graph: DiskSectorGraph<AlignedReaderType>,

    // Flat buffer holding the fp vectors for up to `max_batch_size` loaded nodes,
    // laid out as `max_batch_size * dim` elements.
    vector_buf: Vec<Data::VectorDataType>,

    // The cached adjacency list.
    cached_adjacency_list: Vec<Vec<Data::VectorIdType>>,

    // The cached associated data.
    cached_associated_data: Vec<Data::AssociatedDataType>,

    // A hashmap containing the loaded vertex_ids to local data offsets.
    loaded_nodes: HashMap<Data::VectorIdType, Offsets>,

    // Pipelined async slot state (PipeANN).
    free_slots: Vec<usize>,
    slot_vids: Vec<Option<Data::VectorIdType>>,
    in_flight: usize,
    completed_vid: Option<Data::VectorIdType>,
    completed_vector: Vec<Data::VectorDataType>,
    completed_adjacency_list: Vec<Data::VectorIdType>,
    completed_associated_data: Option<Data::AssociatedDataType>,

    /// The size of the data associated with each vertex.
    associated_data_size: usize,

    // The length of a node.
    node_len: u64,

    // No of IO operations performed via this provider.
    io_operations: u32,

    // Max nodes that can be loaded in a single batch.
    max_batch_size: usize,
}

impl<Data, AlignedReaderType> Drop for DiskVertexProvider<Data, AlignedReaderType>
where
    Data: GraphDataType<VectorIdType = u32>,
    AlignedReaderType: AlignedFileReader,
{
    fn drop(&mut self) {
        // Guarantee no OS asynchronous read remains in flight against `self.sector_graph`'s
        // aligned buffers before they are freed.
        let _ = self.drain_pipeline();
    }
}

impl<Data, AlignedReaderType> VertexProvider<Data> for DiskVertexProvider<Data, AlignedReaderType>
where
    Data: GraphDataType<VectorIdType = u32>,
    AlignedReaderType: AlignedFileReader,
{
    fn get_vector(
        &self,
        vertex_id: &Data::VectorIdType,
    ) -> ANNResult<&[<Data as GraphDataType>::VectorDataType]> {
        if self.completed_vid == Some(*vertex_id) {
            return Ok(&self.completed_vector);
        }
        match self.loaded_nodes.get(vertex_id) {
            Some(local_offset) => Ok(&self.vector_buf
                [local_offset.idx * self.dim..(local_offset.idx * self.dim) + self.dim]),
            None => Err(diskann_error!(
                ErrorKind::IndexError,
                "vertex id {vertex_id} is out-of-bounds",
            )),
        }
    }

    fn get_adjacency_list(
        &self,
        vertex_id: &Data::VectorIdType,
    ) -> ANNResult<&[Data::VectorIdType]> {
        if self.completed_vid == Some(*vertex_id) {
            return Ok(&self.completed_adjacency_list);
        }
        match self.loaded_nodes.get(vertex_id) {
            Some(local_offset) => Ok(&self.cached_adjacency_list[local_offset.vec_idx]),
            None => Err(diskann_error!(
                ErrorKind::IndexError,
                "adjacency list id {vertex_id} is out-of-bounds",
            )),
        }
    }

    fn get_associated_data(
        &self,
        vertex_id: &Data::VectorIdType,
    ) -> ANNResult<&Data::AssociatedDataType> {
        if self.completed_vid == Some(*vertex_id)
            && let Some(ref assoc) = self.completed_associated_data
        {
            return Ok(assoc);
        }
        match self.loaded_nodes.get(vertex_id) {
            Some(local_offset) => Ok(&self.cached_associated_data[local_offset.vec_idx]),
            None => Err(diskann_error!(
                ErrorKind::IndexError,
                "associated data id {vertex_id} is out-of-bounds",
            )),
        }
    }

    fn load_vertices(&mut self, vertex_ids: &[Data::VectorIdType]) -> ANNResult<()> {
        self.drain_pipeline()?;
        self.clear_before_next_read();
        self.fetch_nodes(vertex_ids)?;
        self.io_operations += vertex_ids.len() as u32;
        Ok(())
    }

    fn process_loaded_node(
        &mut self,
        vertex_id: &Data::VectorIdType,
        idx: usize,
    ) -> Result<(), ANNError> {
        let node_buf = self.sector_graph.node_disk_buf(idx, *vertex_id);
        let (adjacency_list, associated_data) = Self::decode_node_buf(
            *vertex_id,
            node_buf,
            self.dim,
            self.fp_vector_len,
            self.node_len,
            self.associated_data_size,
            &mut self.vector_buf[idx * self.dim..(idx + 1) * self.dim],
        )?;
        self.cached_adjacency_list.push(adjacency_list);
        self.cached_associated_data.push(associated_data);

        // due to async nature i/o operation finished: vec_idx is different from request issue index: idx
        let vec_idx = self.loaded_nodes.len();
        self.loaded_nodes
            .insert(*vertex_id, Offsets { vec_idx, idx });

        Ok(())
    }

    fn io_operations(&self) -> u32 {
        self.io_operations
    }

    fn clear(&mut self) {
        let _ = self.drain_pipeline();
        self.clear_before_next_read();
        self.io_operations = 0;
    }

    fn vertices_loaded_count(&self) -> u32 {
        self.io_operations
    }

    fn prepare_pipeline(&mut self, max_in_flight: usize) -> ANNResult<()> {
        if max_in_flight == 0 {
            return Err(diskann_error!(
                ErrorKind::IndexError,
                "pipeline max_in_flight must be greater than zero",
            ));
        }
        self.drain_pipeline()?;
        self.clear_before_next_read();
        self.reconfigure(max_in_flight)?;
        self.free_slots.clear();
        self.free_slots.extend((0..max_in_flight).rev());
        self.slot_vids.clear();
        self.slot_vids.resize(max_in_flight, None);
        self.in_flight = 0;
        self.completed_vid = None;
        Ok(())
    }

    fn submit_vertex(
        &mut self,
        vertex_id: Data::VectorIdType,
    ) -> ANNResult<SubmitOutcome<Data::VectorIdType>> {
        let slot = self.free_slots.pop().ok_or_else(|| {
            diskann_error!(
                ErrorKind::IndexError,
                "no free I/O pipeline slots available (in_flight={})",
                self.in_flight,
            )
        })?;
        let sector_id = self.sector_graph.node_sector_index(vertex_id);
        // SAFETY: `slot` was popped from `free_slots` so it is not in flight; `prepare_pipeline`
        // pre-sized `sector_graph` so it will not be reconfigured while `in_flight > 0`; and
        // `Drop` drains all in-flight reads before freeing `sector_graph`.
        if let Err(err) = unsafe { self.sector_graph.submit_sector(slot, sector_id) } {
            self.free_slots.push(slot);
            return Err(err);
        }
        self.slot_vids[slot] = Some(vertex_id);
        self.in_flight += 1;
        self.io_operations += 1;
        Ok(SubmitOutcome::Pending)
    }

    fn flush_pipeline(&mut self) -> ANNResult<()> {
        self.sector_graph.flush_submissions()
    }

    fn wait_next_vertex(&mut self) -> ANNResult<Data::VectorIdType> {
        if self.in_flight == 0 {
            return Err(diskann_error!(
                ErrorKind::IndexError,
                "wait_next_vertex called with no in-flight reads",
            ));
        }
        let slot = self.sector_graph.wait_any_sector()?;
        self.in_flight -= 1;
        let vertex_id = self
            .slot_vids
            .get_mut(slot)
            .and_then(Option::take)
            .ok_or_else(|| {
                diskann_error!(
                    ErrorKind::IndexError,
                    "completed pipeline slot {slot} had no associated vertex id",
                )
            })?;

        // Decode into dedicated `completed_*` buffers before recycling `slot` so the slot is
        // immediately safe to reuse for the next `submit_vertex` call.
        let decode_result = {
            let node_buf = self.sector_graph.node_disk_buf(slot, vertex_id);
            Self::decode_node_buf(
                vertex_id,
                node_buf,
                self.dim,
                self.fp_vector_len,
                self.node_len,
                self.associated_data_size,
                &mut self.completed_vector,
            )
        };
        self.free_slots.push(slot);

        let (adjacency_list, associated_data) = decode_result?;
        self.completed_adjacency_list = adjacency_list;
        self.completed_associated_data = Some(associated_data);
        self.completed_vid = Some(vertex_id);
        Ok(vertex_id)
    }

    fn drain_pipeline(&mut self) -> ANNResult<()> {
        let mut first_err: Option<ANNError> = None;
        while self.in_flight > 0 {
            match self.sector_graph.wait_any_sector() {
                Ok(slot) => {
                    self.in_flight -= 1;
                    if let Some(entry) = self.slot_vids.get_mut(slot) {
                        *entry = None;
                    }
                    self.free_slots.push(slot);
                }
                Err(err) => {
                    self.in_flight = 0;
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                    break;
                }
            }
        }
        self.completed_vid = None;
        if let Some(err) = first_err {
            Err(err)
        } else {
            Ok(())
        }
    }

    fn in_flight_count(&self) -> usize {
        self.in_flight
    }
}

impl<Data, AlignedReaderType> DiskVertexProvider<Data, AlignedReaderType>
where
    Data: GraphDataType<VectorIdType = u32>,
    AlignedReaderType: AlignedFileReader,
{
    /// Create DiskGraph instance.
    pub fn new(
        header: &GraphHeader,
        max_batch_size: usize,
        sector_reader: AlignedReaderType,
    ) -> ANNResult<Self> {
        let metadata = header.metadata();
        let dim = metadata.dims;
        Ok(Self {
            centroid_vertex_id: metadata.medoid,
            dim,
            fp_vector_len: (dim * std::mem::size_of::<Data::VectorDataType>()) as u64,
            sector_graph: DiskSectorGraph::new(sector_reader, header, max_batch_size)?,

            vector_buf: vec![Data::VectorDataType::default(); max_batch_size * dim],
            cached_adjacency_list: Vec::with_capacity(max_batch_size),
            cached_associated_data: Vec::with_capacity(max_batch_size),
            loaded_nodes: HashMap::with_capacity(max_batch_size),
            free_slots: Vec::new(),
            slot_vids: Vec::new(),
            in_flight: 0,
            completed_vid: None,
            completed_vector: vec![Data::VectorDataType::default(); dim],
            completed_adjacency_list: Vec::new(),
            completed_associated_data: None,
            associated_data_size: metadata.associated_data_length,
            node_len: metadata.node_len,
            io_operations: 0,
            max_batch_size,
        })
    }

    fn decode_node_buf(
        vertex_id: Data::VectorIdType,
        node_buf: &[u8],
        dim: usize,
        fp_vector_len: u64,
        node_len: u64,
        associated_data_size: usize,
        dst_vector: &mut [Data::VectorDataType],
    ) -> Result<(Vec<Data::VectorIdType>, Data::AssociatedDataType), ANNError> {
        let fp_vector_buf = &node_buf[..fp_vector_len as usize];

        debug_assert_eq!(dst_vector.len(), dim);
        // SAFETY: `fp_vector_buf` has exact byte length `dim * size_of::<VectorDataType>()`,
        // `dst_vector` has length `dim`, and `node_buf` cannot alias `dst_vector`.
        unsafe {
            ptr::copy_nonoverlapping(
                fp_vector_buf.as_ptr(),
                dst_vector.as_mut_ptr() as *mut u8,
                fp_vector_buf.len(),
            );
        }

        let neighbor_and_data_buf = &node_buf[fp_vector_len as usize..];
        let num_neighbors = LittleEndian::read_u32(&neighbor_and_data_buf[0..4]) as usize;
        let adjacency_list = match neighbor_and_data_buf.get(4..4 + num_neighbors * 4) {
            Some(buf) => {
                let mut adjacency_list = vec![Default::default(); num_neighbors];

                // `copy_from_slice` cannot panic: we sized `adjacency_list` correctly.
                bytemuck::must_cast_slice_mut::<_, u8>(&mut adjacency_list).copy_from_slice(buf);
                adjacency_list
            }
            None => {
                return Err(diskann_error!(
                    ErrorKind::SerdeError,
                    "malformed length for vertex {} \
                     - reported neighbors is {} ({} bytes) which exceeds the buffer length {}",
                    vertex_id,
                    num_neighbors,
                    4 * num_neighbors + 4,
                    neighbor_and_data_buf.len()
                ));
            }
        };

        let data_end: usize = (node_len - fp_vector_len) as usize;
        let associated_data =
            bincode::deserialize(&neighbor_and_data_buf[data_end - associated_data_size..data_end])
                .map_err(|err| {
                    diskann_error!(
                        ErrorKind::SerdeError,
                        "Error deserializing associated data from bytes: {}",
                        err,
                    )
                })?;

        Ok((adjacency_list, associated_data))
    }

    fn reconfigure(&mut self, max_batch_size: usize) -> ANNResult<()> {
        debug_assert_eq!(
            self.in_flight, 0,
            "reconfigure must not run with in-flight reads"
        );
        if max_batch_size > self.max_batch_size {
            self.clear_before_next_read();
            self.sector_graph.reconfigure(max_batch_size)?;
            self.cached_adjacency_list.reserve(max_batch_size);
            self.cached_associated_data.reserve(max_batch_size);
            self.loaded_nodes.reserve(max_batch_size);
            self.vector_buf = vec![Data::VectorDataType::default(); max_batch_size * self.dim];
            self.max_batch_size = max_batch_size;
        }
        Ok(())
    }

    /// Fetch nodes from disk index
    fn fetch_nodes(&mut self, nodes_to_fetch: &[Data::VectorIdType]) -> ANNResult<()> {
        self.reconfigure(nodes_to_fetch.len())?;
        let sectors_to_fetch: Vec<u64> = nodes_to_fetch
            .iter()
            .map(|&vertex_id| self.sector_graph.node_sector_index(vertex_id))
            .collect();

        self.sector_graph.read_graph(&sectors_to_fetch)?;

        Ok(())
    }

    /// Reset graph
    fn clear_before_next_read(&mut self) {
        self.sector_graph.reset();
        self.loaded_nodes.clear();
        self.cached_adjacency_list.clear();
        self.cached_associated_data.clear();
        self.completed_vid = None;
    }
}

#[cfg(test)]
mod disk_vertex_provider_tests {
    use std::sync::Arc;

    use crate::{data_model::GraphDataType, test_utils::GraphDataF32VectorU32Data};
    use diskann::graph::config;
    use diskann_providers::storage::{
        StorageReadProvider, StorageWriteProvider, VirtualStorageProvider,
    };
    use diskann_providers::{storage::get_disk_index_file, utils::load_metadata_from_file};
    use diskann_utils::test_data_root;
    use vfs::OverlayFS;

    use crate::{
        QuantizationType,
        build::{
            builder::build::DiskIndexBuilder,
            configuration::{DiskIndexBuildConfig, VamanaBuildConfig},
        },
        data_model::{CachingStrategy, GraphHeader},
        disk_index_build_parameter::{DISK_SECTOR_LEN, MemoryBudget, NumPQChunks},
        search::provider::aligned_file_reader::VirtualAlignedReaderFactory,
        search::{
            provider::disk_vertex_provider_factory::DiskVertexProviderFactory,
            traits::{VertexProvider, VertexProviderFactory},
        },
        storage::DiskIndexWriter,
    };

    fn generate_disk_index_with_associated_data<StorageProviderType>(
        storage_provider: &StorageProviderType,
        index_path_prefix: &str,
    ) where
        StorageProviderType: StorageReadProvider + StorageWriteProvider,
        <StorageProviderType as StorageReadProvider>::Reader: std::marker::Send,
        StorageProviderType: 'static,
    {
        let max_degree = 4;
        let l_build = 50;
        let data_path = "/disk_index_search/disk_index_siftsmall_learn_256pts_data.fbin";
        let associated_data_path = "/sift/siftsmall_learn_256pts_u32_associated_data.fbin";

        let metadata = load_metadata_from_file(storage_provider, data_path).unwrap();

        let memory_budget = MemoryBudget::try_from_gb(1.0).unwrap();
        let num_pq_chunks = NumPQChunks::new_with(128, metadata.ndims()).unwrap();

        let config = config::Builder::new_with(
            max_degree,
            config::MaxDegree::default_slack(),
            l_build,
            diskann_vector::distance::Metric::L2.into(),
            |b| {
                b.saturate_after_prune(true);
            },
        )
        .build()
        .unwrap();

        let config = DiskIndexBuildConfig::new(
            diskann_vector::distance::Metric::L2,
            1,
            num_pq_chunks,
            VamanaBuildConfig {
                graph: config,
                memory_budget,
                build_quantization: QuantizationType::FP,
                prefetch_lookahead: None,
            },
        );
        let disk_index_writer = DiskIndexWriter::new(
            data_path.to_string(),
            index_path_prefix.to_string(),
            Some(associated_data_path.to_string()),
            DISK_SECTOR_LEN,
        )
        .unwrap();

        let mut disk_index: DiskIndexBuilder<GraphDataF32VectorU32Data, StorageProviderType> =
            DiskIndexBuilder::<GraphDataF32VectorU32Data, StorageProviderType>::new(
                storage_provider,
                config,
                disk_index_writer,
            );

        let mem_index_file_path = format!("{}_mem.index.data", index_path_prefix);
        let mem_index_associated_data_path =
            format!("{}_mem.index.associated_data", index_path_prefix);

        if storage_provider.exists(&mem_index_file_path) {
            storage_provider
                .delete(&mem_index_file_path)
                .expect("Failed to delete mem index file");
        }

        if storage_provider.exists(&mem_index_associated_data_path) {
            storage_provider
                .delete(&mem_index_associated_data_path)
                .expect("Failed to delete mem index associated data file");
        }

        disk_index.build().unwrap();

        // Assert that all data was kept in memory and no files were written to the disk.
        assert!(!storage_provider.exists(&mem_index_file_path));
        assert!(!storage_provider.exists(&mem_index_associated_data_path));

        storage_provider
            .delete(&format!("{}_pq_pivots.bin", index_path_prefix))
            .expect("Failed to delete file");
        storage_provider
            .delete(&format!("{}_pq_compressed.bin", index_path_prefix))
            .expect("Failed to delete file");
    }

    #[test]
    fn test_disk_index_with_associated_data() {
        let storage_provider = Arc::new(VirtualStorageProvider::new_overlay(test_data_root()));
        let index_path_prefix = "/disk_index_search/disk_index_sift_learn_R4_L50_A1.2_test_disk_index_with_associated_data";
        generate_disk_index_with_associated_data(storage_provider.as_ref(), index_path_prefix);

        // These extra braces are important for passing this test on windows as without them the bellow remove file function call will fail.
        {
            let vertex_provider_factory = DiskVertexProviderFactory::new(
                VirtualAlignedReaderFactory::new(
                    get_disk_index_file(index_path_prefix).to_string(),
                    storage_provider.clone(),
                ),
                CachingStrategy::None,
            )
            .unwrap();
            let (mut vertex_provider, header) =
                create_disk_provider::<GraphDataF32VectorU32Data>(&vertex_provider_factory);

            let nodes = (0..256).map(|i| i as u32).collect::<Vec<u32>>();
            VertexProvider::load_vertices(&mut vertex_provider, nodes.as_slice()).unwrap();

            for (idx, vertex_id) in nodes.iter().enumerate() {
                VertexProvider::process_loaded_node(&mut vertex_provider, vertex_id, idx).unwrap();
            }

            for vertex_id in 0..header.metadata().num_pts {
                let test_vertex_id = vertex_id as u32;
                let associated_data =
                    VertexProvider::get_associated_data(&vertex_provider, &test_vertex_id).unwrap();
                assert_eq!(
                    test_vertex_id,
                    { *associated_data },
                    "vertex_id: {}, associated_data {}",
                    vertex_id,
                    { *associated_data }
                );
            }

            assert_eq!(vertex_provider.io_operations(), 256);
            assert_eq!(vertex_provider.vertices_loaded_count(), 256);
        }

        storage_provider
            .delete(&get_disk_index_file(index_path_prefix))
            .expect("Failed to delete file");
    }

    // Test is broken until proper 64-bit support is implemented.
    //
    // #[test]
    // fn test_disk_index_with_associated_data_u64_vertex_id() {
    //     let storage_provider = VirtualStorageProvider::new_overlay();
    //     let index_path_prefix = "/tests/data/disk_index_search/disk_index_sift_learn_R4_L50_A1.2_test_disk_index_with_associated_data_u64_vid";
    //     generate_disk_index_with_associated_data(storage_provider, index_path_prefix);
    //     {
    //         let reader =
    //             crate::model::build_aligned_file_reader(&get_disk_index_file(index_path_prefix))
    //                 .unwrap();
    //         let (mut vertex_provider, header) = create_disk_provider_factory::<
    //             GraphDataF32WithU64IdVectorU32Data,
    //             AlignedFileReaderType,
    //         >(index_path_prefix, &reader);

    //         let nodes = (0..256).map(|i| i as u64).collect::<Vec<u64>>();
    //         let _ = VertexProvider::load_vertices(&mut vertex_provider, nodes.as_slice());

    //         for (idx, vertex_id) in nodes.iter().enumerate() {
    //             VertexProvider::process_loaded_node(&mut vertex_provider, vertex_id, idx).unwrap();
    //         }

    //         for vertex_id in 0..header.metadata().num_pts {
    //             let test_vertex_id = vertex_id;
    //             let associated_data =
    //                 VertexProvider::get_associated_data(&vertex_provider, &test_vertex_id).unwrap();
    //             assert_eq!(
    //                 test_vertex_id, *associated_data as u64,
    //                 "vertex_id: {}, associated_data {}",
    //                 vertex_id, *associated_data as u64
    //             );
    //         }
    //     }

    //     storage_provider.delete(&get_disk_index_file(index_path_prefix)).expect("Failed to delete file");
    // }

    fn create_disk_provider<Data: GraphDataType<VectorIdType = u32>>(
        vertex_provider_factory: &DiskVertexProviderFactory<Data, VirtualAlignedReaderFactory<OverlayFS>>,
    ) -> (
        <DiskVertexProviderFactory<Data, VirtualAlignedReaderFactory<OverlayFS>> as VertexProviderFactory<
            Data,
        >>::VertexProviderType,
        GraphHeader,
    ){
        let header = vertex_provider_factory.get_header().unwrap();

        let vertex_provider = vertex_provider_factory
            .create_vertex_provider(256, &header)
            .unwrap();

        (vertex_provider, header)
    }
}
