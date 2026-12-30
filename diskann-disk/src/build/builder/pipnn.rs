/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! PiPNN graph step of the disk index build.
//!
//! PiPNN replaces the Vamana graph step and writes the same intermediate
//! in-memory index file, so the PQ and disk layout steps of the disk build do
//! not change.

use diskann::{
    ANNResult,
    graph::{AdjacencyList, pipnn},
    utils::VectorRepr,
};
use diskann_providers::{
    common::MinMaxElement,
    storage::{StorageReadProvider, StorageWriteProvider},
    utils::RayonThreadPoolRef,
};
use diskann_quantization::{
    bits::{BitSlice, Representation, Unsigned},
    distances::InnerProduct,
    minmax::{
        DataRef, MinMaxCompensation, MinMaxCosine, MinMaxCosineNormalized, MinMaxIP,
        MinMaxL2Squared,
    },
};
use diskann_utils::{
    io::read_bin,
    views::rowmajor::{self, Matrix, MatrixMut},
};
use diskann_vector::{PureDistanceFunction, distance::Metric};

use super::inmem_builder;
use crate::error::{ErrorKind, diskann_error};
#[cfg(feature = "pipnn-quantized")]
use {super::build::DiskIndexBuilder, crate::data_model::GraphDataType};

/// Element types supported by the disk PiPNN builder.
///
/// Plain scalar types (`f32`, [`half::f16`], `u8`, `i8`) build through
/// [`pipnn::Rows`]; [`MinMaxElement`] builds through a pre-validated
/// [`pipnn::Dataset`].
pub trait PipnnBuildElement: VectorRepr {
    /// Build the PiPNN graph for the rows in `data`.
    fn build_graph(
        data: rowmajor::Ref<'_, Self>,
        metric: Metric,
        config: &pipnn::Config,
    ) -> ANNResult<Vec<AdjacencyList<u32>>>;
}

fn build_rows<T: pipnn::Element>(
    data: rowmajor::Ref<'_, T>,
    metric: Metric,
    config: &pipnn::Config,
) -> ANNResult<Vec<AdjacencyList<u32>>> {
    pipnn::build_graph(&pipnn::Rows::new(data, metric), config)
}

impl PipnnBuildElement for f32 {
    fn build_graph(
        data: rowmajor::Ref<'_, Self>,
        metric: Metric,
        config: &pipnn::Config,
    ) -> ANNResult<Vec<AdjacencyList<u32>>> {
        build_rows(data, metric, config)
    }
}

impl PipnnBuildElement for half::f16 {
    fn build_graph(
        data: rowmajor::Ref<'_, Self>,
        metric: Metric,
        config: &pipnn::Config,
    ) -> ANNResult<Vec<AdjacencyList<u32>>> {
        build_rows(data, metric, config)
    }
}

impl PipnnBuildElement for u8 {
    fn build_graph(
        data: rowmajor::Ref<'_, Self>,
        metric: Metric,
        config: &pipnn::Config,
    ) -> ANNResult<Vec<AdjacencyList<u32>>> {
        build_rows(data, metric, config)
    }
}

impl PipnnBuildElement for i8 {
    fn build_graph(
        data: rowmajor::Ref<'_, Self>,
        metric: Metric,
        config: &pipnn::Config,
    ) -> ANNResult<Vec<AdjacencyList<u32>>> {
        build_rows(data, metric, config)
    }
}

impl<const NBITS: usize> PipnnBuildElement for MinMaxElement<NBITS>
where
    Self: VectorRepr,
    Unsigned: Representation<NBITS>,
    InnerProduct: for<'a, 'b> PureDistanceFunction<
            BitSlice<'a, NBITS, Unsigned>,
            BitSlice<'b, NBITS, Unsigned>,
            diskann_quantization::distances::MathematicalResult<u32>,
        >,
{
    fn build_graph(
        data: rowmajor::Ref<'_, Self>,
        metric: Metric,
        config: &pipnn::Config,
    ) -> ANNResult<Vec<AdjacencyList<u32>>> {
        let dataset = MinMaxDataset::new(data, metric)?;
        pipnn::build_graph(&dataset, config)
    }
}

/// Pre-validated view of MinMax quantized rows implementing [`pipnn::Dataset`].
///
/// Construction validates every row's embedded [`MinMaxCompensation`] header
/// and checks that all rows share one full dimension and canonical byte length,
/// keeping fallible MinMax metadata decoding out of [`pipnn::Element`].
#[derive(Debug)]
struct MinMaxDataset<'a, const NBITS: usize> {
    data: rowmajor::Ref<'a, MinMaxElement<NBITS>>,
    dimensions: usize,
    canonical_bytes: usize,
    metric: Metric,
}

impl<'a, const NBITS: usize> MinMaxDataset<'a, NBITS>
where
    Unsigned: Representation<NBITS>,
{
    fn new(data: rowmajor::Ref<'a, MinMaxElement<NBITS>>, metric: Metric) -> ANNResult<Self> {
        let (dimensions, canonical_bytes) = match data.get_row(0) {
            None => (0, 0),
            Some(first_row) => {
                let first_bytes: &[u8] = bytemuck::must_cast_slice(first_row);
                let dimensions =
                    MinMaxCompensation::read_dimension(first_bytes).map_err(|err| {
                        diskann_error!(
                            ErrorKind::IndexError,
                            "invalid MinMax metadata at row 0: {err}"
                        )
                    })?;
                let canonical_bytes = dimensions
                    .checked_mul(NBITS)
                    .map(|bits| bits.div_ceil(8))
                    .and_then(|bytes| bytes.checked_add(size_of::<MinMaxCompensation>()))
                    .ok_or_else(|| {
                        diskann_error!(
                            ErrorKind::IndexError,
                            "MinMax dimension {dimensions} overflows canonical byte size"
                        )
                    })?;
                if data.ncols() < canonical_bytes {
                    return Err(diskann_error!(
                        ErrorKind::IndexError,
                        "MinMax row width {} is smaller than canonical size {} for dimension {}",
                        data.ncols(),
                        canonical_bytes,
                        dimensions
                    ));
                }
                DataRef::<NBITS>::from_canonical_front(&first_bytes[..canonical_bytes], dimensions)
                    .map_err(|err| {
                        diskann_error!(ErrorKind::IndexError, "non-canonical MinMax row 0: {err}")
                    })?;

                for (row_idx, row) in data.rows().enumerate().skip(1) {
                    let row_bytes: &[u8] = bytemuck::must_cast_slice(row);
                    let row_dim = MinMaxCompensation::read_dimension(row_bytes).map_err(|err| {
                        diskann_error!(
                            ErrorKind::IndexError,
                            "invalid MinMax metadata at row {row_idx}: {err}"
                        )
                    })?;
                    if row_dim != dimensions {
                        return Err(diskann_error!(
                            ErrorKind::IndexError,
                            "MinMax row {row_idx} declares dimension {row_dim}, expected {dimensions}"
                        ));
                    }
                }
                (dimensions, canonical_bytes)
            }
        };

        Ok(Self {
            data,
            dimensions,
            canonical_bytes,
            metric,
        })
    }

    #[inline]
    fn row(&self, id: u32) -> DataRef<'_, NBITS> {
        let bytes: &[u8] = bytemuck::must_cast_slice(self.data.row(id as usize));
        DataRef::<'_, NBITS>::from_canonical_front(&bytes[..self.canonical_bytes], self.dimensions)
            .expect("MinMaxDataset::new validated every row's canonical length")
    }
}

impl<const NBITS: usize> pipnn::Dataset for MinMaxDataset<'_, NBITS>
where
    Unsigned: Representation<NBITS>,
    InnerProduct: for<'x, 'y> PureDistanceFunction<
            BitSlice<'x, NBITS, Unsigned>,
            BitSlice<'y, NBITS, Unsigned>,
            diskann_quantization::distances::MathematicalResult<u32>,
        >,
{
    fn nrows(&self) -> usize {
        self.data.nrows()
    }

    fn dimensions(&self) -> usize {
        self.dimensions
    }

    fn metric(&self) -> Metric {
        self.metric
    }

    fn gather(&self, ids: &[u32], mut output: rowmajor::Mut<'_, f32>) -> ANNResult<()> {
        assert_eq!(ids.len(), output.nrows());
        assert_eq!(output.ncols(), self.dimensions);
        for (&id, destination) in ids.iter().zip(output.rows_mut()) {
            self.row(id).decompress_into(destination).map_err(|err| {
                diskann_error!(ErrorKind::IndexError, "MinMax decompression failed: {err}")
            })?;
        }
        Ok(())
    }

    fn distance(&self, source: u32, target: u32) -> f32 {
        let (x, y) = (self.row(source), self.row(target));
        match self.metric {
            Metric::Cosine => MinMaxCosine::evaluate(x, y),
            Metric::InnerProduct => MinMaxIP::evaluate(x, y),
            Metric::L2 => MinMaxL2Squared::evaluate(x, y),
            Metric::CosineNormalized => MinMaxCosineNormalized::evaluate(x, y),
        }
        .expect("MinMaxDataset::new validated uniform row dimensions")
    }
}

#[cfg(feature = "pipnn-quantized")]
impl<Data, StorageProvider> DiskIndexBuilder<'_, Data, StorageProvider, pipnn::Config>
where
    Data: GraphDataType<VectorIdType = u32, VectorDataType: PipnnBuildElement>,
    StorageProvider: StorageReadProvider<Reader: Send> + StorageWriteProvider + 'static,
{
    /// Builds a disk index with quantized PiPNN ranking over scalar input.
    ///
    /// The builder calls `prepare` once on its Rayon pool. Pass
    /// `pipnn::QuantizedRows::encode_minmax::<4>` or
    /// `|src| pipnn::QuantizedRows::encode_spherical::<4>(src, 42)` to encode
    /// the source. Use `move |_| Ok(rows)` for existing rows. The codes can
    /// borrow caller-owned storage, but not the temporary source.
    ///
    /// Row ID `i` is the zero-based position in the input file. Quantized row
    /// `i` must encode that same point. The builder checks the row count, input
    /// dimension, and metric, but cannot detect a permutation of the rows.
    /// Search-PQ, the start ID, and disk vectors use the original input.
    /// The builder releases the scalar buffer before partitioning.
    ///
    /// # Errors
    /// Returns preparation, row validation, graph, compression, or storage errors.
    /// The search-PQ files may already exist when preparation fails.
    pub fn build_quantized<'q>(
        &mut self,
        prepare: impl FnOnce(&dyn pipnn::Dataset) -> ANNResult<pipnn::QuantizedRows<'q>> + Send,
    ) -> ANNResult<()>
    where
        Data::VectorDataType: pipnn::Element,
    {
        self.build_pipnn_with(|data, metric, config| {
            let source = pipnn::Rows::new(data.as_view(), metric);
            let rows = prepare(&source)?;
            rows.validate_source(&source)?;
            // The prepared rows cannot borrow this temporary matrix.
            // Release it before the graph workspaces are allocated.
            drop(data);
            pipnn::build_graph(&rows, config)
        })
    }

    /// Builds a disk index by ranking the MinMax codes already in the input.
    ///
    /// Each `MinMaxElement<B>` row must start with a canonical MinMax record
    /// for the same full dimension. Row IDs are zero-based file positions.
    /// PiPNN ranks the stored codes without decoding or requantizing them.
    /// Search-PQ, medoid selection, and the disk layout use the original input.
    ///
    /// # Errors
    /// Returns errors from MinMax validation, graph construction, compression,
    /// or storage.
    pub fn build_minmax<const B: usize>(&mut self) -> ANNResult<()>
    where
        Data: GraphDataType<VectorDataType = MinMaxElement<B>>,
    {
        self.build_pipnn_with(|data, metric, config| {
            // MinMaxElement wraps one byte. Preserve the file stride so padding
            // after a canonical record cannot shift the next row's header.
            let records = rowmajor::Ref::try_from_data(
                bytemuck::must_cast_slice(data.as_slice()),
                data.nrows(),
                data.ncols(),
            )?;
            let rows = pipnn::QuantizedRows::from_minmax::<B>(records, metric)?;
            pipnn::build_graph(&rows, config)
        })
    }
}

/// Build the PiPNN graph of the dataset at `data_path` and write it to
/// `save_path` as an in-memory index file.
///
/// The caller's `start_id` is recorded in the graph header.
pub(super) fn build_inmem_index<T, StorageProvider>(
    start_id: u32,
    data_path: &str,
    save_path: &str,
    storage_provider: &StorageProvider,
    pool: RayonThreadPoolRef<'_>,
    build_graph: impl FnOnce(rowmajor::Owned<T>) -> ANNResult<Vec<AdjacencyList<u32>>> + Send,
) -> ANNResult<()>
where
    T: PipnnBuildElement,
    StorageProvider: StorageReadProvider + StorageWriteProvider,
{
    let data = read_bin::<T>(&mut storage_provider.open_reader(data_path)?)?;
    // The graph step owns the input so it can release it after encoding.
    // Join the preparation and ranking jobs before opening the graph writer.
    let graph = pool.install(|| build_graph(data))?;
    let writer = storage_provider.create_for_write(save_path)?;
    inmem_builder::write_graph(graph.iter().map(|row| Ok(&**row)), writer, start_id)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use diskann::graph::pipnn::Dataset;
    use diskann_providers::{storage::VirtualStorageProvider, utils::create_thread_pool};
    use diskann_quantization::{
        CompressInto,
        algorithms::{Transform, transforms::NullTransform},
        minmax::{DataMutRef, MinMaxQuantizer},
        num::Positive,
    };
    use diskann_utils::{ReborrowMut, io::write_bin, views::rowmajor};
    use diskann_vector::{DistanceFunction, distance::Metric};
    use vfs::MemoryFS;

    use super::*;

    const DATA: &str = "/data.fbin";
    const GRAPH: &str = "/graph";
    const DEGREE: usize = 32;
    const SEED: u64 = 42;

    fn pipnn_config() -> pipnn::Config {
        pipnn::Config::builder(NonZeroUsize::new(DEGREE).unwrap())
            .seed(SEED)
            .build()
            .unwrap()
    }

    fn storage_with_data(points: usize, dimensions: usize) -> VirtualStorageProvider<MemoryFS> {
        let storage = VirtualStorageProvider::new_memory();
        let data: Vec<f32> = (0..points * dimensions)
            .map(|index| ((index * 17) % 251) as f32)
            .collect();
        write_bin(
            rowmajor::Ref::try_from_data(data.as_slice(), points, dimensions).unwrap(),
            &mut storage.create_for_write(DATA).unwrap(),
        )
        .unwrap();
        storage
    }

    fn build(storage: &VirtualStorageProvider<MemoryFS>, start_id: u32) -> ANNResult<()> {
        let pool = create_thread_pool(1)?;
        build_inmem_index::<f32, _>(start_id, DATA, GRAPH, storage, pool.as_ref(), |data| {
            f32::build_graph(data.as_view(), Metric::L2, &pipnn_config())
        })
    }

    fn compress_minmax_rows<const NBITS: usize>(
        rows: &[Vec<f32>],
    ) -> (Vec<MinMaxElement<NBITS>>, usize)
    where
        Unsigned: Representation<NBITS>,
    {
        let dim = rows[0].len();
        let transform = Transform::Null(NullTransform::new(NonZeroUsize::new(dim).unwrap()));
        let quantizer = MinMaxQuantizer::new(transform, Positive::new(1.0).unwrap());
        let row_bytes = DataRef::<NBITS>::canonical_bytes(dim);
        let mut flat = Vec::with_capacity(rows.len() * row_bytes);
        for row in rows {
            let mut bytes = vec![0_u8; row_bytes];
            let mut dst = DataMutRef::<NBITS>::from_canonical_front_mut(&mut bytes, dim).unwrap();
            quantizer
                .compress_into(row.as_slice(), dst.reborrow_mut())
                .unwrap();
            flat.extend_from_slice(MinMaxElement::<NBITS>::from_bytes(&bytes));
        }
        (flat, row_bytes)
    }

    #[test]
    fn build_writes_the_graph_in_the_inmem_index_format() {
        let (points, dimensions) = (256, 8);
        let storage = storage_with_data(points, dimensions);

        let start_id = 17;
        build(&storage, start_id).unwrap();

        let mut file = Vec::new();
        std::io::Read::read_to_end(&mut storage.open_reader(GRAPH).unwrap(), &mut file).unwrap();
        let word = |index: usize| u32::from_le_bytes(file[4 * index..][..4].try_into().unwrap());

        assert_eq!(
            u64::from_le_bytes(file[..8].try_into().unwrap()),
            file.len() as u64
        );
        let header_max_degree = word(2) as usize;
        assert_eq!(word(3), start_id);
        assert_eq!(u64::from_le_bytes(file[16..24].try_into().unwrap()), 0);
        // Each row is its length and then its neighbor IDs.
        let mut index = 6;
        let mut observed_max_degree = 0;
        for _ in 0..points {
            let len = word(index) as usize;
            assert!(len <= DEGREE);
            observed_max_degree = observed_max_degree.max(len);
            assert!(
                (index + 1..index + 1 + len).all(|neighbor| (word(neighbor) as usize) < points)
            );
            index += 1 + len;
        }
        assert!(observed_max_degree > 0);
        assert_eq!(header_max_degree, observed_max_degree);
        assert_eq!(4 * index, file.len());
    }

    #[cfg(feature = "pipnn-quantized")]
    mod quantized_build_tests {
        use std::io::Read;

        use byteorder::{LittleEndian, ReadBytesExt};
        use diskann_providers::{
            storage::{get_compressed_pq_file, get_disk_index_file, get_mem_index_file},
            utils::find_medoid_from_file,
        };

        use super::*;
        use crate::{
            build::{
                builder::core::disk_index_builder_tests::node_data_offset,
                configuration::{DiskIndexBuildConfig, NumPQChunks},
            },
            data_model::{AdHoc, GraphHeader},
            storage::DiskIndexWriter,
        };

        // Give search-PQ one training point per centroid. A single leaf keeps
        // the graph comparison independent of parallel partition ordering.
        const POINTS: usize = 256;
        const DIM: usize = 8;
        const CHUNKS: usize = 2;
        type Storage = VirtualStorageProvider<MemoryFS>;

        fn builder<T: VectorRepr>(
            storage: &Storage,
            graph: pipnn::Config,
        ) -> ANNResult<DiskIndexBuilder<'_, AdHoc<T>, Storage, pipnn::Config>> {
            let config = DiskIndexBuildConfig::new(
                Metric::L2,
                1,
                NumPQChunks::new_with(CHUNKS, DIM)?,
                graph,
            )
            .with_seed(SEED);
            let writer = DiskIndexWriter::new(DATA.into(), GRAPH.into(), None, 4096)?;
            Ok(DiskIndexBuilder::new(storage, config, writer))
        }

        fn assert_disk_graph<T: VectorRepr>(
            storage: &Storage,
            expected: &[AdjacencyList<u32>],
        ) -> ANNResult<()> {
            let input = read_bin::<T>(&mut storage.open_reader(DATA)?)?;
            let pq = read_bin::<u8>(&mut storage.open_reader(&get_compressed_pq_file(GRAPH))?)?;
            assert_eq!((pq.nrows(), pq.ncols()), (POINTS, CHUNKS));
            assert!(!storage.exists(&get_mem_index_file(GRAPH)));

            let mut disk = Vec::new();
            storage
                .open_reader(&get_disk_index_file(GRAPH))?
                .read_to_end(&mut disk)?;
            let header = GraphHeader::try_from(&disk[8..])?;
            let meta = header.metadata();
            let (_, medoid) = find_medoid_from_file::<T, _>(DATA, storage)?;
            assert_eq!(meta.medoid, medoid as u64);
            assert_eq!(meta.dims, input.ncols());
            assert_eq!(meta.num_pts as usize, POINTS);
            assert_eq!(expected.len(), POINTS);

            // Each record must pair the original vector with the neighbor IDs
            // from a direct quantized graph build in the same row order.
            for (id, row) in expected.iter().enumerate() {
                let offset = node_data_offset(
                    id,
                    meta.node_len as usize,
                    meta.num_nodes_per_block as usize,
                    header.block_size() as usize,
                );
                let vector = bytemuck::must_cast_slice::<T, u8>(input.row(id));
                let (stored, mut neighbors) = disk[offset..].split_at(vector.len());
                assert_eq!(stored, vector, "vector {id}");
                assert_eq!(
                    neighbors.read_u32::<LittleEndian>()? as usize,
                    row.len(),
                    "degree {id}"
                );
                for &neighbor in row.iter() {
                    assert_eq!(
                        neighbors.read_u32::<LittleEndian>()?,
                        neighbor,
                        "neighbor of {id}"
                    );
                }
            }
            Ok(())
        }

        #[test]
        fn scalar_disk_rows_keep_their_ids_and_spherical_neighbors() -> ANNResult<()> {
            let graph = pipnn_config();
            let storage = storage_with_data(POINTS, DIM);
            let input = read_bin::<f32>(&mut storage.open_reader(DATA)?)?;
            let source = pipnn::Rows::new(input.as_view(), Metric::L2);
            let expected = create_thread_pool(1)?.install(|| {
                let rows = pipnn::QuantizedRows::encode_spherical::<4>(&source, SEED)?;
                pipnn::build_graph(&rows, &graph)
            })?;

            builder::<f32>(&storage, graph)?.build_quantized(|source| {
                assert!(rayon::current_thread_index().is_some());
                assert_eq!(rayon::current_num_threads(), 1);
                pipnn::QuantizedRows::encode_spherical::<4>(source, SEED)
            })?;

            assert_disk_graph::<f32>(&storage, &expected)
        }

        #[test]
        fn minmax_disk_rows_keep_padding_but_rank_only_canonical_codes() -> ANNResult<()> {
            let graph = pipnn_config();
            let vectors: Vec<Vec<f32>> = (0..POINTS)
                .map(|row| (0..DIM).map(|col| (row + col) as f32).collect())
                .collect();
            let (codes, width) = compress_minmax_rows::<4>(&vectors);
            let input = rowmajor::Ref::try_from_data(&codes, POINTS, width)?;
            let expected = create_thread_pool(1)?.install(|| {
                let bytes =
                    rowmajor::Ref::try_from_data(bytemuck::must_cast_slice(&codes), POINTS, width)?;
                let rows = pipnn::QuantizedRows::from_minmax::<4>(bytes, Metric::L2)?;
                pipnn::build_graph(&rows, &graph)
            })?;
            let storage = Storage::new_memory();
            let mut padded = rowmajor::Owned::from_fn(POINTS, width + 4, |_| 0xa5_u8);
            for (src, dst) in input.rows().zip(padded.rows_mut()) {
                dst[..width].copy_from_slice(bytemuck::must_cast_slice(src));
            }
            write_bin(padded.as_view(), &mut storage.create_for_write(DATA)?)?;

            builder::<MinMaxElement<4>>(&storage, graph)?.build_minmax::<4>()?;

            assert_disk_graph::<MinMaxElement<4>>(&storage, &expected)
        }

        #[test]
        fn borrowed_codes_with_missing_rows_fail_before_graph_output() -> ANNResult<()> {
            let storage = storage_with_data(POINTS, DIM);
            let input = read_bin::<f32>(&mut storage.open_reader(DATA)?)?;
            let (codes, width) = compress_minmax_rows::<4>(&[input.row(0).to_vec()]);
            let bytes = rowmajor::Ref::try_from_data(bytemuck::must_cast_slice(&codes), 1, width)?;
            let rows = pipnn::QuantizedRows::from_minmax::<4>(bytes, Metric::L2)?;
            let mut supplied = false;

            let result = builder::<f32>(&storage, pipnn_config())?.build_quantized(|_| {
                supplied = true;
                Ok(rows)
            });

            assert!(supplied);
            result.unwrap_err();
            assert!(!storage.exists(&get_mem_index_file(GRAPH)));
            assert!(!storage.exists(&get_disk_index_file(GRAPH)));
            Ok(())
        }
    }

    fn verify_minmax_dataset_matches_vector_repr<const NBITS: usize>()
    where
        MinMaxElement<NBITS>: VectorRepr,
        Unsigned: Representation<NBITS>,
        InnerProduct: for<'a, 'b> PureDistanceFunction<
                BitSlice<'a, NBITS, Unsigned>,
                BitSlice<'b, NBITS, Unsigned>,
                diskann_quantization::distances::MathematicalResult<u32>,
            >,
    {
        let dim = 17;
        let vectors: Vec<Vec<f32>> = (0..6)
            .map(|r| {
                (0..dim)
                    .map(|c| ((r * 31 + c * 13) % 97) as f32 * 0.1 - 4.0)
                    .collect()
            })
            .collect();
        let (flat, ncols) = compress_minmax_rows::<NBITS>(&vectors);
        let view = rowmajor::Ref::try_from_data(&flat, vectors.len(), ncols).unwrap();

        for metric in [
            Metric::L2,
            Metric::InnerProduct,
            Metric::Cosine,
            Metric::CosineNormalized,
        ] {
            let dataset = MinMaxDataset::new(view, metric).unwrap();
            assert_eq!(dataset.nrows(), vectors.len());
            assert_eq!(dataset.dimensions(), dim);
            assert_eq!(dataset.metric(), metric);

            let ids = [4_u32, 1, 5, 0];
            let mut gathered = rowmajor::Owned::from_fn(ids.len(), dim, |_| 0.0_f32);
            dataset.gather(&ids, gathered.as_view_mut()).unwrap();
            for (slot, &id) in ids.iter().enumerate() {
                let mut expected = vec![0.0_f32; dim];
                MinMaxElement::<NBITS>::as_f32_into(view.row(id as usize), &mut expected).unwrap();
                assert_eq!(gathered.row(slot), expected.as_slice());
            }

            let reference = MinMaxElement::<NBITS>::distance(metric, None);
            for i in 0..vectors.len() {
                for j in 0..vectors.len() {
                    let actual = dataset.distance(i as u32, j as u32);
                    let expected = reference.evaluate_similarity(view.row(i), view.row(j));
                    assert_eq!(actual.to_bits(), expected.to_bits());
                }
            }
        }
    }

    #[test]
    fn minmax_dataset_matches_vector_repr_across_bitrates() {
        verify_minmax_dataset_matches_vector_repr::<1>();
        verify_minmax_dataset_matches_vector_repr::<2>();
        verify_minmax_dataset_matches_vector_repr::<4>();
        verify_minmax_dataset_matches_vector_repr::<8>();
    }

    #[test]
    fn minmax_dataset_accepts_empty_matrix() {
        let empty: [MinMaxElement<8>; 0] = [];
        let view = rowmajor::Ref::try_from_data(&empty, 0, 0).unwrap();
        let dataset = MinMaxDataset::new(view, Metric::L2).unwrap();
        assert_eq!(dataset.nrows(), 0);
        assert_eq!(dataset.dimensions(), 0);
        assert_eq!(dataset.metric(), Metric::L2);
    }

    #[test]
    fn minmax_dataset_rejects_short_metadata() {
        let raw = vec![0_u8; size_of::<MinMaxCompensation>() - 1];
        let elems = MinMaxElement::<8>::from_bytes(&raw);
        let view = rowmajor::Ref::try_from_data(elems, 1, elems.len()).unwrap();
        let err = MinMaxDataset::new(view, Metric::L2).unwrap_err();
        assert!(err.to_string().contains("invalid MinMax metadata"), "{err}");
    }

    #[test]
    fn minmax_dataset_rejects_truncated_canonical_row() {
        // Metadata declares dim = 32 (requires 20 + 32 = 52 bytes), but row only has 24 bytes.
        let mut raw = vec![0_u8; 24];
        raw[..4].copy_from_slice(&32_u32.to_le_bytes());
        let elems = MinMaxElement::<8>::from_bytes(&raw);
        let view = rowmajor::Ref::try_from_data(elems, 1, elems.len()).unwrap();
        let err = MinMaxDataset::new(view, Metric::L2).unwrap_err();
        assert!(
            err.to_string().contains("smaller than canonical size"),
            "{err}"
        );
    }

    #[test]
    fn minmax_dataset_rejects_mismatched_row_dimensions() {
        let rows = vec![vec![1.0_f32; 16], vec![2.0_f32; 16]];
        let (mut flat, ncols) = compress_minmax_rows::<8>(&rows);
        // Corrupt row 1's embedded dimension header from 16 to 8.
        let raw: &mut [u8] = bytemuck::must_cast_slice_mut(&mut flat);
        raw[ncols..ncols + 4].copy_from_slice(&8_u32.to_le_bytes());
        let view = rowmajor::Ref::try_from_data(&flat, 2, ncols).unwrap();
        let err = MinMaxDataset::new(view, Metric::L2).unwrap_err();
        assert!(
            err.to_string()
                .contains("row 1 declares dimension 8, expected 16"),
            "{err}"
        );
    }
}
