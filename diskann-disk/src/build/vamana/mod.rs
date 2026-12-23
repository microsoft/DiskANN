/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Vamana graph construction for one-shot and sharded disk builds.

use std::{
    any::TypeId,
    io::{Seek, Write},
    num::NonZeroUsize,
    sync::Mutex,
};

use diskann::{
    ANNError, ANNResult,
    graph::Config,
    utils::{IntoUsize, VectorRepr, async_tools},
};
use diskann_inmem::{
    self as di,
    index::buildonly,
    num::{Capacity, MaxDegree, Range},
    repr::{self, quantized},
};
use diskann_providers::{
    model::{MAX_PQ_TRAINING_SET_SIZE, pq::train_pq},
    storage::{PQStorage, SQStorage, StorageReadProvider, StorageWriteProvider},
    utils::{
        BridgeErr, PQPathNames, ParallelIteratorInPool, RayonThreadPoolRef, VectorDataIterator,
        create_rnd_from_optional_seed, create_thread_pool, gen_random_slice,
    },
};
use diskann_quantization::{
    algorithms::transforms::{TargetDim, TransformKind},
    alloc::GlobalAllocator,
    scalar::train::ScalarQuantizationParameters,
    spherical::{PreScale, SphericalQuantizer, SupportedMetric, iface},
};
use diskann_utils::views::rowmajor::{self, Matrix};
use diskann_vector::distance::Metric;
use rayon::iter::IntoParallelIterator;
use tracing::{debug, info};

use super::{builder::start_point_from_medoid, graph_io};
use crate::{
    QuantizationType, SphericalBits,
    build::configuration::CommonBuildConfig,
    error::{ErrorKind, diskann_error},
};

pub(crate) mod sharded;
pub(super) use sharded::{IndexBuildStrategy, MergedVamanaIndexBuilder, determine_build_strategy};

pub(super) enum VamanaBackend {
    FullF32,
    FullF16,
    FullU8,
    FullI8,
    Quantized(QuantizedBackend),
}

pub(super) enum QuantizedBackend {
    Product {
        quantizer: quantized::product::Product,
        cache_capacity: Option<NonZeroUsize>,
    },
    Scalar1Bit(quantized::scalar::Scalar<1>),
    Spherical1Bit(quantized::spherical::Spherical<iface::Impl<1>>),
}

impl QuantizedBackend {
    fn for_build(&self) -> quantized::Backend {
        match self {
            // Share the trained tables, but give each graph its own distance table cache.
            Self::Product {
                quantizer,
                cache_capacity,
            } => quantized::Backend::new(quantizer.share(*cache_capacity)),
            Self::Scalar1Bit(q) => quantized::Backend::new(q.clone()),
            Self::Spherical1Bit(q) => quantized::Backend::new(q.clone()),
        }
    }
}

impl VamanaBackend {
    /// Prepare the Vamana build backend, training and persisting PQ/SQ quantizers once for all
    /// shards when quantized construction is configured.
    pub(super) fn new<T, StorageProvider>(
        quantization: &QuantizationType,
        config: &CommonBuildConfig,
        num_points: usize,
        data_path: &str,
        index_path_prefix: &str,
        storage_provider: &StorageProvider,
    ) -> ANNResult<Self>
    where
        T: VectorRepr,
        StorageProvider: StorageReadProvider + StorageWriteProvider,
    {
        let sample = || -> ANNResult<_> {
            info!("Training quantizer for {} quantized builds.", quantization);
            let p_val = MAX_PQ_TRAINING_SET_SIZE / (num_points as f64);
            let mut rnd = create_rnd_from_optional_seed(config.seed);
            let (data, nrows, ncols) =
                gen_random_slice::<T, _>(data_path, p_val, storage_provider, &mut rnd)?;
            Ok((data, nrows, ncols, rnd))
        };

        match *quantization {
            QuantizationType::FP => {
                let tid = TypeId::of::<T>();
                if tid == TypeId::of::<f32>() {
                    Ok(Self::FullF32)
                } else if tid == TypeId::of::<half::f16>() {
                    Ok(Self::FullF16)
                } else if tid == TypeId::of::<u8>() {
                    Ok(Self::FullU8)
                } else if tid == TypeId::of::<i8>() {
                    Ok(Self::FullI8)
                } else {
                    Err(diskann_error!(
                        ErrorKind::IndexConfigError("quantization"),
                        "full-precision Vamana builds only support f32, f16, u8, and i8 (got {})",
                        std::any::type_name::<T>(),
                    ))
                }
            }
            QuantizationType::PQ { num_chunks } => {
                let (train_data, train_size, train_dim, mut rnd) = sample()?;
                let train_data = rowmajor::Ref::try_from_data(&train_data, train_size, train_dim)
                    .bridge_err()?;
                let table = train_pq(
                    train_data,
                    num_chunks,
                    &mut rnd,
                    create_thread_pool(config.num_threads)?.as_ref(),
                )?;
                // The compressed data path and pivots path are derived from the index prefix
                // and are different than the ones used in quant vector generation.
                let pq_paths = PQPathNames::new(index_path_prefix);
                let pq_build_storage =
                    PQStorage::new(&pq_paths.pivots, &pq_paths.compressed_data, None);
                pq_build_storage.write_pivot_data(
                    table.get_pq_table(),
                    None,
                    table.get_chunk_offsets(),
                    table.get_num_centers(),
                    table.get_dim(),
                    storage_provider,
                )?;

                let quantizer = quantized::product::Product::new(
                    table.into_table(),
                    config.metric.into(),
                    None,
                )?;

                Ok(Self::Quantized(QuantizedBackend::Product {
                    quantizer,
                    cache_capacity: NonZeroUsize::new(config.num_threads),
                }))
            }
            QuantizationType::SQ {
                nbits,
                standard_deviation,
            } => {
                if nbits != 1 {
                    return Err(diskann_error!(
                        ErrorKind::IndexConfigError("quantization"),
                        "SQ quantization is only supported for 1 bit",
                    ));
                }
                let (train_data, train_size, train_dim, _) = sample()?;
                let train_data = rowmajor::Ref::try_from_data(&train_data, train_size, train_dim)
                    .bridge_err()?;
                let quantizer_params = standard_deviation.map_or_else(
                    ScalarQuantizationParameters::default,
                    ScalarQuantizationParameters::new,
                );
                let quantizer = quantizer_params.train(train_data);

                info!("Now quantizer is trained and saving to file");
                let sq_storage = SQStorage::new(index_path_prefix);
                sq_storage.save_quantizer(&quantizer, storage_provider)?;

                let quantizer =
                    quantized::scalar::Scalar::<1>::new(quantizer, config.metric.try_into()?);

                Ok(Self::Quantized(QuantizedBackend::Scalar1Bit(quantizer)))
            }
            QuantizationType::Spherical(SphericalBits::One) => {
                let metric: SupportedMetric = config.metric.try_into().map_err(ANNError::new)?;
                let (train_data, train_size, train_dim, mut rnd) = sample()?;
                let train_data = rowmajor::Ref::try_from_data(&train_data, train_size, train_dim)
                    .bridge_err()?;
                let quantizer = SphericalQuantizer::train(
                    train_data,
                    TransformKind::DoubleHadamard {
                        target_dim: TargetDim::Natural,
                    },
                    metric,
                    PreScale::ReciprocalMeanNorm,
                    &mut rnd,
                    GlobalAllocator,
                )
                .map_err(|err| ANNError::new(err).context("Failed to train spherical quantizer"))?;

                let quantizer = quantized::spherical::Spherical::new(
                    quantizer.as_quantizer_impl::<1>().map_err(ANNError::new)?,
                );

                Ok(Self::Quantized(QuantizedBackend::Spherical1Bit(quantizer)))
            }
        }
    }
}

pub(super) struct InmemRunner<'a, P> {
    metric: Metric,
    num_threads: NonZeroUsize,
    prefetch_lookahead: Option<NonZeroUsize>,
    seed: Option<u64>,
    storage_provider: &'a P,
    pool: RayonThreadPoolRef<'a>,
}

impl<'a, P> InmemRunner<'a, P>
where
    P: StorageReadProvider<Reader: Send> + StorageWriteProvider,
{
    pub(super) fn new(
        metric: Metric,
        num_threads: usize,
        prefetch_lookahead: Option<NonZeroUsize>,
        seed: Option<u64>,
        storage_provider: &'a P,
        pool: RayonThreadPoolRef<'a>,
    ) -> ANNResult<Self> {
        let num_threads = NonZeroUsize::new(num_threads)
            .or_else(|| std::thread::available_parallelism().ok())
            .ok_or_else(|| {
                diskann_error!(
                    ErrorKind::IndexError,
                    "Failed to determine number of threads"
                )
            })?;
        Ok(Self {
            metric,
            num_threads,
            prefetch_lookahead,
            seed,
            storage_provider,
            pool,
        })
    }

    pub(super) fn build<T: VectorRepr>(
        &self,
        backend: &VamanaBackend,
        graph: Config,
        num_points: usize,
        data_path: &str,
        save_path: &str,
    ) -> ANNResult<()> {
        match backend {
            VamanaBackend::FullF32 => {
                self.build_full::<f32>(graph, num_points, data_path, save_path)
            }
            VamanaBackend::FullF16 => {
                self.build_full::<half::f16>(graph, num_points, data_path, save_path)
            }
            VamanaBackend::FullU8 => self.build_full::<u8>(graph, num_points, data_path, save_path),
            VamanaBackend::FullI8 => self.build_full::<i8>(graph, num_points, data_path, save_path),
            VamanaBackend::Quantized(quantized) => {
                self.build_quantized::<T>(quantized, graph, num_points, data_path, save_path)
            }
        }
    }

    fn build_full<T>(
        &self,
        graph: Config,
        num_points: usize,
        data_path: &str,
        save_path: &str,
    ) -> ANNResult<()>
    where
        T: VectorRepr + repr::FullPrecision,
    {
        self.run::<T, _, _>(
            graph,
            num_points,
            data_path,
            save_path,
            |capacity, max_degree, medoid, start_ids| {
                Ok(repr::Full::config(
                    capacity,
                    max_degree,
                    self.metric,
                    rowmajor::Ref::row_vector(medoid).to_rowmajor_owned(),
                )?
                .prefetch(self.prefetch_lookahead)
                .store(store_config(self.num_threads))
                .locate_start_point_ids_at(start_ids)?)
            },
            |index, id, vector| index.write()?.insert(vector, id),
        )
    }

    fn build_quantized<T>(
        &self,
        backend: &QuantizedBackend,
        graph: Config,
        num_points: usize,
        data_path: &str,
        save_path: &str,
    ) -> ANNResult<()>
    where
        T: VectorRepr,
    {
        self.run::<T, _, _>(
            graph,
            num_points,
            data_path,
            save_path,
            |capacity, max_degree, medoid, start_ids| {
                let start_point = {
                    let data = T::as_f32(medoid).map_err(ANNError::new)?;
                    rowmajor::Ref::row_vector(&data).to_rowmajor_owned()
                };
                Ok(repr::Quantized::config(
                    backend.for_build(),
                    capacity,
                    max_degree,
                    start_point,
                    quantized::Rerank::None,
                )?
                .prefetch(self.prefetch_lookahead)
                .store(store_config(self.num_threads))
                .locate_start_point_ids_at(start_ids)?)
            },
            |index, id, vector| {
                let vector = T::as_f32(vector).map_err(ANNError::new)?;
                index.write()?.insert(&vector, id)
            },
        )
    }

    fn run<T, R, C>(
        &self,
        graph: Config,
        num_points: usize,
        data_path: &str,
        save_path: &str,
        make_config: impl FnOnce(Capacity, MaxDegree, &[T], Range) -> ANNResult<C>,
        insert: impl Fn(&buildonly::Index<R>, u32, &[T]) -> ANNResult<()> + Sync,
    ) -> ANNResult<()>
    where
        T: VectorRepr,
        R: repr::Insert,
        C: repr::RepresentationConfig<Representation = R>,
    {
        let non_frozen_points = num_points.checked_sub(1).ok_or_else(|| {
            diskann_error!(
                ErrorKind::IndexError,
                "expected dataset to contain at least 1 point"
            )
        })?;
        // Only the disk layout step needs the associated data stream.
        let vectors = VectorDataIterator::<_, T>::new(data_path, None, self.storage_provider)?;
        let (mut index, start_id) = {
            let (medoid, start_id) =
                start_point_from_medoid::<T, _>(data_path, self.seed, self.storage_provider)?;
            let start_ids = Range::start_plus(start_id, 1)
                .ok_or_else(|| ANNError::message("start point ID should not be u32::MAX"))?;
            let config = make_config(
                Capacity::new(non_frozen_points),
                MaxDegree::new(graph.max_degree().get()),
                &medoid,
                start_ids,
            )?;
            let index = buildonly::Index::new(config, graph)?;
            debug!("Set start point to medoid ID: {}", start_id);
            (index, start_id)
        };

        self.insert_vectors(&index, start_id, vectors, insert)?;

        #[cfg(debug_assertions)]
        {
            // Check graph integrity even when debug logging is disabled.
            let reachable = count_reachable_nodes(index.inspect_neighbors(), start_id);
            debug!("Number of points reachable in the graph: {}", reachable);
        }

        self.prune_graph(&index)?;
        let writer = self.storage_provider.create_for_write(save_path)?;
        save_graph(index.inspect_neighbors(), writer, start_id)?;
        Ok(())
    }

    fn insert_vectors<T, R>(
        &self,
        index: &buildonly::Index<R>,
        start_id: u32,
        vectors: VectorDataIterator<P, T>,
        insert: impl Fn(&buildonly::Index<R>, u32, &[T]) -> ANNResult<()> + Sync,
    ) -> ANNResult<()>
    where
        T: VectorRepr,
        R: repr::Insert,
    {
        let iterator = Mutex::new(vectors.enumerate());
        (0..self.num_threads.get())
            .into_par_iter()
            .try_for_each_in_pool(self.pool, |_| -> ANNResult<()> {
                loop {
                    let next = iterator
                        .lock()
                        .map_err(|_| {
                            diskann_error!(
                                ErrorKind::IndexError,
                                "Poisoned mutex during construction"
                            )
                        })?
                        .next();
                    let Some((i, (vector, ()))) = next else { break };
                    let id = u32_try_from(i)?;
                    // The representation already contains the medoid.
                    if id != start_id {
                        insert(index, id, &vector)?;
                    }
                }
                Ok(())
            })?;
        info!(
            "Linked all points. Num points: #{}",
            index.id_limit().value().into_usize()
        );
        Ok(())
    }

    fn prune_graph<R: repr::Insert>(&self, index: &buildonly::Index<R>) -> ANNResult<()> {
        let total_points = index.id_limit().value().into_usize();
        (0..self.num_threads.get())
            .into_par_iter()
            .try_for_each_in_pool(self.pool, |task| -> ANNResult<()> {
                let partition = async_tools::partition(total_points, self.num_threads, task)?;
                if let Some(range) =
                    Range::new(u32_try_from(partition.start)?, u32_try_from(partition.end)?)
                {
                    index.write()?.prune_range(range)?;
                }
                Ok(())
            })
    }
}

fn u32_try_from(value: usize) -> ANNResult<u32> {
    u32::try_from(value)
        .map_err(|_| diskann_error!(ErrorKind::IndexError, "id {value} exceeds u32::MAX"))
}

fn store_config(num_threads: NonZeroUsize) -> di::store::Config {
    // Use 4x the number of threads.
    //
    // If the user is really in a situation where multiplying the number of threads by 4
    // causes the count to overflow `usize::MAX` - they are going to have much larger
    // problems than simply running out of guard slots.
    //
    // FIXME: Decrease headroom once `diskann-inmem` doesn't need to acquire 2 guard slots
    // per insert.
    const MULTIPLIER: NonZeroUsize = NonZeroUsize::new(4).unwrap();

    let mut config = di::store::Config::new();
    if let Some(slots) = num_threads.checked_mul(MULTIPLIER) {
        config.epoch_guard_slots(slots);
    }

    config
}

#[cfg(debug_assertions)]
fn count_reachable_nodes(
    snapshot: diskann_inmem::repr::NeighborSnapshot<'_>,
    start_point: u32,
) -> usize {
    let mut seen = vec![false; snapshot.entries().into_usize()];
    seen[start_point.into_usize()] = true;

    let mut count = 1;
    let mut queue = vec![start_point];
    while let Some(current) = queue.pop() {
        let Some(neighbors) = snapshot.get(current) else {
            // Since this is compiled under debug-assertions, we can use this to assert
            // that all elements explored are in-bounds.
            panic!("graph construction yielded an out-of-bounds neighbor {current}");
        };

        for n in neighbors.iter() {
            // Panic on out-of-bounds.
            let seen = &mut seen[n.into_usize()];
            if !*seen {
                *seen = true;
                count += 1;
                queue.push(*n);
            }
        }
    }

    count
}

fn save_graph<W: Write + Seek>(
    snapshot: diskann_inmem::repr::NeighborSnapshot<'_>,
    writer: W,
    start_point: u32,
) -> std::io::Result<u64> {
    graph_io::write_graph(
        (0..snapshot.entries()).map(|id| {
            snapshot.get(id).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("snapshot is missing adjacency list {id}"),
                )
            })
        }),
        writer,
        start_point,
    )
}
