/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{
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
    storage::{StorageReadProvider, StorageWriteProvider},
    utils::{ParallelIteratorInPool, RayonThreadPoolRef, VectorDataIterator},
};
use diskann_utils::views::rowmajor::{self, Matrix};
use diskann_vector::distance::Metric;
use rayon::iter::IntoParallelIterator;
use tracing::{debug, info};

use super::{
    backend::{QuantizedBackend, Sealed},
    build::start_point_from_medoid,
};
use crate::error::{ErrorKind, diskann_error};

pub(super) struct InmemRunner<'a, T: Sealed, P> {
    pub(super) backend: &'a T::Backend,
    pub(super) num_threads: usize,
    pub(super) prefetch_lookahead: Option<NonZeroUsize>,
    pub(super) seed: Option<u64>,
    pub(super) storage_provider: &'a P,
    pub(super) pool: RayonThreadPoolRef<'a>,
}

/// Inputs specific to one graph, either the whole dataset or one shard.
pub(super) struct GraphInput<'a, T: VectorRepr, P: StorageReadProvider> {
    graph: Config,
    capacity: Capacity,
    num_threads: NonZeroUsize,
    vectors: VectorDataIterator<P, T>,
    medoid: Vec<T>,
    start_ids: Range,
    save_path: &'a str,
}

impl<T, P> InmemRunner<'_, T, P>
where
    T: Sealed,
    P: StorageReadProvider<Reader: Send> + StorageWriteProvider,
{
    pub(super) fn build(
        &self,
        graph: Config,
        num_points: usize,
        data_path: &str,
        save_path: &str,
    ) -> ANNResult<()> {
        let num_threads = NonZeroUsize::new(self.num_threads)
            .or_else(|| std::thread::available_parallelism().ok())
            .ok_or_else(|| {
                diskann_error!(
                    ErrorKind::IndexError,
                    "Failed to determine number of threads"
                )
            })?;
        let non_frozen_points = num_points.checked_sub(1).ok_or_else(|| {
            diskann_error!(
                ErrorKind::IndexError,
                "expected dataset to contain at least 1 point"
            )
        })?;
        // Only the disk layout step needs the associated data stream.
        let vectors = VectorDataIterator::new(data_path, None, self.storage_provider)?;
        let (medoid, start_id) =
            start_point_from_medoid(data_path, self.seed, self.storage_provider)?;
        let start_ids = Range::start_plus(start_id, 1)
            .ok_or_else(|| ANNError::message("start point ID should not be u32::MAX"))?;
        T::build_graph(
            self,
            GraphInput {
                graph,
                capacity: Capacity::new(non_frozen_points),
                num_threads,
                vectors,
                medoid,
                start_ids,
                save_path,
            },
        )
    }

    pub(super) fn full(&self, metric: Metric, input: GraphInput<'_, T, P>) -> ANNResult<()>
    where
        T: repr::FullPrecision,
    {
        let full = repr::Full::config(
            input.capacity,
            MaxDegree::new(input.graph.max_degree().get()),
            metric,
            rowmajor::Ref::row_vector(&input.medoid).to_rowmajor_owned(),
        )?
        .prefetch(self.prefetch_lookahead)
        .store(store_config(input.num_threads))
        .locate_start_point_ids_at(input.start_ids)?;

        self.run(input, full, |index, id, vector| {
            index.write()?.insert(vector, id)
        })
    }

    pub(super) fn quantized(
        &self,
        backend: &QuantizedBackend,
        input: GraphInput<'_, T, P>,
    ) -> ANNResult<()> {
        let backend = backend.for_build();
        let start_point = {
            let data = T::as_f32(&input.medoid).map_err(ANNError::new)?;
            rowmajor::Ref::row_vector(&data).to_rowmajor_owned()
        };
        let quantized = repr::Quantized::config(
            backend,
            input.capacity,
            MaxDegree::new(input.graph.max_degree().get()),
            start_point,
            quantized::Rerank::None,
        )?
        .prefetch(self.prefetch_lookahead)
        .store(store_config(input.num_threads))
        .locate_start_point_ids_at(input.start_ids)?;

        self.run(input, quantized, |index, id, vector| {
            let vector: Box<[f32]> = (*T::as_f32(vector).map_err(ANNError::new)?).into();
            index.write()?.insert(&vector, id)
        })
    }

    fn run<R: repr::Insert>(
        &self,
        input: GraphInput<'_, T, P>,
        config: impl repr::RepresentationConfig<Representation = R>,
        insert: impl Fn(&buildonly::Index<R>, u32, &[T]) -> ANNResult<()> + Sync,
    ) -> ANNResult<()> {
        let mut index = buildonly::Index::new(config, input.graph)?;
        let start_id = input.start_ids.start();
        debug!("Set start point to medoid ID: {}", start_id);
        drop(input.medoid);
        let total_points = index.id_limit().value().into_usize();
        let num_tasks = input.num_threads;
        let iterator = Mutex::new(input.vectors.enumerate());
        (0..num_tasks.get()).into_par_iter().try_for_each_in_pool(
            self.pool,
            |_| -> ANNResult<()> {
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
                        insert(&index, id, &vector)?;
                    }
                }
                Ok(())
            },
        )?;
        info!("Linked all points. Num points: #{}", total_points);
        drop(iterator);

        #[cfg(debug_assertions)]
        {
            // Check graph integrity even when debug logging is disabled.
            let reachable = count_reachable_nodes(index.inspect_neighbors(), start_id);
            debug!("Number of points reachable in the graph: {}", reachable);
        }

        (0..num_tasks.get()).into_par_iter().try_for_each_in_pool(
            self.pool,
            |task| -> ANNResult<()> {
                let partition = async_tools::partition(total_points, num_tasks, task)?;
                if let Some(range) =
                    Range::new(u32_try_from(partition.start)?, u32_try_from(partition.end)?)
                {
                    index.write()?.prune_range(range)?;
                }
                Ok(())
            },
        )?;
        let writer = self.storage_provider.create_for_write(input.save_path)?;
        save_graph(index.inspect_neighbors(), writer, start_id)?;
        Ok(())
    }
}

fn u32_try_from(value: usize) -> ANNResult<u32> {
    u32::try_from(value)
        .map_err(|_| diskann_error!(ErrorKind::IndexError, "id {value} exceeds u32::MAX"))
}

//----------//
// Internal //
//----------//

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

/// Write packed adjacency lists in the disk builder's intermediate graph format.
///
/// Preserves all rows, including empty lists, without validating graph completeness.
/// `start_point` is a dataset ID; no phantom-point rewriting is performed.
/// The writer must be positioned at the beginning of the output.
pub(super) fn write_graph<W, I, R>(rows: I, writer: W, start_point: u32) -> std::io::Result<u64>
where
    W: Write + Seek,
    I: IntoIterator<Item = std::io::Result<R>>,
    R: AsRef<[u32]>,
{
    let mut out = std::io::BufWriter::new(writer);
    let mut index_size = 24u64;
    let mut max_degree = 0u32;

    out.write_all(&index_size.to_le_bytes())?;
    out.write_all(&max_degree.to_le_bytes())?;
    out.write_all(&start_point.to_le_bytes())?;
    out.write_all(&0u64.to_le_bytes())?;

    for row in rows {
        let row = row?;
        let neighbors = row.as_ref();
        let degree = u32::try_from(neighbors.len())
            .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?;
        out.write_all(&degree.to_le_bytes())?;
        for neighbor in neighbors {
            out.write_all(&neighbor.to_le_bytes())?;
        }

        max_degree = max_degree.max(degree);
        index_size += (1 + u64::from(degree)) * size_of::<u32>() as u64;
    }

    out.seek(std::io::SeekFrom::Start(0))?;
    out.write_all(&index_size.to_le_bytes())?;
    out.write_all(&max_degree.to_le_bytes())?;
    out.flush()?;
    Ok(index_size)
}

fn save_graph<W: Write + Seek>(
    snapshot: diskann_inmem::repr::NeighborSnapshot<'_>,
    writer: W,
    start_point: u32,
) -> std::io::Result<u64> {
    write_graph(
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
