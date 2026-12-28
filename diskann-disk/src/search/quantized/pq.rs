/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Product quantization backend for search-time quantized vectors.

use diskann::ANNResult;
use diskann_providers::{
    model::{NUM_PQ_CENTROIDS, compute_pq_distance},
    storage::{PQStorage, StorageReadProvider},
};
use diskann_quantization::{
    distances::{InnerProduct, SquaredL2},
    error::Format,
    product::TransposedTable,
};
use diskann_utils::{
    io::read_bin,
    object_pool::{AsPooled, ObjectPool, PooledRef},
    views::rowmajor::{self, Matrix, MatrixMut},
};
use diskann_vector::distance::Metric;

use crate::error::{ErrorKind, diskann_error};

#[derive(Debug)]
pub(super) struct PqVectors {
    table: TransposedTable,
    codes: rowmajor::Owned<u8>,
    pool: ObjectPool<QueryBuffers>,
}

impl PqVectors {
    pub(super) fn load<S: StorageReadProvider>(
        pivots_path: &str,
        compressed_path: &str,
        storage: &S,
    ) -> ANNResult<Self> {
        let table = {
            let pivots = PQStorage::new(pivots_path, "", None).load_pivots(storage)?;
            // `compute_pq_distance` hardcodes 256-entry lookup rows.
            if pivots.ncenters() != NUM_PQ_CENTROIDS {
                return Err(diskann_error!(
                    ErrorKind::PQError,
                    "PQ search requires {NUM_PQ_CENTROIDS} centers, got {}",
                    pivots.ncenters()
                ));
            }
            TransposedTable::from_parts(pivots.view_pivots(), pivots.view_offsets().to_owned())
                .map_err(|err| diskann_error!(ErrorKind::PQError, "{}", Format(err)))?
        };
        let codes = read_bin::<u8>(&mut storage.open_reader(compressed_path)?)?;
        if codes.ncols() != table.nchunks() {
            return Err(diskann_error!(
                ErrorKind::PQError,
                "PQ compressed data has {} columns, expected {} chunks",
                codes.ncols(),
                table.nchunks()
            ));
        }

        Ok(Self {
            table,
            codes,
            pool: ObjectPool::with_capacity(None),
        })
    }

    pub(super) fn dim(&self) -> usize {
        self.table.dim()
    }

    pub(super) fn num_points(&self) -> usize {
        self.codes.nrows()
    }

    /// Approximate resident memory for compressed codes, pivots, and chunk offsets,
    /// omitting `TransposedTable`'s per-chunk `square_norms` and pooled query buffers.
    pub(super) fn memory_bytes(&self) -> usize {
        let pivots = self.table.ncenters() * self.table.dim() * size_of::<f32>();
        let offsets = (self.table.nchunks() + 1) * size_of::<usize>();
        self.codes.as_slice().len() + pivots + offsets
    }

    pub(super) fn query_distance(
        &self,
        query: &[f32],
        metric: Metric,
    ) -> ANNResult<QueryDistance<'_>> {
        if query.len() != self.table.dim() {
            return Err(diskann_error!(
                ErrorKind::DimensionMismatchError,
                "expected query of length {}, got {}",
                self.table.dim(),
                query.len()
            ));
        }

        let mut buffers = self.pool.get_ref(&self.table);
        match metric {
            // Disk search historically scores both cosine metrics with squared L2.
            Metric::L2 | Metric::Cosine | Metric::CosineNormalized => {
                self.table
                    .process_into::<SquaredL2, _>(query, buffers.lut.as_view_mut());
            }
            Metric::InnerProduct => {
                self.table
                    .process_into::<InnerProduct, _>(query, buffers.lut.as_view_mut());
            }
        }
        Ok(QueryDistance {
            codes: self.codes.as_view(),
            buffers,
        })
    }
}

#[derive(Debug)]
struct QueryBuffers {
    lut: rowmajor::Owned<f32>,
    coordinates: Vec<u8>,
}

impl AsPooled<&TransposedTable> for QueryBuffers {
    fn create(table: &TransposedTable) -> Self {
        Self {
            lut: rowmajor::Owned::from_element(table.nchunks(), table.ncenters(), 0.0),
            coordinates: Vec::new(),
        }
    }

    fn modify(&mut self, table: &TransposedTable) {
        // Each pool serves one table. Both buffers are overwritten before use.
        debug_assert_eq!(self.lut.nrows(), table.nchunks());
        debug_assert_eq!(self.lut.ncols(), table.ncenters());
    }
}

pub(super) struct QueryDistance<'a> {
    codes: rowmajor::Ref<'a, u8>,
    buffers: PooledRef<'a, QueryBuffers>,
}

impl QueryDistance<'_> {
    pub(super) fn eval_all<I, F>(&mut self, ids: I, mut f: F) -> ANNResult<()>
    where
        I: IntoIterator<Item = u32>,
        F: FnMut(u32, f32),
    {
        // Pairs with `compute_pq_distance`'s 16-chunk LUT tile (16 KiB) to stay within 32 KiB L1d.
        const BATCH: usize = 64;
        let mut iter = ids.into_iter();
        let Some(first) = iter.next() else {
            return Ok(());
        };

        let mut id_buf = [0u32; BATCH];
        let mut dist_buf = [0.0f32; BATCH];
        id_buf[0] = first;
        let mut len = 1;

        loop {
            for slot in &mut id_buf[len..] {
                let Some(id) = iter.next() else {
                    break;
                };
                *slot = id;
                len += 1;
            }

            let batch_ids = &id_buf[..len];
            let batch_dists = &mut dist_buf[..len];
            self.eval_slice(batch_ids, batch_dists)?;
            for (&id, &dist) in batch_ids.iter().zip(batch_dists.iter()) {
                f(id, dist);
            }
            if len < BATCH {
                return Ok(());
            }

            let Some(next) = iter.next() else {
                return Ok(());
            };
            id_buf[0] = next;
            len = 1;
        }
    }

    fn eval_slice(&mut self, ids: &[u32], dists: &mut [f32]) -> ANNResult<()> {
        let nchunks = self.codes.ncols();
        let buffers = &mut *self.buffers;
        let needed = ids.len() * nchunks;
        if buffers.coordinates.len() < needed {
            buffers.coordinates.resize(needed, 0);
        }
        compute_pq_distance(
            ids,
            nchunks,
            buffers.lut.as_slice(),
            self.codes.as_slice(),
            &mut buffers.coordinates,
            dists,
        )
    }
}

#[cfg(test)]
mod tests {
    use diskann_providers::storage::{StorageWriteProvider, VirtualStorageProvider};
    use diskann_utils::io::write_bin;

    use super::*;
    use crate::error::error_kind;

    fn load_vectors(centers: usize, codes: rowmajor::Ref<'_, u8>) -> ANNResult<PqVectors> {
        let storage = VirtualStorageProvider::new_memory();
        let mut pivots = vec![0.0; centers * 2];
        pivots[2..4].copy_from_slice(&[2.0, 3.0]);
        PQStorage::new("/pivots", "/codes", None).write_pivot_data(
            &pivots,
            None,
            &[0, 1, 2],
            centers,
            2,
            &storage,
        )?;
        write_bin(codes, &mut storage.create_for_write("/codes")?)?;
        PqVectors::load("/pivots", "/codes", &storage)
    }

    fn vectors() -> PqVectors {
        let codes = rowmajor::Ref::try_from_data(&[0, 1, 1, 0, 1, 1], 3, 2).unwrap();
        load_vectors(NUM_PQ_CENTROIDS, codes).unwrap()
    }

    #[test]
    fn load_rejects_non_256_centers_and_code_width_mismatch() {
        let codes = rowmajor::Ref::try_from_data(&[0, 1], 1, 2).unwrap();
        let Err(err) = load_vectors(2, codes) else {
            panic!("expected non-256 centers to fail");
        };
        assert_eq!(error_kind(&err), ErrorKind::PQError);

        let Err(err) = load_vectors(NUM_PQ_CENTROIDS, rowmajor::Ref::column_vector(&[0, 1])) else {
            panic!("expected a code width mismatch");
        };
        assert_eq!(error_kind(&err), ErrorKind::PQError);
    }

    #[test]
    fn reject_wrong_query_dimension() {
        let vectors = vectors();
        for query in [&[0.0][..], &[0.0; 3]] {
            let Err(err) = vectors.query_distance(query, Metric::L2) else {
                panic!("expected a query dimension mismatch");
            };
            assert_eq!(error_kind(&err), ErrorKind::DimensionMismatchError);
            assert!(err.to_string().contains("expected query of length"));
        }
    }

    #[test]
    fn distances_preserve_order_across_batches() {
        let vectors = vectors();
        for metric in [Metric::L2, Metric::Cosine, Metric::CosineNormalized] {
            let mut distance = vectors.query_distance(&[2.0, 1.0], metric).unwrap();
            for count in [1, 64, 129] {
                let ids: Vec<_> = (0..count).map(|i| (i % 3) as u32).collect();
                let mut results = Vec::with_capacity(ids.len());
                distance
                    .eval_all(ids.iter().copied(), |id, dist| results.push((id, dist)))
                    .unwrap();
                assert_eq!(results.len(), ids.len());
                for (&expected_id, &(id, dist)) in ids.iter().zip(&results) {
                    assert_eq!(id, expected_id);
                    assert_eq!(dist, [8.0, 1.0, 4.0][id as usize]);
                }
            }
        }
    }

    #[test]
    fn pool_reuses_query_buffers_without_changing_memory_bytes() {
        let vectors = vectors();
        let bytes = 6 + NUM_PQ_CENTROIDS * 2 * size_of::<f32>() + 3 * size_of::<usize>();
        assert_eq!(vectors.memory_bytes(), bytes);
        let first = vectors.query_distance(&[2.0, 1.0], Metric::L2).unwrap();
        let lut = first.buffers.lut.as_slice().as_ptr();
        drop(first);
        assert_eq!(vectors.pool.len(), 1);
        let mut distance = vectors
            .query_distance(&[1.0, 2.0], Metric::InnerProduct)
            .unwrap();
        assert!(vectors.pool.is_empty());
        assert_eq!(distance.buffers.lut.as_slice().as_ptr(), lut);
        let mut dists = Vec::new();
        distance.eval_all([0, 1, 2], |_, d| dists.push(d)).unwrap();
        assert_eq!(dists, [-6.0, -2.0, -8.0]);
        drop(distance);
        assert_eq!(vectors.pool.len(), 1);
        assert_eq!(vectors.memory_bytes(), bytes);
    }

    #[test]
    fn concurrent_query_distances_and_empty_input() {
        let vectors = vectors();
        let mut l2 = vectors.query_distance(&[2.0, 1.0], Metric::L2).unwrap();
        let mut ip = vectors
            .query_distance(&[1.0, 2.0], Metric::InnerProduct)
            .unwrap();
        assert_ne!(
            l2.buffers.lut.as_slice().as_ptr(),
            ip.buffers.lut.as_slice().as_ptr()
        );

        let mut called = false;
        l2.eval_all([], |_, _| called = true).unwrap();
        assert!(!called);

        let mut l2_dists = Vec::new();
        let mut ip_dists = Vec::new();
        l2.eval_all([0, 1, 2], |_, d| l2_dists.push(d)).unwrap();
        ip.eval_all([0, 1, 2], |_, d| ip_dists.push(d)).unwrap();
        assert_eq!(l2_dists, [8.0, 1.0, 4.0]);
        assert_eq!(ip_dists, [-6.0, -2.0, -8.0]);
    }
}
