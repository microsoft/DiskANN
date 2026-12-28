/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! In-memory quantized vectors for disk search.

use std::sync::Arc;

use diskann::ANNResult;
use diskann_providers::storage::StorageReadProvider;
use diskann_vector::distance::Metric;

mod pq;

/// Clones share the index and reuse query buffers across searchers.
#[derive(Debug, Clone)]
pub struct QuantizedVectors(Arc<pq::PqVectors>);

impl QuantizedVectors {
    /// Load PQ pivots and codes from independent storage identifiers.
    ///
    /// The distance metric is selected when constructing the searcher.
    pub fn load_pq<S: StorageReadProvider>(
        pivots_path: &str,
        compressed_path: &str,
        storage: &S,
    ) -> ANNResult<Self> {
        Ok(Self(Arc::new(pq::PqVectors::load(
            pivots_path,
            compressed_path,
            storage,
        )?)))
    }

    /// Dimension of the original vectors.
    pub fn dim(&self) -> usize {
        self.0.dim()
    }

    /// Number of quantized vectors.
    pub fn num_points(&self) -> usize {
        self.0.num_points()
    }

    /// Approximate resident memory footprint in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.0.memory_bytes()
    }

    pub(super) fn query_distance(
        &self,
        query: &[f32],
        metric: Metric,
    ) -> ANNResult<QueryDistance<'_>> {
        Ok(QueryDistance(self.0.query_distance(query, metric)?))
    }
}

pub(super) struct QueryDistance<'a>(pq::QueryDistance<'a>);

impl QueryDistance<'_> {
    pub(super) fn eval_all<I, F>(&mut self, ids: I, f: F) -> ANNResult<()>
    where
        I: IntoIterator<Item = u32>,
        F: FnMut(u32, f32),
    {
        self.0.eval_all(ids, f)
    }
}

#[cfg(test)]
mod tests {
    use diskann_providers::storage::VirtualStorageProvider;
    use diskann_utils::test_data_root;

    use super::*;

    #[test]
    fn send_sync_bounds() {
        fn assert_send_sync<T: Send + Sync>() {}
        fn assert_send<T: Send>() {}

        assert_send_sync::<QuantizedVectors>();
        assert_send::<QueryDistance<'_>>();
    }

    #[test]
    fn load_sift_and_clone_shares_state() {
        let storage = VirtualStorageProvider::new_overlay(test_data_root());
        let vectors = QuantizedVectors::load_pq(
            "/sift/siftsmall_learn_pq_pivots.bin",
            "/sift/siftsmall_learn_pq_compressed.bin",
            &storage,
        )
        .unwrap();
        assert_eq!(vectors.dim(), 128);
        assert_eq!(vectors.num_points(), 25000);
        assert!(vectors.memory_bytes() > 0);

        let clone = vectors.clone();
        assert!(Arc::ptr_eq(&vectors.0, &clone.0));

        let query = [0.0f32; 128];
        let mut a = vectors.query_distance(&query, Metric::L2).unwrap();
        let mut b = clone.query_distance(&query, Metric::L2).unwrap();
        let mut dists_a = Vec::new();
        let mut dists_b = Vec::new();
        a.eval_all([0, 1], |id, d| dists_a.push((id, d))).unwrap();
        b.eval_all([0, 1], |id, d| dists_b.push((id, d))).unwrap();
        assert_eq!(dists_a, dists_b);
    }

    #[test]
    fn missing_pivots() {
        let storage = VirtualStorageProvider::new_memory();
        let Err(err) = QuantizedVectors::load_pq("/missing", "/codes", &storage) else {
            panic!("expected missing pivots to fail");
        };
        assert!(err.to_string().contains("PQ k-means pivot file not found"));
    }
}
