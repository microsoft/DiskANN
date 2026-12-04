/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{collections::BinaryHeap, fmt::Debug, num::NonZeroUsize};

use diskann_quantization::{
    CompressInto,
    binary::BinaryQuantizer,
    bits::{Binary, BitSlice, BoxedBitSlice},
    distances::Hamming,
};
use diskann_utils::{Reborrow, ReborrowMut, future::SendFuture};
use diskann_vector::PureDistanceFunction;

use crate::{
    ANNError, ANNResult,
    error::{ErrorExt, IntoANNResult, ToRanked},
    graph::{SearchOutputBuffer, glue::SearchPostProcess},
    neighbor::{Neighbor, NeighborPriorityQueue},
    provider::HasId,
};

/// Access to precomputed sign signatures and the corresponding vectors in one snapshot.
///
/// A provider can encode directly into a row of its packed signature storage at ingest:
///
/// ```rust
/// use diskann_quantization::{CompressInto, binary::BinaryQuantizer, bits::{Binary, MutBitSlice}};
///
/// let vector = [0.9f32, 0.3, -0.3, 0.0];
/// let mut bytes = [0u8; 1];
/// let row = MutBitSlice::<1, Binary>::new(&mut bytes[..], vector.len())?;
/// let Ok(()) = BinaryQuantizer.compress_into(&vector[..], row);
/// assert_eq!(bytes, [0b0011]);
/// # Ok::<(), diskann_quantization::bits::ConstructionError>(())
/// ```
pub trait BinaryScan<T>: HasId + Send + Sync {
    /// Errors reading signatures or scoring candidate IDs.
    type Error: ToRanked + Debug + Send + Sync + 'static;

    /// Visit each eligible ID once, borrowing its packed signature. Apply ID and metadata
    /// filters here so excluded records do not consume shortlist slots. Build signatures
    /// with [`BinaryQuantizer`] on logical coordinates (positive = 1, zero or negative = 0).
    fn signatures(
        &mut self,
    ) -> impl Iterator<Item = Result<(Self::Id, BitSlice<'_, 1, Binary>), Self::Error>>;

    /// Score the supplied IDs against the original query. Emit each accepted ID once with
    /// its final distance (smaller is better). Apply score thresholds here. Implementations
    /// can batch candidate reads and prepare a SIMD scorer once, e.g. with
    /// [`VectorRepr::query_distance`](crate::utils::VectorRepr::query_distance).
    fn rescore(
        &mut self,
        query: &[T],
        ids: impl Iterator<Item = Self::Id> + Send,
        emit: impl FnMut(Self::Id, f32) + Send,
    ) -> impl SendFuture<Result<(), Self::Error>>;
}

/// Work performed in each stage of [`binary_knn_search`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BinarySearchStats {
    /// Number of eligible signatures compared by Hamming distance.
    pub signatures_scanned: usize,
    /// Number of shortlisted IDs passed to [`BinaryScan::rescore`], before score thresholds.
    pub candidates_to_rescore: usize,
    /// Number of final neighbors written by the post-processor.
    pub result_count: usize,
}

/// Approximate flat search over sign signatures, followed by candidate-only rescoring.
///
/// At most `k * rescoring_factor` IDs reach the second stage. Smaller IDs win Hamming
/// ties at the cutoff. Only rescored distances are passed to `processor`. A true neighbor
/// discarded by the prefilter cannot occur in the result. The query contains logical
/// coordinates, even if the visitor stores vectors in a different format.
///
/// # Errors
/// Returns an error for unequal dimensions, queries exceeding `u32::MAX` dimensions, or
/// failures during scanning, rescoring or post-processing. Neither scan stage writes
/// partial results to `output`.
pub async fn binary_knn_search<'q, V, T, O, PP, OB>(
    visitor: &mut V,
    k: NonZeroUsize,
    rescoring_factor: NonZeroUsize,
    processor: PP,
    query: &'q [T],
    output: &mut OB,
) -> ANNResult<BinarySearchStats>
where
    V: BinaryScan<T>,
    T: Default + PartialOrd + Send + Sync,
    O: Send,
    PP: SearchPostProcess<V, &'q [T], O> + Send + Sync,
    OB: SearchOutputBuffer<O> + Send + ?Sized,
{
    // The Hamming kernel accumulates the number of differing bits in a u32.
    if query.len() > u32::MAX as usize {
        return Err(ANNError::message("binary query dimension exceeds u32::MAX"));
    }
    let mut signature = BoxedBitSlice::<1, Binary>::new_boxed(query.len());
    let Ok(()) = BinaryQuantizer.compress_into(query, signature.reborrow_mut());

    // Grow only as eligible signatures arrive, including when k * factor exceeds N.
    let limit = k.get().saturating_mul(rescoring_factor.get());
    let mut shortlist = BinaryHeap::new();
    let mut signatures_scanned = 0;
    for entry in visitor.signatures() {
        let (id, bits) = entry.escalate("binary flat scan must complete")?;
        let distance = Hamming::evaluate(signature.reborrow(), bits).map_err(ANNError::new)?;
        let candidate = (distance.into_inner(), id);
        if shortlist.len() < limit {
            shortlist.push(candidate);
        } else if let Some(mut worst) = shortlist.peek_mut()
            && candidate < *worst
        {
            *worst = candidate;
        }
        signatures_scanned += 1;
    }

    let candidates_to_rescore = shortlist.len();
    let mut best = NeighborPriorityQueue::new(k.get().min(candidates_to_rescore));
    visitor
        .rescore(
            query,
            shortlist.into_iter().map(|(_, id)| id),
            |id, distance| {
                best.insert(Neighbor::new(id, distance));
            },
        )
        .await
        .escalate("binary flat search must finish rescoring its candidates")?;
    let result_count = processor
        .post_process(visitor, query, best.iter(), output)
        .await
        .into_ann_result()?;
    Ok(BinarySearchStats {
        signatures_scanned,
        candidates_to_rescore,
        result_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{graph::glue::CopyIds, utils::VectorRepr};
    use diskann_vector::{PreprocessedDistanceFunction, distance::Metric};

    const QUERY: [f32; 4] = [0.9, 0.3, -0.3, 0.1];
    const VECTORS: [[f32; 4]; 4] = [
        [0.1, 0.3, -0.3, 0.9],
        [0.9, 0.3, -0.3, -0.1],
        [-0.9, 0.3, 0.3, 0.1],
        [-0.9, -0.3, 0.3, -0.1],
    ];

    struct Visitor<'a> {
        // Eligible IDs and their precomputed packed signatures, in scan order.
        rows: &'a [(u32, u8)],
        reads: Vec<u32>,
        max_distance: f32,
    }

    impl Visitor<'_> {
        async fn search(
            &mut self,
            query: &[f32],
            k: usize,
            factor: usize,
            output: &mut Vec<Neighbor<u32>>,
        ) -> ANNResult<BinarySearchStats> {
            binary_knn_search(
                self,
                NonZeroUsize::new(k).unwrap(),
                NonZeroUsize::new(factor).unwrap(),
                CopyIds,
                query,
                output,
            )
            .await
        }
    }

    impl HasId for Visitor<'_> {
        type Id = u32;
    }

    impl BinaryScan<f32> for Visitor<'_> {
        type Error = ANNError;

        fn signatures(
            &mut self,
        ) -> impl Iterator<Item = ANNResult<(u32, BitSlice<'_, 1, Binary>)>> {
            self.rows.iter().map(|(id, byte)| {
                let bits = BitSlice::new(std::slice::from_ref(byte), QUERY.len())
                    .map_err(ANNError::new)?;
                Ok((*id, bits))
            })
        }

        async fn rescore(
            &mut self,
            query: &[f32],
            ids: impl Iterator<Item = u32> + Send,
            mut emit: impl FnMut(u32, f32) + Send,
        ) -> ANNResult<()> {
            let computer = f32::query_distance(query, Metric::CosineNormalized);
            for id in ids {
                self.reads.push(id);
                let vector = VECTORS
                    .get(id as usize)
                    .ok_or_else(|| ANNError::message("missing candidate"))?;
                let distance = computer.evaluate_similarity(vector.as_slice());
                if distance <= self.max_distance {
                    emit(id, distance);
                }
            }
            Ok(())
        }
    }

    #[tokio::test]
    async fn shortlist_then_rescore() {
        // The high nibble is padding. The best exact neighbor has one sign mismatch.
        let rows = [(3, 0b0100), (2, 0b1110), (1, 0b1111_0011), (0, 0b1011)];
        for (factor, expected_id, expected_distance, reads) in [
            (1, 0, 0.64, vec![0]),
            (2, 1, 0.02, vec![0, 1]),
            (usize::MAX, 1, 0.02, vec![0, 1, 2, 3]),
        ] {
            let mut visitor = Visitor {
                rows: &rows,
                reads: vec![],
                max_distance: f32::INFINITY,
            };
            let mut output = Vec::new();
            let stats = visitor
                .search(&QUERY, 1, factor, &mut output)
                .await
                .unwrap();
            assert_eq!(output.len(), 1);
            assert_eq!(*output[0].id(), expected_id);
            assert!((*output[0].distance() - expected_distance).abs() < 1e-5);
            visitor.reads.sort_unstable();
            assert_eq!(visitor.reads, reads);
            assert_eq!(
                stats,
                BinarySearchStats {
                    signatures_scanned: 4,
                    candidates_to_rescore: reads.len(),
                    result_count: 1
                }
            );
        }
        let mut visitor = Visitor {
            rows: &rows,
            reads: vec![],
            max_distance: f32::INFINITY,
        };
        let mut output = Vec::new();
        let stats = visitor.search(&QUERY, 2, 2, &mut output).await.unwrap();
        assert_eq!(stats.candidates_to_rescore, 4);
        assert_eq!(output.iter().map(|n| *n.id()).collect::<Vec<_>>(), [1, 0]);
    }

    #[tokio::test]
    async fn ties_filters_and_short_results() {
        // With zero encoded as 0 the query is 1010. Rows 0 and 2 tie; ID 0 wins.
        let query = [-0.9, 0.3, 0.0, 0.1];
        let rows = [(3, 0b0100), (2, 0b1110), (0, 0b1011)];
        let mut visitor = Visitor {
            rows: &rows,
            reads: vec![],
            max_distance: -1.0,
        };
        let mut output = Vec::new();
        let stats = visitor.search(&query, 1, 1, &mut output).await.unwrap();
        assert_eq!(visitor.reads, [0]);
        assert_eq!(stats.result_count, 0);
        assert!(output.is_empty());

        for eligible in [&rows[..0], &rows[0..1]] {
            visitor.rows = eligible;
            visitor.max_distance = f32::INFINITY;
            let stats = visitor
                .search(&query, usize::MAX, usize::MAX, &mut output)
                .await
                .unwrap();
            assert_eq!(stats.result_count, eligible.len());
            assert_eq!(stats.candidates_to_rescore, eligible.len());
        }
    }

    #[tokio::test]
    async fn failed_stage_does_not_publish_neighbors() {
        let mut visitor = Visitor {
            rows: &[(0, 0b1011), (99, 0b0011)],
            reads: vec![],
            max_distance: f32::INFINITY,
        };
        let mut output = vec![Neighbor::new(42, 0.5)];
        let error = visitor
            .search(&QUERY[..3], 2, 1, &mut output)
            .await
            .unwrap_err();
        assert!(error.is::<diskann_quantization::distances::UnequalLengths>());
        assert!(visitor.reads.is_empty());
        let error = visitor.search(&QUERY, 2, 1, &mut output).await.unwrap_err();
        assert!(error.to_string().contains("missing candidate"));
        assert_eq!(output.len(), 1);
        assert_eq!(output[0].as_tuple(), (42, 0.5));
    }
}
