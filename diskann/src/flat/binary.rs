/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{fmt::Debug, num::NonZeroUsize};

mod dense;
mod encoder;
mod shortlist;
mod split;

pub use dense::DenseSignatures;
pub use encoder::BinarySignatureEncoder;
pub use split::SplitScan;

use diskann_quantization::bits::{Binary, BitSlice, BoxedBitSlice};
use diskann_utils::{Reborrow, ReborrowMut, future::SendFuture};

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
/// use diskann::flat::BinarySignatureEncoder;
/// use diskann_quantization::bits::{Binary, MutBitSlice};
///
/// let vector = [0.9f32, 0.3, -0.3, 0.0];
/// let mut bytes = [0u8; 1];
/// let row = MutBitSlice::<1, Binary>::new(&mut bytes[..], vector.len())?;
/// let encoder = BinarySignatureEncoder::for_type::<f32>(vector.len(), 42)?;
/// encoder.encode_into(&vector, row)?;
/// assert_eq!(bytes, [0b0011]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait BinaryScan<T>: HasId + Send + Sync {
    /// Errors reading signatures or scoring candidate IDs.
    type Error: ToRanked + Debug + Send + Sync + 'static;

    /// Return the encoder used to build this snapshot's signatures. New unsigned
    /// indexes must return their index-owned rotated encoder; the default reads
    /// existing raw-sign indexes, including unsigned ones, in their original basis.
    fn signature_encoder(&self) -> &BinarySignatureEncoder {
        &BinarySignatureEncoder::Raw
    }

    /// Optional bulk view of exactly the rows that `signatures` would yield for
    /// this query, in increasing ID order. Return `None` for filtered or fallible
    /// streams unless the view already satisfies the same eligibility guarantees.
    fn dense_signatures(&self) -> ANNResult<Option<DenseSignatures<'_, Self::Id>>> {
        Ok(None)
    }

    /// Visit each eligible ID once, borrowing its packed signature. Apply ID and metadata
    /// filters here so excluded records do not consume shortlist slots. Build signatures
    /// with the index's [`BinarySignatureEncoder`] on logical coordinates.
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
/// Sign mismatches are weighted by query magnitude (see
/// [`QueryWeightedHamming`](diskann_quantization::binary::QueryWeightedHamming)).
/// A factor from 1 through 11 uses a bounded heap; 12 and above uses a score
/// histogram and rescores in increasing ID order. Set the factor per query.
/// At most `k * rescoring_factor` IDs reach the second stage. Smaller IDs win Hamming
/// ties at the cutoff. Only rescored distances are passed to `processor`. A true neighbor
/// discarded by the prefilter cannot occur in the result. The query contains logical
/// coordinates, even if the visitor stores vectors in a different format.
///
/// # Errors
/// Returns an error for unequal dimensions, queries exceeding `u32::MAX` dimensions,
/// non-finite query coordinates, or failures during scanning, rescoring or post-processing. Neither scan stage writes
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
    T: num_traits::AsPrimitive<f64> + Send + Sync,
    O: Send,
    PP: SearchPostProcess<V, &'q [T], O> + Send + Sync,
    OB: SearchOutputBuffer<O> + Send + ?Sized,
{
    let scorer = visitor.signature_encoder().weighted_query(query)?;
    search_by_signature(
        visitor,
        k,
        rescoring_factor,
        processor,
        query,
        output,
        shortlist::Scores::Weighted(&scorer),
    )
    .await
}

/// Use ordinary Hamming distance with the same candidate budget, selection policy
/// and exact rescoring as [`binary_knn_search`].
///
/// # Errors
/// Returns an error for unequal or unsupported dimensions or visitor/processor failures.
pub async fn unweighted_binary_knn_search<'q, V, T, O, PP, OB>(
    visitor: &mut V,
    k: NonZeroUsize,
    rescoring_factor: NonZeroUsize,
    processor: PP,
    query: &'q [T],
    output: &mut OB,
) -> ANNResult<BinarySearchStats>
where
    V: BinaryScan<T>,
    T: num_traits::AsPrimitive<f64> + Default + PartialOrd + Send + Sync,
    O: Send,
    PP: SearchPostProcess<V, &'q [T], O> + Send + Sync,
    OB: SearchOutputBuffer<O> + Send + ?Sized,
{
    // The Hamming kernel accumulates the number of differing bits in a u32.
    if query.len() > u32::MAX as usize {
        return Err(ANNError::message("binary query dimension exceeds u32::MAX"));
    }
    let mut signature = BoxedBitSlice::<1, Binary>::new_boxed(query.len());
    visitor
        .signature_encoder()
        .encode_into(query, signature.reborrow_mut())?;

    search_by_signature(
        visitor,
        k,
        rescoring_factor,
        processor,
        query,
        output,
        shortlist::Scores::Unweighted(signature.reborrow()),
    )
    .await
}

/// Explicitly weighted FP32 entry point for [`binary_knn_search`].
///
/// # Errors
/// See [`binary_knn_search`].
pub async fn weighted_binary_knn_search<'q, V, O, PP, OB>(
    visitor: &mut V,
    k: NonZeroUsize,
    rescoring_factor: NonZeroUsize,
    processor: PP,
    query: &'q [f32],
    output: &mut OB,
) -> ANNResult<BinarySearchStats>
where
    V: BinaryScan<f32>,
    O: Send,
    PP: SearchPostProcess<V, &'q [f32], O> + Send + Sync,
    OB: SearchOutputBuffer<O> + Send + ?Sized,
{
    binary_knn_search(visitor, k, rescoring_factor, processor, query, output).await
}

async fn search_by_signature<'q, V, T, O, PP, OB>(
    visitor: &mut V,
    k: NonZeroUsize,
    rescoring_factor: NonZeroUsize,
    processor: PP,
    query: &'q [T],
    output: &mut OB,
    scores: shortlist::Scores<'_>,
) -> ANNResult<BinarySearchStats>
where
    V: BinaryScan<T>,
    T: Send + Sync,
    O: Send,
    PP: SearchPostProcess<V, &'q [T], O> + Send + Sync,
    OB: SearchOutputBuffer<O> + Send + ?Sized,
{
    let max_score = scores.max(query.len());
    let dense = if rescoring_factor.get() >= shortlist::FIRST_HISTOGRAM_FACTOR
        && let Ok(max) = u16::try_from(max_score)
        && let Some(view) = visitor.dense_signatures()?
    {
        Some(view.select(
            query.len(),
            k.get().saturating_mul(rescoring_factor.get()),
            max,
            &scores,
        )?)
    } else {
        None
    };
    let (ids, signatures_scanned) = if let Some(selected) = dense {
        selected
    } else {
        let entries = visitor.signatures().map(|entry| {
            let (id, bits) = entry.escalate("binary flat scan must complete")?;
            Ok((id, scores.distance(bits).map_err(ANNError::new)?))
        });
        shortlist::select(entries, k, rescoring_factor, max_score)?
    };

    let candidates_to_rescore = ids.len();
    let mut best = NeighborPriorityQueue::new(k.get().min(candidates_to_rescore));
    // Merging a batch amortizes shifts in large queues and preserves the
    // arrival order semantics for ties. Avoid the buffer on small searches.
    const BATCH: usize = 1024;
    let batched = k.get() >= 256 && candidates_to_rescore >= 2 * BATCH;
    let mut pending = Vec::with_capacity(if batched { BATCH } else { 0 });
    visitor
        .rescore(query, ids.into_iter(), |id, distance| {
            let neighbor = Neighbor::new(id, distance);
            if batched {
                pending.push(neighbor);
                if pending.len() == BATCH {
                    best.batch_insert(&mut pending);
                }
            } else {
                best.insert(neighbor);
            }
        })
        .await
        .escalate("binary flat search must finish rescoring its candidates")?;
    if !pending.is_empty() {
        best.batch_insert(&mut pending);
    }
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
            unweighted_binary_knn_search(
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
    async fn weighting_changes_the_shortlist_and_preserves_rescoring() {
        let mut visitor = Visitor {
            rows: &[(3, 0b0011), (0, 0b1010)],
            reads: Vec::new(),
            max_distance: f32::INFINITY,
        };
        let mut output = Vec::<Neighbor<u32>>::new();
        visitor.search(&QUERY, 1, 1, &mut output).await.unwrap();
        assert_eq!(visitor.reads, [0]);
        visitor.reads.clear();
        output.clear();
        let stats = binary_knn_search(
            &mut visitor,
            NonZeroUsize::MIN,
            NonZeroUsize::MIN,
            CopyIds,
            &QUERY,
            &mut output,
        )
        .await
        .unwrap();
        assert_eq!(visitor.reads, [3]);
        assert_eq!(stats.candidates_to_rescore, 1);
        assert_eq!(*output[0].id(), 3);
        assert_eq!(
            *output[0].distance(),
            f32::query_distance(&QUERY, Metric::CosineNormalized)
                .evaluate_similarity(VECTORS[3].as_slice())
        );
        let before = output[0].as_tuple();
        assert!(
            weighted_binary_knn_search(
                &mut visitor,
                NonZeroUsize::MIN,
                NonZeroUsize::MIN,
                CopyIds,
                &[f32::NAN; 4],
                &mut output
            )
            .await
            .is_err()
        );
        assert!(
            weighted_binary_knn_search(
                &mut visitor,
                NonZeroUsize::MIN,
                NonZeroUsize::MIN,
                CopyIds,
                &QUERY[..3],
                &mut output
            )
            .await
            .is_err()
        );
        assert_eq!(output[0].as_tuple(), before);
        output.clear();
        visitor.reads.clear();
        weighted_binary_knn_search(
            &mut visitor,
            NonZeroUsize::MIN,
            NonZeroUsize::MIN,
            CopyIds,
            &[0.0; 4],
            &mut output,
        )
        .await
        .unwrap();
        assert_eq!(visitor.reads, [0]);
        assert_eq!(*output[0].id(), 0);
    }

    #[tokio::test]
    async fn default_histogram_respects_sparse_ids_and_errors_before_publishing() {
        // More than 12 eligible IDs, deliberately unordered, all tied. Only IDs 0..11
        // may reach the second stage. The mock rescorer records IDs before it reads them.
        let rows: Vec<_> = (0u32..15).rev().map(|id| (id, 0b0000)).collect();
        let mut v = Visitor {
            rows: &rows,
            reads: Vec::new(),
            max_distance: f32::INFINITY,
        };
        let mut output = vec![Neighbor::new(42, 0.5)];
        let result = binary_knn_search(
            &mut v,
            NonZeroUsize::MIN,
            NonZeroUsize::new(12).unwrap(),
            CopyIds,
            &[0.; 4],
            &mut output,
        )
        .await;
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("missing candidate")
        );
        assert_eq!(v.reads, [0, 1, 2, 3, 4]);
        assert_eq!(output[0].as_tuple(), (42, 0.5));
        v.reads.clear();
        assert!(
            binary_knn_search(
                &mut v,
                NonZeroUsize::MIN,
                NonZeroUsize::new(12).unwrap(),
                CopyIds,
                &QUERY[..3],
                &mut output
            )
            .await
            .unwrap_err()
            .is::<diskann_quantization::distances::UnequalLengths>()
        );
        assert!(v.reads.is_empty());
    }

    #[tokio::test]
    async fn unsigned_rotation_selects_by_transformed_weights_and_rescores_the_original_query() {
        use diskann_quantization::bits::MutBitSlice;
        struct UnsignedVisitor {
            encoder: BinarySignatureEncoder,
            codes: Vec<u8>,
            reads: Vec<u32>,
        }
        impl HasId for UnsignedVisitor {
            type Id = u32;
        }
        fn vector(id: u32) -> [u8; 8] {
            std::array::from_fn(|i| (1 + (id * (i as u32 + 3) * 17 + i as u32 * 37) % 251) as u8)
        }
        let query = [1, 52, 3, 14, 59, 26, 53, 5];
        impl BinaryScan<u8> for UnsignedVisitor {
            type Error = ANNError;
            fn signature_encoder(&self) -> &BinarySignatureEncoder {
                &self.encoder
            }
            fn signatures(
                &mut self,
            ) -> impl Iterator<Item = ANNResult<(u32, BitSlice<'_, 1, Binary>)>> {
                self.codes
                    .iter()
                    .enumerate()
                    .rev()
                    .filter(|(i, _)| i % 3 != 0)
                    .map(|(i, b)| {
                        Ok((i as u32, BitSlice::new(std::slice::from_ref(b), 8).unwrap()))
                    })
            }
            async fn rescore(
                &mut self,
                query: &[u8],
                ids: impl Iterator<Item = u32> + Send,
                mut emit: impl FnMut(u32, f32) + Send,
            ) -> ANNResult<()> {
                assert_eq!(query, &[1, 52, 3, 14, 59, 26, 53, 5]);
                for id in ids {
                    self.reads.push(id);
                    let d: f32 = vector(id)
                        .iter()
                        .zip(query)
                        .map(|(&x, &q)| (f32::from(x) - f32::from(q)).powi(2))
                        .sum();
                    emit(id, d);
                }
                Ok(())
            }
        }
        let encoder = BinarySignatureEncoder::for_type::<u8>(8, 42).unwrap();
        let mut codes = vec![0; 64];
        for (i, b) in codes.iter_mut().enumerate() {
            encoder
                .encode_into(
                    &vector(i as u32),
                    MutBitSlice::new(std::slice::from_mut(b), 8).unwrap(),
                )
                .unwrap();
        }
        // Compute independent references from the actual SphericalQ transform, including weights.
        let BinarySignatureEncoder::Rotated(t) = &encoder else {
            unreachable!()
        };
        let mut rotated = [0.0; 8];
        t.transform_into(
            &mut rotated,
            &query.map(f32::from),
            diskann_quantization::alloc::ScopedAllocator::new(
                &diskann_quantization::alloc::GlobalAllocator,
            ),
        )
        .unwrap();
        let max = rotated.iter().copied().map(f32::abs).fold(0.0, f32::max);
        let mut v = UnsignedVisitor {
            encoder,
            codes,
            reads: Vec::new(),
        };
        for weighted in [false, true] {
            let mut reference: Vec<_> = v
                .codes
                .iter()
                .enumerate()
                .filter(|(i, _)| i % 3 != 0)
                .map(|(id, &b)| {
                    let score: u64 = rotated
                        .iter()
                        .enumerate()
                        .filter(|(i, x)| ((b >> i) & 1 != 0) != (**x > 0.))
                        .map(|(_, x)| {
                            if weighted {
                                (15.0 * (f64::from(x.abs()) / f64::from(max))).round_ties_even()
                                    as u64
                            } else {
                                1
                            }
                        })
                        .sum();
                    (score, id as u32)
                })
                .collect();
            reference.sort_unstable();
            for f in [11, 12] {
                v.reads.clear();
                let mut output = Vec::<Neighbor<u32>>::new();
                let factor = NonZeroUsize::new(f).unwrap();
                let stats = if weighted {
                    binary_knn_search(
                        &mut v,
                        NonZeroUsize::MIN,
                        factor,
                        CopyIds,
                        &query,
                        &mut output,
                    )
                    .await
                } else {
                    unweighted_binary_knn_search(
                        &mut v,
                        NonZeroUsize::MIN,
                        factor,
                        CopyIds,
                        &query,
                        &mut output,
                    )
                    .await
                }
                .unwrap();
                let mut want: Vec<_> = reference.iter().take(f).map(|x| x.1).collect();
                want.sort_unstable();
                if f == 11 {
                    v.reads.sort_unstable();
                }
                assert_eq!(v.reads, want);
                assert_eq!(stats.signatures_scanned, reference.len());
                assert_eq!(stats.candidates_to_rescore, f);
                assert_eq!(output.len(), 1);
            }
        }
    }

    #[tokio::test]
    async fn packed_visitor_is_optional_and_preserves_output_on_invalid_shape() {
        struct Packed<'a> {
            visitor: Visitor<'a>,
            bytes: [u8; 2],
            dim: usize,
            allow: bool,
        }
        impl HasId for Packed<'_> {
            type Id = u32;
        }
        impl BinaryScan<f32> for Packed<'_> {
            type Error = ANNError;
            fn dense_signatures(&self) -> ANNResult<Option<DenseSignatures<'_, u32>>> {
                assert!(self.allow, "heap must read the iterator");
                DenseSignatures::new(&self.bytes, 2, self.dim, |row| row as u32 * 2).map(Some)
            }
            fn signatures(
                &mut self,
            ) -> impl Iterator<Item = ANNResult<(u32, BitSlice<'_, 1, Binary>)>> {
                assert!(!self.allow, "bulk scan must bypass the iterator");
                self.visitor.signatures()
            }
            async fn rescore(
                &mut self,
                query: &[f32],
                ids: impl Iterator<Item = u32> + Send,
                emit: impl FnMut(u32, f32) + Send,
            ) -> ANNResult<()> {
                self.visitor.rescore(query, ids, emit).await
            }
        }
        let mut v = Packed {
            visitor: Visitor {
                rows: &[(0, 1), (2, 2)],
                reads: Vec::new(),
                max_distance: f32::INFINITY,
            },
            bytes: [1, 2],
            dim: 4,
            allow: true,
        };
        let mut output = Vec::<Neighbor<u32>>::new();
        for f in [12, 11] {
            v.allow = f == 12;
            v.visitor.reads.clear();
            output.clear();
            let stats = binary_knn_search(
                &mut v,
                NonZeroUsize::MIN,
                NonZeroUsize::new(f).unwrap(),
                CopyIds,
                &QUERY,
                &mut output,
            )
            .await
            .unwrap();
            assert_eq!(stats.signatures_scanned, 2);
            assert_eq!(stats.candidates_to_rescore, 2);
            v.visitor.reads.sort_unstable();
            assert_eq!(v.visitor.reads, [0, 2]);
        }
        let before = output[0].as_tuple();
        v.allow = true;
        v.dim = 7;
        v.visitor.reads.clear();
        let err = binary_knn_search(
            &mut v,
            NonZeroUsize::MIN,
            NonZeroUsize::new(12).unwrap(),
            CopyIds,
            &QUERY,
            &mut output,
        )
        .await
        .unwrap_err();
        assert!(err.is::<diskann_quantization::distances::UnequalLengths>());
        assert_eq!(output[0].as_tuple(), before);
        assert!(v.visitor.reads.is_empty());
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
