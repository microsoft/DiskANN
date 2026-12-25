/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::num::NonZeroUsize;

use super::{
    BinaryScan, BinarySearchStats, DenseSignatures, binary_knn_search, unweighted_binary_knn_search,
};
use crate::{
    ANNError, ANNResult, HasId,
    graph::{SearchOutputBuffer, glue::CopyIds},
};
use diskann_quantization::{
    CompressInto,
    alloc::GlobalAllocator,
    binary::split::{F16Codec, SignSplitCodec, SignSplitStorage},
    bits::{Binary, BitSlice},
    distances,
    minmax::{DataRef, FullQuery, FullQueryRef, MinMax8Codec, MinMaxQuantizer},
};
use diskann_utils::{Reborrow, ReborrowMut};

/// A query-local visitor for unfiltered, zero-based rows. Use the same query
/// for the raw-sign prefilter and the scorer. For MinMax8, use [`MinMax8Scan`].
/// Only shortlisted rows are decoded, all into the same scratch buffer.
///
/// # Example
///
/// ```rust
/// use diskann::{flat::{SplitScan, binary_knn_search}, graph::glue::CopyIds, neighbor::Neighbor};
/// use diskann_quantization::binary::split::{F16Codec, SignSplitStorage};
/// use half::f16;
/// use std::num::NonZeroUsize;
///
/// # async fn example() -> Result<(), Box<dyn std::error::Error>> {
/// let mut rows = SignSplitStorage::new(F16Codec, 2, 2)?;
/// rows.push(&[f16::ONE, f16::from_f32(-1.)])?;
/// rows.push(&[f16::from_f32(-1.), f16::ONE])?;
/// let query = [1.0f32, -1.0];
/// let mut scratch = [f16::ZERO; 2];
/// let mut scan = SplitScan::new(&rows, &mut scratch, |row| {
///     Ok(-row.iter().zip(query).map(|(x, y)| x.to_f32() * y).sum::<f32>())
/// })?;
/// let mut out: Vec<Neighbor<u32>> = Vec::new();
/// let one = NonZeroUsize::MIN;
/// binary_knn_search(&mut scan, one, one, CopyIds, &query, &mut out).await?;
/// assert_eq!(*out[0].id(), 0);
/// # Ok(())
/// # }
/// # tokio::runtime::Builder::new_current_thread().build().unwrap().block_on(example()).unwrap();
/// ```
pub struct SplitScan<'a, C: SignSplitCodec, F> {
    store: &'a SignSplitStorage<C>,
    scratch: &'a mut [C::Element],
    score: F,
}

impl<'a, F> SplitScan<'a, F16Codec, F>
where
    F: FnMut(&[half::f16]) -> ANNResult<f32>,
{
    /// # Errors
    /// Returns an error if the scratch length differs from the stored row length
    /// or if any row index would exceed the u32 ID range.
    pub fn new(
        store: &'a SignSplitStorage<F16Codec>,
        scratch: &'a mut [half::f16],
        score: F,
    ) -> ANNResult<Self> {
        Self::from_prepared(store, scratch, score)
    }
}

impl<'a, C: SignSplitCodec, F> SplitScan<'a, C, F>
where
    F: FnMut(&[C::Element]) -> ANNResult<f32>,
{
    /// Low-level entry point for queries already in the stored coordinate system.
    /// For transformed rows the caller must apply the index transform to the query
    /// passed to both search stages. [`MinMax8Scan`] does this automatically for MinMax8.
    ///
    /// # Errors
    /// Returns an error for invalid scratch length or row IDs exceeding u32.
    pub fn from_prepared(
        store: &'a SignSplitStorage<C>,
        scratch: &'a mut [C::Element],
        score: F,
    ) -> ANNResult<Self> {
        validate_split_scan(store, scratch)?;
        Ok(Self {
            store,
            scratch,
            score,
        })
    }
}

fn validate_split_scan<C: SignSplitCodec>(
    store: &SignSplitStorage<C>,
    scratch: &[C::Element],
) -> ANNResult<()> {
    if scratch.len() != store.row_len() {
        return Err(ANNError::message(
            "split scan scratch must hold exactly one row",
        ));
    }
    if u32::try_from(store.len().saturating_sub(1)).is_err() {
        return Err(ANNError::message("split scan row IDs exceed u32"));
    }
    Ok(())
}

/// Search MinMax8 rows using the quantizer that produced them. The sign bits
/// represent reconstructed coordinates after the index transform. Both stages
/// borrow the same transformed query, including when the transform changes size.
///
/// # Example
///
/// ```rust
/// # use std::num::NonZeroUsize;
/// use diskann::{flat::MinMax8Scan, neighbor::Neighbor};
/// use diskann_quantization::minmax::{MinMax8Codec, MinMaxIP, MinMaxQuantizer};
/// use diskann_quantization::binary::split::SignSplitStorage;
/// use diskann_vector::PureDistanceFunction;
/// # async fn example(rows: &SignSplitStorage<MinMax8Codec>, quantizer: &MinMaxQuantizer, query: &[f32]) -> diskann::ANNResult<()> {
/// let mut scratch = vec![0; rows.row_len()];
/// let mut scan = MinMax8Scan::new(rows, &mut scratch, quantizer, |q, row| {
///     MinMaxIP::evaluate(q, row)
/// })?;
/// let mut output = Vec::<Neighbor<u32>>::new();
/// scan.search(query, NonZeroUsize::MIN, NonZeroUsize::MIN, &mut output).await?;
/// # Ok(())
/// # }
/// ```
pub struct MinMax8Scan<'a, F> {
    store: &'a SignSplitStorage<MinMax8Codec>,
    scratch: &'a mut [u8],
    quantizer: &'a MinMaxQuantizer,
    query: FullQuery,
    score: F,
}

impl<'a, F> MinMax8Scan<'a, F>
where
    F: FnMut(FullQueryRef<'_>, DataRef<'_, 8>) -> distances::Result<f32> + Send + Sync,
{
    /// Supply the original index quantizer and a distance function such as
    /// [`MinMaxIP`](diskann_quantization::minmax::MinMaxIP). Smaller scores win.
    ///
    /// # Errors
    /// Returns an error for incompatible dimensions, scratch length, row IDs
    /// or query allocation failure.
    pub fn new(
        store: &'a SignSplitStorage<MinMax8Codec>,
        scratch: &'a mut [u8],
        quantizer: &'a MinMaxQuantizer,
        score: F,
    ) -> ANNResult<Self> {
        validate_split_scan(store, scratch)?;
        if store.dim() != quantizer.output_dim() {
            return Err(ANNError::message(
                "MinMax8 store and quantizer dimensions differ",
            ));
        }
        let query = FullQuery::new_in(store.dim(), GlobalAllocator).map_err(ANNError::new)?;
        Ok(Self {
            store,
            scratch,
            quantizer,
            query,
            score,
        })
    }

    /// Accepts original coordinates. The quantizer applies its transform once per search.
    ///
    /// # Errors
    /// Returns an error for invalid query coordinates or scoring failures.
    pub async fn search(
        &mut self,
        query: &[f32],
        k: NonZeroUsize,
        rescoring_factor: NonZeroUsize,
        output: &mut (impl SearchOutputBuffer<u32> + Send + ?Sized),
    ) -> ANNResult<BinarySearchStats> {
        self.run(query, k, rescoring_factor, output, true).await
    }

    /// Uses ordinary Hamming distance with the same query preparation as [`Self::search`].
    ///
    /// # Errors
    /// See [`Self::search`].
    pub async fn unweighted_search(
        &mut self,
        query: &[f32],
        k: NonZeroUsize,
        rescoring_factor: NonZeroUsize,
        output: &mut (impl SearchOutputBuffer<u32> + Send + ?Sized),
    ) -> ANNResult<BinarySearchStats> {
        self.run(query, k, rescoring_factor, output, false).await
    }

    async fn run(
        &mut self,
        query: &[f32],
        k: NonZeroUsize,
        factor: NonZeroUsize,
        output: &mut (impl SearchOutputBuffer<u32> + Send + ?Sized),
        weighted: bool,
    ) -> ANNResult<BinarySearchStats> {
        if query.len() != self.quantizer.dim() {
            return Err(ANNError::message("wrong MinMax8 input dimension"));
        }
        // Subsampling can discard non-finite inputs. The transform itself can also overflow.
        if !query.iter().all(|x| x.is_finite()) {
            return Err(ANNError::message("non-finite MinMax8 query coordinates"));
        }
        self.quantizer
            .compress_into(query, self.query.reborrow_mut())
            .map_err(ANNError::new)?;
        let prepared = self.query.reborrow();
        if !prepared.vector().iter().all(|x| x.is_finite()) {
            return Err(ANNError::message(
                "non-finite transformed MinMax8 coordinates",
            ));
        }
        let score = |row: &[u8]| {
            let data =
                DataRef::<8>::from_canonical_front(row, prepared.len()).map_err(ANNError::new)?;
            (self.score)(prepared, data).map_err(ANNError::new)
        };
        let mut scan = SplitScan {
            store: self.store,
            scratch: self.scratch,
            score,
        };
        if weighted {
            binary_knn_search(&mut scan, k, factor, CopyIds, prepared.vector(), output).await
        } else {
            unweighted_binary_knn_search(&mut scan, k, factor, CopyIds, prepared.vector(), output)
                .await
        }
    }
}

impl<C: SignSplitCodec, F> HasId for SplitScan<'_, C, F> {
    type Id = u32;
}
impl<C, F, T> BinaryScan<T> for SplitScan<'_, C, F>
where
    C: SignSplitCodec + Sync,
    C::Element: Send + Sync,
    F: FnMut(&[C::Element]) -> ANNResult<f32> + Send + Sync,
    T: Send + Sync,
{
    type Error = ANNError;
    fn dense_signatures(&self) -> ANNResult<Option<DenseSignatures<'_, u32>>> {
        Ok(Some(DenseSignatures::new(
            self.store.signatures(),
            self.store.len(),
            self.store.dim(),
            |i| i as u32,
        )?))
    }
    fn signatures(&mut self) -> impl Iterator<Item = ANNResult<(u32, BitSlice<'_, 1, Binary>)>> {
        let dim = self.store.dim();
        self.store
            .signatures()
            .chunks_exact(dim.div_ceil(8))
            .enumerate()
            .map(move |(i, row)| {
                let bits = BitSlice::new(row, dim).map_err(ANNError::new)?;
                Ok((i as u32, bits))
            })
    }
    async fn rescore(
        &mut self,
        _: &[T],
        ids: impl Iterator<Item = u32> + Send,
        mut emit: impl FnMut(u32, f32) + Send,
    ) -> ANNResult<()> {
        // Look ahead without reordering candidates or copying the shortlist.
        const AHEAD: usize = 8;
        let mut pending = [0; AHEAD];
        let mut ids = ids.fuse();
        let mut len = 0;
        for id in ids.by_ref().take(AHEAD) {
            pending[len] = id;
            len += 1;
        }
        let mut score = |id: u32| -> ANNResult<()> {
            self.store
                .decode_into(id as usize, self.scratch)
                .map_err(ANNError::new)?;
            emit(id, (self.score)(self.scratch)?);
            Ok(())
        };
        let mut next = 0;
        for ahead in ids {
            self.store.prefetch(ahead as usize);
            score(std::mem::replace(&mut pending[next], ahead))?;
            next = (next + 1) % AHEAD;
        }
        for &id in pending[next..len].iter().chain(&pending[..next]) {
            score(id)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neighbor::Neighbor;
    use diskann_quantization::{
        algorithms::{
            Transform,
            transforms::{DoubleHadamard, TargetDim},
        },
        minmax::{DataMutRef, MinMaxIP},
        num::POSITIVE_ONE_F32,
    };
    use diskann_vector::PureDistanceFunction;
    use half::f16;
    use rand::{SeedableRng, rngs::StdRng};

    fn minmax_quantizer(target: TargetDim) -> MinMaxQuantizer {
        let rotation = DoubleHadamard::new(
            NonZeroUsize::new(8).unwrap(),
            target,
            &mut StdRng::seed_from_u64(1),
            GlobalAllocator,
        )
        .unwrap();
        MinMaxQuantizer::new(Transform::DoubleHadamard(rotation), POSITIVE_ONE_F32)
    }

    #[tokio::test]
    async fn minmax_prefilter_and_rescore_share_the_index_transform() {
        // With this seed, comparing the raw query to the rotated signatures picks -q.
        let q = [1.0f32, 2., -3., 4., 5., -6., 7., 8.];
        let opposite = q.map(|x| -x);
        for target in [
            TargetDim::Same,
            TargetDim::Override(NonZeroUsize::new(4).unwrap()),
        ] {
            let quantizer = minmax_quantizer(target);
            let dim = quantizer.output_dim();
            let mut store = SignSplitStorage::new(MinMax8Codec, dim, 13).unwrap();
            let mut row = vec![0; store.row_len()];
            for vector in std::iter::repeat_n(&opposite, 12).chain([&q]) {
                let dst = DataMutRef::<8>::from_canonical_front_mut(&mut row, dim).unwrap();
                quantizer.compress_into(vector.as_slice(), dst).unwrap();
                store.push(&row).unwrap();
            }
            let mut scratch = vec![0; store.row_len()];
            let mut scan = MinMax8Scan::new(&store, &mut scratch, &quantizer, |query, row| {
                MinMaxIP::evaluate(query, row)
            })
            .unwrap();
            let k = NonZeroUsize::MIN;
            for query in [&q, &opposite] {
                let mut reference = FullQuery::new_in(dim, GlobalAllocator).unwrap();
                quantizer
                    .compress_into(query.as_slice(), reference.reborrow_mut())
                    .unwrap();
                let expected = (0..store.len())
                    .map(|id| {
                        store.decode_into(id, &mut row).unwrap();
                        let data = DataRef::<8>::from_canonical_front(&row, dim).unwrap();
                        let distance: distances::Result<f32> =
                            MinMaxIP::evaluate(reference.reborrow(), data);
                        distance.unwrap()
                    })
                    .reduce(f32::min)
                    .unwrap();
                for factor in [1, 12] {
                    let factor = NonZeroUsize::new(factor).unwrap();
                    for weighted in [true, false] {
                        let mut out = Vec::<Neighbor<u32>>::new();
                        let stats = if weighted {
                            scan.search(query, k, factor, &mut out).await
                        } else {
                            scan.unweighted_search(query, k, factor, &mut out).await
                        }
                        .unwrap();
                        assert_eq!(stats.candidates_to_rescore, factor.get());
                        assert_eq!(out.len(), 1);
                        assert_eq!(*out[0].distance(), expected);
                        assert_eq!(*out[0].id() == 12, query == &q);
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn minmax_validates_dimensions_and_coordinates_before_scanning() {
        let quantizer = minmax_quantizer(TargetDim::Same);
        let wrong = SignSplitStorage::new(MinMax8Codec, 4, 0).unwrap();
        let mut scratch = vec![0; wrong.row_len()];
        assert!(MinMax8Scan::new(&wrong, &mut scratch, &quantizer, |_, _| Ok(0.)).is_err());
        let store = SignSplitStorage::new(MinMax8Codec, 8, 0).unwrap();
        assert!(MinMax8Scan::new(&store, &mut scratch, &quantizer, |_, _| Ok(0.)).is_err());
        scratch.resize(store.row_len(), 0);
        let mut scan = MinMax8Scan::new(&store, &mut scratch, &quantizer, |_, _| Ok(0.)).unwrap();
        let mut out = vec![Neighbor::new(42u32, 0.5)];
        let k = NonZeroUsize::MIN;
        for invalid in [
            &[0.0f32; 7][..],
            &[f32::NAN; 8],
            &[f32::INFINITY; 8],
            &[f32::MAX; 8],
        ] {
            assert!(scan.search(invalid, k, k, &mut out).await.is_err());
            assert!(
                scan.unweighted_search(invalid, k, k, &mut out)
                    .await
                    .is_err()
            );
            assert_eq!(out[0].as_tuple(), (42, 0.5));
        }
    }

    #[tokio::test]
    async fn dense_and_streamed_candidates_are_scored_from_restored_rows() {
        let mut store = SignSplitStorage::new(F16Codec, 3, 32).unwrap();
        for i in 0..32 {
            let v = if i < 14 { 1. } else { -1. };
            store
                .push(&[
                    f16::from_f32(v),
                    f16::from_f32(i as f32 + 1.),
                    f16::NEG_ZERO,
                ])
                .unwrap();
        }
        let q = [1f32, 1., -1.];
        let k = NonZeroUsize::MIN;
        for f in [2, 12] {
            let factor = NonZeroUsize::new(f).unwrap();
            for weighted in [false, true] {
                let mut scratch = [f16::ZERO; 3];
                let mut calls = 0;
                let mut visitor = SplitScan::new(&store, &mut scratch, |v| {
                    calls += 1;
                    assert_eq!(v[2].to_bits(), f16::NEG_ZERO.to_bits());
                    Ok(-v[1].to_f32())
                })
                .unwrap();
                let mut out: Vec<Neighbor<u32>> = Vec::new();
                let stats = if weighted {
                    binary_knn_search(&mut visitor, k, factor, CopyIds, &q, &mut out).await
                } else {
                    unweighted_binary_knn_search(&mut visitor, k, factor, CopyIds, &q, &mut out)
                        .await
                }
                .unwrap();
                assert_eq!(stats.signatures_scanned, 32);
                assert_eq!(calls, f);
                assert_eq!(*out[0].id(), f as u32 - 1);
            }
        }
        assert!(SplitScan::new(&store, &mut [], |_| Ok(0.)).is_err());
    }
    #[tokio::test]
    async fn prefetch_preserves_order_and_handles_short_tails() {
        let mut store = SignSplitStorage::new(F16Codec, 1, 19).unwrap();
        for id in 0..19 {
            store.push(&[f16::from_f32(id as f32)]).unwrap();
        }
        for n in 0..=19u32 {
            let mut scratch = [f16::ZERO];
            let mut scan = SplitScan::new(&store, &mut scratch, |row| Ok(row[0].to_f32())).unwrap();
            let mut got = Vec::new();
            scan.rescore(&[0f32], (0..n).rev(), |id, score| {
                got.push((id, score as u32))
            })
            .await
            .unwrap();
            assert_eq!(got, (0..n).rev().map(|id| (id, id)).collect::<Vec<_>>());
        }
    }

    #[tokio::test]
    async fn large_shortlist_matches_sequential_queue_and_never_publishes_on_error() {
        use crate::neighbor::NeighborPriorityQueue;
        let mut store = SignSplitStorage::new(F16Codec, 1, 4096).unwrap();
        // All signatures tie. The first stage must choose the earliest rows.
        for i in 0..4096 {
            store.push(&[f16::from_f32((i % 17 + 1) as f32)]).unwrap();
        }
        let k = NonZeroUsize::new(257).unwrap();
        let factor = NonZeroUsize::new(12).unwrap();
        let count = k.get() * factor.get();
        let distance = |v: u32| match v {
            1 => f32::NAN,
            2 => -0.0,
            3 => 0.0,
            _ => v as f32,
        };
        let mut expected = NeighborPriorityQueue::new(k.get());
        for id in 0..count as u32 {
            expected.insert(Neighbor::new(id, distance(id % 17 + 1)));
        }
        for fail_at in [Some(1025), Some(count), None] {
            let mut calls = 0;
            let mut scratch = [f16::ZERO];
            let mut visitor = SplitScan::new(&store, &mut scratch, |row| {
                calls += 1;
                if Some(calls) == fail_at {
                    return Err(ANNError::message("scorer failed"));
                }
                Ok(distance(row[0].to_f32() as u32))
            })
            .unwrap();
            let mut out = Vec::<Neighbor<u32>>::new();
            let result =
                binary_knn_search(&mut visitor, k, factor, CopyIds, &[1.0f32], &mut out).await;
            assert_eq!(calls, fail_at.unwrap_or(count));
            if fail_at.is_some() {
                assert!(result.is_err() && out.is_empty());
            } else {
                assert_eq!(result.unwrap().candidates_to_rescore, count);
                let key = |n: Neighbor<u32>| (*n.id(), n.distance().to_bits());
                assert!(out.into_iter().map(key).eq(expected.iter().map(key)));
            }
        }
    }

    #[tokio::test]
    async fn overflowing_minmax_row_can_win_and_scoring_failures_propagate() {
        use diskann_quantization::minmax::{MinMax8Codec, MinMaxCompensation};
        let meta = MinMaxCompensation {
            dim: 32,
            a: 1.,
            b: -130.,
            n: 0.,
            norm_squared: 0.,
        };
        let mut row = bytemuck::bytes_of(&meta).to_vec();
        row.extend([131; 32]);
        let mut store = SignSplitStorage::new(MinMax8Codec, 32, 15).unwrap();
        for _ in 0..14 {
            store.push(&row).unwrap();
        }
        row[20..].fill(0);
        store.push(&row).unwrap();
        assert_eq!(store.overflow_rows(), 1);
        let mut scratch = vec![0; store.row_len()];
        let mut out: Vec<Neighbor<u32>> = Vec::new();
        let query = [-1f32; 32];
        let k = NonZeroUsize::MIN;
        let factor = NonZeroUsize::new(12).unwrap();
        let mut scan =
            SplitScan::from_prepared(&store, &mut scratch, |v| Ok(f32::from(v[51]))).unwrap();
        binary_knn_search(&mut scan, k, factor, CopyIds, &query, &mut out)
            .await
            .unwrap();
        assert_eq!(*out[0].id(), 14);
        assert_eq!(*out[0].distance(), 0.);
        out.clear();
        let mut failing = SplitScan::from_prepared(&store, &mut scratch, |_| {
            Err(ANNError::message("scorer failed"))
        })
        .unwrap();
        assert!(
            binary_knn_search(&mut failing, k, factor, CopyIds, &query, &mut out)
                .await
                .is_err()
        );
        assert!(out.is_empty());
    }
}
