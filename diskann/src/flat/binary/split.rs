/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use super::{BinaryScan, DenseSignatures};
use crate::{ANNError, ANNResult, provider::HasId};
use diskann_quantization::{
    binary::split::{SignSplitCodec, SignSplitStorage},
    bits::{Binary, BitSlice},
};

/// A query-local visitor for unfiltered, zero-based rows. Use the same logical
/// query for the raw-sign prefilter and the scorer. The scorer can capture a
/// prepared query in its native representation (including MinMax8).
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

impl<'a, C: SignSplitCodec, F> SplitScan<'a, C, F>
where
    F: FnMut(&[C::Element]) -> ANNResult<f32>,
{
    /// # Errors
    /// Returns an error if the scratch length differs from the stored row length
    /// or if any row index would exceed the u32 ID range.
    pub fn new(
        store: &'a SignSplitStorage<C>,
        scratch: &'a mut [C::Element],
        score: F,
    ) -> ANNResult<Self> {
        if scratch.len() != store.row_len() {
            return Err(ANNError::message(
                "split scan scratch must hold exactly one row",
            ));
        }
        if u32::try_from(store.len().saturating_sub(1)).is_err() {
            return Err(ANNError::message("split scan row IDs exceed u32"));
        }
        Ok(Self {
            store,
            scratch,
            score,
        })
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
    use crate::{
        flat::{binary_knn_search, unweighted_binary_knn_search},
        graph::glue::CopyIds,
        neighbor::Neighbor,
    };
    use diskann_quantization::binary::split::F16Codec;
    use half::f16;
    use std::num::NonZeroUsize;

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
        let mut scan = SplitScan::new(&store, &mut scratch, |v| Ok(f32::from(v[51]))).unwrap();
        binary_knn_search(&mut scan, k, factor, CopyIds, &query, &mut out)
            .await
            .unwrap();
        assert_eq!(*out[0].id(), 14);
        assert_eq!(*out[0].distance(), 0.);
        out.clear();
        let mut failing = SplitScan::new(&store, &mut scratch, |_| {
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
