/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{collections::BinaryHeap, num::NonZeroUsize};

use diskann_quantization::{
    binary::QueryWeightedHamming,
    bits::{Binary, BitSlice},
    distances::{self, Hamming},
};
use diskann_vector::PureDistanceFunction;

use crate::ANNResult;

// The smallest weighted factor measured to benefit from histogram selection on the
// million-row benchmarks. This is a policy choice, not a universal crossover.
pub(super) const FIRST_HISTOGRAM_FACTOR: usize = 12;

pub(super) enum Scores<'a> {
    Weighted(&'a QueryWeightedHamming),
    Unweighted(BitSlice<'a, 1, Binary>),
}

impl Scores<'_> {
    pub(super) fn max(&self, dim: usize) -> u64 {
        match self {
            Self::Weighted(_) => 15 * dim as u64,
            Self::Unweighted(_) => dim as u64,
        }
    }
    #[inline]
    pub(super) fn distance(&self, bits: BitSlice<'_, 1, Binary>) -> distances::Result<u64> {
        match self {
            Self::Weighted(query) => query.distance(bits),
            Self::Unweighted(query) => {
                Hamming::evaluate(*query, bits).map(|d| u64::from(d.into_inner()))
            }
        }
    }
}

pub(super) fn select<I, D>(
    entries: impl Iterator<Item = ANNResult<(I, D)>>,
    k: NonZeroUsize,
    factor: NonZeroUsize,
    max_score: u64,
) -> ANNResult<(Vec<I>, usize)>
where
    I: Ord + Copy,
    D: Ord + Copy + Into<u64>,
{
    let limit = k.get().saturating_mul(factor.get());
    if factor.get() < FIRST_HISTOGRAM_FACTOR {
        let mut scanned = 0;
        let mut heap = BinaryHeap::new();
        for item in entries {
            let (id, score) = item?;
            let candidate = (score, id);
            if heap.len() < limit {
                heap.push(candidate);
            } else if let Some(mut worst) = heap.peek_mut()
                && candidate < *worst
            {
                *worst = candidate;
            }
            scanned += 1;
        }
        return Ok((heap.into_iter().map(|(_, id)| id).collect(), scanned));
    }

    if let Ok(max) = u16::try_from(max_score) {
        // The bound comes from the metric (dim or 15*dim). Store only two score
        // bytes per eligible ID for ordinary embedding dimensions.
        let narrow = entries.map(|entry| entry.map(|(id, d)| (id, d.into() as u16)));
        histogram(narrow, limit, u64::from(max))
    } else {
        histogram(entries, limit, max_score)
    }
}

fn histogram<I: Ord + Copy, D: Ord + Copy + Into<u64>>(
    entries: impl Iterator<Item = ANNResult<(I, D)>>,
    limit: usize,
    max_score: u64,
) -> ANNResult<(Vec<I>, usize)> {
    // Keep counters bounded even for the full supported u32 dimension range. For
    // large scores the coarse bucket identifies an interval; refine that interval
    // by the original (score, ID), so the cutoff is still exact.
    let shift = (u64::BITS - max_score.leading_zeros()).saturating_sub(16);
    let bucket = |d: D| (d.into() >> shift) as usize;
    let capacity = entries.size_hint().0;
    let mut ids = Vec::with_capacity(capacity);
    let mut scores = Vec::with_capacity(capacity);
    // Allocate from the number of eligible rows, never from a potentially enormous k*factor.
    for item in entries {
        let (id, d) = item?;
        ids.push(id);
        scores.push(d);
    }
    let scanned = ids.len();
    if scanned <= limit {
        if !ids.is_sorted() {
            ids.sort_unstable();
        }
        return Ok((ids, scanned));
    }
    let ascending = ids.is_sorted();
    let mut counts = vec![0usize; (max_score >> shift) as usize + 1];
    for &d in &scores {
        counts[bucket(d)] += 1;
    }
    let (cutoff, mut remaining) = cutoff(&counts, limit);
    let mut winners = Vec::with_capacity(limit);
    if ascending && shift == 0 {
        // Common case: filtering an ascending stream preserves ID order, even with holes.
        for (id, d) in ids.into_iter().zip(scores) {
            let b = bucket(d);
            if b < cutoff {
                winners.push(id);
            } else if b == cutoff && remaining != 0 {
                remaining -= 1;
                winners.push(id);
            }
        }
    } else {
        let mut boundary = Vec::with_capacity(counts[cutoff]);
        for (id, d) in ids.into_iter().zip(scores) {
            match bucket(d).cmp(&cutoff) {
                std::cmp::Ordering::Less => winners.push(id),
                std::cmp::Ordering::Equal => boundary.push((d, id)),
                std::cmp::Ordering::Greater => (),
            }
        }
        if boundary.len() > remaining {
            boundary.select_nth_unstable(remaining);
            boundary.truncate(remaining);
        }
        winners.extend(boundary.into_iter().map(|(_, id)| id));
        winners.sort_unstable();
    }
    Ok((winners, scanned))
}

// Requires 0 < limit <= sum(counts).
pub(super) fn cutoff(counts: &[usize], mut limit: usize) -> (usize, usize) {
    let mut cutoff = 0;
    while counts[cutoff] < limit {
        limit -= counts[cutoff];
        cutoff += 1;
    }
    (cutoff, limit)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_strategies_match_score_then_id_order() {
        for max in [0u64, 15, 65_535, 65_536, 15 * u64::from(u32::MAX)] {
            let mut rows: Vec<_> = (0..257u32)
                .map(|i| (i * 7 + 99, max.saturating_sub(u64::from(i % 7))))
                .collect();
            for reverse in [false, true] {
                if reverse {
                    rows.reverse();
                }
                for factor in [1, 11, 12, 13, 256, usize::MAX] {
                    let k = NonZeroUsize::new(2).unwrap();
                    let limit = k.get().saturating_mul(factor);
                    let (mut got, scanned) = select(
                        rows.iter().copied().map(Ok),
                        k,
                        NonZeroUsize::new(factor).unwrap(),
                        max,
                    )
                    .unwrap();
                    assert_eq!(scanned, rows.len());
                    if factor >= 12 {
                        assert!(got.is_sorted());
                    } else {
                        got.sort_unstable();
                    }
                    let mut reference = rows.clone();
                    reference.sort_unstable_by_key(|&(id, score)| (score, id));
                    let mut want: Vec<_> = reference.iter().take(limit).map(|r| r.0).collect();
                    want.sort_unstable();
                    assert_eq!(got, want);
                }
            }
        }
    }
}
