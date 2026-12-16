/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Streaming top-k selection for scored neighbors.
//! Borrow a heap or reservoir as a collector to reuse its buffer across scans.
//! Dropping the result iterator leaves it empty, even if some results were skipped.
//!
//! ```rust
//! use std::num::NonZeroUsize;
//! use diskann::neighbor::{Neighbor, topk::{Collector, Reservoir}};
//!
//! let mut best = Reservoir::new(NonZeroUsize::new(2).unwrap());
//! for (id, distance) in [(0, 3.0), (1, 1.0), (2, 1.0)] {
//!     best.insert(Neighbor::new(id, distance));
//! }
//! assert!(best.finish().map(Neighbor::as_tuple).eq([(2, 1.0), (1, 1.0)]));
//! ```

use std::{cmp::Ordering, collections::BinaryHeap, num::NonZeroUsize};

use super::{Neighbor, NeighborPriorityQueue, ord};

/// Keeps the best neighbors in a stream of distinct IDs. NaN distances are ignored.
/// At equal distances (including signed zeros), later arrivals take precedence both
/// in the output order and at the top-k boundary.
pub trait Collector<I> {
    /// Consider a scored neighbor for inclusion.
    fn insert(&mut self, neighbor: Neighbor<I>);
    /// Yield the retained neighbors in increasing distance order.
    fn finish(self) -> impl Iterator<Item = Neighbor<I>> + Send;
}

impl<I: PartialEq + std::fmt::Debug + Copy + Send + Sync> Collector<I> for &mut NeighborPriorityQueue<I> {
    fn insert(&mut self, neighbor: Neighbor<I>) {
        NeighborPriorityQueue::insert(self, neighbor);
    }

    fn finish(self) -> impl Iterator<Item = Neighbor<I>> + Send {
        self.iter()
    }
}

/// Tracks a single best neighbor without allocating.
#[derive(Debug, Clone)]
pub struct Top1<I> {
    best: Option<Neighbor<I>>,
}

impl<I> Default for Top1<I> {
    fn default() -> Self {
        Self { best: None }
    }
}

impl<I: Send> Collector<I> for Top1<I> {
    #[inline]
    fn insert(&mut self, neighbor: Neighbor<I>) {
        let distance = *neighbor.distance();
        // Accept infinities even before any finite candidate, and replace ties
        // (including signed zero) to preserve the queue's later-arrival preference.
        if !distance.is_nan()
            && self
                .best
                .as_ref()
                .is_none_or(|best| distance <= *best.distance())
        {
            self.best = Some(neighbor);
        }
    }

    fn finish(self) -> impl Iterator<Item = Neighbor<I>> + Send {
        self.best.into_iter()
    }
}

#[derive(Debug, Clone)]
struct Entry<I> {
    neighbor: Neighbor<I>,
    // Preserve the sorted queue's preference for later arrivals on distance ties.
    arrival: usize,
}

impl<I> PartialEq for Entry<I> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl<I> Eq for Entry<I> {}
impl<I> PartialOrd for Entry<I> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl<I> Ord for Entry<I> {
    fn cmp(&self, other: &Self) -> Ordering {
        // Insertion excludes NaNs. Signed zeros tie, as in NeighborPriorityQueue.
        ord::fast_distance(&self.neighbor, &other.neighbor)
            .then_with(|| other.arrival.cmp(&self.arrival))
    }
}

/// Bounded max-heap. Its root supplies the distance cutoff once the heap is full.
/// Replacing the root costs O(log k).
#[derive(Debug, Clone)]
pub struct Heap<I> {
    entries: BinaryHeap<Entry<I>>,
    k: NonZeroUsize,
    arrival: usize,
}

impl<I> Heap<I> {
    /// Create an empty heap for the best `k` neighbors.
    pub fn new(k: NonZeroUsize) -> Self {
        Self {
            entries: BinaryHeap::new(),
            k,
            arrival: 0,
        }
    }

    /// Discard candidates from an unfinished scan and keep the allocation for reuse.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.arrival = 0;
    }

    fn take_worst_first(&mut self) -> Vec<Entry<I>> {
        let mut sorted = std::mem::take(&mut self.entries).into_vec();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        self.arrival = 0;
        sorted
    }
}

impl<I: Send> Collector<I> for Heap<I> {
    #[inline]
    fn insert(&mut self, neighbor: Neighbor<I>) {
        let distance = *neighbor.distance();
        if distance.is_nan() {
            return;
        }
        if self.entries.len() == self.k.get()
            && self
                .entries
                .peek()
                .is_some_and(|worst| distance > *worst.neighbor.distance())
        {
            return;
        }
        let entry = Entry {
            neighbor,
            arrival: self.arrival,
        };
        self.arrival += 1;
        if self.entries.len() < self.k.get() {
            self.entries.push(entry);
        } else if let Some(mut worst) = self.entries.peek_mut() {
            *worst = entry;
        }
    }

    fn finish(mut self) -> impl Iterator<Item = Neighbor<I>> + Send {
        self.take_worst_first()
            .into_iter()
            .rev()
            .map(|entry| entry.neighbor)
    }
}

impl<I: Send> Collector<I> for &mut Heap<I> {
    #[inline]
    fn insert(&mut self, neighbor: Neighbor<I>) {
        (**self).insert(neighbor);
    }

    fn finish(self) -> impl Iterator<Item = Neighbor<I>> + Send {
        HeapResults {
            sorted: self.take_worst_first(),
            heap: &mut self.entries,
        }
    }
}

// Return the allocation even when post-processing stops before consuming all results.
struct HeapResults<'a, I> {
    sorted: Vec<Entry<I>>,
    heap: &'a mut BinaryHeap<Entry<I>>,
}

impl<I> Iterator for HeapResults<'_, I> {
    type Item = Neighbor<I>;

    fn next(&mut self) -> Option<Self::Item> {
        self.sorted.pop().map(|entry| entry.neighbor)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.sorted.iter().size_hint()
    }
}

impl<I> Drop for HeapResults<'_, I> {
    fn drop(&mut self) {
        self.sorted.clear();
        *self.heap = std::mem::take(&mut self.sorted).into();
    }
}

/// Buffers up to `2 * k` candidates in arbitrary order. When full, a linear-time
/// partition keeps the best `k` and tightens the distance cutoff. An arrival index
/// breaks ties at the partition boundary. Only the final survivors are sorted.
#[derive(Debug, Clone)]
pub struct Reservoir<I> {
    entries: Vec<Entry<I>>,
    k: NonZeroUsize,
    limit: NonZeroUsize,
    arrival: usize,
    threshold: f32,
}

impl<I> Reservoir<I> {
    /// Grow the buffer on demand when a scan yields fewer candidates than requested.
    pub fn new(k: NonZeroUsize) -> Self {
        // A short scan may yield far fewer candidates than the requested k.
        const MAX_INITIAL_ENTRIES: usize = 256;
        let limit = k.saturating_add(k.get());
        Self {
            entries: Vec::with_capacity(limit.get().min(MAX_INITIAL_ENTRIES)),
            k,
            limit,
            arrival: 0,
            threshold: f32::INFINITY,
        }
    }

    /// Discard candidates from an unfinished scan and keep the allocation for reuse.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.arrival = 0;
        self.threshold = f32::INFINITY;
    }

    #[cold]
    fn grow(&mut self, len: usize) {
        // Double the buffer, capping its final growth at the shrink limit.
        self.entries.reserve_exact(len.min(self.limit.get() - len));
    }

    #[cold]
    fn shrink(&mut self) {
        let (_, pivot, _) = self.entries.select_nth_unstable(self.k.get() - 1);
        self.threshold = *pivot.neighbor.distance();
        self.entries.truncate(self.k.get());
    }

    fn sort_results(&mut self) {
        if self.entries.len() > self.k.get() {
            self.shrink();
        }
        self.entries.sort_unstable();
    }
}

impl<I: Send> Collector<I> for Reservoir<I> {
    #[inline]
    fn insert(&mut self, neighbor: Neighbor<I>) {
        let distance = *neighbor.distance();
        if distance.is_nan() || distance > self.threshold {
            return;
        }
        let len = self.entries.len();
        if len == self.entries.capacity() {
            self.grow(len);
        }
        self.entries.push(Entry {
            neighbor,
            arrival: self.arrival,
        });
        self.arrival += 1;
        if self.entries.len() == self.limit.get() {
            self.shrink();
        }
    }

    fn finish(mut self) -> impl Iterator<Item = Neighbor<I>> + Send {
        self.sort_results();
        self.entries.into_iter().map(|entry| entry.neighbor)
    }
}

impl<I: Send> Collector<I> for &mut Reservoir<I> {
    #[inline]
    fn insert(&mut self, neighbor: Neighbor<I>) {
        (**self).insert(neighbor);
    }

    fn finish(self) -> impl Iterator<Item = Neighbor<I>> + Send {
        self.sort_results();
        self.arrival = 0;
        self.threshold = f32::INFINITY;
        self.entries.drain(..).map(|entry| entry.neighbor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_queue_collector_accepts_an_empty_result_limit() {
        let mut queue = NeighborPriorityQueue::new(0);
        let mut collector = &mut queue;
        Collector::insert(&mut collector, Neighbor::new(1, 0.0));
        assert!(collector.finish().next().is_none());
    }

    #[test]
    fn entry_order_uses_arrival_to_break_distance_ties() {
        let entry = |id, distance, arrival| Entry {
            neighbor: Neighbor::new(id, distance),
            arrival,
        };
        let first = entry(1, 0.0, 0);
        let later = entry(2, -0.0, 1);
        assert!(first == entry(2, -0.0, 0));
        assert!(later < first);
    }

    #[test]
    fn short_scan_with_large_k_keeps_the_reservoir_small() {
        let mut reservoir = Reservoir::new(NonZeroUsize::MAX);
        let count = 300_u32;
        for id in (0..count).rev() {
            reservoir.insert(Neighbor::new(id, id as f32));
        }
        assert!(reservoir.entries.capacity() <= 2 * count as usize);
        assert!(reservoir.finish().map(|n| *n.id()).eq(0..count));
    }

    #[test]
    fn reservoir_growth_stops_at_the_shrink_limit() {
        let k = 1001;
        let mut reservoir = Reservoir::new(NonZeroUsize::new(k).unwrap());
        for id in 0..2 * k {
            reservoir.insert(Neighbor::new(id, 1.0));
        }
        assert_eq!(reservoir.entries.len(), k);
        assert_eq!(reservoir.entries.capacity(), 2 * k);
    }

    #[test]
    fn borrowed_collectors_keep_buffers_after_partial_consumption_and_clear() {
        let k = NonZeroUsize::new(300).unwrap();
        let mut heap = Heap::new(k);
        let mut reservoir = Reservoir::new(k);
        for id in 0..800 {
            let neighbor = Neighbor::new(id, 0.0);
            heap.insert(neighbor);
            reservoir.insert(neighbor);
        }
        let heap_capacity = heap.entries.capacity();
        let reservoir_capacity = reservoir.entries.capacity();
        assert_eq!(*(&mut heap).finish().next().unwrap().id(), 799);
        assert_eq!(*(&mut reservoir).finish().next().unwrap().id(), 799);
        let next = Neighbor::new(1, f32::INFINITY);
        heap.insert(next);
        reservoir.insert(next);
        assert!(
            (&mut heap)
                .finish()
                .map(Neighbor::as_tuple)
                .eq([next.as_tuple()])
        );
        assert!(
            (&mut reservoir)
                .finish()
                .map(Neighbor::as_tuple)
                .eq([next.as_tuple()])
        );
        heap.insert(next);
        reservoir.insert(next);
        heap.clear();
        reservoir.clear();
        assert_eq!((&mut heap).finish().count(), 0);
        assert_eq!((&mut reservoir).finish().count(), 0);
        assert_eq!(heap.entries.capacity(), heap_capacity);
        assert_eq!(reservoir.entries.capacity(), reservoir_capacity);
    }

    fn assert_matches_queue(distances: &[f32], k: usize) {
        let mut reference = NeighborPriorityQueue::new(k);
        let k = NonZeroUsize::new(k).unwrap();
        let mut heap = Heap::new(k);
        let mut reservoir = Reservoir::new(k);
        let mut top1 = Top1::default();
        for (id, &distance) in distances.iter().enumerate() {
            let neighbor = Neighbor::new(id as u128, distance);
            reference.insert(neighbor);
            heap.insert(neighbor);
            reservoir.insert(neighbor);
            top1.insert(neighbor);
        }
        let bits = |n: Neighbor<u128>| (*n.id(), n.distance().to_bits());
        let expected: Vec<_> = reference.iter().map(bits).collect();
        assert_eq!(
            top1.finish().map(bits).collect::<Vec<_>>(),
            expected.iter().take(1).copied().collect::<Vec<_>>()
        );
        assert_eq!(heap.finish().map(bits).collect::<Vec<_>>(), expected);
        assert_eq!(reservoir.finish().map(bits).collect::<Vec<_>>(), expected);
    }

    #[test]
    fn matches_sorted_queue_across_orders_and_boundaries() {
        use rand::{Rng, SeedableRng, rngs::StdRng};
        let mut rng = StdRng::seed_from_u64(0x1824_99af);
        let random: Vec<f32> = (0..4097).map(|_| rng.random_range(-2.0..2.0)).collect();
        let ties: Vec<f32> = random.iter().map(|d| (d * 8.0).floor()).collect();
        let mut ascending = random.clone();
        ascending.sort_by(f32::total_cmp);
        let descending: Vec<_> = ascending.iter().rev().copied().collect();
        for distances in [&random, &ties, &ascending, &descending] {
            for k in [1, 2, 10, 99, 100, 101, 1000, 4096, 5000] {
                assert_matches_queue(distances, k);
            }
        }
    }

    #[test]
    fn empty_nan_infinity_and_signed_zero() {
        for k in [1, 3, 10, 100] {
            assert_matches_queue(&[], k);
            assert_matches_queue(&[f32::NAN; 257], k);
            let distances: Vec<_> = [
                f32::NAN,
                f32::NEG_INFINITY,
                0.0,
                -0.0,
                1.0,
                f32::INFINITY,
                0.0,
                -0.0,
            ]
            .into_iter()
            .cycle()
            .take(1025)
            .collect();
            assert_matches_queue(&distances, k);
            assert_matches_queue(&[f32::INFINITY; 257], k);
            assert_matches_queue(
                &[0.0, -0.0]
                    .into_iter()
                    .cycle()
                    .take(257)
                    .collect::<Vec<_>>(),
                k,
            );
        }
    }
}
