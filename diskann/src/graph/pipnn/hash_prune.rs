/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Merge leaf edges by direction. Each source keeps a reservoir of at most
//! `l_max` neighbors, with one neighbor per direction hash. A closer edge can
//! replace a neighbor in the same direction or the farthest neighbor of a full
//! reservoir. Equal distances keep the earlier edge.
//!
//! Each source has one lock. The block pool gives each reservoir storage as
//! it grows. Only the job with the source lock can access those blocks.

mod block_pool;

use crate::{ANNResult, graph::AdjacencyList};
use diskann_utils::views::rowmajor::{self, Matrix};
use diskann_wide::{
    SIMDMask, SIMDPartialEq, SIMDVector,
    arch::{self, Target},
};
use rayon::prelude::*;

use self::block_pool::{BLOCK_LEN, Group, Row};
use super::{
    HashPruneConfig,
    dataset::inner::Dataset,
    lsh::{Sketch, Sketches},
    simd::Simd,
    topk::Candidate,
};

/// The length and the farthest position each fit in one byte.
pub(super) const MAX_RESERVOIR_LEN: usize = u8::MAX as usize;

// Even full reservoirs fit the group's block index space. The block pool
// checks this bound against its block length at compile time.
pub(super) const GROUP_SIZE: usize = 2048;

#[derive(Default)]
struct Reservoir {
    len: u8,
    // Only a full reservoir can evict an entry. Before that neither field
    // participates in selection.
    farthest_idx: u8,
    farthest_dist: u16,
}

/// Truncate the distance to bfloat16. Flip the sign bit of positive values
/// and all bits of negative values so unsigned comparisons also order negative
/// inner-product distances. Both zeros have the same key.
fn distance_key(distance: f32) -> u16 {
    let bits = (distance.to_bits() >> 16) as u16;
    if bits > 0x8000 { !bits } else { bits | 0x8000 }
}

impl Row<'_> {
    /// Scan full hash vectors, but never match an unused lane in the last block.
    #[inline]
    fn find_hash<A: Simd>(&self, arch: A, hash: u16) -> Option<usize> {
        let target = A::i16x8::splat(arch, hash as i16);
        let len = usize::from(self.state.len);
        for k in 0..len.div_ceil(BLOCK_LEN) {
            let hashes = A::i16x8::from_array(arch, self.block(k).hashes);
            if let Some(lane) = hashes.eq_simd(target).first() {
                let idx = k * BLOCK_LEN + lane;
                return (idx < len).then_some(idx);
            }
        }
        None
    }

    /// Keep the first slot on a farthest-distance tie, including across blocks.
    fn update_farthest(&mut self) {
        let len = usize::from(self.state.len);
        let mut max = (0, 0);
        for k in 0..len.div_ceil(BLOCK_LEN) {
            let used = (len - k * BLOCK_LEN).min(BLOCK_LEN);
            for (lane, &distance) in self.block(k).distances[..used].iter().enumerate() {
                if distance > max.0 {
                    max = (distance, (k * BLOCK_LEN + lane) as u8);
                }
            }
        }
        (self.state.farthest_dist, self.state.farthest_idx) = max;
    }

    /// Reject a distant edge before computing its direction. A tie in the
    /// compact sketch can require two full dot products.
    #[inline]
    fn insert<A: Simd>(
        &mut self,
        arch: A,
        neighbor: u32,
        distance: f32,
        direction: impl FnOnce() -> u16,
    ) {
        // A negative NaN would otherwise sort before every numeric key.
        if distance.is_nan() {
            return;
        }
        let key = distance_key(distance);
        let len = self.state.len;
        let full = len == self.capacity();
        if full && key >= self.state.farthest_dist {
            return;
        }

        let hash = direction();
        if let Some(index) = self.find_hash(arch, hash) {
            let block = self.block_mut(index / BLOCK_LEN);
            let lane = index % BLOCK_LEN;
            if key < block.distances[lane] {
                block.distances[lane] = key;
                block.neighbors[lane] = neighbor;
                if full && index == usize::from(self.state.farthest_idx) {
                    self.update_farthest();
                }
            }
            return;
        }

        // A new direction takes the next slot or displaces the farthest
        // neighbor. Only an append can need an extra block.
        let index = usize::from(if full { self.state.farthest_idx } else { len });
        let block = index / BLOCK_LEN;
        let lane = index % BLOCK_LEN;
        if !full && lane == 0 && block != 0 {
            self.claim_overflow(block);
        }
        let block = self.block_mut(block);
        block.hashes[lane] = hash as i16;
        block.distances[lane] = key;
        block.neighbors[lane] = neighbor;
        if !full {
            self.state.len += 1;
        }
        if self.state.len == self.capacity() {
            self.update_farthest();
        }
    }

    /// Keep slot order for RobustPrune. Without RobustPrune, sort by the
    /// truncated distance key and break ties by neighbor ID.
    fn extract(&self, nearest: Option<usize>, scratch: &mut Vec<(u16, u32)>) -> AdjacencyList<u32> {
        let len = usize::from(self.state.len);
        let count = len.min(nearest.unwrap_or(len));
        let mut list = AdjacencyList::new();
        let mut ids = list.resize(count);
        scratch.clear();
        for k in 0..len.div_ceil(BLOCK_LEN) {
            let first = k * BLOCK_LEN;
            let used = (len - first).min(BLOCK_LEN);
            let block = self.block(k);
            if nearest.is_some() {
                scratch.extend(
                    block.distances[..used]
                        .iter()
                        .copied()
                        .zip(block.neighbors.iter().copied()),
                );
            } else {
                ids[first..first + used].copy_from_slice(&block.neighbors[..used]);
            }
        }
        if nearest.is_some() {
            scratch.sort_unstable();
            for (id, &(_, neighbor)) in ids.iter_mut().zip(scratch.iter()) {
                *id = neighbor;
            }
        }
        // A given neighbor always has the same hash for this source. Each
        // hash occupies at most one slot, so the IDs are unique.
        ids.finish(count);
        list
    }
}

pub(super) struct HashPrune {
    groups: Vec<Group>,
    sketches: Sketches,
}

impl HashPrune {
    pub(super) fn new(data: &dyn Dataset, config: &HashPruneConfig) -> ANNResult<Self> {
        // Keep the directions independent of the seed for leader sampling.
        const HYPERPLANE_SEED: u64 = 42;
        let sketches = Sketches::new(data, config.num_hash_planes, HYPERPLANE_SEED)?;
        let points = data.nrows();
        let groups = (0..points)
            .step_by(GROUP_SIZE)
            .map(|first| Group::new((points - first).min(GROUP_SIZE), config.capacity()))
            .collect();
        Ok(Self { groups, sketches })
    }

    #[inline]
    fn source(&self, id: u32) -> (&Group, usize) {
        let id = id as usize;
        (&self.groups[id / GROUP_SIZE], id % GROUP_SIZE)
    }

    /// A leaf lists both directions of each selected pair in local IDs.
    /// Use those IDs to compare sketches and store only dataset IDs.
    pub(super) fn add_leaf(
        &self,
        ids: &[u32],
        points: rowmajor::Ref<'_, f32>,
        edges: &[Vec<Candidate>],
        sketches: &mut Vec<Sketch>,
    ) {
        debug_assert_eq!(ids.len(), points.nrows());
        debug_assert_eq!(ids.len(), edges.len());
        self.sketches.gather(ids, sketches);
        arch::dispatch(Leaf {
            reservoirs: self,
            ids,
            points,
            edges,
            sketches,
        });
    }

    /// Stop all updates and release the sketches before allocating output
    /// rows. Each job then consumes one group in source order.
    pub(super) fn into_lists(self, nearest: Option<usize>) -> Vec<AdjacencyList<u32>> {
        drop(self.sketches);
        self.groups
            .into_par_iter()
            .flat_map_iter(|group| {
                let mut scratch = Vec::new();
                (0..group.len()).map(move |source| {
                    group.with_row(source, |row| row.extract(nearest, &mut scratch))
                })
            })
            .collect()
    }
}

/// One SIMD dispatch covers all the pairs of the leaf. The points and
/// sketches share the same leaf-local order.
struct Leaf<'a> {
    reservoirs: &'a HashPrune,
    ids: &'a [u32],
    points: rowmajor::Ref<'a, f32>,
    edges: &'a [Vec<Candidate>],
    sketches: &'a [Sketch],
}

impl<A: Simd> Target<A, ()> for Leaf<'_> {
    #[inline]
    fn run(self, arch: A) {
        // Overlap the two dependent reads. Fetch the directory first and
        // the blocks four sources later, without taking a second lock.
        const LOOKAHEAD: usize = 4;
        for (source, &id) in self.ids.iter().enumerate() {
            if let Some(&next) = self.ids.get(source + 2 * LOOKAHEAD) {
                let (group, index) = self.reservoirs.source(next);
                group.prefetch_row(index);
            }
            if let Some(&next) = self.ids.get(source + LOOKAHEAD) {
                let (group, index) = self.reservoirs.source(next);
                group.prefetch_blocks(index);
            }
            let neighbors = &self.edges[source];
            if neighbors.is_empty() {
                continue;
            }
            let (group, index) = self.reservoirs.source(id);
            group.with_row(index, |row| {
                for edge in neighbors {
                    let target = edge.local_idx as usize;
                    row.insert(arch, self.ids[target], edge.distance, || {
                        self.reservoirs.sketches.relative_hash(
                            arch,
                            self.points,
                            self.sketches,
                            source,
                            target,
                        )
                    });
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::graph::pipnn::test_support::{ArchCheck, for_each_arch};
    use diskann_wide::ARCH;

    impl Group {
        fn add(&self, source: usize, hash: u16, neighbor: u32, distance: f32) {
            self.with_row(source, |row| row.insert(ARCH, neighbor, distance, || hash));
        }

        fn extract(
            &self,
            source: usize,
            nearest: Option<usize>,
            scratch: &mut Vec<(u16, u32)>,
        ) -> AdjacencyList<u32> {
            self.with_row(source, |row| row.extract(nearest, scratch))
        }
    }

    #[test]
    fn distance_keys_order_signed_scores_and_truncate_instead_of_rounding() {
        let distances = [f32::NEG_INFINITY, -2.0, -1.0, 0.0, 1.0, 2.0, f32::INFINITY];
        let keys = distances.map(distance_key);
        assert!(keys.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(distance_key(-0.0), distance_key(0.0));

        // The bfloat16 step at 1 is 1/128. Just below the next step, rounding
        // would change the key but truncation must leave it at 1.
        let next = 1.0_f32 + 1.0 / 128.0;
        assert_eq!(distance_key(next.next_down()), distance_key(1.0));
        assert!(distance_key(1.0) < distance_key(next));
    }

    #[test]
    fn only_a_closer_neighbor_replaces_a_direction() {
        let group = Group::new(1, 3);
        group.add(0, 7, 20, -1.0);
        group.add(0, 7, 30, -2.0);
        group.add(0, 7, 10, -2.001); // Same bfloat16 key.
        group.add(0, 7, 40, -1.5);

        assert_eq!(&*group.extract(0, None, &mut Vec::new()), &[30]);
    }

    #[test]
    fn a_full_reservoir_refreshes_the_threshold_after_replacement_and_eviction() {
        let group = Group::new(1, 3);
        group.add(0, 1, 1, 4.0);
        group.add(0, 2, 2, 3.0);
        group.add(0, 3, 3, 3.0);
        // Replace direction 1. The two remaining farthest entries tie at 3.
        group.add(0, 1, 4, 1.0);
        group.add(0, 4, 5, 3.0); // No closer than the threshold.
        group.add(0, 5, 6, 2.0); // Evict the first 3.
        assert_eq!(&*group.extract(0, None, &mut Vec::new()), &[4, 6, 3]);

        group.add(0, 6, 7, 2.5); // Evict the remaining 3.
        group.add(0, 7, 8, 2.75); // Now too far.
        assert_eq!(&*group.extract(0, None, &mut Vec::new()), &[4, 6, 7]);
    }

    #[test]
    fn a_partial_block_never_matches_an_evicted_hash_in_its_padding() {
        let group = Group::new(1, 1);
        group.add(0, 0, 1, 3.0);
        group.add(0, u16::MAX, 2, 2.0);
        group.add(0, 0, 3, 1.0);

        assert_eq!(&*group.extract(0, None, &mut Vec::new()), &[3]);
    }

    #[test]
    fn nearest_extraction_breaks_ties_by_id_and_reuses_scratch_across_rows() {
        let group = Group::new(3, 4);
        let mut scratch = Vec::new();
        group.add(0, 1, 30, 1.0);
        group.add(0, 2, 20, 1.0);
        group.add(0, 3, 40, 0.5);
        group.add(1, 9, 10, 5.0);

        assert_eq!(&*group.extract(0, Some(2), &mut scratch), &[40, 20]);
        assert_eq!(&*group.extract(1, Some(2), &mut scratch), &[10]);
        assert!(group.extract(2, Some(2), &mut scratch).is_empty());
    }

    #[test]
    fn neither_sign_of_nan_can_claim_or_replace_a_direction() {
        let group = Group::new(1, 2);
        group.add(0, 7, 1, 1.0);
        group.add(0, 7, 2, -f32::NAN);
        group.add(0, 9, 3, f32::NAN);

        assert_eq!(&*group.extract(0, None, &mut Vec::new()), &[1]);
    }

    #[test]
    fn parallel_rows_claim_disjoint_blocks() {
        // Each source crosses two block boundaries. A shared block would
        // replace one row's IDs with the IDs of another row.
        let count = 2 * BLOCK_LEN + 1;
        let group = Group::new(2, count);
        std::thread::scope(|scope| {
            for source in 0..2 {
                let group = &group;
                scope.spawn(move || {
                    for i in 0..count {
                        group.prefetch_row(1 - source);
                        group.prefetch_blocks(1 - source);
                        group.add(source, i as u16, (source * count + i) as u32, 1.0);
                    }
                });
            }
        });

        assert_eq!(
            &*group.extract(0, None, &mut Vec::new()),
            (0..count as u32).collect::<Vec<_>>()
        );
        assert_eq!(
            &*group.extract(1, None, &mut Vec::new()),
            (count as u32..2 * count as u32).collect::<Vec<_>>()
        );
    }

    #[test]
    fn only_active_hash_lanes_match() {
        struct Check;
        impl ArchCheck for Check {
            fn check<A: Simd>(&self, arch: A) {
                let group = Group::new(1, 17);
                group.with_row(0, |row| {
                    assert_eq!(row.find_hash(arch, 0), None);
                    for i in 0..17 {
                        let hash = u16::MAX - i;
                        row.insert(arch, u32::from(i), 1.0, || hash);
                        assert_eq!(row.find_hash(arch, hash), Some(usize::from(i)));
                        // Zero occurs in every unused lane of a fresh block.
                        assert_eq!(row.find_hash(arch, 0), None);
                    }
                });
            }
        }
        for_each_arch(&Check);
    }

    #[test]
    fn the_last_source_can_fill_the_last_block_of_a_full_group() {
        // All block IDs, including the last one, must address disjoint slots.
        // A wrapped index would overwrite a neighbor of the first source.
        let group = Group::new(GROUP_SIZE, MAX_RESERVOIR_LEN);
        for source in 0..GROUP_SIZE {
            for hash in 0..MAX_RESERVOIR_LEN {
                let neighbor = (source * MAX_RESERVOIR_LEN + hash) as u32;
                group.add(source, hash as u16, neighbor, hash as f32);
            }
        }
        let mut scratch = Vec::new();
        for source in [0, GROUP_SIZE - 1] {
            let first = (source * MAX_RESERVOIR_LEN) as u32;
            let expected: Vec<_> = (first..first + MAX_RESERVOIR_LEN as u32).collect();

            assert_eq!(&*group.extract(source, None, &mut scratch), expected);
        }
    }

    #[test]
    fn interleaved_sources_keep_the_closest_distinct_directions_across_blocks() {
        // Each new direction is closer than the preceding direction. A full
        // row must drop the oldest direction. Repeated directions then replace
        // every retained neighbor without growing the row.
        for capacity in [1, 7, 8, 9, 15, 16, 17, 63, 64, 65, 254, 255] {
            let group = Group::new(2, capacity);
            let mut scratch = Vec::new();
            for i in 0..=capacity {
                let distance = (capacity + 1 - i) as f32;
                group.add(0, i as u16, i as u32 + 1, distance);
                group.add(1, i as u16, 1000 + i as u32, distance);
            }
            for i in 1..=capacity {
                group.add(0, i as u16, u32::MAX - i as u32, -(i as f32));
            }

            let nearest = group.extract(0, Some(capacity), &mut scratch);
            let other = group.extract(1, Some(capacity), &mut scratch);

            let expected: Vec<_> = (1..=capacity as u32).rev().map(|i| u32::MAX - i).collect();
            let unchanged: Vec<_> = (1..=capacity as u32).rev().map(|i| 1000 + i).collect();
            assert_eq!(&*nearest, expected, "capacity={capacity}");
            assert_eq!(&*other, unchanged, "capacity={capacity}");
        }
    }
}
