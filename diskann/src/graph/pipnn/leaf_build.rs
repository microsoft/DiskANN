/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Leaf construction: select the nearest neighbors inside each leaf and merge
//! them into one candidate list per data point.
//!
//! A leaf job gathers the vectors of its points as `f32`. The leaf kernel then
//! selects the `k` nearest leaf points of each point. The job groups the selected
//! pairs by source in both directions. It holds one lock per source update,
//! since overlapping leaves can add edges to the same point in parallel.

use std::sync::{Mutex, PoisonError};

use crate::{ANNResult, graph::AdjacencyList};
use diskann_utils::{
    object_pool::{AsPooled, ObjectPool},
    views::rowmajor::{self, Matrix, MatrixMut},
};
use rayon::prelude::*;

use super::{
    dataset::inner::Dataset, hash_prune::HashPrune, kernels::Kernels,
    leaf_kernel::LeafKernelWorkspace, lsh::Sketch, topk::Candidate,
};

/// Scratch for one leaf job.
///
/// Each buffer keeps the largest allocation that the job needed, and takes
/// the shape of the current leaf.
#[derive(Default)]
pub(super) struct LeafBuffers {
    points: rowmajor::Resizable<f32>,
    neighbors: rowmajor::Resizable<Candidate>,
    local_adjacency: Vec<Vec<Candidate>>,
    kernel_workspace: LeafKernelWorkspace,
    sketches: Vec<Sketch>,
}

impl AsPooled<()> for LeafBuffers {
    fn create(_: ()) -> Self {
        Self::default()
    }

    fn modify(&mut self, _: ()) {
        // Each leaf sets the active shape before it reads any scratch.
    }
}

/// Share scratch across subtrees. A new set per batch makes the allocator
/// retain many leaf distance matrices after the corresponding leaves are gone.
pub(super) type LeafBufferPool = ObjectPool<LeafBuffers>;

impl LeafBuffers {
    /// Shape the buffers for a leaf of `point_count` points that selects
    /// `leaf_k` neighbors each, and clear the edge lists of those points.
    fn prepare(
        &mut self,
        point_count: usize,
        dimension_count: usize,
        leaf_k: usize,
    ) -> ANNResult<()> {
        self.points.resize(point_count, dimension_count)?;
        self.neighbors.resize(point_count, leaf_k)?;
        if self.local_adjacency.len() < point_count {
            self.local_adjacency.resize_with(point_count, Vec::new);
        }
        self.local_adjacency[..point_count]
            .iter_mut()
            .for_each(Vec::clear);
        Ok(())
    }
}

/// Direct merge keeps each distinct neighbor ID. HashPrune keeps the nearest
/// neighbor of each direction, up to the reservoir capacity.
pub(super) enum Merge {
    Direct(Vec<Mutex<AdjacencyList<u32>>>),
    HashPrune(HashPrune),
}

impl Merge {
    pub(super) fn direct(point_count: usize) -> Self {
        Self::Direct(
            (0..point_count)
                .map(|_| Mutex::new(AdjacencyList::new()))
                .collect(),
        )
    }

    /// Each job releases the point IDs of its leaf after adding its edges.
    pub(super) fn add_leaves(
        &self,
        data: &dyn Dataset,
        kernels: &dyn Kernels,
        leaves: Vec<Vec<u32>>,
        requested_k: usize,
        buffers: &LeafBufferPool,
    ) -> ANNResult<()> {
        leaves.into_par_iter().try_for_each_init(
            || buffers.get_ref(()),
            |buffers, point_ids| {
                add_leaf_candidates(data, kernels, &point_ids, requested_k, buffers, self)
            },
        )
    }

    /// Direct merge passes all distinct IDs to RobustPrune in insertion order.
    /// Only a HashPrune build without RobustPrune requests the nearest IDs.
    pub(super) fn into_lists(self, nearest: Option<usize>) -> Vec<AdjacencyList<u32>> {
        match self {
            Self::Direct(lists) => lists
                .into_iter()
                .map(|list| list.into_inner().unwrap_or_else(PoisonError::into_inner))
                .collect(),
            Self::HashPrune(reservoirs) => reservoirs.into_lists(nearest),
        }
    }
}

/// Add the selected pairs of one leaf to the candidate lists.
///
/// The IDs of a leaf are distinct dataset rows, so `points x dimensions` is not
/// larger than the dataset.
fn add_leaf_candidates(
    data: &dyn Dataset,
    kernels: &dyn Kernels,
    point_ids: &[u32],
    requested_k: usize,
    buffers: &mut LeafBuffers,
    merge: &Merge,
) -> ANNResult<()> {
    let point_count = point_ids.len();
    // A point has at most `point_count - 1` other points in its leaf. Wider rows
    // would hold only empty slots.
    let leaf_k = requested_k.min(point_count.saturating_sub(1));
    if leaf_k == 0 {
        return Ok(());
    }

    buffers.prepare(point_count, data.dimensions(), leaf_k)?;
    data.gather(point_ids, buffers.points.as_view_mut())?;
    kernels.select_leaf_neighbors(
        buffers.points.as_view(),
        buffers.neighbors.as_view_mut(),
        &mut buffers.kernel_workspace,
    )?;

    let edges = &mut buffers.local_adjacency[..point_count];
    add_symmetric_neighbors(buffers.neighbors.as_view(), edges);
    match merge {
        Merge::Direct(candidates) => {
            for (&point_id, additions) in point_ids.iter().zip(edges) {
                let mut list = candidates[point_id as usize]
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                for neighbor in additions {
                    list.push(point_ids[neighbor.local_idx as usize]);
                }
            }
        }
        Merge::HashPrune(reservoirs) => reservoirs.add_leaf(
            point_ids,
            buffers.points.as_view(),
            edges,
            &mut buffers.sketches,
        ),
    }
    Ok(())
}

/// Group edges by leaf position. Both merges discard repeated edges, including
/// a pair that both endpoints selected with the same distance.
fn add_symmetric_neighbors(
    neighbors: rowmajor::Ref<'_, Candidate>,
    local_adjacency: &mut [Vec<Candidate>],
) {
    for (source, source_neighbors) in neighbors.rows().enumerate() {
        for &neighbor in source_neighbors {
            // The kernel leaves empty slots for unrankable pairs.
            if !neighbor.is_assigned() {
                continue;
            }
            let target = neighbor.local_idx as usize;
            // The kernel never selects a point for itself, and the IDs of a leaf
            // are unique, so no list gets a self edge.
            local_adjacency[source].push(neighbor);
            local_adjacency[target].push(Candidate::new(source as u32, neighbor.distance));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::pipnn::{
        Dataset as _,
        dataset::Rows,
        kernels,
        test_support::{both_directions, edges},
    };
    use diskann_vector::distance::Metric;
    use rand::{Rng, SeedableRng, rngs::StdRng};
    use std::collections::BTreeSet;

    fn build_leaf_candidates(
        data: &dyn Dataset,
        kernels: &dyn Kernels,
        leaves: Vec<Vec<u32>>,
        requested_k: usize,
    ) -> ANNResult<Vec<AdjacencyList<u32>>> {
        let merge = Merge::direct(data.nrows());
        let buffers = LeafBufferPool::new((), 0, None);
        merge.add_leaves(data, kernels, leaves, requested_k, &buffers)?;
        Ok(merge.into_lists(None))
    }

    /// Build L2 candidates from one-dimensional points.
    fn build_1d(x: &[f32], leaves: Vec<Vec<u32>>, k: usize) -> Vec<Vec<u32>> {
        let dimensions = 1;
        let data = rowmajor::Ref::try_from_data(x, x.len(), dimensions).unwrap();
        let candidates = build_leaf_candidates(
            Rows::new(data, Metric::L2).backend().dataset(),
            &*kernels::select(Metric::L2),
            leaves,
            k,
        )
        .unwrap();
        candidates.into_iter().map(Vec::from).collect()
    }

    /// Build the candidates of one leaf, given as `(point ID, value)` pairs in
    /// leaf order. Points outside the leaf are NaN, so a read of a wrong row
    /// drops edges and fails the test.
    fn build_one_leaf(leaf: &[(u32, f32)], k: usize) -> Vec<Vec<u32>> {
        let len = leaf
            .iter()
            .map(|&(id, _)| id as usize + 1)
            .max()
            .unwrap_or(0);
        let mut x = vec![f32::NAN; len];
        for &(id, value) in leaf {
            x[id as usize] = value;
        }
        let ids = leaf.iter().map(|&(id, _)| id).collect();
        build_1d(&x, vec![ids], k)
    }

    #[test]
    fn selected_pairs_add_global_ids_in_both_directions() {
        // (point ID, one-dimensional vector) pairs, in leaf order.
        let leaf = [(7, 0.0), (2, 1.0), (5, 3.0), (0, 7.0)];
        // Nearest pairs: 7 picks 2 and 5; 2 picks 7 and 5;
        // 5 picks 2 and 7; 0 picks 5 and 2.
        let k = 2;
        let expected = both_directions([(2, 7), (5, 7), (2, 5), (0, 5), (0, 2)]);

        let actual = build_one_leaf(&leaf, k);

        assert_eq!(edges(&actual), expected);
    }

    #[test]
    fn should_build_leaf_candidates_successfully() {
        // The main path of leaf build: multi-dimensional rows, leaves of 1 to 64
        // points that overlap, k cut to the leaf size, and one thread that reuses
        // its buffers across leaf sizes.
        let point_count = 300;
        let dimensions = 16;
        let seed = 1290;
        let leaf_count = 40;
        let max_leaf_size = 64;
        let k = 2;
        let mut rng = StdRng::seed_from_u64(seed);
        let values: Vec<f32> = (0..point_count * dimensions)
            .map(|_| rng.random())
            .collect();
        let data =
            rowmajor::Ref::try_from_data(values.as_slice(), point_count, dimensions).unwrap();
        // The stride 11 is coprime to 300, so no leaf repeats a point.
        let leaves: Vec<Vec<u32>> = (0..leaf_count)
            .map(|j| {
                let size = 1 + (j * 13) % max_leaf_size;
                (0..size)
                    .map(|i| ((j * 7 + i * 11) % point_count) as u32)
                    .collect()
            })
            .collect();
        assert!(
            leaves.iter().any(|leaf| leaf.len() == 1),
            "fixture must contain a single-point leaf"
        );
        assert!(
            leaves.iter().any(|leaf| leaf.len() == 2),
            "fixture must contain a two-point leaf below k + 1"
        );

        let squared_l2 = |source: u32, target: u32| {
            data.row(source as usize)
                .iter()
                .zip(data.row(target as usize))
                .map(|(&a, &b)| {
                    let delta = f64::from(a) - f64::from(b);
                    delta * delta
                })
                .sum::<f64>()
        };
        let mut expected = BTreeSet::new();
        let mut selected_pairs = BTreeSet::new();
        let mut pair_selected_in_different_leaves = false;
        for leaf in &leaves {
            let mut leaf_pairs = BTreeSet::new();
            for &source in leaf {
                let mut nearest: Vec<_> = leaf
                    .iter()
                    .copied()
                    .filter(|&target| target != source)
                    .map(|target| (target, squared_l2(source, target)))
                    .collect();
                nearest.sort_unstable_by(|left, right| left.1.total_cmp(&right.1));
                for (target, _) in nearest.into_iter().take(k.min(leaf.len() - 1)) {
                    expected.extend([(source, target), (target, source)]);
                    leaf_pairs.insert((source.min(target), source.max(target)));
                }
            }
            // Count a pair once per leaf; selection from both ends is not overlap.
            for pair in leaf_pairs {
                pair_selected_in_different_leaves |= !selected_pairs.insert(pair);
            }
        }
        assert!(
            pair_selected_in_different_leaves,
            "the oracle must select a pair in two different leaves"
        );

        let actual = build_leaf_candidates(
            Rows::new(data, Metric::L2).backend().dataset(),
            &*kernels::select(Metric::L2),
            leaves,
            k,
        )
        .unwrap();

        let actual: Vec<Vec<u32>> = actual.into_iter().map(Vec::from).collect();
        assert_eq!(edges(&actual), expected, "seed {seed}");
    }

    #[test]
    fn a_pair_found_in_several_leaves_is_added_only_once() {
        // x[i] = i² is the one-dimensional vector of point i, so each point's
        // nearest point is an index neighbor.
        let x = [0.0, 1.0, 4.0, 9.0, 16.0];
        // The leaves overlap, and the last one repeats the first.
        let leaves = vec![vec![0, 1, 2], vec![1, 2, 3], vec![2, 3, 4], vec![0, 1, 2]];
        let k = 1;
        // Three leaves find pair 1-2, and two leaves each find 0-1 and 2-3.
        let expected = both_directions([(0, 1), (1, 2), (2, 3), (3, 4)]);

        let actual = build_1d(&x, leaves, k);

        // `edges` panics on a repeated edge.
        assert_eq!(edges(&actual), expected);
    }

    #[test]
    fn k_above_the_leaf_size_selects_every_other_point() {
        // (point ID, one-dimensional vector) pairs, in leaf order.
        let leaf = [(1, 0.0), (3, 2.0), (5, 9.0)];
        let k = leaf.len() + 1;
        let expected = both_directions([(1, 3), (1, 5), (3, 5)]);

        let actual = build_one_leaf(&leaf, k);

        assert_eq!(edges(&actual), expected);
    }

    #[test]
    fn a_single_point_leaf_adds_no_candidates() {
        // (point ID, one-dimensional vector) pairs, in leaf order.
        let leaf = [(0, 3.0)];
        // No other point exists, so the leaf returns without adding candidates.
        let k = 2;

        let actual = build_one_leaf(&leaf, k);

        assert_eq!(actual, [Vec::<u32>::new()]);
    }

    #[test]
    fn unrankable_pairs_add_no_candidates() {
        // x[i] is the one-dimensional vector of point i.
        let x = [0.0, 3.0, f32::NAN];
        let leaf = vec![0, 1, 2];
        let k = leaf.len() - 1;
        // Point 2 is NaN, so its pairs are not rankable.
        let expected = both_directions([(0, 1)]);

        let actual = build_1d(&x, vec![leaf], k);

        assert_eq!(edges(&actual), expected);
    }

    /// Run `add_leaf_candidates` for one leaf of one-dimensional points `x` with
    /// the given buffers, and return the candidate list of each point.
    fn add_one_leaf(x: &[f32], leaf: &[u32], k: usize, buffers: &mut LeafBuffers) -> Vec<Vec<u32>> {
        let dimensions = 1;
        let data = rowmajor::Ref::try_from_data(x, x.len(), dimensions).unwrap();
        let candidates = Merge::direct(x.len());

        add_leaf_candidates(
            Rows::new(data, Metric::L2).backend().dataset(),
            &*kernels::select(Metric::L2),
            leaf,
            k,
            buffers,
            &candidates,
        )
        .unwrap();

        candidates
            .into_lists(None)
            .into_iter()
            .map(Vec::from)
            .collect()
    }

    #[test]
    fn overlapping_leaves_keep_the_closest_point_in_a_shared_direction() {
        // Each leaf pairs point 0 with one positive point. All pairs from
        // point 0 have the same direction, but only point 1 is nearest.
        let values: Vec<_> = (0..=64).map(|i| i as f32).collect();
        let data = rowmajor::Ref::try_from_data(&values[..], values.len(), 1).unwrap();
        let rows = Rows::new(data, Metric::L2);
        let policy = crate::graph::pipnn::HashPruneConfig {
            num_hash_planes: 1,
            l_max: 1,
            final_prune: false,
        };
        let mut expected = vec![vec![0]; values.len()];
        expected[0] = vec![1];
        for threads in [1, 4] {
            let leaves = (1..=64).rev().map(|i| vec![0, i]).collect();
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let merge =
                Merge::HashPrune(HashPrune::new(rows.backend().dataset(), &policy).unwrap());
            let buffers = LeafBufferPool::new((), 0, None);

            let graph = pool.install(|| {
                merge
                    .add_leaves(
                        rows.backend().dataset(),
                        &*kernels::select(Metric::L2),
                        leaves,
                        1,
                        &buffers,
                    )
                    .unwrap();
                merge.into_lists(Some(1))
            });

            let actual: Vec<_> = graph.into_iter().map(Vec::from).collect();
            assert_eq!(actual, expected, "threads={threads}");
        }
    }

    #[test]
    fn hash_prune_maps_leaf_positions_across_groups_and_reuses_scratch() {
        use crate::graph::pipnn::{HashPruneConfig, hash_prune::GROUP_SIZE};

        // Place three points on a line. Point 2 has one neighbor on each
        // side, in different groups. The NaN rows must add no edges.
        let last = GROUP_SIZE as u32;
        let mut values = vec![f32::NAN; GROUP_SIZE + 1];
        values[1] = -1.0;
        values[2] = 0.0;
        values[GROUP_SIZE] = 3.0;
        let data = rowmajor::Ref::try_from_data(&values[..], values.len(), 1).unwrap();
        let rows = Rows::new(data, Metric::L2);
        let policy = HashPruneConfig {
            num_hash_planes: 8,
            l_max: 2,
            final_prune: true,
        };
        let merge = Merge::HashPrune(HashPrune::new(rows.backend().dataset(), &policy).unwrap());
        let mut buffers = LeafBuffers::default();
        let kernels = kernels::select(Metric::L2);
        let expected = both_directions([(1, 2), (2, last)]);

        for leaf in [&[2, 0, 1, 3, last][..], &[2, 1], &[last, 0, 2]] {
            add_leaf_candidates(
                rows.backend().dataset(),
                &*kernels,
                leaf,
                3,
                &mut buffers,
                &merge,
            )
            .unwrap();
        }

        let graph: Vec<_> = merge.into_lists(None).into_iter().map(Vec::from).collect();
        assert_eq!(edges(&graph), expected);
    }

    #[test]
    fn reused_buffers_do_not_carry_edges_between_leaves() {
        // x[i] = i² is the one-dimensional vector of point i, so its nearest
        // neighbors are its index neighbors.
        let x = [0.0, 1.0, 4.0, 9.0, 16.0, 25.0, 36.0];
        let mut buffers = LeafBuffers::default();

        // One thread runs a leaf, a smaller leaf with k above its size, then a
        // third leaf with a larger k. Each call must see only its own points.
        for (leaf, k, expected) in [
            // k = 1 selects one of the three other points of this leaf.
            (
                vec![0, 1, 2, 3],
                1,
                both_directions([(0, 1), (1, 2), (2, 3)]),
            ),
            // k = 2 is above the one other point of this leaf.
            (vec![4, 6], 2, both_directions([(4, 6)])),
            // k = 2 selects both other points of this leaf.
            (vec![1, 3, 5], 2, both_directions([(1, 3), (1, 5), (3, 5)])),
        ] {
            let actual = add_one_leaf(&x, &leaf, k, &mut buffers);

            assert_eq!(edges(&actual), expected, "leaf {leaf:?}, k={k}");
        }
    }
}
