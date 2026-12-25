/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! SPANN-style Hierarchical Balanced Clustering (HBC).
//!
//! Partitions a corpus top-down by recursively splitting any cluster whose size
//! exceeds [`HbcParams::max_cluster_size`] using size-penalized balanced
//! k-means. The result is a set of leaf centroids whose cluster sizes are
//! bounded and balanced, ready to be indexed by the in-memory Vamana centroid
//! graph.

use diskann_providers::utils::{ParallelIteratorInPool, RayonThreadPool};
use diskann_utils::views::{Matrix, MatrixView};
use rand::{rngs::StdRng, Rng, SeedableRng};
use rayon::prelude::*;

use crate::{
    cluster::{normalize, sq_l2},
    params::HbcParams,
    GraphIvfError, Result,
};

/// Minimum points in a single node before its assignment step is fanned out
/// across the thread pool.
const PARALLEL_POINT_THRESHOLD: usize = 2048;

/// Chunk size when parallelizing a single large node's assignment step.
const POINT_CHUNK: usize = 256;

/// Frontier size threshold below which we process nodes sequentially with inner
/// point-level parallelism, and at or above which we parallelize across nodes.
const PARALLEL_FRONTIER_THRESHOLD: usize = 8;

/// Outcome of attempting to split one internal HBC node.
enum NodeSplit {
    /// The node could not be partitioned into two or more non-empty children
    /// (e.g. all points coincide), so it becomes a leaf.
    Leaf(Vec<u32>),
    /// Non-empty child partitions produced by balanced k-means.
    Children(Vec<Vec<u32>>),
}

/// Partition `data` with Hierarchical Balanced Clustering and return the
/// resulting leaf centroids (`num_leaves x dim`).
///
/// The centroid order is deterministic for a given `(data, params, normalize,
/// seed)` regardless of thread count.
pub(crate) fn hierarchical_balanced_clustering(
    data: MatrixView<'_, f32>,
    params: &HbcParams,
    normalize_centroids: bool,
    seed: u64,
    pool: &RayonThreadPool,
) -> Result<Matrix<f32>> {
    params.validate()?;
    let num_points = data.nrows();
    let dim = data.ncols();
    if num_points == 0 {
        return Err(GraphIvfError::invalid("corpus is empty"));
    }
    if dim == 0 {
        return Err(GraphIvfError::invalid("dim must be non-zero"));
    }

    if num_points <= params.max_cluster_size {
        let all: Vec<u32> = (0..num_points as u32).collect();
        let centroid = compute_leaf_centroid(data, &all, params, normalize_centroids);
        return Matrix::try_from(centroid.into_boxed_slice(), 1, dim)
            .map_err(|_| GraphIvfError::invalid("hbc centroid matrix shape mismatch"));
    }

    // Track each node's `(tree_path, point_ids)` so parallel BFS execution still
    // emits leaves in deterministic DFS pre-order, keeping geometrically sibling
    // clusters contiguous on disk for better I/O coalescing.
    let mut leaf_groups: Vec<(Vec<u16>, Vec<u32>)> = Vec::new();
    let mut frontier: Vec<(Vec<u16>, Vec<u32>)> =
        vec![(Vec::new(), (0..num_points as u32).collect())];
    let mut level: u64 = 0;

    while !frontier.is_empty() {
        let outcomes: Vec<(Vec<u16>, NodeSplit)> = if frontier.len() < PARALLEL_FRONTIER_THRESHOLD {
            frontier
                .into_iter()
                .enumerate()
                .map(|(idx, (path, pts))| {
                    let split = split_node(
                        data,
                        pts,
                        params,
                        normalize_centroids,
                        node_seed(seed, level, idx as u64),
                        Some(pool),
                    );
                    (path, split)
                })
                .collect()
        } else {
            frontier
                .into_par_iter()
                .enumerate()
                .map(|(idx, (path, pts))| {
                    let split = split_node(
                        data,
                        pts,
                        params,
                        normalize_centroids,
                        node_seed(seed, level, idx as u64),
                        None,
                    );
                    (path, split)
                })
                .collect_in_pool(pool.as_ref())
        };

        let mut next_frontier = Vec::new();
        for (path, outcome) in outcomes {
            match outcome {
                NodeSplit::Leaf(pts) => leaf_groups.push((path, pts)),
                NodeSplit::Children(children) => {
                    for (child_idx, child) in children.into_iter().enumerate() {
                        let mut child_path = Vec::with_capacity(path.len() + 1);
                        child_path.extend_from_slice(&path);
                        child_path.push(child_idx as u16);
                        if child.len() <= params.max_cluster_size {
                            leaf_groups.push((child_path, child));
                        } else {
                            next_frontier.push((child_path, child));
                        }
                    }
                }
            }
        }
        frontier = next_frontier;
        level += 1;
    }

    // Lexicographical sort on tree paths orders leaves in exact DFS pre-order.
    leaf_groups.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    let num_leaves = leaf_groups.len();
    let mut centroids_buf = vec![0.0f32; num_leaves * dim];
    centroids_buf
        .par_chunks_mut(dim)
        .zip(leaf_groups.par_iter())
        .for_each_in_pool(pool.as_ref(), |(dst, (_, pts))| {
            let centroid = compute_leaf_centroid(data, pts, params, normalize_centroids);
            dst.copy_from_slice(&centroid);
        });

    Matrix::try_from(centroids_buf.into_boxed_slice(), num_leaves, dim)
        .map_err(|_| GraphIvfError::invalid("hbc centroid matrix shape mismatch"))
}

/// Derive a deterministic per-node RNG seed from the global seed and tree
/// position `(level, index)`.
fn node_seed(seed: u64, level: u64, index: u64) -> u64 {
    let mut x = seed
        .wrapping_add(level.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(index.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Split `pts` into up to `params.branching_factor` balanced sub-clusters.
///
/// When `pool` is `Some` and `pts` is large, the per-point assignment step runs
/// in parallel across `pool`.
fn split_node(
    data: MatrixView<'_, f32>,
    pts: Vec<u32>,
    params: &HbcParams,
    normalize_centroids: bool,
    seed: u64,
    pool: Option<&RayonThreadPool>,
) -> NodeSplit {
    let n = pts.len();
    let b = params.branching_factor.min(n);
    if b < 2 {
        return NodeSplit::Leaf(pts);
    }

    let dim = data.ncols();
    let mut rng = StdRng::seed_from_u64(seed);
    let (mut centers, k) = kmeans_pp_init(data, &pts, b, &mut rng, pool);
    if k < 2 {
        // Every point in this node is identical to the first chosen center.
        return NodeSplit::Leaf(pts);
    }

    let target = n as f32 / k as f32;
    let mut penalties = vec![0.0f32; k];
    let mut prev_penalties = vec![0.0f32; k];
    let mut next_penalties = vec![0.0f32; k];
    let mut lambda = params.balance_lambda;
    let mut step = 0.5f64;
    let mut penalty_bound = 0.0f64;
    let mut prev_max_imbalance = f32::INFINITY;
    let mut assignments = vec![u32::MAX; n];
    let mut best_assignments = Vec::new();
    let mut best_max_size = usize::MAX;
    let mut best_nonempty = 0usize;
    let mut best_sse = f64::INFINITY;
    let mut dists = vec![0.0f32; n];
    let mut counts = vec![0usize; k];
    let mut sums = vec![0.0f64; k * dim];

    for iter in 0..params.iters_per_level {
        let mut changed = assign_with_penalties(
            data,
            &pts,
            &centers,
            k,
            dim,
            &penalties,
            &mut assignments,
            &mut dists,
            pool,
        );

        counts.fill(0);
        for &cid in &assignments {
            counts[cid as usize] += 1;
        }
        let mut nonempty = counts.iter().filter(|&&c| c > 0).count();

        if iter == 0 {
            let max_dist = dists.iter().copied().fold(0.0f32, f32::max);
            // Bounding penalties to the node's distance scale prevents f32
            // overflow / NaN even for extreme caller-supplied balance_lambda.
            penalty_bound = (f64::from(max_dist) * 4.0).max(1.0);
            lambda.get_or_insert_with(|| {
                let mean_dist = dists.iter().map(|&d| d as f64).sum::<f64>() / n as f64;
                if mean_dist <= 0.0 || !mean_dist.is_finite() || target <= 0.0 {
                    0.0
                } else {
                    (mean_dist as f32) / target
                }
            });
        }
        let eff_lambda = lambda.unwrap_or(0.0);

        // If a penalty step collapsed all points into a single cluster, pull
        // penalties back toward `prev_penalties` (and finally 0) against the
        // *same* fixed `centers` so we never corrupt centroids or livelock
        // against stale centroid imbalance.
        if iter > 0 && eff_lambda > 0.0 && nonempty < 2 {
            let mut recovered = false;
            for attempt in 0..4 {
                step = (step * 0.5).max(1e-3);
                if attempt < 3 {
                    for (p, &prev) in penalties.iter_mut().zip(&prev_penalties) {
                        *p = 0.5 * (prev + *p);
                    }
                } else {
                    penalties.fill(0.0);
                }
                changed = assign_with_penalties(
                    data,
                    &pts,
                    &centers,
                    k,
                    dim,
                    &penalties,
                    &mut assignments,
                    &mut dists,
                    pool,
                );
                counts.fill(0);
                for &cid in &assignments {
                    counts[cid as usize] += 1;
                }
                nonempty = counts.iter().filter(|&&c| c > 0).count();
                if nonempty >= 2 {
                    recovered = true;
                    break;
                }
            }
            if !recovered {
                break;
            }
        }

        let max_size = counts.iter().copied().max().unwrap_or(0);
        let max_imbalance = counts
            .iter()
            .map(|&cnt| (cnt as f32 - target).abs())
            .fold(0.0f32, f32::max);
        let sse: f64 = dists.iter().map(|&d| f64::from(d)).sum();

        // Record the best valid split seen so far, breaking balance ties by
        // lower squared-distance distortion so Lloyd centroid refinement is
        // never discarded when `max_size` ties.
        if nonempty >= 2 {
            let is_better = if eff_lambda == 0.0 {
                true
            } else {
                best_assignments.is_empty()
                    || max_size < best_max_size
                    || (max_size == best_max_size && nonempty > best_nonempty)
                    || (max_size == best_max_size && nonempty == best_nonempty && sse <= best_sse)
            };
            if is_better {
                best_assignments.clear();
                best_assignments.extend_from_slice(&assignments);
                best_max_size = max_size;
                best_nonempty = nonempty;
                best_sse = sse;
            }
        }

        sums.fill(0.0);
        for (&pid, &cid) in pts.iter().zip(assignments.iter()) {
            let c = cid as usize;
            let row = data.row(pid as usize);
            let sum_slice = &mut sums[c * dim..(c + 1) * dim];
            for (s, &v) in sum_slice.iter_mut().zip(row) {
                *s += v as f64;
            }
        }

        for c in 0..k {
            if counts[c] == 0 {
                continue;
            }
            let inv = 1.0f64 / counts[c] as f64;
            let center = &mut centers[c * dim..(c + 1) * dim];
            let sum_slice = &sums[c * dim..(c + 1) * dim];
            for (cv, &s) in center.iter_mut().zip(sum_slice) {
                *cv = (s * inv) as f32;
            }
            if normalize_centroids {
                normalize(center);
            }
        }

        if iter > 0 && changed == 0 && (eff_lambda == 0.0 || max_imbalance <= 1.0) {
            break;
        }

        if eff_lambda > 0.0 {
            if iter > 0 && max_imbalance > prev_max_imbalance {
                step = (step * 0.5).max(1e-3);
            }
            prev_max_imbalance = max_imbalance;
            prev_penalties.copy_from_slice(&penalties);
            let iter_step = step / (iter as f64 + 1.0).sqrt();
            apply_penalty_step(
                &penalties,
                &counts,
                target,
                eff_lambda,
                iter_step,
                penalty_bound,
                &mut next_penalties,
            );
            penalties.copy_from_slice(&next_penalties);
        }
    }

    let final_assignments = if best_assignments.is_empty() {
        &assignments
    } else {
        &best_assignments
    };

    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); k];
    for (&pid, &cid) in pts.iter().zip(final_assignments.iter()) {
        buckets[cid as usize].push(pid);
    }
    buckets.retain(|b| !b.is_empty());

    if buckets.len() <= 1 {
        NodeSplit::Leaf(pts)
    } else {
        NodeSplit::Children(buckets)
    }
}

/// Compute `out[c] = base[c] + step * lambda * (counts[c] - target)` in `f64`,
/// centered around zero and clamped to `[-bound, bound]` so penalties stay
/// finite regardless of `lambda`.
fn apply_penalty_step(
    base: &[f32],
    counts: &[usize],
    target: f32,
    lambda: f32,
    step: f64,
    bound: f64,
    out: &mut [f32],
) {
    let k = base.len();
    let mut raw = vec![0.0f64; k];
    let mut mean = 0.0f64;
    let coeff = step * f64::from(lambda);
    let target64 = f64::from(target);

    for c in 0..k {
        let delta = (coeff * (counts[c] as f64 - target64)).clamp(-bound, bound);
        let next = (f64::from(base[c]) + delta).clamp(-bound, bound);
        raw[c] = next;
        mean += next;
    }
    mean /= k as f64;
    for (dst, val) in out.iter_mut().zip(raw) {
        *dst = (val - mean).clamp(-bound, bound) as f32;
    }
}

/// Deterministic k-means++ seeding of up to `b` distinct centers from `pts`.
///
/// Returns `(flat_centers, actual_k)` where `actual_k <= b`. If all points are
/// identical, `actual_k == 1`.
fn kmeans_pp_init(
    data: MatrixView<'_, f32>,
    pts: &[u32],
    b: usize,
    rng: &mut StdRng,
    pool: Option<&RayonThreadPool>,
) -> (Vec<f32>, usize) {
    let n = pts.len();
    let dim = data.ncols();
    let mut centers = Vec::with_capacity(b * dim);

    let first = rng.random_range(0..n);
    let first_row = data.row(pts[first] as usize);
    centers.extend_from_slice(first_row);

    let mut min_dist = vec![0.0f32; n];
    update_min_dists(data, pts, first_row, &mut min_dist, true, pool);

    let mut chosen = 1usize;
    while chosen < b {
        let total: f64 = min_dist.iter().map(|&d| d as f64).sum();
        if total <= 0.0 || !total.is_finite() {
            break;
        }
        let target = rng.random_range(0.0..total);
        let mut acc = 0.0f64;
        let mut pick = None;
        let mut last_nonzero = None;
        for (i, &d) in min_dist.iter().enumerate() {
            if d > 0.0 {
                last_nonzero = Some(i);
            }
            acc += d as f64;
            if acc >= target && d > 0.0 {
                pick = Some(i);
                break;
            }
        }
        let Some(idx) = pick.or(last_nonzero) else {
            break;
        };
        let row = data.row(pts[idx] as usize);
        centers.extend_from_slice(row);
        chosen += 1;
        if chosen < b {
            update_min_dists(data, pts, row, &mut min_dist, false, pool);
        }
    }

    (centers, chosen)
}

fn update_min_dists(
    data: MatrixView<'_, f32>,
    pts: &[u32],
    center: &[f32],
    min_dist: &mut [f32],
    init: bool,
    pool: Option<&RayonThreadPool>,
) {
    let use_pool = pool.filter(|_| pts.len() >= PARALLEL_POINT_THRESHOLD);
    if let Some(pool) = use_pool {
        min_dist
            .par_chunks_mut(POINT_CHUNK)
            .zip(pts.par_chunks(POINT_CHUNK))
            .for_each_in_pool(pool.as_ref(), |(d_chunk, p_chunk)| {
                for (d_slot, &pid) in d_chunk.iter_mut().zip(p_chunk) {
                    let d = sq_l2(data.row(pid as usize), center);
                    if init || d < *d_slot {
                        *d_slot = d;
                    }
                }
            });
    } else {
        for (d_slot, &pid) in min_dist.iter_mut().zip(pts) {
            let d = sq_l2(data.row(pid as usize), center);
            if init || d < *d_slot {
                *d_slot = d;
            }
        }
    }
}

/// Assign every point in `pts` to `argmin_c (||x - center_c||^2 + penalties[c])`,
/// returning the number of points whose assignment changed.
#[allow(clippy::too_many_arguments)]
fn assign_with_penalties(
    data: MatrixView<'_, f32>,
    pts: &[u32],
    centers: &[f32],
    k: usize,
    dim: usize,
    penalties: &[f32],
    assignments: &mut [u32],
    dists: &mut [f32],
    pool: Option<&RayonThreadPool>,
) -> usize {
    let score_one = |pid: u32| -> (u32, f32) {
        let row = data.row(pid as usize);
        let mut best_c = 0usize;
        let mut best_score = f32::INFINITY;
        let mut best_dist = 0.0f32;
        for c in 0..k {
            let d = sq_l2(row, &centers[c * dim..(c + 1) * dim]);
            let score = d + penalties[c];
            if score < best_score {
                best_score = score;
                best_c = c;
                best_dist = d;
            }
        }
        (best_c as u32, best_dist)
    };

    let use_pool = pool.filter(|_| pts.len() >= PARALLEL_POINT_THRESHOLD);
    if let Some(pool) = use_pool {
        assignments
            .par_chunks_mut(POINT_CHUNK)
            .zip(dists.par_chunks_mut(POINT_CHUNK))
            .zip(pts.par_chunks(POINT_CHUNK))
            .map(|((a_chunk, d_chunk), p_chunk)| {
                let mut local_changed = 0usize;
                for ((a_slot, d_slot), &pid) in
                    a_chunk.iter_mut().zip(d_chunk.iter_mut()).zip(p_chunk)
                {
                    let (best_c, best_d) = score_one(pid);
                    if *a_slot != best_c {
                        *a_slot = best_c;
                        local_changed += 1;
                    }
                    *d_slot = best_d;
                }
                local_changed
            })
            .sum_in_pool(pool.as_ref())
    } else {
        let mut changed = 0usize;
        for ((a_slot, d_slot), &pid) in assignments.iter_mut().zip(dists.iter_mut()).zip(pts) {
            let (best_c, best_d) = score_one(pid);
            if *a_slot != best_c {
                *a_slot = best_c;
                changed += 1;
            }
            *d_slot = best_d;
        }
        changed
    }
}

/// Compute the representative centroid for a leaf cluster `pts`.
fn compute_leaf_centroid(
    data: MatrixView<'_, f32>,
    pts: &[u32],
    params: &HbcParams,
    normalize_centroids: bool,
) -> Vec<f32> {
    let dim = data.ncols();
    let mut sum = vec![0.0f64; dim];
    for &pid in pts {
        for (s, &v) in sum.iter_mut().zip(data.row(pid as usize)) {
            *s += v as f64;
        }
    }
    let inv = 1.0f64 / pts.len() as f64;
    let mut centroid: Vec<f32> = sum.iter().map(|&s| (s * inv) as f32).collect();
    if normalize_centroids {
        normalize(&mut centroid);
    }

    if params.select_nearest_point {
        let mut best_pid = pts[0];
        let mut best_d = f32::INFINITY;
        for &pid in pts {
            let d = sq_l2(data.row(pid as usize), &centroid);
            if d < best_d {
                best_d = d;
                best_pid = pid;
            }
        }
        centroid.copy_from_slice(data.row(best_pid as usize));
        if normalize_centroids {
            normalize(&mut centroid);
        }
    }

    centroid
}

#[cfg(test)]
mod tests {
    use super::*;
    use diskann_providers::utils::create_thread_pool;

    fn mat(data: Vec<f32>, nrows: usize, ncols: usize) -> Matrix<f32> {
        Matrix::try_from(data.into_boxed_slice(), nrows, ncols).unwrap()
    }

    /// Assign every point to its nearest centroid and return per-cluster counts.
    fn exact_cluster_sizes(
        data: MatrixView<'_, f32>,
        centroids: MatrixView<'_, f32>,
    ) -> Vec<usize> {
        let mut counts = vec![0usize; centroids.nrows()];
        for p in 0..data.nrows() {
            let row = data.row(p);
            let mut best = 0usize;
            let mut best_d = f32::INFINITY;
            for c in 0..centroids.nrows() {
                let d = sq_l2(row, centroids.row(c));
                if d < best_d {
                    best_d = d;
                    best = c;
                }
            }
            counts[best] += 1;
        }
        counts
    }

    #[test]
    fn hbc_produces_balanced_clusters_on_skewed_corpus() {
        let pool = create_thread_pool(2).unwrap();
        let dim = 4;
        let mut rng = StdRng::seed_from_u64(123);
        // 400 points in one dense region + 100 points in a distant region.
        let mut raw = Vec::with_capacity(500 * dim);
        for i in 0..500 {
            let base = if i < 400 { 0.0f32 } else { 20.0f32 };
            for _ in 0..dim {
                raw.push(base + rng.random_range(-1.0..1.0));
            }
        }
        let data = mat(raw, 500, dim);

        let params = HbcParams {
            max_cluster_size: 40,
            branching_factor: 4,
            balance_lambda: None,
            iters_per_level: 10,
            select_nearest_point: false,
        };
        let centroids =
            hierarchical_balanced_clustering(data.as_view(), &params, false, 7, &pool).unwrap();

        // At least ceil(500 / 40) = 13 clusters must be produced.
        assert!(centroids.nrows() >= 13);
        assert!(centroids.nrows() < 500);
        assert_eq!(centroids.ncols(), dim);

        // No cluster should be wildly oversized under exact assignment either.
        let sizes = exact_cluster_sizes(data.as_view(), centroids.as_view());
        let max_size = *sizes.iter().max().unwrap();
        assert!(
            max_size <= params.max_cluster_size * 3,
            "expected balanced clusters, got max_size={max_size}, sizes={sizes:?}"
        );
    }

    #[test]
    fn hbc_is_deterministic_across_thread_counts() {
        let dim = 6;
        let mut rng = StdRng::seed_from_u64(99);
        let raw: Vec<f32> = (0..300 * dim)
            .map(|_| rng.random_range(-5.0..5.0))
            .collect();
        let data = mat(raw, 300, dim);

        let params = HbcParams {
            max_cluster_size: 25,
            branching_factor: 3,
            balance_lambda: None,
            iters_per_level: 8,
            select_nearest_point: false,
        };

        let pool1 = create_thread_pool(1).unwrap();
        let pool4 = create_thread_pool(4).unwrap();
        let c1 =
            hierarchical_balanced_clustering(data.as_view(), &params, false, 42, &pool1).unwrap();
        let c4 =
            hierarchical_balanced_clustering(data.as_view(), &params, false, 42, &pool4).unwrap();

        assert_eq!(c1.nrows(), c4.nrows());
        assert_eq!(c1.as_slice(), c4.as_slice());
    }

    #[test]
    fn hbc_handles_identical_points_without_infinite_recursion() {
        let pool = create_thread_pool(2).unwrap();
        let dim = 4;
        let raw = vec![3.5f32; 100 * dim];
        let data = mat(raw, 100, dim);

        let params = HbcParams::new(10);
        let centroids =
            hierarchical_balanced_clustering(data.as_view(), &params, false, 0, &pool).unwrap();
        assert_eq!(centroids.nrows(), 1);
        assert_eq!(centroids.row(0), &[3.5f32; 4]);
    }

    #[test]
    fn hbc_select_nearest_point_picks_real_corpus_vectors() {
        let pool = create_thread_pool(2).unwrap();
        let dim = 4;
        let mut rng = StdRng::seed_from_u64(55);
        let raw: Vec<f32> = (0..120 * dim)
            .map(|_| rng.random_range(-10.0..10.0))
            .collect();
        let data = mat(raw, 120, dim);

        let mut params = HbcParams::new(20);
        params.select_nearest_point = true;
        let centroids =
            hierarchical_balanced_clustering(data.as_view(), &params, false, 11, &pool).unwrap();

        for c in 0..centroids.nrows() {
            let crow = centroids.row(c);
            let exists = (0..data.nrows()).any(|p| data.row(p) == crow);
            assert!(exists, "centroid {c} is not an exact corpus vector");
        }
    }

    #[test]
    fn hbc_normalizes_centroids_when_requested() {
        let pool = create_thread_pool(2).unwrap();
        let dim = 4;
        let mut rng = StdRng::seed_from_u64(77);
        let raw: Vec<f32> = (0..100 * dim).map(|_| rng.random_range(1.0..5.0)).collect();
        let data = mat(raw, 100, dim);

        let params = HbcParams::new(20);
        let centroids =
            hierarchical_balanced_clustering(data.as_view(), &params, true, 3, &pool).unwrap();

        for c in 0..centroids.nrows() {
            let norm: f32 = centroids.row(c).iter().map(|x| x * x).sum::<f32>().sqrt();
            assert!((norm - 1.0).abs() < 1e-5, "centroid {c} norm={norm}");
        }
    }

    /// Generate `n_dense` tightly clustered unit-sphere points plus `n_uniform`
    /// uniform unit-sphere points — a multi-density regime that previously
    /// caused synchronous penalty updates to overshoot and collapse to 1 leaf.
    fn skewed_unit_sphere(n_dense: usize, n_uniform: usize, dim: usize, seed: u64) -> Matrix<f32> {
        let mut rng = StdRng::seed_from_u64(seed);
        let n = n_dense + n_uniform;
        let mut raw = vec![0.0f32; n * dim];
        for i in 0..n {
            let row = &mut raw[i * dim..(i + 1) * dim];
            if i < n_dense {
                row[0] = 1.0;
                for v in &mut row[1..] {
                    *v = rng.random_range(-0.05f32..0.05f32);
                }
            } else {
                for v in row.iter_mut() {
                    *v = rng.random_range(-1.0f32..1.0f32);
                }
            }
            normalize(row);
        }
        mat(raw, n, dim)
    }

    #[test]
    fn hbc_does_not_collapse_on_skewed_unit_sphere_with_default_params() {
        let pool = create_thread_pool(2).unwrap();
        let data = skewed_unit_sphere(1300, 300, 4, 2026);
        let params = HbcParams::new(64); // default: B=2, auto lambda, 10 iters

        for seed in 0..10u64 {
            let centroids =
                hierarchical_balanced_clustering(data.as_view(), &params, false, seed, &pool)
                    .unwrap();
            assert!(
                centroids.nrows() >= 25,
                "seed {seed} collapsed to {} clusters (expected >= 25)",
                centroids.nrows()
            );
            assert!(centroids.as_slice().iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn hbc_handles_large_and_extreme_explicit_balance_lambda_without_collapse() {
        let pool = create_thread_pool(2).unwrap();
        let data = skewed_unit_sphere(0, 1000, 4, 777);

        for lambda in [0.05f32, 100.0, 1e30] {
            let params = HbcParams {
                max_cluster_size: 80,
                branching_factor: 2,
                balance_lambda: Some(lambda),
                iters_per_level: 10,
                select_nearest_point: false,
            };
            let centroids =
                hierarchical_balanced_clustering(data.as_view(), &params, false, 1, &pool).unwrap();
            assert!(
                centroids.nrows() >= 13,
                "lambda={lambda} collapsed to {} clusters",
                centroids.nrows()
            );
            assert!(centroids.as_slice().iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn hbc_high_branching_factor_stays_balanced_on_multi_density_corpus() {
        let pool = create_thread_pool(2).unwrap();
        let data = skewed_unit_sphere(1000, 600, 4, 888);
        let params = HbcParams {
            max_cluster_size: 80,
            branching_factor: 16,
            balance_lambda: None,
            iters_per_level: 10,
            select_nearest_point: false,
        };
        let centroids =
            hierarchical_balanced_clustering(data.as_view(), &params, false, 5, &pool).unwrap();
        assert!(
            centroids.nrows() >= 20,
            "expected >= 20 clusters, got {}",
            centroids.nrows()
        );
        let sizes = exact_cluster_sizes(data.as_view(), centroids.as_view());
        let max_size = *sizes.iter().max().unwrap();
        assert!(
            max_size <= params.max_cluster_size * 4,
            "expected balanced clusters, got max_size={max_size}, clusters={}",
            centroids.nrows()
        );
    }

    #[test]
    fn hbc_refines_geometry_when_cluster_balance_ties() {
        let pool = create_thread_pool(2).unwrap();
        // Two horizontal rows along [-10, 10] at y = -1 and y = +1 (400 points).
        // Optimal balanced 2-way split cuts x < 0 vs x >= 0 with SSE ~ 3733
        // (far below an unrefined random cut along y ~ 13700).
        let mut raw = Vec::with_capacity(400 * 2);
        for i in 0..200 {
            let x = -10.0 + (i as f32) * (20.0 / 199.0);
            raw.push(x);
            raw.push(-1.0);
            raw.push(x);
            raw.push(1.0);
        }
        let data = mat(raw, 400, 2);

        let params = HbcParams {
            max_cluster_size: 250,
            branching_factor: 2,
            balance_lambda: None,
            iters_per_level: 10,
            select_nearest_point: false,
        };
        let centroids =
            hierarchical_balanced_clustering(data.as_view(), &params, false, 0, &pool).unwrap();
        assert_eq!(centroids.nrows(), 2);

        // Compute total squared distortion to the returned leaf centroids.
        let mut sse = 0.0f64;
        for p in 0..data.nrows() {
            let row = data.row(p);
            let d0 = sq_l2(row, centroids.row(0));
            let d1 = sq_l2(row, centroids.row(1));
            sse += f64::from(d0.min(d1));
        }
        assert!(
            sse < 5000.0,
            "expected Lloyd refinement along x-axis (SSE < 5000), got SSE={sse:.1}"
        );
    }
}
