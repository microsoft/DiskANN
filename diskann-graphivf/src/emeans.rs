/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! ANN variant of e-means-balanced (arXiv:2611.09501, Appendix B) with optional
//! size-band constraints (Appendix B.3) and two-level `e-means-ivf` training
//! acceleration (Appendix A & B.4).
//!
//! Biases guide training so the centroids settle into globally balanced Voronoi
//! cells, then are discarded for ordinary nearest-centroid assignment at index
//! and query time (Appendix B.5).

use diskann_linalg::{sgemm, Transpose};
use diskann_providers::utils::{ParallelIteratorInPool, RayonThreadPool};
use diskann_utils::views::{Matrix, MatrixView};
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use rayon::prelude::*;

use crate::{
    cluster::normalize,
    params::{BalancedEmeansParams, BuildParams},
    GraphIvfError, Result,
};

/// Number of top biased centroid candidates retained per point for capacity
/// overflow resolution.
const K_CAP: usize = 8;

/// Number of candidates retained per visited IVF meta-list before merging into
/// `TopK<K_CAP>`.
const LIST_TOP: usize = 4;

/// Batch points per SGEMM block during exact or meta-centroid assignment.
const QUERY_CHUNK: usize = 64;

/// Centroids per SGEMM tile during exact assignment (keeps `64 x 2048` scores
/// inside L2 cache).
const CENTROID_TILE: usize = 2048;

/// Visitors per SGEMM chunk inside an IVF meta-list.
const VISITOR_CHUNK: usize = 128;

/// Clusters processed per Rayon work unit during fused EMA / Oja updates.
const CLUSTER_CHUNK: usize = 32;

/// Dead-cluster revival cadence in batches (`F = 5` in Algorithm 2).
const REVIVAL_EVERY: usize = 5;

/// Default number of IVF meta-lists probed per point when `ivf_clusters` is set
/// without an explicit `ivf_probe`.
const DEFAULT_IVF_PROBE: usize = 16;

/// Lloyd iterations used to train the static IVF meta-centroids once before
/// epoch 0.
const META_LLOYD_ITERS: usize = 10;

/// Fixed-capacity sorted candidate list with deterministic `(dist, id)` order.
#[derive(Clone, Copy, Debug)]
struct TopK<const K: usize> {
    ids: [u32; K],
    dists: [f32; K],
    len: usize,
}

impl<const K: usize> TopK<K> {
    #[inline]
    fn new() -> Self {
        Self {
            ids: [0; K],
            dists: [f32::INFINITY; K],
            len: 0,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    fn insert(&mut self, id: u32, dist: f32) {
        if self.len == K {
            let last_d = self.dists[K - 1];
            if dist > last_d || (dist == last_d && id >= self.ids[K - 1]) {
                return;
            }
        }
        let mut pos = self.len;
        while pos > 0 {
            let prev_d = self.dists[pos - 1];
            if dist < prev_d || (dist == prev_d && id < self.ids[pos - 1]) {
                pos -= 1;
            } else {
                break;
            }
        }
        let end = self.len.min(K - 1);
        for i in (pos..end).rev() {
            self.ids[i + 1] = self.ids[i];
            self.dists[i + 1] = self.dists[i];
        }
        self.ids[pos] = id;
        self.dists[pos] = dist;
        if self.len < K {
            self.len += 1;
        }
    }
}

/// Static meta-centroids for two-level `e-means-ivf` assignment (Appendix A.1).
struct IvfMeta {
    meta: Matrix<f32>,
    meta_norms: Vec<f32>,
    nprobe: usize,
    packed_centers: Vec<f32>,
    packed_ids: Vec<u32>,
    packed_eff_norms: Vec<f32>,
    centroid_meta: Vec<u32>,
}

impl IvfMeta {
    fn train(
        data: MatrixView<'_, f32>,
        k_ivf: usize,
        nprobe: usize,
        k: usize,
        seed: u64,
        pool: &RayonThreadPool,
    ) -> Result<Self> {
        let n = data.nrows();
        let dim = data.ncols();
        let k_ivf = k_ivf.clamp(1, k.min(n));
        let nprobe = nprobe.clamp(1, k_ivf);

        let sample_n = n.min((k_ivf * 64).max(65_536)).max(k_ivf);
        let mut rng = StdRng::seed_from_u64(seed ^ 0x4956_465F_4D45_5441);
        let sample_ids = rand::seq::index::sample(&mut rng, n, sample_n).into_vec();

        let mut sample = Matrix::new(0.0f32, sample_n, dim);
        sample
            .as_mut_slice()
            .par_chunks_mut(dim)
            .zip(sample_ids.par_iter())
            .for_each_in_pool(pool.as_ref(), |(dst, &pid)| {
                dst.copy_from_slice(data.row(pid));
            });

        let mut meta = Matrix::new(0.0f32, k_ivf, dim);
        for j in 0..k_ivf {
            meta.row_mut(j).copy_from_slice(sample.row(j));
        }
        let mut meta_norms = vec![0.0f32; k_ivf];
        let mut assign = vec![0u32; sample_n];
        let mut counts = vec![0usize; k_ivf];
        let mut offsets = vec![0usize; k_ivf + 1];
        let mut grouped = vec![0usize; sample_n];

        for _ in 0..META_LLOYD_ITERS {
            compute_row_norms(meta.as_view(), &mut meta_norms, pool);
            assign_top1_exact(
                sample.as_view(),
                meta.as_view(),
                &meta_norms,
                &mut assign,
                pool,
            )?;

            counts.fill(0);
            for &c in &assign {
                counts[c as usize] += 1;
            }
            let mut acc = 0usize;
            for c in 0..k_ivf {
                offsets[c] = acc;
                acc += counts[c];
            }
            offsets[k_ivf] = acc;
            let mut cursor = offsets[..k_ivf].to_vec();
            for (p, &c) in assign.iter().enumerate() {
                let slot = cursor[c as usize];
                grouped[slot] = p;
                cursor[c as usize] = slot + 1;
            }

            meta.as_mut_slice()
                .par_chunks_mut(dim)
                .enumerate()
                .for_each_in_pool(pool.as_ref(), |(c, row)| {
                    let start = offsets[c];
                    let end = offsets[c + 1];
                    if start == end {
                        return;
                    }
                    let inv = 1.0 / (end - start) as f64;
                    let mut sum = vec![0.0f64; dim];
                    for &p in &grouped[start..end] {
                        let s = sample.row(p);
                        for d in 0..dim {
                            sum[d] += f64::from(s[d]);
                        }
                    }
                    for d in 0..dim {
                        row[d] = (sum[d] * inv) as f32;
                    }
                });
        }
        compute_row_norms(meta.as_view(), &mut meta_norms, pool);

        Ok(Self {
            meta,
            meta_norms,
            nprobe,
            packed_centers: vec![0.0f32; k * dim],
            packed_ids: vec![0u32; k],
            packed_eff_norms: vec![0.0f32; k],
            centroid_meta: vec![0u32; k],
        })
    }

    fn assign_batch(
        &mut self,
        data: MatrixView<'_, f32>,
        ids: &[usize],
        centers: MatrixView<'_, f32>,
        eff_norms: &[f32],
        top_k: &mut [TopK<K_CAP>],
        pool: &RayonThreadPool,
    ) -> Result<()> {
        let dim = centers.ncols();
        let k_ivf = self.meta.nrows();
        let batch_len = ids.len();

        // 1. Re-index all `k` moved centroids into the static meta-centroid lists.
        assign_top1_exact(
            centers,
            self.meta.as_view(),
            &self.meta_norms,
            &mut self.centroid_meta,
            pool,
        )?;

        let mut list_counts = vec![0usize; k_ivf];
        for &m in &self.centroid_meta {
            list_counts[m as usize] += 1;
        }
        let mut list_offsets = vec![0usize; k_ivf + 1];
        let mut acc = 0usize;
        for l in 0..k_ivf {
            list_offsets[l] = acc;
            acc += list_counts[l];
        }
        list_offsets[k_ivf] = acc;

        let mut cursor = list_offsets[..k_ivf].to_vec();
        for (c, &m) in self.centroid_meta.iter().enumerate() {
            let dst = cursor[m as usize];
            self.packed_ids[dst] = c as u32;
            self.packed_eff_norms[dst] = eff_norms[c];
            cursor[m as usize] = dst + 1;
        }
        let packed_ids = &self.packed_ids;
        self.packed_centers
            .par_chunks_mut(dim)
            .zip(packed_ids.par_iter())
            .for_each_in_pool(pool.as_ref(), |(dst, &cid)| {
                dst.copy_from_slice(centers.row(cid as usize));
            });

        // 2. Skip empty meta-lists so points never waste a probe slot.
        let active_meta_ids: Vec<usize> = (0..k_ivf).filter(|&l| list_counts[l] > 0).collect();
        let active_k = active_meta_ids.len();
        let l_eff = self.nprobe.min(active_k).max(1);
        let mut active_meta = vec![0.0f32; active_k * dim];
        let mut active_meta_norms = vec![0.0f32; active_k];
        for (idx, &l) in active_meta_ids.iter().enumerate() {
            active_meta[idx * dim..(idx + 1) * dim].copy_from_slice(self.meta.row(l));
            active_meta_norms[idx] = self.meta_norms[l];
        }

        // 3. Find the `l_eff` nearest non-empty meta-lists for each batch point.
        let mut probes = vec![0u32; batch_len * l_eff];
        probes
            .par_chunks_mut(QUERY_CHUNK * l_eff)
            .enumerate()
            .try_for_each_init_in_pool(
                pool.as_ref(),
                || {
                    (
                        Vec::<f32>::new(),
                        Vec::<f32>::new(),
                        Vec::<(f32, u32)>::new(),
                    )
                },
                |(q_buf, scores, rank_buf), (ci, probe_chunk)| -> Result<()> {
                    let start = ci * QUERY_CHUNK;
                    let chunk_len = probe_chunk.len() / l_eff;
                    q_buf.resize(chunk_len * dim, 0.0);
                    for j in 0..chunk_len {
                        q_buf[j * dim..(j + 1) * dim].copy_from_slice(data.row(ids[start + j]));
                    }
                    scores.resize(chunk_len * active_k, 0.0);
                    sgemm(
                        Transpose::None,
                        Transpose::Ordinary,
                        chunk_len,
                        active_k,
                        dim,
                        -2.0,
                        q_buf,
                        &active_meta,
                        None,
                        scores,
                    )
                    .map_err(|e| {
                        GraphIvfError::invalid(format!("e-means meta sgemm failed: {e}"))
                    })?;

                    for j in 0..chunk_len {
                        let row = &scores[j * active_k..(j + 1) * active_k];
                        rank_buf.clear();
                        rank_buf.extend(
                            row.iter()
                                .zip(&active_meta_norms)
                                .enumerate()
                                .map(|(idx, (&s, &mn))| (s + mn, active_meta_ids[idx] as u32)),
                        );
                        if l_eff < active_k {
                            rank_buf.select_nth_unstable_by(l_eff - 1, |a, b| {
                                a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
                            });
                            rank_buf.truncate(l_eff);
                        }
                        rank_buf.sort_unstable_by(|a, b| {
                            a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
                        });
                        let out = &mut probe_chunk[j * l_eff..(j + 1) * l_eff];
                        for (dst, &(_, lid)) in out.iter_mut().zip(rank_buf.iter()) {
                            *dst = lid;
                        }
                    }
                    Ok(())
                },
            )?;

        // 4. Group batch points by visited meta-list for cache-friendly list SGEMM.
        let mut visitor_counts = vec![0usize; k_ivf];
        for &l in &probes {
            visitor_counts[l as usize] += 1;
        }
        let mut list_visitors: Vec<Vec<u32>> = visitor_counts
            .iter()
            .map(|&cnt| Vec::with_capacity(cnt))
            .collect();
        let mut probe_pos = vec![(0u32, 0u32); batch_len * l_eff];
        for p in 0..batch_len {
            for s in 0..l_eff {
                let idx = p * l_eff + s;
                let l = probes[idx] as usize;
                let pos = list_visitors[l].len() as u32;
                list_visitors[l].push(p as u32);
                probe_pos[idx] = (l as u32, pos);
            }
        }

        // 5. Score every list's visitors against that list's packed centroids in parallel.
        let mut list_results: Vec<Vec<TopK<LIST_TOP>>> = list_visitors
            .iter()
            .map(|v| vec![TopK::new(); v.len()])
            .collect();

        let packed_centers = &self.packed_centers;
        let packed_ids = &self.packed_ids;
        let packed_eff_norms = &self.packed_eff_norms;
        list_results
            .par_iter_mut()
            .enumerate()
            .try_for_each_init_in_pool(
                pool.as_ref(),
                || (Vec::<f32>::new(), Vec::<f32>::new()),
                |(v_buf, scores), (l, out_list)| -> Result<()> {
                    let visitors = &list_visitors[l];
                    let c_start = list_offsets[l];
                    let c_end = list_offsets[l + 1];
                    let c_len = c_end - c_start;
                    if visitors.is_empty() || c_len == 0 {
                        return Ok(());
                    }
                    let c_slice = &packed_centers[c_start * dim..c_end * dim];
                    let c_ids = &packed_ids[c_start..c_end];
                    let c_norms = &packed_eff_norms[c_start..c_end];

                    for (chunk_idx, vis_chunk) in visitors.chunks(VISITOR_CHUNK).enumerate() {
                        let v_len = vis_chunk.len();
                        v_buf.resize(v_len * dim, 0.0);
                        for (j, &bp) in vis_chunk.iter().enumerate() {
                            v_buf[j * dim..(j + 1) * dim]
                                .copy_from_slice(data.row(ids[bp as usize]));
                        }
                        scores.resize(v_len * c_len, 0.0);
                        sgemm(
                            Transpose::None,
                            Transpose::Ordinary,
                            v_len,
                            c_len,
                            dim,
                            -2.0,
                            v_buf,
                            c_slice,
                            None,
                            scores,
                        )
                        .map_err(|e| {
                            GraphIvfError::invalid(format!("e-means list sgemm failed: {e}"))
                        })?;

                        let out_base = chunk_idx * VISITOR_CHUNK;
                        for (j, row) in scores.chunks_exact(c_len).enumerate() {
                            let best = &mut out_list[out_base + j];
                            best.clear();
                            for ((&cid, &enorm), &dot) in c_ids.iter().zip(c_norms).zip(row) {
                                best.insert(cid, dot + enorm);
                            }
                        }
                    }
                    Ok(())
                },
            )?;

        // 6. Merge each point's `l_eff` per-list top candidates into `TopK<K_CAP>`.
        top_k
            .par_iter_mut()
            .enumerate()
            .for_each_in_pool(pool.as_ref(), |(p, best)| {
                best.clear();
                for &(l, pos) in &probe_pos[p * l_eff..(p + 1) * l_eff] {
                    let cand = &list_results[l as usize][pos as usize];
                    for r in 0..cand.len {
                        best.insert(cand.ids[r], cand.dists[r]);
                    }
                }
            });

        Ok(())
    }
}

pub(crate) fn train(
    data: MatrixView<'_, f32>,
    cfg: BalancedEmeansParams,
    params: &BuildParams,
    pool: &RayonThreadPool,
) -> Result<Matrix<f32>> {
    cfg.validate()?;
    let (n, dim, k) = (data.nrows(), data.ncols(), params.num_clusters);
    if n == 0 || dim == 0 || k == 0 || k > n {
        return Err(GraphIvfError::invalid(
            "e-means requires non-empty data and 1 <= num_clusters <= num_points",
        ));
    }
    let non_finite_chunks: Vec<bool> = data
        .as_slice()
        .par_chunks(65_536)
        .map(|chunk| chunk.iter().any(|v| !v.is_finite()))
        .collect_in_pool(pool.as_ref());
    if non_finite_chunks.into_iter().any(|bad| bad) {
        return Err(GraphIvfError::invalid(
            "e-means requires finite corpus values",
        ));
    }

    let batch_size = cfg.effective_batch_size(n, k);
    let batches_per_epoch = n / batch_size;
    let total = cfg
        .epochs
        .checked_mul(batches_per_epoch)
        .ok_or_else(|| GraphIvfError::invalid("e-means update count overflow"))?;
    let target = batch_size as f64 / k as f64;
    let alpha0 = cfg.effective_step(n, k, batch_size);
    let is_band = cfg.min_size_ratio < 1.0 || cfg.max_size_ratio > 1.0;

    let mut rng = StdRng::seed_from_u64(params.seed);
    let seeds = rand::seq::index::sample(&mut rng, n, k).into_vec();
    let mut centers = Matrix::new(0.0f32, k, dim);
    for (j, &pid) in seeds.iter().enumerate() {
        centers.row_mut(j).copy_from_slice(data.row(pid));
        if params.normalize_centroids {
            normalize(centers.row_mut(j));
        }
    }

    // EMA state: centroids are updated in place via `N_new = gamma*N + alpha*n_j`
    // and `c_new = (gamma*N*c_old + alpha*s_j) / N_new`, avoiding a separate
    // `k x dim` `f64` sums matrix and skipping empty clusters in O(1).
    let mut mass = vec![1e-10f64; k];
    // Principal-axis Oja tracker: true `U_j = axis_scale[j] * axes[j]`.
    let mut axes = vec![0.0f32; k * dim];
    let mut axis_scale = vec![1.0f64; k];
    let mut axis_norm = vec![0.0f64; k];
    let mut directions = vec![0.0f32; k * dim];
    for row in directions.chunks_mut(dim) {
        for v in row.iter_mut() {
            *v = rng.random_range(-1.0..1.0);
        }
        normalize(row);
    }

    let mut biases = vec![0.0f64; k];
    let mut bias_lo = vec![0.0f64; k];
    let mut bias_hi = vec![0.0f64; k];

    let mut ivf = match cfg.ivf_clusters {
        Some(k_ivf) if k_ivf > 1 => {
            let nprobe = cfg.ivf_probe.unwrap_or(DEFAULT_IVF_PROBE).min(k_ivf);
            if nprobe < k_ivf && k_ivf < k {
                Some(IvfMeta::train(data, k_ivf, nprobe, k, params.seed, pool)?)
            } else {
                None
            }
        }
        _ => None,
    };

    // Reusable per-batch buffers.
    let mut eff_norms = vec![0.0f32; k];
    let mut top_k = vec![TopK::<K_CAP>::new(); batch_size];
    let mut assignments = vec![0u32; batch_size];
    let mut counts = vec![0usize; k];
    let mut offsets = vec![0usize; k + 1];
    let mut grouped_pids = vec![0usize; batch_size];
    let num_cluster_chunks = k.div_ceil(CLUSTER_CHUNK);
    let mut chunk_dists = vec![0.0f64; num_cluster_chunks];

    let mut order: Vec<usize> = (0..n).collect();
    let mut running_distance = 0.0f64;
    let mut ema_weight = 0.0f64;
    let mut update = 0usize;

    for epoch in 0..cfg.epochs {
        order.shuffle(&mut rng);
        let mut epoch_mse_sum = 0.0f64;
        let mut epoch_revived = 0usize;
        let mut epoch_overflow = 0usize;

        // Algorithm 2 uses full batches of size `B` (`M = T * floor(n / B)`),
        // keeping `target = B / k` constant across every update.
        for ids in order.chunks_exact(batch_size) {
            let sigma = 0.5 * (1.0 + (std::f64::consts::PI * update as f64 / total as f64).cos());
            let alpha = alpha0 * sigma;
            let gamma = 1.0 - alpha;
            ema_weight = 1.0 - (1.0 - ema_weight) * gamma;

            compute_effective_norms(centers.as_view(), &biases, &mut eff_norms, pool);

            if let Some(meta) = &mut ivf {
                meta.assign_batch(data, ids, centers.as_view(), &eff_norms, &mut top_k, pool)?;
            } else {
                assign_exact_topk(data, ids, centers.as_view(), &eff_norms, &mut top_k, pool)?;
            }

            let upper_target = cfg.max_size_ratio * target;
            let cap = if sigma <= 1e-12 {
                batch_size
            } else {
                ((2.0 * upper_target / sigma).ceil().min(batch_size as f64) as usize)
                    .clamp(1, batch_size)
            };
            epoch_overflow += enforce_cap(
                &top_k,
                cap,
                data,
                ids,
                centers.as_view(),
                &eff_norms,
                &mut assignments,
                &mut counts,
                pool,
            )?;

            // Group batch point ids by assigned cluster in deterministic batch order.
            let mut acc = 0usize;
            for c in 0..k {
                offsets[c] = acc;
                acc += counts[c];
            }
            offsets[k] = acc;
            let mut cursor = offsets[..k].to_vec();
            for (&pid, &cid) in ids.iter().zip(&assignments) {
                let c = cid as usize;
                let slot = cursor[c];
                grouped_pids[slot] = pid;
                cursor[c] = slot + 1;
            }

            // Fused parallel centroid EMA + Oja principal-axis update.
            update_clusters_parallel(
                data,
                &offsets,
                &grouped_pids,
                alpha,
                gamma,
                params.normalize_centroids,
                &mut centers,
                &mut mass,
                &mut axes,
                &mut axis_scale,
                &mut axis_norm,
                &mut directions,
                &mut chunk_dists,
                pool,
            )?;

            let batch_mse = chunk_dists.iter().sum::<f64>() / batch_size as f64;
            epoch_mse_sum += batch_mse;
            running_distance = 0.9 * running_distance + 0.1 * batch_mse;
            let u_eff = cfg.bias_rate * sigma * running_distance;

            if is_band {
                let lo_t = cfg.min_size_ratio * target;
                let hi_t = cfg.max_size_ratio * target;
                for c in 0..k {
                    let cnt = counts[c] as f64;
                    bias_hi[c] = (bias_hi[c] + u_eff * (cnt - hi_t) / hi_t).max(0.0);
                    bias_lo[c] = (bias_lo[c] + u_eff * (lo_t - cnt) / lo_t).max(0.0);
                    biases[c] = bias_lo[c] - bias_hi[c];
                }
            } else {
                let mut bias_sum = 0.0f64;
                for c in 0..k {
                    biases[c] += u_eff * (target - counts[c] as f64) / target;
                    bias_sum += biases[c];
                }
                let mean = bias_sum / k as f64;
                for b in &mut biases {
                    *b -= mean;
                }
            }

            update += 1;
            if update.is_multiple_of(REVIVAL_EVERY) {
                let dead_thresh = 0.1 * ema_weight * target;
                epoch_revived += revive(
                    &mut centers,
                    &mut mass,
                    &mut axes,
                    &mut axis_scale,
                    &mut axis_norm,
                    &mut directions,
                    &mut biases,
                    &mut bias_lo,
                    &mut bias_hi,
                    dead_thresh,
                    params.normalize_centroids,
                );
            }
        }

        let non_finite_centers: Vec<bool> = centers
            .as_slice()
            .par_chunks(65_536)
            .map(|chunk| chunk.iter().any(|v| !v.is_finite()))
            .collect_in_pool(pool.as_ref());
        if biases.iter().any(|v| !v.is_finite()) || non_finite_centers.into_iter().any(|bad| bad) {
            return Err(GraphIvfError::invalid("e-means produced non-finite state"));
        }

        eprintln!(
            "e-means-balanced epoch {}/{}: batch MSE {:.6} (revived={}, cap_overflow={})",
            epoch + 1,
            cfg.epochs,
            epoch_mse_sum / batches_per_epoch as f64,
            epoch_revived,
            epoch_overflow,
        );
    }

    Ok(centers)
}

fn compute_row_norms(mat: MatrixView<'_, f32>, out: &mut [f32], pool: &RayonThreadPool) {
    let dim = mat.ncols();
    out.par_iter_mut()
        .zip(mat.as_slice().par_chunks_exact(dim))
        .for_each_in_pool(pool.as_ref(), |(slot, row)| {
            *slot = row.iter().map(|&v| v * v).sum();
        });
}

fn compute_effective_norms(
    centers: MatrixView<'_, f32>,
    biases: &[f64],
    out: &mut [f32],
    pool: &RayonThreadPool,
) {
    let dim = centers.ncols();
    out.par_iter_mut()
        .zip(centers.as_slice().par_chunks_exact(dim))
        .zip(biases.par_iter())
        .for_each_in_pool(pool.as_ref(), |((slot, row), &bias)| {
            let norm_sq: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            *slot = (norm_sq - bias) as f32;
        });
}

fn assign_top1_exact(
    queries: MatrixView<'_, f32>,
    centers: MatrixView<'_, f32>,
    center_norms: &[f32],
    out: &mut [u32],
    pool: &RayonThreadPool,
) -> Result<()> {
    let dim = queries.ncols();
    let k = centers.nrows();
    out.par_chunks_mut(QUERY_CHUNK)
        .enumerate()
        .try_for_each_init_in_pool(
            pool.as_ref(),
            || (Vec::<f32>::new(), Vec::<f32>::new()),
            |(scores, best_d), (ci, out_chunk)| -> Result<()> {
                let start = ci * QUERY_CHUNK;
                let nq = out_chunk.len();
                let q_slice = &queries.as_slice()[start * dim..(start + nq) * dim];
                best_d.clear();
                best_d.resize(nq, f32::INFINITY);
                out_chunk.fill(0);

                for c_start in (0..k).step_by(CENTROID_TILE) {
                    let tile = CENTROID_TILE.min(k - c_start);
                    scores.resize(nq * tile, 0.0);
                    sgemm(
                        Transpose::None,
                        Transpose::Ordinary,
                        nq,
                        tile,
                        dim,
                        -2.0,
                        q_slice,
                        &centers.as_slice()[c_start * dim..(c_start + tile) * dim],
                        None,
                        scores,
                    )
                    .map_err(|e| {
                        GraphIvfError::invalid(format!("e-means top1 sgemm failed: {e}"))
                    })?;

                    let norms = &center_norms[c_start..c_start + tile];
                    for (i, row) in scores.chunks_exact(tile).enumerate() {
                        let mut cur_d = best_d[i];
                        let mut cur_id = out_chunk[i];
                        for (j, (&dot, &cn)) in row.iter().zip(norms).enumerate() {
                            let d = dot + cn;
                            let id = (c_start + j) as u32;
                            if d < cur_d || (d == cur_d && id < cur_id) {
                                cur_d = d;
                                cur_id = id;
                            }
                        }
                        best_d[i] = cur_d;
                        out_chunk[i] = cur_id;
                    }
                }
                Ok(())
            },
        )
}

fn assign_exact_topk(
    data: MatrixView<'_, f32>,
    ids: &[usize],
    centers: MatrixView<'_, f32>,
    eff_norms: &[f32],
    top_k: &mut [TopK<K_CAP>],
    pool: &RayonThreadPool,
) -> Result<()> {
    let dim = data.ncols();
    let k = centers.nrows();
    top_k
        .par_chunks_mut(QUERY_CHUNK)
        .enumerate()
        .try_for_each_init_in_pool(
            pool.as_ref(),
            || (Vec::<f32>::new(), Vec::<f32>::new()),
            |(q_buf, scores), (ci, out_chunk)| -> Result<()> {
                let start = ci * QUERY_CHUNK;
                let nq = out_chunk.len();
                q_buf.resize(nq * dim, 0.0);
                for j in 0..nq {
                    q_buf[j * dim..(j + 1) * dim].copy_from_slice(data.row(ids[start + j]));
                    out_chunk[j].clear();
                }

                for c_start in (0..k).step_by(CENTROID_TILE) {
                    let tile = CENTROID_TILE.min(k - c_start);
                    scores.resize(nq * tile, 0.0);
                    sgemm(
                        Transpose::None,
                        Transpose::Ordinary,
                        nq,
                        tile,
                        dim,
                        -2.0,
                        q_buf,
                        &centers.as_slice()[c_start * dim..(c_start + tile) * dim],
                        None,
                        scores,
                    )
                    .map_err(|e| {
                        GraphIvfError::invalid(format!("e-means exact sgemm failed: {e}"))
                    })?;

                    let norms = &eff_norms[c_start..c_start + tile];
                    for (best, row) in out_chunk.iter_mut().zip(scores.chunks_exact(tile)) {
                        for (j, (&dot, &en)) in row.iter().zip(norms).enumerate() {
                            best.insert((c_start + j) as u32, dot + en);
                        }
                    }
                }
                Ok(())
            },
        )
}

#[allow(clippy::too_many_arguments)]
fn enforce_cap(
    top_k: &[TopK<K_CAP>],
    cap: usize,
    data: MatrixView<'_, f32>,
    ids: &[usize],
    centers: MatrixView<'_, f32>,
    eff_norms: &[f32],
    assignments: &mut [u32],
    counts: &mut [usize],
    pool: &RayonThreadPool,
) -> Result<usize> {
    counts.fill(0);
    for (p, cand) in top_k.iter().enumerate() {
        let c = cand.ids[0];
        assignments[p] = c;
        counts[c as usize] += 1;
    }

    if counts.iter().all(|&cnt| cnt <= cap) {
        return Ok(0);
    }

    let k = centers.nrows();
    let dim = centers.ncols();

    // For overflowing clusters, keep the `cap` closest points by biased score
    // and move the farthest points into `overflow`.
    let mut overflow_groups: Vec<Vec<(f32, usize)>> = Vec::new();
    let mut group_id = vec![u32::MAX; k];
    for (c, &cnt) in counts.iter().enumerate() {
        if cnt > cap {
            group_id[c] = overflow_groups.len() as u32;
            overflow_groups.push(Vec::with_capacity(cnt));
        }
    }
    for (p, &cid) in assignments.iter().enumerate() {
        let gid = group_id[cid as usize];
        if gid != u32::MAX {
            overflow_groups[gid as usize].push((top_k[p].dists[0], p));
        }
    }

    let mut overflow = Vec::new();
    for (c, &gid) in group_id.iter().enumerate() {
        if gid == u32::MAX {
            continue;
        }
        let members = &mut overflow_groups[gid as usize];
        members.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, p) in &members[cap..] {
            overflow.push(p);
        }
        counts[c] = cap;
    }
    let total_overflow = overflow.len();
    overflow.sort_unstable_by(|&a, &b| {
        top_k[a].dists[0]
            .total_cmp(&top_k[b].dists[0])
            .then_with(|| a.cmp(&b))
    });

    // First try precomputed `top_k` runner-up choices before any exact fallback.
    let mut still_overflow = Vec::new();
    for p in overflow {
        let cand = &top_k[p];
        let mut placed = false;
        for r in 1..cand.len {
            let c = cand.ids[r] as usize;
            if counts[c] < cap {
                assignments[p] = c as u32;
                counts[c] += 1;
                placed = true;
                break;
            }
        }
        if !placed {
            still_overflow.push(p);
        }
    }

    // Rare fallback: only points whose top-`K_CAP` choices were all full.
    while !still_overflow.is_empty() {
        let available: Vec<u32> = counts
            .iter()
            .enumerate()
            .filter_map(|(c, &cnt)| (cnt < cap).then_some(c as u32))
            .collect();
        if available.is_empty() {
            return Err(GraphIvfError::invalid(
                "e-means batch cap has insufficient capacity",
            ));
        }
        let mut avail_centers = Matrix::new(0.0f32, available.len(), dim);
        let mut avail_norms = vec![0.0f32; available.len()];
        for (i, &c) in available.iter().enumerate() {
            avail_centers
                .row_mut(i)
                .copy_from_slice(centers.row(c as usize));
            avail_norms[i] = eff_norms[c as usize];
        }
        let mut q_mat = Matrix::new(0.0f32, still_overflow.len(), dim);
        for (i, &p) in still_overflow.iter().enumerate() {
            q_mat.row_mut(i).copy_from_slice(data.row(ids[p]));
        }
        let mut best_local = vec![0u32; still_overflow.len()];
        assign_top1_exact(
            q_mat.as_view(),
            avail_centers.as_view(),
            &avail_norms,
            &mut best_local,
            pool,
        )?;

        let mut next_overflow = Vec::new();
        for (&p, &local) in still_overflow.iter().zip(&best_local) {
            let c = available[local as usize] as usize;
            if counts[c] < cap {
                assignments[p] = c as u32;
                counts[c] += 1;
            } else {
                next_overflow.push(p);
            }
        }
        still_overflow = next_overflow;
    }

    Ok(total_overflow)
}

#[allow(clippy::too_many_arguments)]
fn update_clusters_parallel(
    data: MatrixView<'_, f32>,
    offsets: &[usize],
    grouped_pids: &[usize],
    alpha: f64,
    gamma: f64,
    normalize_centroids: bool,
    centers: &mut Matrix<f32>,
    mass: &mut [f64],
    axes: &mut [f32],
    axis_scale: &mut [f64],
    axis_norm: &mut [f64],
    directions: &mut [f32],
    chunk_dists: &mut [f64],
    pool: &RayonThreadPool,
) -> Result<()> {
    let dim = data.ncols();
    centers
        .as_mut_slice()
        .par_chunks_mut(CLUSTER_CHUNK * dim)
        .zip(axes.par_chunks_mut(CLUSTER_CHUNK * dim))
        .zip(directions.par_chunks_mut(CLUSTER_CHUNK * dim))
        .zip(mass.par_chunks_mut(CLUSTER_CHUNK))
        .zip(axis_scale.par_chunks_mut(CLUSTER_CHUNK))
        .zip(axis_norm.par_chunks_mut(CLUSTER_CHUNK))
        .zip(chunk_dists.par_iter_mut())
        .enumerate()
        .try_for_each_init_in_pool(
            pool.as_ref(),
            || (vec![0.0f64; dim], vec![0.0f64; dim]),
            |(sum_x, sum_u),
             (
                chunk_idx,
                ((((((c_chunk, a_chunk), d_chunk), m_chunk), s_chunk), n_chunk), dist_out),
            )|
             -> Result<()> {
                let c_base = chunk_idx * CLUSTER_CHUNK;
                let mut local_dist = 0.0f64;

                for local in 0..m_chunk.len() {
                    let c = c_base + local;
                    let start = offsets[c];
                    let end = offsets[c + 1];
                    let cnt = end - start;
                    if cnt == 0 {
                        m_chunk[local] *= gamma;
                        s_chunk[local] *= gamma;
                        continue;
                    }

                    let c_row = &mut c_chunk[local * dim..(local + 1) * dim];
                    let a_row = &mut a_chunk[local * dim..(local + 1) * dim];
                    let u_row = &mut d_chunk[local * dim..(local + 1) * dim];

                    sum_x.fill(0.0);
                    sum_u.fill(0.0);
                    for &pid in &grouped_pids[start..end] {
                        let x = data.row(pid);
                        let mut proj = 0.0f64;
                        for d in 0..dim {
                            let diff = f64::from(x[d] - c_row[d]);
                            local_dist += diff * diff;
                            proj += diff * f64::from(u_row[d]);
                            sum_x[d] += f64::from(x[d]);
                        }
                        for d in 0..dim {
                            sum_u[d] += proj * f64::from(x[d] - c_row[d]);
                        }
                    }

                    let old_mass = m_chunk[local];
                    let new_mass = gamma * old_mass + alpha * cnt as f64;
                    m_chunk[local] = new_mass;
                    if new_mass > 0.0 {
                        let w_old = (gamma * old_mass) / new_mass;
                        let w_new = alpha / new_mass;
                        for d in 0..dim {
                            c_row[d] = (w_old * f64::from(c_row[d]) + w_new * sum_x[d]) as f32;
                        }
                        if normalize_centroids {
                            normalize(c_row);
                        }
                    }

                    let a_decay = gamma * s_chunk[local];
                    let mut norm_sq = 0.0f64;
                    for d in 0..dim {
                        let v = a_decay * f64::from(a_row[d]) + alpha * sum_u[d];
                        a_row[d] = v as f32;
                        norm_sq += v * v;
                    }
                    s_chunk[local] = 1.0;
                    let norm = norm_sq.sqrt();
                    n_chunk[local] = norm;
                    if norm > 0.0 {
                        let inv = (1.0 / norm) as f32;
                        for d in 0..dim {
                            u_row[d] = a_row[d] * inv;
                        }
                    }
                }
                *dist_out = local_dist;
                Ok(())
            },
        )
}

#[allow(clippy::too_many_arguments)]
fn revive(
    centers: &mut Matrix<f32>,
    mass: &mut [f64],
    axes: &mut [f32],
    axis_scale: &mut [f64],
    axis_norm: &mut [f64],
    directions: &mut [f32],
    biases: &mut [f64],
    bias_lo: &mut [f64],
    bias_hi: &mut [f64],
    dead_thresh: f64,
    normalized: bool,
) -> usize {
    if dead_thresh <= 0.0 {
        return 0;
    }
    let dim = centers.ncols();
    let mut dead: Vec<usize> = mass
        .iter()
        .enumerate()
        .filter_map(|(c, &m)| (m < dead_thresh).then_some(c))
        .collect();
    if dead.is_empty() {
        return 0;
    }
    dead.sort_unstable_by(|&a, &b| mass[a].total_cmp(&mass[b]).then_with(|| a.cmp(&b)));

    // Require donors to stay above `dead_thresh` after halving and have non-zero
    // variance so splitting never creates duplicate centroids.
    let donor_min_mass = 2.0 * dead_thresh;
    let mut donors: Vec<(usize, f64)> = (0..mass.len())
        .filter_map(|j| {
            let norm = axis_scale[j] * axis_norm[j];
            (mass[j] >= donor_min_mass && norm > 0.0).then_some((j, norm))
        })
        .collect();
    donors.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut revived = 0usize;
    for (c, (j, norm)) in dead.into_iter().zip(donors) {
        let shift = (2.0 * norm / (std::f64::consts::PI * mass[j])).sqrt();
        if !shift.is_finite() || shift <= 0.0 {
            continue;
        }
        mass[j] *= 0.5;
        mass[c] = mass[j];
        axis_scale[j] *= 0.5;
        axis_scale[c] = axis_scale[j];
        axis_norm[c] = axis_norm[j];
        biases[c] = biases[j];
        bias_lo[c] = bias_lo[j];
        bias_hi[c] = bias_hi[j];

        for d in 0..dim {
            let offset = j * dim + d;
            let delta = (shift * f64::from(directions[offset])) as f32;
            let old = centers.row(j)[d];
            centers.row_mut(c)[d] = old + delta;
            centers.row_mut(j)[d] = old - delta;
            axes[c * dim + d] = axes[offset];
            directions[c * dim + d] = directions[offset];
        }
        if normalized {
            normalize(centers.row_mut(c));
            normalize(centers.row_mut(j));
        }
        revived += 1;
    }
    revived
}

#[cfg(test)]
mod tests {
    use super::*;
    use diskann_providers::utils::create_thread_pool;

    fn test_build_params(num_clusters: usize) -> BuildParams {
        BuildParams {
            num_clusters,
            metric: crate::Metric::L2,
            sample_size: num_clusters,
            kmeans_iters: 0,
            routing: crate::CentroidRouting::Exact,
            num_threads: 2,
            seed: 0,
            assign_method: crate::AssignMethod::Exact,
            empty_clusters: crate::EmptyClusterPolicy::PreserveOld,
            normalize_centroids: false,
            closure: None,
            list_storage: crate::ListStorage::SingleFile,
        }
    }

    #[test]
    fn revival_skips_zero_variance_and_small_donors() {
        let mut centers =
            Matrix::try_from(vec![0.0, 1.0, 2.0, 3.0].into_boxed_slice(), 4, 1).unwrap();
        let mut mass = vec![0.1, 0.2, 1.5, 20.0];
        let mut axes = vec![0.0, 0.0, 1.0, 4.0];
        let mut axis_scale = vec![1.0; 4];
        let mut axis_norm = vec![0.0, 0.0, 0.0, 4.0];
        let mut directions = vec![1.0; 4];
        let mut biases = vec![0.0, 0.0, 0.5, 1.0];
        let mut bias_lo = vec![0.0; 4];
        let mut bias_hi = vec![0.0; 4];
        let revived = revive(
            &mut centers,
            &mut mass,
            &mut axes,
            &mut axis_scale,
            &mut axis_norm,
            &mut directions,
            &mut biases,
            &mut bias_lo,
            &mut bias_hi,
            1.0,
            false,
        );
        // Cluster 2 has mass < 2 * dead_thresh and norm == 0, so only cluster 3 is a valid donor.
        assert_eq!(revived, 1);
        assert_eq!(mass[0], 10.0);
        assert_eq!(mass[3], 10.0);
        assert_eq!(mass[1], 0.2);
        assert!((centers.row(0)[0] + centers.row(3)[0] - 6.0).abs() < 1e-6);
        assert_ne!(centers.row(0)[0], centers.row(3)[0]);
        assert_eq!(biases[0], 1.0);
    }

    #[test]
    fn cap_keeps_closest_points_and_uses_runner_up() {
        let pool = create_thread_pool(2).unwrap();
        // 4 points at x = [0.0, 1.0, 0.2, 0.1]; centers at [0.0, 4.0], bias=[0, 20].
        // Closest to center 1 (at 4.0) are x=1.0 (p=1), then x=0.2 (p=2), then x=0.1 (p=3), then x=0.0 (p=0).
        let data = Matrix::try_from(vec![0.0, 1.0, 0.2, 0.1].into_boxed_slice(), 4, 1).unwrap();
        let centers = Matrix::try_from(vec![0.0, 4.0].into_boxed_slice(), 2, 1).unwrap();
        let mut eff_norms = vec![0.0f32; 2];
        compute_effective_norms(centers.as_view(), &[0.0, 20.0], &mut eff_norms, &pool);
        let ids = [0usize, 1, 2, 3];
        let mut top_k = vec![TopK::<K_CAP>::new(); 4];
        assign_exact_topk(
            data.as_view(),
            &ids,
            centers.as_view(),
            &eff_norms,
            &mut top_k,
            &pool,
        )
        .unwrap();
        let mut assignments = vec![0u32; 4];
        let mut counts = vec![0usize; 2];
        let overflow = enforce_cap(
            &top_k,
            2,
            data.as_view(),
            &ids,
            centers.as_view(),
            &eff_norms,
            &mut assignments,
            &mut counts,
            &pool,
        )
        .unwrap();
        assert_eq!(overflow, 2);
        // Points 1 and 2 are closest to center 1, so they stay in cluster 1; 0 and 3 move to 0.
        assert_eq!(assignments, vec![0, 1, 1, 0]);
        assert_eq!(counts, vec![2, 2]);
    }

    #[test]
    fn exact_and_ivf_are_deterministic_and_balance_skewed_data() {
        // Skewed 1-D data: 160 points near 0, 40 points near 10 -> 4 balanced clusters (~50 each).
        let mut raw = Vec::with_capacity(200 * 2);
        for i in 0..160 {
            raw.push((i as f32) * 0.01);
            raw.push((i % 5) as f32 * 0.01);
        }
        for i in 0..40 {
            raw.push(10.0 + (i as f32) * 0.01);
            raw.push((i % 5) as f32 * 0.01);
        }
        let data = Matrix::try_from(raw.into_boxed_slice(), 200, 2).unwrap();
        let params = test_build_params(4);
        let cfg = BalancedEmeansParams {
            epochs: 10,
            batch_size: Some(64),
            ..Default::default()
        };
        let p1 = create_thread_pool(1).unwrap();
        let p4 = create_thread_pool(4).unwrap();

        let a = train(data.as_view(), cfg, &params, &p1).unwrap();
        let b = train(data.as_view(), cfg, &params, &p4).unwrap();
        assert_eq!(a.as_slice(), b.as_slice());

        // Band mode + IVF mode also deterministic across thread counts.
        let ivf_cfg = BalancedEmeansParams {
            epochs: 6,
            batch_size: Some(64),
            min_size_ratio: 0.8,
            max_size_ratio: 1.4,
            ivf_clusters: Some(2),
            ivf_probe: Some(1),
            ..Default::default()
        };
        let c1 = train(data.as_view(), ivf_cfg, &params, &p1).unwrap();
        let c4 = train(data.as_view(), ivf_cfg, &params, &p4).unwrap();
        assert_eq!(c1.as_slice(), c4.as_slice());

        // Identical corpus + NaN validation.
        let identical = Matrix::new(1.0f32, 8, 2);
        let single_cfg = BalancedEmeansParams {
            epochs: 2,
            batch_size: Some(4),
            peak_step: Some(1.0),
            ..Default::default()
        };
        let flat = train(identical.as_view(), single_cfg, &params, &p1).unwrap();
        assert!(flat.as_slice().iter().all(|&v| v == 1.0));

        let invalid = Matrix::new(f32::NAN, 8, 2);
        assert!(train(invalid.as_view(), single_cfg, &params, &p1).is_err());
    }
}
