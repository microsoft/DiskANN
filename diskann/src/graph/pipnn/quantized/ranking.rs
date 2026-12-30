/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Ranking on encoded rows. A split shares immutable leaders between stripes.
//! A leaf job owns both operands and the nearest sets for both endpoints.

use diskann_quantization::integer::{CodeMatrix, IntegerGemm};
use diskann_utils::{
    object_pool::{AsPooled, ObjectPool},
    views::rowmajor::{self, Matrix, MatrixMut},
};
use diskann_wide::{SIMDMask, SIMDPartialOrd, SIMDSelect, SIMDVector};

use super::{
    TileArch,
    product::{PairBuffers, Panels, Product, Rows},
    pruning::Pruner,
    score::Compensation,
};
use crate::{
    ANNResult,
    graph::pipnn::{
        PruneConfig, finalization,
        kernels::{self, Kernels},
        simd::{LANES, Simd},
        topk::{self, Candidate, UNASSIGNED},
    },
    graph::{AdjacencyList, config::PruneKind},
};

/// One rank for 16 independent points. Lanes never exchange candidates.
#[derive(Clone, Copy)]
struct Rank {
    scores: [f32; LANES],
    ids: [u32; LANES],
}

impl Rank {
    const EMPTY: Self = Self {
        scores: [f32::INFINITY; LANES],
        ids: [UNASSIGNED; LANES],
    };
}

#[inline(always)]
fn offer<A: TileArch>(arch: A, leader: u32, scores: A::Vector, nearest: &mut [Rank]) {
    let last = A::Vector::from_array(arch, nearest[nearest.len() - 1].scores);
    if scores.lt_simd(last).none() {
        return;
    }
    let mut distance = scores;
    let mut id = A::u32x16::splat(arch, leader);
    for rank in nearest {
        let previous = A::Vector::from_array(arch, rank.scores);
        let previous_id = A::u32x16::from_array(arch, rank.ids);
        // Compare the original score at every rank. A displaced leader must
        // move ahead of later ties, even when its own distance equals theirs.
        let better = scores.lt_simd(previous);
        rank.scores = better.select(distance, previous).to_array();
        rank.ids = better.select(id, previous_id).to_array();
        distance = better.select(previous, distance);
        id = better.select(previous_id, id);
    }
}

#[inline(always)]
fn rank_panel<A: TileArch>(arch: A, first: usize, scores: &[A::Vector], nearest: &mut [Rank]) {
    // Test the group while its scores are still in the epilogue. A lane's
    // threshold can only decrease. Ties and NaNs cannot displace a leader.
    let last = A::Vector::from_array(arch, nearest[nearest.len() - 1].scores);
    // Use one branch for the whole group. Each comparison is independent.
    let improves = scores
        .iter()
        .fold(false, |hit, &score| hit | score.lt_simd(last).any());
    if improves {
        insert_leaders(arch, first, scores, nearest);
    }
}

// Keep the fanout specializations outside the GEMM tile loop. Revisit
// contenders in sampling order, not in order of their distances.
#[inline(never)]
fn insert_leaders<A: TileArch>(arch: A, first: usize, scores: &[A::Vector], nearest: &mut [Rank]) {
    arch.run_inline(
        #[inline(always)]
        || match nearest.len() {
            1 => fixed::<A, 1>(arch, first, scores, nearest),
            2 => fixed::<A, 2>(arch, first, scores, nearest),
            3 => fixed::<A, 3>(arch, first, scores, nearest),
            8 => fixed::<A, 8>(arch, first, scores, nearest),
            10 => fixed::<A, 10>(arch, first, scores, nearest),
            _ => {
                for (i, &score) in scores.iter().enumerate() {
                    offer(arch, (first + i) as u32, score, nearest);
                }
            }
        },
    );
}

#[inline(always)]
fn fixed<A: TileArch, const F: usize>(
    arch: A,
    first: usize,
    scores: &[A::Vector],
    nearest: &mut [Rank],
) {
    let mut held: [Rank; F] = std::array::from_fn(|i| nearest[i]);
    for (i, &score) in scores.iter().enumerate() {
        offer(arch, (first + i) as u32, score, &mut held);
    }
    nearest.copy_from_slice(&held);
}

struct Stripe<E: Compensation> {
    points: Panels<E>,
    ranks: Vec<Rank>,
}

impl<E: Compensation> AsPooled<()> for Stripe<E> {
    fn create(_: ()) -> Self {
        Self {
            points: Panels::new(),
            ranks: Vec::new(),
        }
    }
    fn modify(&mut self, _: ()) {
        self.ranks.clear();
    }
}

struct Leaf<E: Compensation> {
    pairs: PairBuffers<E>,
    distances: rowmajor::Resizable<f32>,
    kth: Vec<f32>,
    #[cfg(target_arch = "x86_64")]
    top2: super::fused::Top2,
}

impl<E: Compensation> Leaf<E> {
    fn new() -> Self {
        Self {
            pairs: PairBuffers::new(),
            distances: rowmajor::Resizable::new(),
            kth: Vec::new(),
            #[cfg(target_arch = "x86_64")]
            top2: super::fused::Top2::default(),
        }
    }

    fn select<A: TileArch>(
        &mut self,
        arch: A,
        codes: CodeMatrix<'_>,
        scoring: &E,
        ids: &[u32],
        output: rowmajor::Mut<'_, Candidate>,
    ) -> ANNResult<()> {
        crate::graph::pipnn::check_output_rows(ids.len(), output.nrows())?;
        // The next leaf can be shorter. Discard all old thresholds.
        self.kth.clear();
        let product = self.pairs.pack(codes, scoring, ids, ids)?;
        let k = output.ncols();
        #[cfg(target_arch = "x86_64")]
        if k == 2 && !A::Vector::EMULATED {
            // Compact comparison masks leave room for both endpoint
            // trackers. Full-vector masks compete with the score vectors.
            if <A::Vector as SIMDVector>::Mask::ISBITS {
                super::fused::select(arch, &product, output, &mut self.top2);
                return Ok(());
            }
            let slots = output.into_mut_slice().as_chunks_mut::<2>().0;
            self.kth
                .resize(ids.len().next_multiple_of(LANES), f32::INFINITY);
            for first in (0..ids.len()).step_by(LANES) {
                let end = (first + LANES).min(ids.len());
                let strip = product
                    .window(first..end, 0..end)
                    .store(arch, &mut self.distances)?;
                super::fused::select_strip(arch, first, strip, slots, &mut self.kth);
            }
            return Ok(());
        }
        let slots = output.into_mut_slice();
        slots.fill(Candidate::EMPTY);
        self.kth.resize(ids.len(), f32::INFINITY);
        let (distances, kth) = (&mut self.distances, &mut self.kth);
        match k {
            1 => Self::scan(arch, &product, distances, kth, slots.as_chunks_mut::<1>().0),
            2 => Self::scan(arch, &product, distances, kth, slots.as_chunks_mut::<2>().0),
            3 => Self::scan(arch, &product, distances, kth, slots.as_chunks_mut::<3>().0),
            _ => Self::scan(
                arch,
                &product,
                distances,
                kth,
                &mut slots.chunks_exact_mut(k).collect::<Vec<_>>(),
            ),
        }
    }

    fn scan<A: Simd + IntegerGemm>(
        arch: A,
        product: &Product<'_, E>,
        distances: &mut rowmajor::Resizable<f32>,
        kth: &mut [f32],
        nearest: &mut [impl AsMut<[Candidate]>],
    ) -> ANNResult<()> {
        // Bound scratch to a strip. Offer the same score to both endpoints.
        const STRIP: usize = 12;
        for first in (0..nearest.len()).step_by(STRIP) {
            let end = (first + STRIP).min(nearest.len());
            let strip = product.window(first..end, 0..end).store(arch, distances)?;
            for i in first.max(1)..end {
                topk::offer_pairs(arch, i, strip.row(i - first), nearest, kth);
            }
        }
        Ok(())
    }
}

pub(super) struct Integer<'a, A, E: Compensation> {
    arch: A,
    codes: CodeMatrix<'a>,
    scoring: &'a E,
    kind: PruneKind,
    stripes: ObjectPool<Stripe<E>>,
}

impl<'a, A, E: Compensation> Integer<'a, A, E> {
    pub(super) fn new(arch: A, codes: CodeMatrix<'a>, scoring: &'a E, kind: PruneKind) -> Self {
        Self {
            arch,
            codes,
            scoring,
            kind,
            stripes: ObjectPool::with_capacity(None),
        }
    }
}

impl<A, E> Kernels for Integer<'_, A, E>
where
    A: TileArch,
    E: Compensation,
{
    fn assign_leaders(
        &self,
        ids: &[u32],
        leader_ids: &[u32],
        output: rowmajor::Mut<'_, u32>,
    ) -> ANNResult<()> {
        let mut leaders = Rows::new();
        leaders.pack(self.codes, self.scoring, leader_ids)?;
        kernels::assign_stripes(ids, output, |stripe, mut assignments| {
            let mut job = self.stripes.get_ref(());
            let Stripe { points, ranks } = &mut *job;
            points.pack(self.codes, self.scoring, stripe)?;
            let fanout = assignments.ncols();
            let product = Product::new(self.scoring, &leaders, points)?;
            ranks.resize(product.panel_count() * fanout, Rank::EMPTY);
            product.visit(self.arch, |leader, panel, scores| {
                let start = panel * fanout;
                rank_panel(self.arch, leader, scores, &mut ranks[start..start + fanout]);
            });
            // Invalid lanes in the last panel have no output row.
            for (i, row) in assignments.rows_mut().enumerate() {
                let start = i / LANES * fanout;
                for (dst, rank) in row.iter_mut().zip(&ranks[start..start + fanout]) {
                    *dst = rank.ids[i % LANES];
                }
            }
            Ok(())
        })
    }

    fn leaf_ranker(&self) -> Box<kernels::LeafRanker<'_>> {
        let mut leaf = Leaf::new();
        Box::new(move |ids, output| leaf.select(self.arch, self.codes, self.scoring, ids, output))
    }

    fn prune(
        self: Box<Self>,
        candidates: Vec<AdjacencyList<u32>>,
        config: &PruneConfig,
    ) -> ANNResult<Vec<AdjacencyList<u32>>> {
        let (arch, codes, scoring, kind) = (self.arch, self.codes, self.scoring, self.kind);
        drop(self);
        finalization::prune_with(candidates, config, || {
            Pruner::new(arch, codes, scoring, kind)
        })
    }
}

#[cfg(test)]
mod rank_panel_tests {
    use super::*;
    use diskann_wide::{ARCH, arch::Current};

    #[test]
    fn group_threshold_ignores_nan_after_the_only_improvement() {
        let mut lanes = [f32::INFINITY; LANES];
        lanes[LANES - 1] = -0.0;
        let scores = [
            <Current as Simd>::Vector::from_array(ARCH, lanes),
            <Current as Simd>::Vector::splat(ARCH, f32::NAN),
        ];
        let mut nearest = [Rank::EMPTY];
        rank_panel(ARCH, 11, &scores, &mut nearest);
        // Every lane now ties or misses. Keep the earlier leader.
        rank_panel(ARCH, 13, &scores, &mut nearest);
        assert_eq!(nearest[0].ids[0], UNASSIGNED);
        assert_eq!(nearest[0].ids[LANES - 1], 11);
        assert_eq!(nearest[0].scores[LANES - 1].to_bits(), (-0.0f32).to_bits());
    }

    #[rstest::rstest]
    fn sampled_order_and_score_bits_survive_displacement_across_tiles(
        #[values(1, 2, 3, 8, 10, 7, 13)] fanout: usize,
    ) {
        // The last two groups displace earlier ties. Alternate lanes
        // reject every score and must retain their unassigned sentinels.
        let values = [
            f32::NAN,
            f32::INFINITY,
            4.0,
            2.0,
            2.0,
            3.0,
            5.0,
            -0.0,
            0.0,
            1.0,
            f32::NEG_INFINITY,
            2.0,
            -0.0,
        ];
        let order = [10, 7, 8, 12, 9, 3, 4, 11, 5, 2, 6];
        let scores = values.map(|value| {
            <Current as Simd>::Vector::from_array(
                ARCH,
                std::array::from_fn(|lane| if lane % 2 == 0 { value } else { f32::NAN }),
            )
        });
        // IDs above 2^24 cannot all round-trip through f32.
        let first = 0x0100_0001;
        let mut ranks = vec![Rank::EMPTY; fanout];
        for (group, leaders) in scores.chunks(6).enumerate() {
            rank_panel(ARCH, first + group * 6, leaders, &mut ranks);
        }
        for (i, rank) in ranks.iter().enumerate() {
            let (id, distance) = order.get(i).map_or((UNASSIGNED, f32::INFINITY), |&j| {
                ((first + j) as u32, values[j])
            });
            assert_eq!(rank.ids[0], id, "rank {i}");
            assert_eq!(rank.scores[0].to_bits(), distance.to_bits(), "rank {i}");
            assert_eq!(rank.ids[LANES - 1], UNASSIGNED);
            assert_eq!(rank.scores[LANES - 1], f32::INFINITY);
        }
    }
}
