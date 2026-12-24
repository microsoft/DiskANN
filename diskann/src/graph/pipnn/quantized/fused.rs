/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Select two neighbors per leaf position from the strict lower triangle.
//! Each pair contributes the same score bits to both endpoints. The later
//! position supplies the row. The earlier position supplies the column.

use diskann_quantization::integer::{Epilogue, MAX_BLOCK_ROWS};
use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};
use diskann_wide::{
    BitMask, SIMDMask, SIMDMinMax, SIMDPartialEq, SIMDPartialOrd, SIMDSelect, SIMDVector,
};

use super::{TileArch, product::Product, score::Compensation};
use crate::graph::pipnn::{
    simd::{LANES, Simd},
    topk::Candidate,
};

type Mask<A> = <<A as Simd>::Vector as SIMDVector>::Mask;

/// Column winners persist across row batches, but not across leaves.
#[derive(Debug, Default)]
pub(super) struct Top2 {
    database: Vec<Panel>,
}

impl Top2 {
    fn reset(&mut self, count: usize) -> &mut [Panel] {
        // Retain the allocation. Reset even the padded lanes of a reused panel.
        self.database.clear();
        self.database.resize(count.div_ceil(LANES), Panel::EMPTY);
        &mut self.database
    }
}

/// Keep column winners for the whole leaf. Row winners need to live
/// only until the last group of columns in their block.
pub(super) fn select<A: TileArch, E: Compensation>(
    arch: A,
    product: &Product<'_, E>,
    mut output: rowmajor::Mut<'_, Candidate>,
    scratch: &mut Top2,
) {
    let database = scratch.reset(output.nrows());
    product.gemm.lower_triangle().run(
        arch,
        &mut Winners {
            product,
            database,
            queries: [Tracker::empty(arch); MAX_BLOCK_ROWS],
        },
    );
    for (point, pair) in output
        .as_mut_slice()
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .enumerate()
    {
        *pair = database[point / LANES].nearest(point % LANES);
    }
}

struct Winners<'a, A: TileArch, E: Compensation> {
    product: &'a Product<'a, E>,
    database: &'a mut [Panel],
    queries: [Tracker<A>; MAX_BLOCK_ROWS],
}

impl<A: TileArch, E: Compensation> Epilogue<A, A::u32x16> for Winners<'_, A, E> {
    #[inline(always)]
    fn apply<const R: usize, const P: usize>(
        &mut self,
        arch: A,
        first: usize,
        col: usize,
        _: usize,
        products: [[A::u32x16; P]; R],
    ) {
        self.product
            .compensate(arch, first, col, products, |first, index, scores| {
                let base = index * LANES;
                let positions =
                    A::u32x16::from_array(arch, std::array::from_fn(|i| (base + i) as u32));
                let mut db = self.database[index].load(arch);
                for (r, &scores) in scores.iter().enumerate() {
                    // Only earlier positions are eligible. This also excludes
                    // padding and the diagonal in the last group.
                    let source = first + r;
                    let valid = source.saturating_sub(base).min(LANES);
                    let mask = Mask::<A>::keep_first(arch, valid);
                    let scores = mask.select(scores, A::Vector::splat(arch, f32::INFINITY));
                    self.queries[r].insert(scores, positions);
                    db.insert(scores, A::u32x16::splat(arch, source as u32));
                }
                self.database[index] = db.store();
            });
    }

    #[inline(always)]
    fn finish_rows(&mut self, arch: A, first: usize, count: usize) {
        for r in 0..count {
            let source = first + r;
            let query = std::mem::replace(&mut self.queries[r], Tracker::empty(arch));
            self.database[source / LANES].merge(source % LANES, query.winners(arch));
        }
    }
}

/// Each lane owns the two winners for one column position in the leaf.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy)]
struct Panel {
    s0: [f32; LANES],
    s1: [f32; LANES],
    i0: [u32; LANES],
    i1: [u32; LANES],
}

impl Panel {
    const EMPTY: Self = Self {
        s0: [Candidate::EMPTY.distance; LANES],
        s1: [Candidate::EMPTY.distance; LANES],
        i0: [Candidate::EMPTY.local_idx; LANES],
        i1: [Candidate::EMPTY.local_idx; LANES],
    };

    #[inline(always)]
    fn load<A: TileArch>(&self, arch: A) -> Tracker<A> {
        Tracker {
            s0: A::Vector::from_array(arch, self.s0),
            s1: A::Vector::from_array(arch, self.s1),
            i0: A::u32x16::from_array(arch, self.i0),
            i1: A::u32x16::from_array(arch, self.i1),
        }
    }

    #[inline(always)]
    fn nearest(&self, lane: usize) -> [Candidate; 2] {
        [
            Candidate::new(self.i0[lane], self.s0[lane]),
            Candidate::new(self.i1[lane], self.s1[lane]),
        ]
    }

    #[inline(always)]
    fn merge(&mut self, lane: usize, winners: [Candidate; 2]) {
        // Later rows in this batch can already occupy the column. Break ties
        // by leaf position here, not by arrival time as in the SIMD streams.
        let mut nearest = self.nearest(lane);
        for candidate in winners {
            insert_scalar(&mut nearest, candidate);
        }
        self.s0[lane] = nearest[0].distance;
        self.s1[lane] = nearest[1].distance;
        self.i0[lane] = nearest[0].local_idx;
        self.i1[lane] = nearest[1].local_idx;
    }
}

/// Row trackers span panels. Column trackers span rows in a batch.
#[derive(Clone, Copy)]
struct Tracker<A: Simd> {
    s0: A::Vector,
    s1: A::Vector,
    i0: A::u32x16,
    i1: A::u32x16,
}

impl<A: TileArch> Tracker<A> {
    #[inline(always)]
    fn empty(arch: A) -> Self {
        Panel::EMPTY.load(arch)
    }

    #[inline(always)]
    fn insert(&mut self, scores: A::Vector, positions: A::u32x16) {
        // Each lane receives positions in ascending order. Strict comparisons
        // retain earlier ties and reject NaN and positive infinity. Demote the
        // old head before replacing it, even when both comparisons succeed.
        let first = scores.lt_simd(self.s0);
        let second = scores.lt_simd(self.s1);
        self.s1 = first.select(self.s0, second.select(scores, self.s1));
        self.i1 = first.select(self.i0, second.select(positions, self.i1));
        self.s0 = first.select(scores, self.s0);
        self.i0 = first.select(positions, self.i0);
    }

    #[inline(always)]
    fn store(self) -> Panel {
        Panel {
            s0: self.s0.to_array(),
            s1: self.s1.to_array(),
            i0: self.i0.to_array(),
            i1: self.i1.to_array(),
        }
    }

    #[inline(always)]
    fn winners(mut self, arch: A) -> [Candidate; 2] {
        let mut winners = [Candidate::EMPTY; 2];
        for (rank, winner) in winners.iter_mut().enumerate() {
            // A lane head is the best remaining position in that lane. Flip
            // each lane-index bit in turn to compare all 16 heads.
            let minimum = min_pair::<8, _>(arch, self.s0);
            let minimum = min_pair::<4, _>(arch, minimum);
            let minimum = min_pair::<2, _>(arch, minimum);
            let minimum = min_pair::<1, _>(arch, minimum);
            if minimum.to_array()[0] == f32::INFINITY {
                break;
            }
            // Insertion rejects NaNs, so at least one head equals the minimum.
            // A lower lane can come from a later panel and lose a position tie.
            let positions = self.i0.to_array();
            let mut equal = A::active_lanes(self.s0.eq_simd(minimum)) as u16;
            let mut lane = equal.trailing_zeros() as usize;
            equal &= equal - 1;
            while equal != 0 {
                let other = equal.trailing_zeros() as usize;
                equal &= equal - 1;
                if positions[other] < positions[lane] {
                    lane = other;
                }
            }
            // The minimum can have either zero sign. Copy the winning score
            // from its original lane and advance only that lane for rank two.
            *winner = Candidate::new(positions[lane], self.s0.to_array()[lane]);
            if rank == 0 {
                let advance: Mask<A> =
                    BitMask::<LANES, A>::from_underlying(arch, 1_u16 << lane).into();
                self.s0 = advance.select(self.s1, self.s0);
                self.i0 = advance.select(self.i1, self.i0);
            }
        }
        winners
    }
}

#[inline(always)]
fn min_pair<const BIT: usize, A: Simd>(arch: A, scores: A::Vector) -> A::Vector {
    let lanes = scores.to_array();
    let peers = A::Vector::from_array(arch, std::array::from_fn(|i| lanes[i ^ BIT]));
    scores.min_simd(peers)
}

/// With full-vector comparison masks, keep one row tracker live and
/// gate scalar column updates by the current second-best threshold.
pub(super) fn select_strip<A: TileArch>(
    arch: A,
    first: usize,
    scores: rowmajor::Ref<'_, f32>,
    neighbors: &mut [[Candidate; 2]],
    kth: &mut [f32],
) {
    arch.run(
        #[inline(always)]
        || {
            for (offset, row) in scores.rows().enumerate() {
                let source = first + offset;
                let mut tracker = Tracker::empty(arch);
                for (group, values) in row.as_chunks::<LANES>().0[..source.div_ceil(LANES)]
                    .iter()
                    .enumerate()
                {
                    let base = group * LANES;
                    let mut distances = A::Vector::from_array(arch, *values);
                    // Mask the diagonal and all later positions, including
                    // padding, before either endpoint can accept a pair.
                    if source - base < LANES {
                        distances = Mask::<A>::keep_first(arch, source - base)
                            .select(distances, A::Vector::splat(arch, f32::INFINITY));
                    }
                    tracker.insert(
                        distances,
                        A::u32x16::from_array(arch, std::array::from_fn(|i| (base + i) as u32)),
                    );
                    crate::graph::pipnn::topk::offer_columns(
                        arch, source, group, values, distances, neighbors, kth,
                    );
                }
                // Only a later source can offer this point a column update.
                // Replace both old slots before the next source visits them.
                let nearest = tracker.winners(arch);
                kth[source] = nearest[1].distance;
                neighbors[source] = nearest;
            }
        },
    );
}

#[inline(always)]
fn insert_scalar(nearest: &mut [Candidate; 2], candidate: Candidate) {
    if candidate.distance.is_nan() || candidate.distance == f32::INFINITY {
        return;
    }
    let before = |old: Candidate| {
        candidate.distance < old.distance
            || (candidate.distance == old.distance && candidate.local_idx < old.local_idx)
    };
    if before(nearest[0]) {
        nearest[1] = nearest[0];
        nearest[0] = candidate;
    } else if before(nearest[1]) {
        nearest[1] = candidate;
    }
}

#[cfg(test)]
mod tracker_tests {
    use super::*;
    use diskann_wide::arch::x86_64::{V3, V4};

    use diskann_wide::arch::Scalar;
    fn offer_panel<A: TileArch>(arch: A, row: &mut Tracker<A>, base: u32, scores: [f32; LANES]) {
        row.insert(
            A::Vector::from_array(arch, scores),
            A::u32x16::from_array(arch, std::array::from_fn(|lane| base + lane as u32)),
        );
    }

    #[rstest::rstest]
    #[case::scalar(Some(Scalar::new()))]
    #[case::v3(V3::new_checked())]
    #[case::v4(V4::new_checked_miri())]
    fn tied_heads_rank_by_position_and_keep_their_zero_signs<A: TileArch>(#[case] arch: Option<A>) {
        let Some(arch) = arch else {
            return;
        };
        let mut row = Tracker::empty(arch);
        let mut first = [1.0; LANES];
        first[15] = 0.0;
        let mut second = [1.0; LANES];
        second[0] = -0.0;
        second[15] = -0.0;

        offer_panel(arch, &mut row, 0, first);
        offer_panel(arch, &mut row, 16, second);
        let winners = row.winners(arch);

        assert_eq!(
            winners.map(|c| (c.local_idx, c.distance.to_bits())),
            [(15, 0.0_f32.to_bits()), (16, (-0.0_f32).to_bits())]
        );
    }

    #[rstest::rstest]
    #[case::scalar(Some(Scalar::new()))]
    #[case::v3(V3::new_checked())]
    #[case::v4(V4::new_checked_miri())]
    fn second_winner_can_be_the_demoted_head_in_the_same_lane<A: TileArch>(
        #[case] arch: Option<A>,
    ) {
        let Some(arch) = arch else {
            return;
        };
        let mut row = Tracker::empty(arch);
        let mut tied = [3.0; LANES];
        tied[7] = 2.0;
        let mut better = [3.0; LANES];
        better[7] = f32::NEG_INFINITY;

        offer_panel(arch, &mut row, 0, tied);
        offer_panel(arch, &mut row, 16, better);
        offer_panel(arch, &mut row, 32, tied);

        assert_eq!(
            row.winners(arch),
            [
                Candidate::new(23, f32::NEG_INFINITY),
                Candidate::new(7, 2.0)
            ]
        );
    }

    #[rstest::rstest]
    #[case::scalar(Some(Scalar::new()))]
    #[case::v3(V3::new_checked())]
    #[case::v4(V4::new_checked_miri())]
    fn nan_and_positive_infinity_leave_the_second_slot_empty<A: TileArch>(#[case] arch: Option<A>) {
        let Some(arch) = arch else {
            return;
        };
        let mut row = Tracker::empty(arch);
        let mut scores = [f32::NAN; LANES];
        scores[3] = 1.0;

        offer_panel(arch, &mut row, 0, scores);
        offer_panel(arch, &mut row, 16, [f32::INFINITY; LANES]);
        let panel = row.store();

        assert_eq!(panel.nearest(0), [Candidate::EMPTY; 2]);
        assert_eq!(
            panel.load(arch).winners(arch),
            [Candidate::new(3, 1.0), Candidate::EMPTY]
        );
    }

    #[test]
    fn buffered_strips_ignore_the_upper_triangle_and_preserve_cross_strip_ties() {
        let Some(arch) = V3::new_checked() else {
            return;
        };
        // Two adjacent pairs tie at zero across strips. A score above the
        // diagonal or in a padding lane would outrank every valid neighbor.
        let scores = rowmajor::Owned::from_fn(18, 32, |p| match (p.row, p.col) {
            (i, j) if i <= j => f32::NEG_INFINITY,
            (16, 15) => -0.0,
            (17, 16) => 0.0,
            (i, j) => (i - j) as f32,
        });
        let mut slots = [[Candidate::new(9, -10.0); 2]; 18];
        let mut kth = [-1.0; 32];
        for strip in [0..16, 16..18] {
            select_strip(
                arch,
                strip.start,
                scores.subview(strip).unwrap(),
                &mut slots,
                &mut kth,
            );
        }

        assert_eq!(slots[0], [Candidate::new(1, 1.0), Candidate::new(2, 2.0)]);
        assert_eq!(
            slots[16].map(|c| (c.local_idx, c.distance.to_bits())),
            [(15, (-0.0_f32).to_bits()), (17, 0.0_f32.to_bits())],
        );
        assert_eq!(
            slots[17],
            [Candidate::new(16, 0.0), Candidate::new(15, 2.0)]
        );
    }

    #[test]
    fn earlier_row_displaces_a_tied_column_without_changing_zero_signs() {
        let mut panel = Panel::EMPTY;
        panel.merge(9, [Candidate::new(10, -0.0), Candidate::new(11, 1.0)]);

        panel.merge(9, [Candidate::new(1, 0.0), Candidate::EMPTY]);

        assert_eq!(
            panel
                .nearest(9)
                .map(|c| (c.local_idx, c.distance.to_bits())),
            [(1, 0.0_f32.to_bits()), (10, (-0.0_f32).to_bits())]
        );
    }

    #[test]
    fn nonrankable_rows_cannot_claim_an_empty_column_slot() {
        let mut panel = Panel::EMPTY;
        panel.merge(
            4,
            [
                Candidate::new(1, f32::NAN),
                Candidate::new(2, f32::INFINITY),
            ],
        );
        assert_eq!(panel.nearest(4), [Candidate::EMPTY; 2]);
    }

    #[test]
    fn smaller_leaf_discards_both_winners_in_active_and_padded_lanes() {
        let mut scratch = Top2::default();
        let old = scratch.reset(17);
        let pair = [Candidate::new(1, 1.0), Candidate::new(2, 2.0)];
        old[0].merge(0, pair);
        old[0].merge(15, pair);
        old[1].merge(0, pair);

        let small = scratch.reset(1);
        assert_eq!(small[0].nearest(0), [Candidate::EMPTY; 2]);
        assert_eq!(small[0].nearest(15), [Candidate::EMPTY; 2]);

        let large = scratch.reset(17);
        assert_eq!(large[1].nearest(0), [Candidate::EMPTY; 2]);
    }
}
