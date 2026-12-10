/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Posting-list scenarios, each written once over any implementation and run on every
//! configuration.

use std::{assert_matches, num::NonZeroUsize};

use diskann::ANNError;
use diskann_ivf::{
    clustering::{Centers, KMeans, KMeansError},
    lists::{AssignList, Fit, ListError, Move, PackedLists, Plain},
    ListId, PointId,
};
use diskann_utils::views::rowmajor;
use half::f16;
use rand::seq::IndexedRandom;

use crate::{common::Element, harness::Harness};

/// Runs every scenario on each configuration, so the configurations can't drift apart. Each
/// configuration becomes a module of tests named after the scenarios.
macro_rules! lists {
    ($($name:ident => $lists:expr),+ $(,)?) => {$(
        mod $name {
            use super::*;

            #[test]
            fn lifecycle() {
                super::lifecycle($lists, stringify!($name));
            }

            #[test]
            fn random_batches() {
                super::random_batches($lists, stringify!($name));
            }

            #[test]
            fn rejected_calls_change_nothing() {
                super::rejected_calls_change_nothing($lists, stringify!($name));
            }
        }
    )+};
}

/// The row width of the wider configurations.
const DIM: NonZeroUsize = NonZeroUsize::new(5).unwrap();

lists! {
    packed_f32 => PackedLists::new(Plain::<f32>::new(DIM)),
    packed_f16 => PackedLists::new(Plain::<f16>::new(DIM)),
    packed_f32_dim1 => PackedLists::new(Plain::<f32>::new(NonZeroUsize::MIN)),
}

const A: ListId = ListId::new(5);
const B: ListId = ListId::new(17);
const C: ListId = ListId::new(200);

/// One pass through every operation:
///
/// 1. Insert into two of three lists.
/// 2. Move points, including a list's first member, whose place its last member takes before
///    moving too, and a same-list no-op.
/// 3. Delete a batch that repeats an ID and empties a list, then retire that list.
/// 4. Reject inserts that repeat a live ID or target a retired list.
/// 5. Retry: reinsert a deleted ID with a new row, and insert another ID.
fn lifecycle<L>(lists: L, ctx: &str)
where
    L: Fit + AssignList,
    L::Element: Element,
{
    let mut h = Harness::new(lists, 0x3c4f_9d2e_a7b1_6085, ctx);
    h.create_lists(&[A, B, C]);
    h.insert(&[1, 2, 3, 4, 5, 6], &[A, A, A, A, B, B]);
    h.reassign(&[(1, C), (4, B), (3, A), (5, A)]);

    // B now holds 4 and 6.
    h.delete(&[4, 6, 2, 6]);
    h.retire_list(B);

    let err = h.insert_rejected(&[2, 5], &[A, A]);
    assert_matches!(err, ListError::PointAlreadyPresent(id) if id == PointId::new(5));
    let err = h.insert_rejected(&[2], &[B]);
    assert_matches!(err, ListError::UnknownList(list) if list == B);

    h.insert(&[2, 7], &[A, C]);
}

/// Random rounds of inserts, moves, and deletes over a small ID space, so deleted IDs return.
/// Each round ends by merging a random list away, as the index does: its members move to other
/// lists, it retires, and a list with a new ID replaces it.
fn random_batches<L>(lists: L, ctx: &str)
where
    L: Fit + AssignList,
    L::Element: Element,
{
    const ROUNDS: u32 = 20;
    const LISTS: u32 = 3;
    const IDS: u32 = 24;

    let mut h = Harness::new(lists, 0x6d2f_a1c4_83b0_e957, ctx);
    h.create_lists(&(0..LISTS).map(ListId::new).collect::<Vec<_>>());

    for round in 0..ROUNDS {
        let lists = h.live_lists();

        let live = h.live_points();
        let absent: Vec<u32> = (0..IDS).filter(|id| !live.contains(id)).collect();
        let ids: Vec<u32> = absent.choose_multiple(h.rng(), 6).copied().collect();
        let destinations: Vec<ListId> = ids.iter().map(|_| pick(&lists, h.rng())).collect();
        h.insert(&ids, &destinations);

        // Some destinations are the point's current list.
        let chosen: Vec<u32> = h
            .live_points()
            .choose_multiple(h.rng(), 6)
            .copied()
            .collect();
        let moves: Vec<_> = chosen
            .iter()
            .map(|&id| (id, pick(&lists, h.rng())))
            .collect();
        h.reassign(&moves);

        let mut ids: Vec<u32> = h
            .live_points()
            .choose_multiple(h.rng(), 4)
            .copied()
            .collect();
        ids.extend(ids.first().copied());
        h.delete(&ids);

        let victim = pick(&lists, h.rng());
        let others: Vec<ListId> = lists.iter().copied().filter(|&l| l != victim).collect();
        let moves: Vec<_> = h
            .members(victim)
            .into_iter()
            .map(|id| (id, pick(&others, h.rng())))
            .collect();
        h.reassign(&moves);
        h.retire_list(victim);
        h.create_lists(&[ListId::new(LISTS + round)]);
    }
}

/// Every validation failure is reported by variant and changes nothing, even when the batch
/// holds valid entries before the failing one. Empty batches succeed.
fn rejected_calls_change_nothing<L>(lists: L, ctx: &str)
where
    L: Fit + AssignList,
    L::Element: Element,
{
    use ListError::*;

    let mut h = Harness::new(lists, 0x0b5f_2e91_47c3_d86a, ctx);
    h.create_lists(&[A, B]);
    h.insert(&[1, 2, 3, 4], &[A, A, A, B]);
    let [live, fresh] = [1, 100].map(PointId::new);
    let dim = h.dim();
    let data = h.sample_rows(2);
    let rows = |count| rowmajor::Ref::try_from_data(&data[..count * dim], count, dim).unwrap();
    let wide = rowmajor::Ref::try_from_data(&data[..dim + 1], 1, dim + 1).unwrap();

    let err = h.rejected("insert without destinations", |l| {
        l.insert(&[fresh], rows(1), &[])
    });
    assert_matches!(
        err,
        DestinationCountMismatch {
            ids: 1,
            destinations: 0
        }
    );
    let err = h.rejected("insert of more rows than IDs", |l| {
        l.insert(&[], rows(1), &[])
    });
    assert_matches!(err, RowCountMismatch { ids: 0, rows: 1 });
    let err = h.rejected("insert of a wide row", |l| l.insert(&[fresh], wide, &[A]));
    assert_matches!(err, DimensionMismatch { expected, actual } if expected == dim && actual == dim + 1);
    let err = h.rejected("insert of a repeated ID", |l| {
        l.insert(&[fresh, fresh], rows(2), &[A, B])
    });
    assert_matches!(err, RepeatedPoint(id) if id == fresh);
    let err = h.rejected("insert of a live ID", |l| {
        l.insert(&[fresh, live], rows(2), &[A, B])
    });
    assert_matches!(err, PointAlreadyPresent(id) if id == live);
    let err = h.rejected("insert into an unknown list", |l| {
        l.insert(&[fresh], rows(1), &[C])
    });
    assert_matches!(err, UnknownList(C));

    let err = h.rejected("move of an unknown ID", |l| {
        l.reassign(&[Move { id: live, to: B }, Move { id: fresh, to: B }])
    });
    assert_matches!(err, UnknownPoint(id) if id == fresh);
    let err = h.rejected("repeated move", |l| {
        l.reassign(&[Move { id: live, to: B }, Move { id: live, to: A }])
    });
    assert_matches!(err, RepeatedPoint(id) if id == live);
    let err = h.rejected("move to an unknown list", |l| {
        l.reassign(&[Move { id: live, to: C }])
    });
    assert_matches!(err, UnknownList(C));
    let err = h.rejected("delete of an unknown ID", |l| l.delete(&[live, fresh]));
    assert_matches!(err, UnknownPoint(id) if id == fresh);

    let err = h.rejected("retirement of a nonempty list", |l| l.retire_empty_list(A));
    assert_matches!(
        err,
        ListNotEmpty {
            list: A,
            members: 3
        }
    );
    let err = h.rejected("creation of a live list", |l| l.create_list(A));
    assert_matches!(err, ListAlreadyExists(A));
    let err = h.rejected("retirement of an unknown list", |l| l.retire_empty_list(C));
    let err = ANNError::from(err);
    assert_matches!(err.downcast_ref::<ListError>(), Some(UnknownList(C)));

    let two = KMeans::new(NonZeroUsize::new(2).unwrap(), 1);
    let err = h.rejected("fit of an unknown list", |l| l.fit_centers(C, &two));
    assert_matches!(err, UnknownList(C));
    let err = h.rejected("fit of a list smaller than k", |l| l.fit_centers(B, &two));
    assert_matches!(err, Fit(KMeansError::TooFewRows { rows: 1, k: 2 }));
    let centers = Centers::new(rowmajor::Owned::from_element(1, dim + 1, 0.0)).unwrap();
    let err = h.rejected("assigning to wide centers", |l| l.assign_list(A, &centers));
    assert_matches!(err, DimensionMismatch { expected, actual } if expected == dim && actual == dim + 1);
    let origin = h.origin();
    let err = h.rejected("assigning an unknown list", |l| l.assign_list(C, &origin));
    assert_matches!(err, UnknownList(C));

    h.insert(&[], &[]);
    h.delete(&[]);
}

fn pick(lists: &[ListId], rng: &mut impl rand::Rng) -> ListId {
    *lists.choose(rng).unwrap()
}
