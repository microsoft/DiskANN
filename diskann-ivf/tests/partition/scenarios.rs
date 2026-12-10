/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Partition scenarios, each written once over any store and run on every real store
//! configuration.

use std::{assert_matches, num::NonZeroUsize};

use diskann_ivf::{
    partition::PartitionError,
    store::{FlatStore, Plain, VectorStore},
    ListId, PointId,
};
use half::f16;
use rand::seq::IndexedRandom;

use crate::{common::Element, harness::Harness};

/// Runs every scenario on each store configuration, so the configurations can't drift apart. Each
/// configuration becomes a module of tests named after the scenarios.
macro_rules! stores {
    ($($name:ident => $store:expr),+ $(,)?) => {$(
        mod $name {
            use super::*;

            #[test]
            fn lifecycle() {
                super::lifecycle($store, stringify!($name));
            }

            #[test]
            fn random_batches() {
                super::random_batches($store, stringify!($name));
            }
        }
    )+};
}

/// The row width of the wider configurations.
const DIM: NonZeroUsize = NonZeroUsize::new(5).unwrap();

stores! {
    flat_f32 => FlatStore::new(Plain::<f32>::new(DIM)),
    flat_f16 => FlatStore::new(Plain::<f16>::new(DIM)),
    flat_f32_dim1 => FlatStore::new(Plain::<f32>::new(NonZeroUsize::MIN)),
}

/// One pass through every partition operation:
///
/// 1. Insert into two of three lists.
/// 2. Move points, including a list's first member, whose slot its last member takes before
///    moving too, and a same-list no-op.
/// 3. Delete a batch that repeats an ID and empties a list, then retire that list.
/// 4. Reject inserts that repeat a live ID or target a retired list. Nothing is published, not
///    even the fresh ID that the store would put in a freed slot.
/// 5. Retry: reinsert a deleted ID with a new row, and insert another ID into a freed slot.
fn lifecycle<S>(store: S, ctx: &str)
where
    S: VectorStore,
    S::Element: Element,
{
    const A: ListId = ListId::new(5);
    const B: ListId = ListId::new(17);
    const C: ListId = ListId::new(200);

    let mut h = Harness::new(store, 0x3c4f_9d2e_a7b1_6085, ctx);
    h.create_lists(&[A, B, C]);
    h.insert(&[1, 2, 3, 4, 5, 6], &[A, A, A, A, B, B]);
    h.reassign(&[(1, C), (4, B), (3, A), (5, A)]);

    // B now holds 4 and 6.
    h.delete(&[4, 6, 2, 6]);
    h.retire_list(B);

    let err = h.insert_rejected(&[2, 5], &[A, A]);
    assert_matches!(err, PartitionError::PointAlreadyPresent(id) if id == PointId::new(5));
    let err = h.insert_rejected(&[2], &[B]);
    assert_matches!(err, PartitionError::UnknownList(list) if list == B);

    h.insert(&[2, 7], &[A, C]);
}

/// Random rounds of inserts, moves, and deletes over a small ID space, so deleted IDs return
/// and freed slots are reused. Each round ends by merging a random list away, as the index does:
/// its members move to other lists, it retires, and a list with a new ID replaces it.
fn random_batches<S>(store: S, ctx: &str)
where
    S: VectorStore,
    S::Element: Element,
{
    const ROUNDS: u32 = 20;
    const LISTS: u32 = 3;
    const IDS: u32 = 24;

    let mut h = Harness::new(store, 0x6d2f_a1c4_83b0_e957, ctx);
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

fn pick(lists: &[ListId], rng: &mut impl rand::Rng) -> ListId {
    *lists.choose(rng).unwrap()
}
