/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Posting-list scenarios, each written once over any implementation and run on every
//! configuration.

use rand::seq::IndexedRandom;

use super::harness::{moves_to, Harness};
use crate::{
    lists::{AssignList, Fit},
    test::{Element, TestId},
    ListId,
};

/// Runs every scenario on each configuration that `test::for_each_lists!` supplies, so the
/// configurations can't drift apart. Each configuration becomes a module of tests named after the
/// scenarios.
macro_rules! lists {
    ($($name:ident => $lists:expr),+ $(,)?) => {$(
        mod $name {
            #[test]
            fn lifecycle() {
                super::lifecycle($lists, stringify!($name));
            }

            #[test]
            fn random_batches() {
                super::random_batches($lists, stringify!($name));
            }
        }
    )+};
}

crate::test::for_each_lists!(lists, dim = 5);

const A: ListId = ListId::new(5);
const B: ListId = ListId::new(17);
const C: ListId = ListId::new(200);

/// One pass through every operation:
///
/// 1. Insert into two of three lists.
/// 2. Move points, including a list's first and last members, and a same-list no-op.
/// 3. Delete a batch that repeats an ID and empties a list, then retire that list.
/// 4. Reinsert a deleted ID with a new row, and insert another ID.
/// 5. Make calls with nothing to do. A group without points may name a retired list.
fn lifecycle<L>(lists: L, ctx: &str)
where
    L: Fit + AssignList,
    L::Element: Element,
    L::Id: TestId,
{
    let mut h = Harness::new(lists, 0x3c4f_9d2e_a7b1_6085, ctx);
    h.create_lists(&[A, B, C]);
    h.insert(&[5, 6, 1, 2, 3, 4], &[B, B, A, A, A, A]);
    h.reassign(vec![
        moves_to(C, &[1, 4]),
        moves_to(A, &[3, 5]),
        moves_to(C, &[2]),
    ]);

    // Only 6 remains in B; 4 and 2 left A in different groups bound for C.
    h.delete(&[4, 6, 2, 6]);
    h.retire_list(B);

    h.insert(&[2, 7], &[A, C]);

    h.insert(&[], &[]);
    h.reassign(vec![]);
    h.reassign(vec![moves_to(B, &[])]);
    h.delete(&[]);
}

/// Random rounds of inserts, moves, and deletes over a small ID space, so deleted IDs return.
/// Each round ends by merging a random list away, as the index does: its members move to other
/// lists, it retires, and a list with a new ID replaces it.
fn random_batches<L>(lists: L, ctx: &str)
where
    L: Fit + AssignList,
    L::Element: Element,
    L::Id: TestId,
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
            .chunks(2)
            .map(|ids| moves_to(pick(&lists, h.rng()), ids))
            .collect();
        h.reassign(moves);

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
            .chunks(2)
            .map(|ids| moves_to(pick(&others, h.rng()), ids))
            .collect();
        h.reassign(moves);
        h.retire_list(victim);
        h.create_lists(&[ListId::new(LISTS + round)]);
    }
}

fn pick(lists: &[ListId], rng: &mut impl rand::Rng) -> ListId {
    *lists.choose(rng).unwrap()
}
