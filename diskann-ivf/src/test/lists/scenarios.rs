/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Posting-list scenarios, each written once over any implementation and run on every
//! configuration.

use rand::{rngs::StdRng, seq::IndexedRandom, SeedableRng};

use super::harness::Harness;
use crate::{
    lists::{AssignList, Fit},
    test::{sample_rows, Element, TestId},
    ListId,
};

crate::test::for_each_lists!(dim = 5, [lifecycle, random_batches]);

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
fn lifecycle<L>(lists: impl Fn() -> L, ctx: &str)
where
    L: Fit + AssignList,
    L::Element: Element,
    L::Id: TestId,
{
    const SEED: u64 = 0x3c4f_9d2e_a7b1_6085;
    let lists = lists();
    let mut rng = StdRng::seed_from_u64(SEED);
    let dim = lists.dim().get();
    let mut sample = |count| sample_rows(&mut rng, count, dim);

    let mut h = Harness::new(lists, format!("{ctx} (seed {SEED:#x})"));
    h.create_lists(&[A, B, C]);
    h.insert(&[5, 6, 1, 2, 3, 4], &[B, B, A, A, A, A], &sample(6));
    h.reassign(&[(C, &[1, 4]), (A, &[3, 5]), (C, &[2])]);

    // Only 6 remains in B; 4 and 2 left A in different groups bound for C.
    h.delete(&[4, 6, 2, 6]);
    h.retire_list(B);

    h.insert(&[2, 7], &[A, C], &sample(2));

    h.insert(&[], &[], &[]);
    h.reassign(&[]);
    h.reassign(&[(B, &[])]);
    h.delete(&[]);
}

/// Random rounds of inserts, moves, and deletes over a small ID space, so deleted IDs return.
/// Each round ends by merging a random list away, as the index does: its members move to other
/// lists, it retires, and a list with a new ID replaces it.
fn random_batches<L>(lists: impl Fn() -> L, ctx: &str)
where
    L: Fit + AssignList,
    L::Element: Element,
    L::Id: TestId,
{
    const SEED: u64 = 0x6d2f_a1c4_83b0_e957;
    const ROUNDS: u32 = 20;
    const LISTS: u32 = 3;
    const IDS: u32 = 24;

    let lists = lists();
    let rng = &mut StdRng::seed_from_u64(SEED);
    let dim = lists.dim().get();

    fn choose<T: Copy>(from: &[T], count: usize, rng: &mut StdRng) -> Vec<T> {
        from.choose_multiple(rng, count).copied().collect()
    }

    let mut h = Harness::new(lists, format!("{ctx} (seed {SEED:#x})"));
    h.create_lists(&(0..LISTS).map(ListId::new).collect::<Vec<_>>());

    for round in 0..ROUNDS {
        let lists = h.live_lists();

        let live = h.live_points();
        let absent: Vec<u32> = (0..IDS).filter(|id| !live.contains(id)).collect();
        let ids = choose(&absent, 6, rng);
        let to: Vec<_> = ids.iter().map(|_| *lists.choose(rng).unwrap()).collect();
        h.insert(&ids, &to, &sample_rows(rng, ids.len(), dim));

        // Some destinations are the point's current list.
        let chosen = choose(&h.live_points(), 6, rng);
        let groups = chosen
            .chunks(2)
            .map(|ids| (*lists.choose(rng).unwrap(), ids));
        h.reassign(&groups.collect::<Vec<_>>());

        let mut ids = choose(&h.live_points(), 4, rng);
        ids.extend(ids.first().copied());
        h.delete(&ids);

        let victim = *lists.choose(rng).unwrap();
        let others: Vec<ListId> = lists.iter().copied().filter(|&l| l != victim).collect();
        let members = h.members(victim);
        let groups = members
            .chunks(2)
            .map(|ids| (*others.choose(rng).unwrap(), ids));
        h.reassign(&groups.collect::<Vec<_>>());
        h.retire_list(victim);
        h.create_lists(&[ListId::new(LISTS + round)]);
    }
}
