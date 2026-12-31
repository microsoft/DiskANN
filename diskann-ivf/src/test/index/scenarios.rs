/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Index scenarios, each written once over any posting lists and run on every real configuration of
//! them.

use rand::{rngs::StdRng, seq::IndexedRandom, SeedableRng};

use super::harness::{Batch, Harness, Snapshot};
use crate::{
    centroids::{Assign, Flat},
    config,
    lists::{AssignList, Fit},
    parallel::tests::EVERY,
    test::{kmeans, rows, sample_rows, Element, TestId},
    InvalidBatch, Parallelism,
};

crate::test::for_each_lists!(dim = 4, [random_batches]);

/// Random batches leave the same index wherever they plan their maintenance.
fn random_batches<L>(lists: impl Fn() -> L, ctx: &str)
where
    L: Fit + AssignList + Sync,
    L::Element: Element,
    L::Id: TestId,
    Flat: Assign<L::Element>,
{
    let expected = run_batches(Parallelism::Sequential, lists(), ctx);
    for &parallelism in EVERY {
        let got = run_batches(parallelism, lists(), ctx);
        assert_eq!(got, expected, "{ctx}: {parallelism:?}");
    }
}

/// Rounds of random inserts and deletes: lists fill and split, and deletes leave lists underfull
/// so that they merge. Each round also tries batches that must be rejected whole: an insert that
/// repeats a live ID, and a delete of a deleted ID.
fn run_batches<L>(parallelism: Parallelism, lists: L, ctx: &str) -> Snapshot<L::Id>
where
    L: Fit + AssignList + Sync,
    L::Element: Element,
    L::Id: TestId,
    Flat: Assign<L::Element>,
{
    const SEED: u64 = 0x9e37_79b9_7f4a_7c15;
    const ROUNDS: u32 = 12;
    const BATCH: u32 = 10;

    let config = config::Builder::new(12, kmeans(2, 3), Some(2), 4, 2);
    let dim = lists.dim().get();
    let seeds = sample_rows(&mut StdRng::seed_from_u64(SEED), 3, dim);
    let ctx = format!("{ctx} ({parallelism:?}, seed {SEED:#x})");
    let mut h = Harness::new(
        config.build().unwrap(),
        parallelism,
        lists,
        rows(&seeds, dim),
        ctx.clone(),
    );

    let rng = &mut StdRng::seed_from_u64(SEED);
    for round in 0..ROUNDS {
        let ids: Vec<u32> = (round * BATCH..(round + 1) * BATCH).collect();
        let data = sample_rows(rng, ids.len(), dim);
        h.apply(Batch::Insert(&ids, rows(&data, dim)));

        let live = h.live_points();
        let data = sample_rows(rng, 2, dim);
        let repeat = [(round + 1) * BATCH, live[0]];
        let cause = h.reject(Batch::Insert(&repeat, rows(&data, dim)));
        assert_eq!(
            cause,
            InvalidBatch::AlreadyLive(L::Id::from_number(live[0]))
        );

        let victims: Vec<u32> = live.choose_multiple(rng, 6).copied().collect();
        h.apply(Batch::Delete(&victims));
        let cause = h.reject(Batch::Delete(&victims[..1]));
        let gone = L::Id::from_number(victims[0]);
        assert_eq!(cause, InvalidBatch::UnknownPoint(gone));
    }

    assert!(h.splits > 0 && h.merges > 0, "{ctx}: no split or no merge");
    h.snapshot()
}
