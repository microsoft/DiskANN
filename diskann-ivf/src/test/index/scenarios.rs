/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Index scenarios, each written once over any posting lists and run on every real configuration of
//! them.

use std::num::NonZeroUsize;

use diskann_utils::views::rowmajor;
use rand::{rngs::StdRng, seq::IndexedRandom, SeedableRng};

use super::harness::{Harness, Snapshot};
use crate::{
    centroids::{Assign, Flat},
    config,
    lists::{AssignList, Fit},
    test::{self, Element, TestId},
    InvalidBatch, KMeans, Parallelism,
};

/// Runs every scenario on each lists configuration that `test::for_each_lists!` supplies, so
/// the configurations can't drift apart. Each configuration becomes a module of tests named after
/// the scenarios.
macro_rules! lists {
    ($($name:ident => $lists:expr),+ $(,)?) => {$(
        mod $name {
            use super::*;

            #[test]
            fn random_batches() {
                super::random_batches(Parallelism::Sequential, $lists, stringify!($name));
            }

            #[cfg(feature = "rayon")]
            #[test]
            fn rayon_plans_like_sequential() {
                let ctx = stringify!($name);
                let sequential = super::random_batches(Parallelism::Sequential, $lists, ctx);
                let rayon = super::random_batches(Parallelism::Rayon, $lists, ctx);
                assert_eq!(rayon, sequential, "{ctx}");
            }
        }
    )+};
}

crate::test::for_each_lists!(lists, dim = 4);

/// Rounds of random inserts and deletes: lists fill and split, and deletes leave lists underfull
/// so that they merge. Each round also tries batches that must be rejected whole: an insert that
/// repeats a live ID, and a delete of a deleted ID.
fn random_batches<L>(parallelism: Parallelism, lists: L, ctx: &str) -> Snapshot<L::Id>
where
    L: Fit + AssignList + Sync,
    L::Element: Element,
    L::Id: TestId,
    Flat: Assign<L::Element>,
{
    const SEED: u64 = 0x9e37_79b9_7f4a_7c15;
    const ROUNDS: u32 = 12;
    const BATCH: u32 = 10;

    let config = config::Builder::new(
        12,
        KMeans::new(NonZeroUsize::new(2).unwrap(), 3),
        Some(2),
        4,
        2,
    )
    .build()
    .unwrap();

    let dim = lists.dim().get();
    let mut rng = StdRng::seed_from_u64(SEED);
    let seeds: Vec<f32> = test::sample_rows(&mut rng, 3, dim);
    let seeds = rowmajor::Ref::try_from_data(seeds.as_slice(), 3, dim).unwrap();
    let mut h = Harness::new(config, parallelism, lists, seeds, SEED, ctx);

    for round in 0..ROUNDS {
        let ids: Vec<u32> = (round * BATCH..(round + 1) * BATCH).collect();
        let data = h.sample_rows(ids.len());
        h.insert(&ids, &data);

        let live = h.live_points();
        let fresh = (round + 1) * BATCH;
        let data = h.sample_rows(2);
        let rows = rowmajor::Ref::try_from_data(data.as_slice(), 2, dim).unwrap();
        let cause = h.insert_rejected(&[fresh, live[0]], rows);
        assert_eq!(
            cause,
            InvalidBatch::AlreadyLive(TestId::from_number(live[0]))
        );

        let victims: Vec<u32> = live.choose_multiple(h.rng(), 6).copied().collect();
        h.delete(&victims);
        let cause = h.delete_rejected(&victims[..1]);
        assert_eq!(
            cause,
            InvalidBatch::UnknownPoint(TestId::from_number(victims[0]))
        );
    }

    let (splits, merges) = h.maintenance();
    assert!(
        splits > 0 && merges > 0,
        "{ctx}: the scenario should split and merge lists, not {splits} and {merges}"
    );
    h.snapshot()
}
