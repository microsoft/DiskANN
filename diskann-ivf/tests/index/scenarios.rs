/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Index scenarios, each written once over any store and run on every real store configuration.

use std::num::NonZeroUsize;

use diskann_ivf::{
    centroids::{Assign, FlatCentroids},
    store::{FlatStore, Plain, VectorStore},
    IvfConfig, KMeans, MergeConfig, Parallelism, SplitConfig,
};
use diskann_utils::views::rowmajor;
use half::f16;
use rand::{rngs::StdRng, seq::IndexedRandom, SeedableRng};

use crate::{
    common::Element,
    harness::{Harness, Snapshot},
};

/// Runs every scenario on each store configuration, so the configurations can't drift apart. Each
/// configuration becomes a module of tests named after the scenarios.
macro_rules! stores {
    ($($name:ident => $store:expr),+ $(,)?) => {$(
        mod $name {
            use super::*;

            #[test]
            fn random_batches() {
                super::random_batches(Parallelism::Sequential, $store, stringify!($name));
            }

            #[cfg(feature = "rayon")]
            #[test]
            fn rayon_plans_like_sequential() {
                let ctx = stringify!($name);
                let sequential = super::random_batches(Parallelism::Sequential, $store, ctx);
                let rayon = super::random_batches(Parallelism::Rayon, $store, ctx);
                assert_eq!(rayon, sequential, "{ctx}");
            }
        }
    )+};
}

/// The row width of the wider configurations.
const DIM: NonZeroUsize = NonZeroUsize::new(4).unwrap();

stores! {
    flat_f32 => FlatStore::new(Plain::<f32>::new(DIM)),
    flat_f16 => FlatStore::new(Plain::<f16>::new(DIM)),
    flat_f32_dim1 => FlatStore::new(Plain::<f32>::new(NonZeroUsize::MIN)),
}

/// Rounds of random inserts and deletes: lists fill and split, and deletes leave lists underfull
/// so that they merge. Each round also tries batches that must be rejected whole: an insert that
/// repeats a live ID, and a delete of a deleted ID.
fn random_batches<S>(parallelism: Parallelism, store: S, ctx: &str) -> Snapshot
where
    S: VectorStore + Sync,
    S::Element: Element,
    FlatCentroids: Assign<S::Element>,
{
    const SEED: u64 = 0x9e37_79b9_7f4a_7c15;
    const ROUNDS: u32 = 12;
    const BATCH: u32 = 10;

    let split = SplitConfig {
        threshold: NonZeroUsize::new(12).unwrap(),
        kmeans: KMeans::new(NonZeroUsize::new(2).unwrap(), 3),
        reassign_neighbors: Some(NonZeroUsize::new(2).unwrap()),
    };
    let merge = MergeConfig {
        threshold: NonZeroUsize::new(4).unwrap(),
        neighbors: NonZeroUsize::new(2).unwrap(),
    };
    let config = IvfConfig::new(split, merge).unwrap();

    let dim = store.logical_dim().get();
    let mut rng = StdRng::seed_from_u64(SEED);
    let seeds: Vec<f32> = (0..3 * dim).map(|_| f32::sample(&mut rng)).collect();
    let seeds = rowmajor::Ref::try_from_data(seeds.as_slice(), 3, dim).unwrap();
    let mut h = Harness::new(config, parallelism, store, seeds, SEED, ctx);

    for round in 0..ROUNDS {
        let ids: Vec<u32> = (round * BATCH..(round + 1) * BATCH).collect();
        let data = h.sample_rows(ids.len());
        h.insert(&ids, &data);

        let live = h.live_points();
        let fresh = (round + 1) * BATCH;
        let data = h.sample_rows(2);
        h.insert_rejected(&[fresh, live[0]], &data);

        let victims: Vec<u32> = live.choose_multiple(h.rng(), 6).copied().collect();
        h.delete(&victims);
        h.delete_rejected(&victims[..1]);
    }

    let (splits, merges) = h.maintenance();
    assert!(
        splits > 0 && merges > 0,
        "{ctx}: the scenario should split and merge lists, not {splits} and {merges}"
    );
    h.snapshot()
}
