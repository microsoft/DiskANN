/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Insertion scenarios with shared routing and consistency checks.
//!
//! Organized into:
//! - **Routing and splitting**: threshold boundaries, multi-step splits, `split_k`, equal points.
//! - **Reassignment**: neighbor exchange, non-sibling filtering, cross-parent moves.
//! - **Error handling and fault injection**: invalid batches, rollback, and every-call retry.
//! - **Randomized invariants**: multi-dimensional incremental builds checked across execution modes.

use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroUsize,
    sync::Arc,
};

use diskann_quantization::Parallelism;
use rand::{
    Rng, SeedableRng,
    distr::{Distribution, Uniform},
    rngs::StdRng,
};

use super::helpers::{PARALLELISMS, config, nearest_lists, run_search};
use crate::{
    ANNResult,
    ivf::{
        self, Config, InsertStats, ReassignCount,
        test::{
            assert_fails,
            provider::{Build, Call, Metrics, Provider, Snapshot},
        },
    },
    test::cmp::assert_eq_verbose,
};

///////////////////////////////////
// Shared insertion verification //
///////////////////////////////////

/// Captured outputs of one verified batch insertion.
#[derive(Debug)]
pub(super) struct InsertResults {
    pub(super) stats: InsertStats,
    snapshot: Arc<Snapshot>,
    metrics: Metrics,
}

impl InsertResults {
    #[track_caller]
    fn assert_matches(&self, other: &Self) {
        assert_eq!(self.stats, other.stats);
        assert_eq!(self.snapshot, other.snapshot);
        assert_eq_verbose!(self.metrics, other.metrics);
    }
}

/// Run one successful insertion and verify it against [`routing_model`] and the build
/// contracts.
pub(super) async fn run_insert(
    config: &Config,
    provider: &Provider,
    points: &[(u32, &[f32])],
    parallelism: Parallelism,
) -> InsertResults {
    let before = provider.snapshot();
    let metrics_before = provider.metrics();
    let expected = routing_model(&before, points, config.split_threshold().get());

    let stats = insert(config, provider, points, parallelism).await.unwrap();
    let snapshot = provider.snapshot();
    let metrics = provider.metrics().since(metrics_before);

    assert_eq!(stats, expected, "{config:?}, {parallelism:?}");
    assert_insert_transition(
        &before,
        &snapshot,
        points,
        stats.splits,
        config.split_k().get(),
    );
    assert_protocol(&before, &snapshot, *config, &stats, metrics);

    InsertResults {
        stats,
        snapshot,
        metrics,
    }
}

/// Count only touched lists whose routed size exceeds the threshold, without running a split.
fn routing_model(snapshot: &Snapshot, points: &[(u32, &[f32])], threshold: usize) -> InsertStats {
    let mut arrivals = BTreeMap::<_, usize>::new();
    for &(_, point) in points {
        let list = nearest_lists(snapshot, point, 1, |_| true)[0];
        *arrivals.entry(list).or_default() += 1;
    }

    InsertStats {
        inserted: points.len(),
        splits: arrivals
            .into_iter()
            .filter(|&(id, count)| snapshot.lists()[&id].members().len() + count > threshold)
            .count(),
    }
}

#[track_caller]
fn assert_insert_transition(
    before: &Snapshot,
    after: &Snapshot,
    points: &[(u32, &[f32])],
    splits: usize,
    split_k: usize,
) {
    // Consistency guarantees that each stored vector belongs to exactly one list.
    after.is_consistent().unwrap();
    assert_eq!(after.vectors().len(), before.vectors().len() + points.len());
    let existing = before.vectors().iter().map(|(&id, v)| (id, v.as_slice()));
    for (id, vector) in existing.chain(points.iter().copied()) {
        assert_eq!(after.vector(id), Some(vector), "vector of point {id}");
    }

    assert_eq!(
        after.lists().len(),
        before.lists().len() + splits * (split_k - 1)
    );
    assert_eq!(
        after.next_list(),
        before.next_list() + u32::try_from(splits * split_k).unwrap()
    );
    for (&id, list) in before.lists() {
        if let Some(survivor) = after.lists().get(&id) {
            assert_eq!(
                survivor.centroid(),
                list.centroid(),
                "centroid of list {id}"
            );
        }
    }
}

/// Check the calls required by the insertion protocol, including the distinct lists
/// selected by the post-split, non-sibling neighborhood queries.
#[track_caller]
fn assert_protocol(
    before: &Snapshot,
    after: &Snapshot,
    config: Config,
    stats: &InsertStats,
    metrics: Metrics,
) {
    let children = stats.splits * config.split_k().get();
    let neighbors = match config.reassign_count() {
        ReassignCount::Count(n) if stats.splits != 0 => n.get(),
        ReassignCount::None | ReassignCount::Count(_) => 0,
    };
    let stages = usize::from(stats.splits != 0) + usize::from(neighbors != 0);
    let linked = if neighbors == 0 {
        0
    } else {
        let first = before.next_list();
        let family = |id: u32| {
            id.checked_sub(first)
                .map(|offset| offset as usize / config.split_k().get())
        };
        let mut linked: BTreeSet<u32> = after.lists().range(first..).map(|(&id, _)| id).collect();
        assert_eq!(linked.len(), children);
        for child in linked.clone() {
            linked.extend(nearest_lists(
                after,
                after.lists()[&child].centroid(),
                neighbors,
                |id| family(id) != family(child),
            ));
        }
        linked.len()
    };

    assert_eq_verbose!(
        metrics,
        Metrics {
            route: 1,
            finish: 1,
            fill: stages,
            region_finish: stages,
            retire: stats.splits,
            create: children,
            find: if neighbors == 0 { 0 } else { children },
            remove_members: linked,
            append_members: linked,
            ..Metrics::default()
        }
    );
}

/////////////
// Helpers //
/////////////

/// Return one-dimensional `points`, given as `(id, x)`, as a batch to route.
fn batch(points: &[(u32, f32)]) -> Vec<(u32, &[f32])> {
    points
        .iter()
        .map(|(id, x)| (*id, std::slice::from_ref(x)))
        .collect()
}

/// Insert `points` through a fresh build.
async fn insert(
    config: &Config,
    provider: &Provider,
    points: &[(u32, &[f32])],
    parallelism: Parallelism,
) -> ANNResult<InsertStats> {
    ivf::insert_batch(config, Build::new(provider)?, points, parallelism).await
}

fn random_config(dim: usize, rng: &mut StdRng) -> Config {
    let threshold = rng.random_range(2..=8);
    let k = rng.random_range(2..=4.min(threshold + 1));
    let iterations = rng.random_range(1..=4);
    let neighbors = NonZeroUsize::new(rng.random_range(0..=3))
        .map_or(ReassignCount::None, ReassignCount::Count);
    Config::new(
        NonZeroUsize::new(dim).unwrap(),
        NonZeroUsize::new(threshold).unwrap(),
        NonZeroUsize::new(k).unwrap(),
        neighbors,
        NonZeroUsize::new(iterations).unwrap(),
    )
    .unwrap()
}

fn random_vector(dim: usize, rng: &mut StdRng) -> Vec<f32> {
    let coordinate = Uniform::new_inclusive(-8i8, 8).unwrap();
    (0..dim)
        .map(|_| f32::from(coordinate.sample(rng)))
        .collect()
}

async fn assert_full_probe_searches(provider: &Provider, queries: &[&[f32]], point_count: usize) {
    for query in queries {
        for k in [1, 5, point_count + 1] {
            run_search(provider, query, k, usize::MAX).await;
        }
    }
}

////////////////
// Test logic //
////////////////

/// Parameters for a single insertion scenario.
#[derive(Debug)]
struct TestParams<'a> {
    lists: &'a [(f32, &'a [f32])],
    points: &'a [(u32, f32)],
    config: Config,
}

async fn run_case(params: TestParams<'_>) -> InsertResults {
    insert_in_both_modes(
        &params.config,
        &Provider::line(params.lists),
        &Provider::line(params.lists),
        &batch(params.points),
    )
    .await
}

async fn insert_in_both_modes(
    config: &Config,
    sequential: &Provider,
    rayon: &Provider,
    points: &[(u32, &[f32])],
) -> InsertResults {
    let sequential = run_insert(config, sequential, points, Parallelism::Sequential).await;
    let rayon = run_insert(config, rayon, points, Parallelism::Rayon).await;
    sequential.assert_matches(&rayon);
    sequential
}

/// Build from the same empty lists in both modes and compare after each batch.
async fn run_random_insert_trial(dim: usize, rng: &mut StdRng) {
    let config = random_config(dim, rng);
    let centroids = (0..rng.random_range(1..=3))
        .map(|_| (random_vector(dim, rng), std::iter::empty::<Vec<f32>>()));
    let initial = Snapshot::from_lists(config.dim(), centroids).unwrap();
    let sequential = Provider::new(initial.clone());
    let rayon = Provider::new(initial);
    let origin = vec![0.0; dim];
    let mut point_count = 0;

    for _ in 0..6 {
        let vectors: Vec<_> = (0..rng.random_range(1..=12))
            .map(|_| random_vector(dim, rng))
            .collect();
        let ids = (point_count..).map(|id| u32::try_from(id).unwrap());
        let points: Vec<_> = ids.zip(vectors.iter().map(Vec::as_slice)).collect();
        point_count += points.len();

        insert_in_both_modes(&config, &sequential, &rayon, &points).await;

        let queries = [origin.as_slice(), vectors[0].as_slice()];
        for provider in [&sequential, &rayon] {
            assert_full_probe_searches(provider, &queries, point_count).await;
        }
        assert_eq_verbose!(sequential.metrics(), rayon.metrics());
    }
}

///////////////////////////
// Routing and splitting //
///////////////////////////

#[tokio::test(flavor = "current_thread")]
async fn insert_without_split_only_routes_and_publishes() {
    for neighbors in [0, 2] {
        // The point at 5 breaks a routing tie; list 0 reaches the threshold exactly.
        let result = run_case(TestParams {
            lists: &[(0.0, &[]), (10.0, &[])],
            points: &[(0, 1.0), (1, 9.0), (2, 5.0)],
            config: config(2, 2, neighbors),
        })
        .await;
        assert_eq!(result.stats.splits, 0);
        assert_eq!(result.snapshot.lists()[&0].members(), [0, 2]);
        assert_eq!(result.snapshot.lists()[&1].members(), [1]);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn insert_builds_on_published_children() {
    for parallelism in PARALLELISMS {
        let provider = Provider::line(&[(0.0, &[0.0, 1.0])]);
        let config = config(2, 2, 0);
        let mut previous = provider.snapshot();
        let initial = Arc::clone(&previous);
        let steps = [(2, 2.0, [0.0, 1.5]), (3, 3.0, [1.0, 2.5])];
        for (id, x, expected_centroids) in steps {
            let old_lists = previous.lists().clone();
            let result = run_insert(&config, &provider, &batch(&[(id, x)]), parallelism).await;
            assert_eq!(result.stats.splits, 1);
            assert_eq!(
                previous.lists(),
                &old_lists,
                "published snapshots must stay immutable"
            );
            let centroids: Vec<_> = result
                .snapshot
                .lists()
                .range(previous.next_list()..)
                .map(|(_, list)| list.centroid()[0])
                .collect();
            assert_eq!(centroids, expected_centroids);
            previous = result.snapshot;
        }
        assert_eq!(initial.lists()[&0].members(), [0, 1]);
        assert_eq!(initial.lists()[&0].centroid(), [0.0]);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn insert_splits_into_the_configured_number_of_children() {
    for k in [2, 3, 4] {
        let result = run_case(TestParams {
            lists: &[(0.0, &[0.0, 2.0, 8.0, 10.0])],
            points: &[(4, 12.0)],
            config: config(4, k, 0),
        })
        .await;
        assert_eq!(result.snapshot.lists().len(), k);
        assert!(!result.snapshot.lists().contains_key(&0));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn insert_keeps_an_empty_child_for_equal_points() {
    for neighbors in [0, 2] {
        let result = run_case(TestParams {
            lists: &[(4.0, &[4.0, 4.0])],
            points: &[(2, 4.0)],
            config: config(2, 2, neighbors),
        })
        .await;
        let lists = result.snapshot.lists();
        assert_eq!(lists[&1].centroid(), [4.0]);
        assert_eq!(lists[&1].members(), [0, 1, 2]);
        assert_eq!(lists[&2].centroid(), [0.0]);
        assert!(lists[&2].members().is_empty());
    }
}

//////////////////
// Reassignment //
//////////////////

#[tokio::test(flavor = "current_thread")]
async fn insert_reassigns_points_with_neighbors() {
    for neighbors in [0, 1, 2] {
        let result = run_case(TestParams {
            lists: &[
                (3.0, &[0.0, 10.0, 4.0, 6.0]),
                (5.0, &[5.5, 9.0]),
                (100.0, &[100.0]),
            ],
            points: &[(7, 2.0), (8, 5.2)],
            config: config(3, 2, neighbors),
        })
        .await;
        let lists = result.snapshot.lists();
        assert_eq!(lists[&2].members(), [6]);
        assert_eq!(lists[&3].centroid(), [2.0]);
        assert_eq!(lists[&4].centroid(), [8.0]);
        if neighbors == 0 {
            assert_eq!(lists[&1].members(), [4, 5, 8]);
            assert_eq!(lists[&3].members(), [0, 2, 7]);
            assert_eq!(lists[&4].members(), [1, 3]);
        } else {
            // Points 2 (x=4) and 3 (x=6) move into list 1; point 5 (x=9) leaves it.
            assert_eq!(lists[&1].members(), [4, 8, 2, 3]);
            assert_eq!(lists[&3].members(), [0, 7]);
            assert_eq!(lists[&4].members(), [1, 5]);
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn insert_links_each_child_to_the_nearest_non_siblings() {
    for neighbors in [0, 1, 2, 3, 4, usize::MAX] {
        let result = run_case(TestParams {
            lists: &[
                (1.0, &[0.0, 2.0]),
                (11.0, &[10.0, 12.0]),
                (100.0, &[100.0]),
                (200.0, &[]),
            ],
            points: &[(5, 0.5), (6, 10.5)],
            config: config(2, 2, neighbors),
        })
        .await;
        let linked = match neighbors {
            0 => 0,
            1 | 2 => 4,
            3 => 5,
            _ => 6,
        };
        assert_eq!(result.metrics.remove_members, linked);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn insert_reassigns_across_split_parents() {
    let result = run_case(TestParams {
        lists: &[(45.0, &[0.0, 40.0]), (81.0, &[62.0, 100.0])],
        points: &[(4, 60.0), (5, 64.0)],
        config: config(2, 2, 1),
    })
    .await;
    let lists = result.snapshot.lists();
    assert_eq!(lists[&3].members(), [1]);
    assert_eq!(lists[&4].members(), [2, 5, 4]);
    assert_eq!(lists[&3].centroid(), [50.0]);
    assert_eq!(lists[&4].centroid(), [63.0]);
}

////////////////////////////////////////
// Error handling and fault injection //
////////////////////////////////////////

#[tokio::test(flavor = "current_thread")]
async fn insert_rejects_bad_batches_without_publishing() {
    let cases: [(&[(u32, f32)], &str); 3] = [
        (&[], "cannot insert an empty batch"),
        (&[(3, 1.0), (3, 2.0)], "point 3 already exists"),
        (&[(3, 1.0), (2, 2.0)], "point 2 already exists"),
    ];
    for (points, expected) in cases {
        for parallelism in PARALLELISMS {
            let provider = Provider::line(&[(0.0, &[0.0, 1.0]), (10.0, &[10.0])]);
            let before = provider.snapshot();
            let config = config(2, 2, 2);
            assert_fails(
                insert(&config, &provider, &batch(points), parallelism).await,
                expected,
            );
            provider.assert_abandoned(&before);
            assert_eq_verbose!(
                provider.metrics(),
                Metrics {
                    route: 1,
                    ..Metrics::default()
                }
            );
        }
    }
}

#[tokio::test(flavor = "current_thread")]
async fn insert_requires_a_live_list() {
    for parallelism in PARALLELISMS {
        let provider = Provider::line(&[]);
        let before = provider.snapshot();
        let config = config(2, 2, 0);
        assert_fails(
            insert(&config, &provider, &batch(&[(0, 1.0)]), parallelism).await,
            "there is no list to route point 0 to",
        );
        provider.assert_abandoned(&before);
        assert_eq_verbose!(
            provider.metrics(),
            Metrics {
                route: 1,
                ..Metrics::default()
            }
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn insert_abandons_routed_points_when_fitting_fails() {
    for parallelism in PARALLELISMS {
        let provider = Provider::line(&[(0.0, &[0.0, 1.0])]);
        let before = provider.snapshot();
        let config = config(2, 2, 0);
        let wrong_dim = Config::new(
            NonZeroUsize::new(2).unwrap(),
            config.split_threshold(),
            config.split_k(),
            config.reassign_count(),
            config.split_iterations(),
        )
        .unwrap();
        assert_fails(
            insert(&wrong_dim, &provider, &batch(&[(2, 2.0)]), parallelism).await,
            "Expected dimension 2, got 1",
        );
        provider.assert_abandoned(&before);
        assert_eq_verbose!(
            provider.metrics(),
            Metrics {
                route: 1,
                fill: 1,
                ..Metrics::default()
            }
        );

        let result = run_insert(&config, &provider, &batch(&[(2, 2.0)]), parallelism).await;
        assert_eq!(result.snapshot.lists()[&1].members(), [0]);
        assert_eq!(result.snapshot.lists()[&2].members(), [1, 2]);
        assert_eq!(result.snapshot.lists()[&2].centroid(), [1.5]);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn failed_insert_at_every_provider_call_can_be_retried() {
    let lists: &[(f32, &[f32])] = &[
        (45.0, &[0.0, 40.0]),
        (81.0, &[62.0, 100.0]),
        (200.0, &[200.0]),
    ];
    let coordinates = [(5, 60.0), (6, 64.0)];
    let points = batch(&coordinates);
    let config = config(2, 2, usize::MAX);
    for parallelism in PARALLELISMS {
        let golden = run_insert(&config, &Provider::line(lists), &points, parallelism).await;

        // Inject one failure at each call reached by the successful run; insertion never scans.
        for call in Call::ALL {
            for nth in 0..golden.metrics.count(call) {
                let provider = Provider::line(lists).with_fault(call, nth);
                let before = provider.snapshot();
                assert_fails(
                    insert(&config, &provider, &points, parallelism).await,
                    &format!("injected {call:?} failure"),
                );
                provider.assert_abandoned(&before);
                let failed = provider.metrics();
                assert_eq!(
                    failed.count(call),
                    nth + 1,
                    "{call:?} {nth}, {parallelism:?}"
                );
                assert_eq!(failed.finish, usize::from(call == Call::Finish));

                let retry = run_insert(&config, &provider, &points, parallelism).await;
                golden.assert_matches(&retry);
            }
        }
    }
}

///////////////////////////
// Randomized invariants //
///////////////////////////

#[tokio::test(flavor = "current_thread")]
async fn insert_fuzz_preserves_invariants_and_matches_parallel_modes() {
    let mut rng = StdRng::seed_from_u64(0x6a1c9e2b47d03f85);
    for dim in [1, 2, 5] {
        for _ in 0..5 {
            run_random_insert_trial(dim, &mut rng).await;
        }
    }
}
