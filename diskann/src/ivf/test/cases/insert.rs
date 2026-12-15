/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Insertion scenarios with shared routing and consistency checks.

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

    /// Check the centroid and ordered member IDs of the named 1D lists.
    #[track_caller]
    fn assert_lists(&self, expected: &[(u32, f32, &[u32])]) {
        for &(id, centroid, members) in expected {
            let list = &self.snapshot.lists()[&id];
            assert_eq!(list.centroid(), [centroid], "centroid of list {id}");
            assert_eq!(list.members(), members, "members of list {id}");
        }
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
    for (&id, code) in before.vectors() {
        assert_eq!(
            after.vector_code(id),
            Some(code.as_slice()),
            "vector of point {id}"
        );
    }
    let codec = crate::ivf::provider::MinMax8Codec::new(NonZeroUsize::new(after.dim()).unwrap());
    for &(id, vector) in points {
        assert_eq!(
            after.vector_code(id).unwrap(),
            codec.encode(vector).unwrap(),
            "vector of point {id}"
        );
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
                &after.lists()[&child].centroid(),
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

//////////////////
// Case runners //
//////////////////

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

/// Verify that the failed batch published nothing and released its build lease.
async fn run_failed_insert(
    config: &Config,
    provider: &Provider,
    points: &[(u32, &[f32])],
    parallelism: Parallelism,
    error: &str,
) -> Metrics {
    let before = provider.snapshot();
    let metrics = provider.metrics();
    assert_fails(insert(config, provider, points, parallelism).await, error);
    provider.assert_abandoned(&before);
    provider.metrics().since(metrics)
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

/// A handwritten batch and its starting lists, reused across configurations.
struct InsertCase<'a> {
    lists: &'a [(f32, &'a [f32])],
    points: &'a [(u32, f32)],
}

impl InsertCase<'_> {
    async fn run(&self, config: Config) -> InsertResults {
        insert_in_both_modes(
            &config,
            &Provider::line(self.lists),
            &Provider::line(self.lists),
            &batch(self.points),
        )
        .await
    }

    async fn assert_route_error(&self, config: Config, error: &str) {
        let points = batch(self.points);
        for parallelism in PARALLELISMS {
            let provider = Provider::line(self.lists);
            let metrics = run_failed_insert(&config, &provider, &points, parallelism, error).await;
            assert_eq_verbose!(
                metrics,
                Metrics {
                    route: 1,
                    ..Metrics::default()
                }
            );
        }
    }
}

///////////////////////////
// Routing and splitting //
///////////////////////////

#[tokio::test(flavor = "current_thread")]
async fn insert_without_split_only_routes_and_publishes() {
    // The point at 5 breaks a routing tie; list 0 reaches the threshold exactly.
    let case = InsertCase {
        lists: &[(0.0, &[]), (10.0, &[])],
        points: &[(0, 1.0), (1, 9.0), (2, 5.0)],
    };
    for neighbors in [0, 2] {
        let result = case.run(config(2, 2, neighbors)).await;
        assert_eq!(result.stats.splits, 0);
        result.assert_lists(&[(0, 0.0, &[0, 2]), (1, 10.0, &[1])]);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn insert_builds_on_published_children() {
    let [sequential, rayon] = PARALLELISMS.map(|_| Provider::line(&[(0.0, &[0.0, 1.0])]));
    let config = config(2, 2, 0);
    let steps = [((2, 2.0), [0.0, 1.5]), ((3, 3.0), [1.0, 2.5])];
    for (point, expected_centroids) in steps {
        let first_child = sequential.with_snapshot(Snapshot::next_list);
        let result = insert_in_both_modes(&config, &sequential, &rayon, &batch(&[point])).await;
        assert_eq!(result.stats.splits, 1);
        let centroids: Vec<_> = result
            .snapshot
            .lists()
            .range(first_child..)
            .map(|(_, list)| list.centroid()[0])
            .collect();
        assert_eq!(centroids, expected_centroids);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn insert_splits_into_the_configured_number_of_children() {
    let case = InsertCase {
        lists: &[(0.0, &[0.0, 2.0, 8.0, 10.0])],
        points: &[(4, 12.0)],
    };
    for k in [2, 3, 4] {
        let result = case.run(config(4, k, 0)).await;
        let lists = result.snapshot.lists();
        assert_eq!(lists.len(), k);
        assert!(!lists.contains_key(&0));
    }
}

#[tokio::test(flavor = "current_thread")]
async fn insert_keeps_an_empty_child_for_equal_points() {
    let case = InsertCase {
        lists: &[(4.0, &[4.0, 4.0])],
        points: &[(2, 4.0)],
    };
    for neighbors in [0, 2] {
        let result = case.run(config(2, 2, neighbors)).await;
        result.assert_lists(&[(1, 4.0, &[0, 1, 2]), (2, 0.0, &[])]);
    }
}

//////////////////
// Reassignment //
//////////////////

#[tokio::test(flavor = "current_thread")]
async fn insert_reassigns_points_with_neighbors() {
    let case = InsertCase {
        lists: &[
            (3.0, &[0.0, 10.0, 4.0, 6.0]),
            (5.0, &[5.5, 9.0]),
            (100.0, &[100.0]),
        ],
        points: &[(7, 2.0), (8, 5.2)],
    };
    for neighbors in [0, 1, 2] {
        let result = case.run(config(3, 2, neighbors)).await;
        result.assert_lists(&[(2, 100.0, &[6])]);
        result.assert_lists(if neighbors == 0 {
            &[
                (1, 5.0, &[4, 5, 8]),
                (3, 2.0, &[0, 2, 7]),
                (4, 8.0, &[1, 3]),
            ]
        } else {
            // Points 2 (x=4) and 3 (x=6) move into list 1; point 5 (x=9) leaves it.
            &[
                (1, 5.0, &[4, 8, 2, 3]),
                (3, 2.0, &[0, 7]),
                (4, 8.0, &[1, 5]),
            ]
        });
    }
}

#[tokio::test(flavor = "current_thread")]
async fn insert_links_each_child_to_the_nearest_non_siblings() {
    let case = InsertCase {
        lists: &[
            (1.0, &[0.0, 2.0]),
            (11.0, &[10.0, 12.0]),
            (100.0, &[100.0]),
            (200.0, &[]),
        ],
        points: &[(5, 0.5), (6, 10.5)],
    };
    for (neighbors, linked) in [(0, 0), (1, 4), (2, 4), (3, 5), (4, 6), (usize::MAX, 6)] {
        let result = case.run(config(2, 2, neighbors)).await;
        assert_eq!(
            result.metrics.remove_members, linked,
            "{neighbors} neighbors"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn insert_reassigns_across_split_parents() {
    let case = InsertCase {
        lists: &[(45.0, &[0.0, 40.0]), (81.0, &[62.0, 100.0])],
        points: &[(4, 60.0), (5, 64.0)],
    };
    let result = case.run(config(2, 2, 1)).await;
    result.assert_lists(&[(3, 50.0, &[1]), (4, 63.0, &[2, 5, 4])]);
}

////////////////////////////////////////
// Error handling and fault injection //
////////////////////////////////////////

#[tokio::test(flavor = "current_thread")]
async fn insert_rejects_bad_batches_without_publishing() {
    let lists: &[(f32, &[f32])] = &[(0.0, &[0.0, 1.0]), (10.0, &[10.0])];
    let cases: [(&[(u32, f32)], &str); 3] = [
        (&[], "cannot insert an empty batch"),
        (&[(3, 1.0), (3, 2.0)], "point 3 already exists"),
        (&[(3, 1.0), (2, 2.0)], "point 2 already exists"),
    ];
    for (points, error) in cases {
        InsertCase { lists, points }
            .assert_route_error(config(2, 2, 2), error)
            .await;
    }
}

#[tokio::test(flavor = "current_thread")]
async fn insert_requires_a_live_list() {
    let case = InsertCase {
        lists: &[],
        points: &[(0, 1.0)],
    };
    case.assert_route_error(config(2, 2, 0), "there is no list to route point 0 to")
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn insert_abandons_routed_points_when_fitting_fails() {
    let points = batch(&[(2, 2.0)]);
    let config = config(2, 2, 0);
    let wrong_dim = Config::new(
        NonZeroUsize::new(2).unwrap(),
        config.split_threshold(),
        config.split_k(),
        config.reassign_count(),
        config.split_iterations(),
    )
    .unwrap();
    for parallelism in PARALLELISMS {
        let provider = Provider::line(&[(0.0, &[0.0, 1.0])]);
        let failed = run_failed_insert(
            &wrong_dim,
            &provider,
            &points,
            parallelism,
            "Expected dimension 2, got 1",
        )
        .await;
        assert_eq_verbose!(
            failed,
            Metrics {
                route: 1,
                fill: 1,
                ..Metrics::default()
            }
        );

        let retry = run_insert(&config, &provider, &points, parallelism).await;
        retry.assert_lists(&[(1, 0.0, &[0]), (2, 1.5, &[1, 2])]);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn failed_insert_at_every_provider_call_can_be_retried() {
    let lists: &[(f32, &[f32])] = &[
        (45.0, &[0.0, 40.0]),
        (81.0, &[62.0, 100.0]),
        (200.0, &[200.0]),
    ];
    let points = batch(&[(5, 60.0), (6, 64.0)]);
    let config = config(2, 2, usize::MAX);
    for parallelism in PARALLELISMS {
        let golden = run_insert(&config, &Provider::line(lists), &points, parallelism).await;

        // Inject one failure at each call reached by the successful run; insertion never scans.
        for call in Call::ALL {
            for nth in 0..golden.metrics.count(call) {
                let provider = Provider::line(lists).with_fault(call, nth);
                let failed = run_failed_insert(
                    &config,
                    &provider,
                    &points,
                    parallelism,
                    &format!("injected {call:?} failure"),
                )
                .await;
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
        for provider in [&sequential, &rayon] {
            for query in [origin.as_slice(), vectors[0].as_slice()] {
                for k in [1, 5, point_count + 1] {
                    run_search(provider, query, k, usize::MAX).await;
                }
            }
        }
        assert_eq_verbose!(sequential.metrics(), rayon.metrics());
    }
}

#[tokio::test(flavor = "current_thread")]
async fn insert_fuzz_preserves_invariants_and_matches_parallel_modes() {
    let mut rng = StdRng::seed_from_u64(0x6a1c9e2b47d03f85);
    for dim in [1, 2, 5] {
        for _ in 0..5 {
            run_random_insert_trial(dim, &mut rng).await;
        }
    }
}
