/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Tests for [`Linked`] reassignment over filled regions: link-only moves, tie-breaking,
//! pre-write validation, and a randomized 1D oracle.

use std::{collections::BTreeMap, sync::Arc};

use rand::{
    Rng, SeedableRng,
    distr::{Distribution, Uniform},
    rngs::StdRng,
    seq::SliceRandom,
};

use super::helpers::RegionCase;
use crate::{
    ivf::{
        split::{Linked, Links, Reassign as _, policies::NearestCentroid},
        test::provider::{Metrics, Snapshot},
    },
    utils::ONE,
};

/////////////
// Helpers //
/////////////

fn make_links(sources: &[u32], edges: &[(u32, u32)]) -> Links<u32> {
    let mut links = Links::new(sources.iter().copied());
    for &(from, to) in edges {
        links.link(from, to).unwrap();
    }
    links
}

/// Expect one remove and one append per participating list, even if it stays empty.
async fn run_reassign(case: &RegionCase<'_>, links: &Links<u32>, touched: usize) -> Arc<Snapshot> {
    case.run(
        Metrics {
            remove_members: touched,
            append_members: touched,
            ..Metrics::default()
        },
        |region, mode| Linked::new(NearestCentroid).reassign(region, links, mode),
    )
    .await
}

///////////
// Tests //
///////////

#[tokio::test(flavor = "current_thread")]
async fn linked_moves_only_along_links_and_keeps_empty_lists() {
    let case = RegionCase {
        initial: Snapshot::line(&[
            (0.0, &[19.0, 10.0]),
            (10.0, &[20.0]),
            (20.0, &[30.0, 20.0, 9.0]),
            (30.0, &[-1.0]),
            (100.0, &[100.0]),
        ]),
        filled: &[3, 2, 0, 1],
    };
    let links = make_links(&[1, 0], &[(0, 1), (1, 2)]);
    let after = run_reassign(&case, &links, 3).await;

    // Point 19 cannot jump from list 0 to list 2; point 30 cannot reach unlinked list 3.
    // Arrivals follow source and member order.
    assert_eq!(
        after.layout_1d(),
        [
            (0, 0.0, vec![]),
            (1, 10.0, vec![19.0, 10.0, 9.0]),
            (2, 20.0, vec![30.0, 20.0, 20.0]),
            (3, 30.0, vec![-1.0]),
            (4, 100.0, vec![100.0]),
        ]
    );
}

#[tokio::test(flavor = "current_thread")]
async fn linked_breaks_ties_in_link_order_before_its_own_list() {
    // Point 5 is equally near both linked centroids and its own centroid.
    let case = RegionCase {
        initial: Snapshot::line(&[(0.0, &[5.0]), (10.0, &[]), (10.0, &[])]),
        filled: &[0, 1, 2],
    };
    for ([first, second], list_1, list_2) in
        [([2, 1], vec![], vec![5.0]), ([1, 2], vec![5.0], vec![])]
    {
        let links = make_links(&[0], &[(0, first), (0, second)]);
        let after = run_reassign(&case, &links, 3).await;
        assert_eq!(
            after.layout_1d(),
            [(0, 0.0, vec![]), (1, 10.0, list_1), (2, 10.0, list_2)],
            "first target {first}"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn linked_rejects_unfilled_sources_and_neighbors_before_writing() {
    let case = RegionCase {
        initial: Snapshot::line(&[(0.0, &[9.0]), (10.0, &[1.0]), (20.0, &[20.0])]),
        filled: &[0, 1],
    };
    for links in [
        make_links(&[0, 1], &[(0, 1), (1, 2)]), // Unfilled neighbor.
        make_links(&[0, 1, 2], &[(0, 1)]),      // Unfilled source.
    ] {
        case.assert_rejected(
            "Split could not retrieve list 2 from the region",
            |region, mode| Linked::new(NearestCentroid).reassign(region, &links, mode),
        )
        .await;
    }
}

///////////////////////////
// Randomized invariants //
///////////////////////////

/// Independent 1D oracle: absolute distance gives the same ordering as squared L2.
///
/// Rank linked candidates in edge order before the source; defer arrivals until all
/// original memberships have been processed so incoming points cannot move twice.
fn model(snapshot: &Snapshot, sources: &[u32], edges: &[(u32, u32)]) -> BTreeMap<u32, Vec<u32>> {
    let mut expected: BTreeMap<_, _> = snapshot
        .lists()
        .iter()
        .map(|(&id, list)| (id, list.members().to_vec()))
        .collect();
    let mut moved = Vec::new();

    for &source in sources {
        let candidates: Vec<u32> = edges
            .iter()
            .filter_map(|&(from, to)| {
                if from == source {
                    Some(to)
                } else if to == source {
                    Some(from)
                } else {
                    None
                }
            })
            .chain(std::iter::once(source))
            .collect();

        expected.get_mut(&source).unwrap().retain(|&member| {
            let point = snapshot.vector(member).unwrap()[0];
            let distance = |id| (point - snapshot.lists()[&id].centroid()[0]).abs();
            let destination = candidates
                .iter()
                .copied()
                .min_by(|&a, &b| distance(a).total_cmp(&distance(b)))
                .unwrap();
            if destination == source {
                true
            } else {
                moved.push((destination, member));
                false
            }
        });
    }

    for (destination, member) in moved {
        expected.get_mut(&destination).unwrap().push(member);
    }
    expected
}

async fn run_random_trial(filled: &[u32], trial: usize, rng: &mut StdRng) {
    let coordinate = Uniform::new_inclusive(-16i8, 16).unwrap();
    let lists = (0..filled.len()).map(|_| {
        let centroid = vec![f32::from(coordinate.sample(rng))];
        let points = (0..rng.random_range(0..=8))
            .map(|_| vec![f32::from(coordinate.sample(rng))])
            .collect::<Vec<_>>();
        (centroid, points)
    });
    let case = RegionCase {
        initial: Snapshot::from_lists(ONE, lists).unwrap(),
        filled,
    };
    let mut sources = filled.to_vec();
    sources.shuffle(rng);
    sources.truncate(rng.random_range(0..=sources.len()));
    let mut edges = Vec::new();
    if sources.len() > 1 {
        for _ in 0..3 * sources.len() {
            let from = sources[rng.random_range(0..sources.len())];
            let to = sources[rng.random_range(0..sources.len())];
            if from != to {
                edges.push((from, to));
            }
        }
    }

    let expected = model(&case.initial, &sources, &edges);
    let links = make_links(&sources, &edges);
    let after = run_reassign(&case, &links, sources.len()).await;
    after.is_consistent().unwrap();
    assert_eq!(after.lists().len(), expected.len());
    for (id, members) in expected {
        let list = &after.lists()[&id];
        assert_eq!(list.members(), members, "list {id}, trial {trial}");
        assert_eq!(
            list.centroid(),
            case.initial.lists()[&id].centroid(),
            "list {id}"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn linked_fuzz() {
    let mut rng = StdRng::seed_from_u64(0x1f83d9abfb41bd6b);
    for nlists in [0, 1, 2, 5, 9] {
        let filled: Vec<_> = (0..nlists).rev().collect();
        for trial in 0..10 {
            run_random_trial(&filled, trial, &mut rng).await;
        }
    }
}
