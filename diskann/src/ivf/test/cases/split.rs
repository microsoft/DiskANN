/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Tests for [`KMeansSplit`] over filled regions: parent-local isolation, parent order,
//! empty-child retention, and pre-write validation.

use std::num::NonZeroUsize;

use super::helpers::RegionCase;
use crate::ivf::{
    split::{
        KMeansSplit, Split as _,
        policies::{FirstPoints, NearestCentroid},
    },
    test::provider::{Metrics, Snapshot},
};

/////////////
// Helpers //
/////////////

/// Use first-point seeding so expected centroids and member order are deterministic.
fn kmeans(k: usize, dim: usize) -> KMeansSplit {
    KMeansSplit::new(
        NonZeroUsize::new(k).unwrap(),
        NonZeroUsize::new(10).unwrap(),
        NonZeroUsize::new(dim).unwrap(),
        NearestCentroid,
        FirstPoints,
    )
}

/// Each expected row is `((parent, child), centroid, member coordinates)` in emission order.
async fn assert_split(
    case: &RegionCase<'_>,
    parents: &[u32],
    k: usize,
    children: &[((u32, u32), f32, &[f32])],
) {
    let pairs: Vec<_> = children.iter().map(|&(pair, _, _)| pair).collect();
    let after = case
        .run(
            Metrics {
                retire: parents.len(),
                create: k * parents.len(),
                ..Metrics::default()
            },
            |region, mode| {
                let mut emitted = Vec::new();
                kmeans(k, case.initial.dim()).split(region, parents, mode, |parent, child| {
                    emitted.push((parent, child))
                })?;
                assert_eq!(emitted, pairs, "k {k}, {mode:?}");
                Ok(())
            },
        )
        .await;

    // Replace only the named parents; even unfilled lists must survive unchanged.
    let mut expected = case.initial.layout_1d();
    expected.retain(|(id, _, _)| !parents.contains(id));
    expected.extend(
        children
            .iter()
            .map(|&((_, id), x, xs)| (id, x, xs.to_vec())),
    );
    expected.sort_unstable_by_key(|&(id, _, _)| id);
    assert_eq!(after.layout_1d(), expected, "k {k}");
}

///////////
// Tests //
///////////

#[tokio::test(flavor = "current_thread")]
async fn kmeans_split_creates_parent_local_children_in_parent_order() {
    // The parents overlap: a global assignment would mix their points. List 2 is
    // filled but not split; list 3 is outside the region.
    let case = RegionCase {
        initial: Snapshot::line(&[
            (0.0, &[0.0, 2.0, 8.0, 10.0]),
            (10.0, &[1.0, 3.0, 7.0, 9.0]),
            (50.0, &[50.0]),
            (-50.0, &[-50.0]),
        ]),
        filled: &[2, 0, 1],
    };
    let parents = &[1, 0];
    assert_split(
        &case,
        parents,
        2,
        &[
            ((1, 4), 2.0, &[1.0, 3.0]),
            ((1, 5), 8.0, &[7.0, 9.0]),
            ((0, 6), 1.0, &[0.0, 2.0]),
            ((0, 7), 9.0, &[8.0, 10.0]),
        ],
    )
    .await;
    assert_split(
        &case,
        parents,
        3,
        &[
            ((1, 4), 1.0, &[1.0]),
            ((1, 5), 3.0, &[3.0]),
            ((1, 6), 8.0, &[7.0, 9.0]),
            ((0, 7), 0.0, &[0.0]),
            ((0, 8), 2.0, &[2.0]),
            ((0, 9), 9.0, &[8.0, 10.0]),
        ],
    )
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn kmeans_split_keeps_an_empty_child_at_the_origin() {
    let case = RegionCase {
        initial: Snapshot::line(&[(4.0, &[4.0, 4.0, 4.0, 4.0])]),
        filled: &[0],
    };
    assert_split(
        &case,
        &[0],
        2,
        &[((0, 1), 4.0, &[4.0, 4.0, 4.0, 4.0]), ((0, 2), 0.0, &[])],
    )
    .await;
}

#[tokio::test(flavor = "current_thread")]
async fn kmeans_split_rejects_bad_inputs_before_writing() {
    let case = RegionCase {
        initial: Snapshot::line(&[
            (0.0, &[0.0, 2.0, 8.0, 10.0]),
            (10.0, &[10.0]),
            (20.0, &[]),
            (30.0, &[30.0, 31.0]),
        ]),
        filled: &[0, 1, 2],
    };
    let cases: [(&[u32], usize, &str); 5] = [
        (
            &[0, 3],
            1,
            "Split could not retrieve list 3 from the region",
        ),
        (&[], 1, "Parents is empty"),
        (&[0, 1], 1, "Expected at least 2 points to seed, got 1"),
        (&[0, 2], 1, "Expected at least 2 points to seed, got 0"),
        (&[0], 2, "Expected dimension 2, got 1"),
    ];

    for (parents, dim, error) in cases {
        case.assert_rejected(error, |region, mode| {
            kmeans(2, dim).split(region, parents, mode, |_, _| {
                panic!("an invalid split must not emit children")
            })
        })
        .await;
    }
}
