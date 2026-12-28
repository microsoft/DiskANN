/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Small cases whose outcome can be worked out by hand.

use diskann_utils::views::rowmajor::Ref;

use super::{
    faulty::{Call, Faulty, Injected},
    harness::{Batch, Harness},
};
use crate::{
    clustering::KMeansError,
    config,
    lists::{Packed, Plain},
    test::{kmeans, size},
    Config, InvalidBatch, ListId, Parallelism,
};

/// Batches of one-coordinate points, declared in order with what they leave in the index. Points
/// are numbered from 1 in the order that they are inserted.
struct Case {
    /// The index under test.
    harness: Harness<Faulty<Packed<Plain<f32>>>>,
    /// The number of points inserted so far.
    inserted: u32,
    /// How the next batch's maintenance fails, if it does.
    failure: Option<Failure>,
}

/// Why a batch's maintenance fails.
enum Failure {
    /// This call fails.
    Injected(Call),
    /// A split can't measure distances to a row.
    NonFiniteDistance,
}

impl Case {
    /// One list per seed.
    fn new(config: config::Builder, seeds: &[f32]) -> Self {
        let config: Config = config.build().unwrap();
        let lists = Faulty::new(Packed::new(Plain::new(size(1))));
        let ctx = format!("{config:?}, seeds {seeds:?}");
        let seeds = Ref::column_vector(seeds);
        Self {
            harness: Harness::new(config, Parallelism::Sequential, lists, seeds, ctx),
            inserted: 0,
            failure: None,
        }
    }

    /// Lists split in two at four points, and merge only if a delete empties them.
    fn splitting(seeds: &[f32], reassign_neighbors: Option<usize>) -> Self {
        let config = config::Builder::new(4, kmeans(2, 5), reassign_neighbors, 1, 1);
        Self::new(config, seeds)
    }

    /// Lists at 0, 10 and 20 merge into their two nearest neighbors below `threshold` points, and
    /// never split.
    fn merging(threshold: usize) -> Self {
        let config = config::Builder::new(100, kmeans(2, 1), None, threshold, 2);
        Self::new(config, &[0.0, 10.0, 20.0])
    }

    /// The next batch's maintenance fails.
    fn failing(mut self, failure: Failure) -> Self {
        self.failure = Some(failure);
        self
    }

    fn insert(mut self, coordinates: &[f32]) -> Self {
        let first = self.inserted + 1;
        self.inserted += coordinates.len() as u32;
        let ids: Vec<u32> = (first..=self.inserted).collect();
        self.apply(Batch::Insert(&ids, Ref::column_vector(coordinates)))
    }

    fn delete(self, ids: &[u32]) -> Self {
        self.apply(Batch::Delete(ids))
    }

    fn apply(mut self, batch: Batch<'_, f32>) -> Self {
        match self.failure.take() {
            None => self.harness.apply(batch),
            Some(Failure::Injected(call)) => {
                self.harness.index.lists.arm(call);
                let err = self.harness.fail(batch);
                assert_eq!(err.downcast_ref(), Some(&Injected(call)), "{err}");
            }
            Some(Failure::NonFiniteDistance) => {
                let err = self.harness.fail(batch).downcast().unwrap();
                let expected = matches!(err, KMeansError::NonFiniteDistance { .. });
                assert!(expected, "{err}");
            }
        }
        self
    }

    /// The live lists are exactly `lists`, each given as its ID, centroid, and members.
    #[track_caller]
    fn leaves(self, lists: &[(u32, f32, &[u32])]) -> Self {
        let lists = lists.iter().map(|&(list, centroid, members)| {
            let members = members.iter().copied().collect();
            (ListId::new(list), (vec![centroid], members))
        });
        assert_eq!(self.harness.snapshot(), lists.collect());
        self
    }
}

/// The point at 5.5 goes to list 1. Four points then fill list 0, which splits into children at
/// -1/3 and 4, and each of its points moves to its nearest child. Without reassignment, no other
/// point moves.
#[test]
fn a_split_moves_each_point_to_its_nearest_child() {
    Case::splitting(&[0.0, 10.0], None)
        .insert(&[5.5])
        .leaves(&[(0, 0.0, &[]), (1, 10.0, &[1])])
        .insert(&[-1.0, -0.5, 0.5, 4.0])
        .leaves(&[(1, 10.0, &[1]), (2, -1.0 / 3.0, &[2, 3, 4]), (3, 4.0, &[5])]);
}

/// The split above, with reassignment: the child at 4 chooses list 1 as a neighbor, and 5.5 is
/// nearer 4 than 10, so it moves into that child.
#[test]
fn a_split_pulls_nearby_points_into_its_children() {
    Case::splitting(&[0.0, 10.0], Some(2))
        .insert(&[5.5])
        .leaves(&[(0, 0.0, &[]), (1, 10.0, &[1])])
        .insert(&[-1.0, -0.5, 0.5, 4.0])
        .leaves(&[
            (1, 10.0, &[]),
            (2, -1.0 / 3.0, &[2, 3, 4]),
            (3, 4.0, &[1, 5]),
        ]);
}

/// Four points fill list 0, which splits into children at -10 and -1. The point at 1 joins the
/// child at -1, but list 1, at 2.5, is nearer, so it moves out of its new child.
#[test]
fn a_split_moves_points_out_to_nearer_neighbors() {
    Case::splitting(&[0.0, 2.5], Some(2))
        .insert(&[-10.0, -3.0, -1.0, 1.0])
        .leaves(&[(1, 2.5, &[4]), (2, -10.0, &[1]), (3, -1.0, &[2, 3])]);
}

/// The point at 2.75 goes to list 1. Four points then fill list 0, which splits into children at
/// -1.5 and 1.5. The point at 2.75 is as near the child at 1.5 as its own list at 4, and a tie
/// keeps it where it is.
#[test]
fn a_tie_keeps_a_point_in_its_list() {
    Case::splitting(&[0.0, 4.0], Some(2))
        .insert(&[2.75])
        .leaves(&[(0, 0.0, &[]), (1, 4.0, &[1])])
        .insert(&[-2.0, -1.0, 1.0, 2.0])
        .leaves(&[(1, 4.0, &[1]), (2, -1.5, &[2, 3]), (3, 1.5, &[4, 5])]);
}

/// Four points fill list 0, but planning its split fails. A fifth point fills it again, and
/// committing its split fails once both children, 2 and 3, are open: they retire, so the parent
/// keeps its points. A point at 0 fills it a third time, and it splits.
#[test]
fn a_failed_split_keeps_its_parent() {
    Case::splitting(&[0.0, 10.0], None)
        .failing(Failure::Injected(Call::Fit))
        .insert(&[-1.0, -0.5, 0.5, 4.0])
        .leaves(&[(0, 0.0, &[1, 2, 3, 4]), (1, 10.0, &[])])
        .failing(Failure::Injected(Call::Reassign))
        .insert(&[1.0])
        .leaves(&[(0, 0.0, &[1, 2, 3, 4, 5]), (1, 10.0, &[])])
        .insert(&[0.0])
        .leaves(&[(1, 10.0, &[]), (4, 0.0, &[1, 2, 3, 5, 6]), (5, 4.0, &[4])]);
}

/// Four points fill a list, but one is so large that no split can measure distances to it. The list
/// keeps its points, and splits once that point is gone.
#[test]
fn a_row_too_large_to_split_on_is_reported() {
    Case::splitting(&[0.0], None)
        .failing(Failure::NonFiniteDistance)
        .insert(&[-1.0, -0.5, 1e20, 0.5])
        .leaves(&[(0, 0.0, &[1, 2, 3, 4])])
        .delete(&[3])
        .leaves(&[(0, 0.0, &[1, 2, 4])])
        .insert(&[1.0])
        .leaves(&[(1, -0.75, &[1, 2]), (2, 0.75, &[4, 5])]);
}

/// Deleting two of list 1's three points leaves it underfull. Its neighbors 0 and 20 are equally
/// near, and its last point, 14, moves to the nearer of them, list 2. Deleting from lists 0 and 2
/// then leaves both underfull. Neither may merge into the other, so both stay.
#[test]
fn underfull_lists_merge_into_their_nearest_neighbors() {
    Case::merging(2)
        .insert(&[-1.0, 1.0, 9.0, 11.0, 14.0, 19.0, 21.0])
        .leaves(&[(0, 0.0, &[1, 2]), (1, 10.0, &[3, 4, 5]), (2, 20.0, &[6, 7])])
        .delete(&[3, 4])
        .leaves(&[(0, 0.0, &[1, 2]), (2, 20.0, &[5, 6, 7])])
        .delete(&[1, 6, 7])
        .leaves(&[(0, 0.0, &[2]), (2, 20.0, &[5])]);
}

/// List 1 holds four points. Deleting one leaves it underfull, but planning its merge fails.
/// Deleting another leaves it underfull again, and committing its merge fails before any point
/// moves. Deleting a third leaves its last point, 10.5, which moves to the nearer neighbor, list 2.
#[test]
fn a_failed_merge_keeps_its_list() {
    Case::merging(4)
        .insert(&[-1.0, 9.0, 9.5, 10.0, 10.5, 21.0])
        .leaves(&[(0, 0.0, &[1]), (1, 10.0, &[2, 3, 4, 5]), (2, 20.0, &[6])])
        .failing(Failure::Injected(Call::AssignList))
        .delete(&[2])
        .leaves(&[(0, 0.0, &[1]), (1, 10.0, &[3, 4, 5]), (2, 20.0, &[6])])
        .failing(Failure::Injected(Call::Reassign))
        .delete(&[3])
        .leaves(&[(0, 0.0, &[1]), (1, 10.0, &[4, 5]), (2, 20.0, &[6])])
        .delete(&[4])
        .leaves(&[(0, 0.0, &[1]), (2, 20.0, &[5, 6])]);
}

/// Every mistake that a caller can make in a batch is reported by variant and changes nothing, even
/// when valid entries come before it.
#[test]
fn invalid_batches_are_rejected() {
    use {Batch::*, InvalidBatch::*};

    let mut case = Case::splitting(&[0.0], None).insert(&[1.0]);
    let two = Ref::column_vector(&[2.0, 3.0]);
    let wide = Ref::row_vector(&[2.0, 3.0]);
    let mismatch = crate::DimensionMismatch {
        expected: 1,
        actual: 2,
    };
    for (batch, expected) in [
        (Insert(&[2], two), RowCountMismatch { ids: 1, rows: 2 }),
        (Insert(&[2], wide), DimensionMismatch(mismatch)),
        (Insert(&[2, 2], two), RepeatedPoint(2)),
        (Insert(&[2, 1], two), AlreadyLive(1)),
        (Delete(&[1, 2]), UnknownPoint(2)),
    ] {
        assert_eq!(case.harness.reject(batch), expected);
    }
}
