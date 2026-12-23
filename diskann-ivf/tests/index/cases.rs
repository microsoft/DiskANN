/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Small scenarios whose outcome can be worked out by hand.

use std::{collections::BTreeSet, num::NonZeroUsize, sync::Arc};

use diskann::ANNResult;
use diskann_ivf::{
    centroids::{Change, Flat, Router},
    config,
    lists::{AssignList, Fit, Packed, Plain, Postings},
    DimensionMismatch, IVFIndex, KMeans, ListId, Parallelism, SeedError,
};
use diskann_utils::views::rowmajor;

use crate::{
    common::TestId,
    faulty::{Call, Fault, Faulty, Injected},
    harness::Harness,
};

const SEED: u64 = 0x243f_6a88_85a3_08d3;
/// Every case is one-dimensional.
const DIM: NonZeroUsize = NonZeroUsize::MIN;

fn kmeans(k: usize, iterations: usize) -> KMeans {
    KMeans::new(NonZeroUsize::new(k).unwrap(), iterations)
}

/// Empty lists of one-coordinate rows.
fn packed() -> Packed<Plain<f32>> {
    Packed::new(Plain::new(DIM))
}

fn ids(ids: &[u32]) -> Option<BTreeSet<u32>> {
    Some(ids.iter().copied().collect())
}

/// Lists at `seeds` over the one-coordinate rows of `lists`, which split in two at 4 points. The
/// cases that use them delete nothing, so nothing merges.
fn splitting<L>(lists: L, seeds: &[f32], reassign_neighbors: Option<usize>, ctx: &str) -> Harness<L>
where
    L: Fit<Element = f32> + AssignList + Sync,
    L::Id: TestId,
{
    let config = config::Builder::new(4, kmeans(2, 5), reassign_neighbors, 1, 1)
        .build()
        .unwrap();
    let seeds = rowmajor::Ref::column_vector(seeds);
    Harness::new(config, Parallelism::Sequential, lists, seeds, SEED, ctx)
}

/// Lists start at 0 and 10, and the point at 5.5 goes to list 1. Four points then fill list 0,
/// which splits into children at -1/3 and 4, and each of its points moves to its nearest child.
/// Without reassignment, no other point moves.
#[test]
fn a_split_moves_each_point_to_its_nearest_child() {
    let lists = packed();
    let mut h = splitting(lists, &[0.0, 10.0], None, "split");
    let [parent, far, low, high] = [0, 1, 2, 3].map(ListId::new);

    h.insert(&[1], &[5.5]);
    h.insert(&[2, 3, 4, 5], &[-1.0, -0.5, 0.5, 4.0]);

    assert_eq!(h.members(parent), None);
    assert_eq!(h.centroid(low), Some([-1.0 / 3.0].as_slice()));
    assert_eq!(h.members(low), ids(&[2, 3, 4]));
    assert_eq!(h.centroid(high), Some([4.0].as_slice()));
    assert_eq!(h.members(high), ids(&[5]));
    assert_eq!(h.members(far), ids(&[1]));
}

/// The split above, with reassignment: the child at 4 chooses list 1 as a neighbor, and 5.5 is
/// nearer 4 than 10, so it moves into that child.
#[test]
fn a_split_pulls_nearby_points_into_its_children() {
    let lists = packed();
    let mut h = splitting(lists, &[0.0, 10.0], Some(2), "pull");
    let [far, low, high] = [1, 2, 3].map(ListId::new);

    h.insert(&[1], &[5.5]);
    h.insert(&[2, 3, 4, 5], &[-1.0, -0.5, 0.5, 4.0]);

    assert_eq!(h.members(low), ids(&[2, 3, 4]));
    assert_eq!(h.members(high), ids(&[1, 5]));
    assert_eq!(h.members(far), ids(&[]));
}

/// Lists start at 0 and 4. The point at 2.75 goes to list 1. Four points then fill list 0, which
/// splits into children at -1.5 and 1.5. The point at 2.75 is as near the child at 1.5 as its own
/// list at 4, and a tie keeps it where it is.
#[test]
fn a_tie_keeps_a_point_in_its_list() {
    let lists = packed();
    let mut h = splitting(lists, &[0.0, 4.0], Some(2), "tie");
    let [own, low, high] = [1, 2, 3].map(ListId::new);

    h.insert(&[1], &[2.75]);
    h.insert(&[2, 3, 4, 5], &[-2.0, -1.0, 1.0, 2.0]);

    assert_eq!(h.centroid(low), Some([-1.5].as_slice()));
    assert_eq!(h.centroid(high), Some([1.5].as_slice()));
    assert_eq!(h.members(own), ids(&[1]));
    assert_eq!(h.members(high), ids(&[4, 5]));
}

/// Lists start at 0 and 10. Four points fill list 0, but planning its split fails. A fifth point
/// fills it again, and committing its split fails once both children are open: they retire, so
/// the parent keeps its points. A point at 0 fills it a third time, and it splits.
#[test]
fn a_failed_split_keeps_its_parent() {
    let fault = Arc::<Fault>::default();
    let lists = Faulty::new(packed(), fault.clone());
    let mut h = splitting(lists, &[0.0, 10.0], None, "failed split");
    let parent = ListId::new(0);
    let opened = [2, 3].map(ListId::new);

    fault.arm(Call::Fit);
    let err = h.insert_failing(&[1, 2, 3, 4], &[-1.0, -0.5, 0.5, 4.0]);
    assert_eq!(err.downcast_ref(), Some(&Injected(Call::Fit)), "{err}");
    assert_eq!(h.members(parent), ids(&[1, 2, 3, 4]));

    fault.arm(Call::Reassign);
    let err = h.insert_failing(&[5], &[1.0]);
    assert_eq!(err.downcast_ref(), Some(&Injected(Call::Reassign)), "{err}");
    assert_eq!(h.members(parent), ids(&[1, 2, 3, 4, 5]));
    for list in opened {
        assert_eq!(h.members(list), None);
    }

    h.insert(&[6], &[0.0]);
    assert_eq!(h.members(parent), None);
}

/// A list at 0 fills, but moving its points into its children fails, and so does retiring those
/// children. Whichever failure reports broken bookkeeping, the other doesn't hide it.
#[test]
fn broken_bookkeeping_is_reported() {
    let arm_moves_broken = |fault: &Fault| {
        fault.arm_inconsistent(Call::Reassign);
        fault.arm(Call::RetireList);
    };
    let arm_cleanup_broken = |fault: &Fault| {
        fault.arm(Call::Reassign);
        fault.arm_inconsistent(Call::RetireList);
    };
    for arm in [arm_moves_broken, arm_cleanup_broken] {
        let fault = Arc::<Fault>::default();
        let lists = Faulty::new(packed(), fault.clone());
        let mut h = splitting(lists, &[0.0], None, "broken bookkeeping");
        arm(&fault);
        h.insert_broken(&[1, 2, 3, 4], &[-1.0, -0.5, 0.5, 4.0]);
    }
}

/// Lists start at 0, 10 and 20. Deleting two of list 1's three points leaves it underfull. Its
/// neighbors 0 and 20 are equally near, and its last point, 14, moves to the nearer of them,
/// list 2. Deleting from lists 0 and 2 then leaves both underfull. Neither may merge into the
/// other, so neither has a neighbor to merge into, and both stay.
#[test]
fn underfull_lists_merge_into_their_nearest_neighbors() {
    let config = config::Builder::new(100, kmeans(2, 1), None, 2, 2)
        .build()
        .unwrap();
    let lists = packed();
    let seeds = rowmajor::Ref::column_vector(&[0.0, 10.0, 20.0]);
    let mut h = Harness::new(config, Parallelism::Sequential, lists, seeds, SEED, "merge");
    let [low, middle, high] = [0, 1, 2].map(ListId::new);

    h.insert(
        &[1, 2, 3, 4, 5, 6, 7],
        &[-1.0, 1.0, 9.0, 11.0, 14.0, 19.0, 21.0],
    );
    assert_eq!(h.members(middle), ids(&[3, 4, 5]));

    h.delete(&[3, 4]);
    assert_eq!(h.members(middle), None);
    assert_eq!(h.members(high), ids(&[5, 6, 7]));

    h.delete(&[1, 6, 7]);
    assert_eq!(h.members(low), ids(&[2]));
    assert_eq!(h.members(high), ids(&[5]));
}

/// Lists start at 0, 10 and 20, and list 1 holds four points. Deleting one leaves it underfull,
/// but planning its merge fails. Deleting another leaves it underfull again, and committing its
/// merge fails before any point moves. Deleting a third leaves its last point, 10.5, which moves
/// to the nearer neighbor, list 2.
#[test]
fn a_failed_merge_keeps_its_list() {
    let config = config::Builder::new(100, kmeans(2, 1), None, 4, 2)
        .build()
        .unwrap();
    let fault = Arc::<Fault>::default();
    let lists = Faulty::new(packed(), fault.clone());
    let seeds = rowmajor::Ref::column_vector(&[0.0, 10.0, 20.0]);
    let mut h = Harness::new(
        config,
        Parallelism::Sequential,
        lists,
        seeds,
        SEED,
        "failed merge",
    );
    let [middle, high] = [1, 2].map(ListId::new);

    h.insert(&[1, 2, 3, 4, 5, 6], &[-1.0, 9.0, 9.5, 10.0, 10.5, 21.0]);
    assert_eq!(h.members(middle), ids(&[2, 3, 4, 5]));

    fault.arm(Call::AssignList);
    let err = h.delete_failing(&[2]);
    assert_eq!(
        err.downcast_ref(),
        Some(&Injected(Call::AssignList)),
        "{err}"
    );
    assert_eq!(h.members(middle), ids(&[3, 4, 5]));

    fault.arm(Call::Reassign);
    let err = h.delete_failing(&[3]);
    assert_eq!(err.downcast_ref(), Some(&Injected(Call::Reassign)), "{err}");
    assert_eq!(h.members(middle), ids(&[4, 5]));

    h.delete(&[4]);
    assert_eq!(h.members(middle), None);
    assert_eq!(h.members(high), ids(&[5, 6]));
}

#[test]
fn seeds_must_fit_empty_lists_and_an_empty_router() {
    type Index = IVFIndex<Packed<Plain<f32>>>;

    let config = config::Builder::new(4, kmeans(2, 1), Some(1), 1, 1)
        .build()
        .unwrap();
    let error = |result: ANNResult<Index>| result.unwrap_err().downcast::<SeedError>().unwrap();
    let seeds = rowmajor::Ref::column_vector(&[1.0]);

    let mut busy = Flat::new(DIM);
    busy.add(&[0.0]).unwrap().publish();
    let result = Index::with_seeds(config, packed(), busy, seeds);
    assert_eq!(error(result), SeedError::RouterNotEmpty);

    let mut busy = packed();
    busy.create_list(ListId::new(0)).unwrap();
    let result = Index::with_seeds(config, busy, Flat::new(DIM), seeds);
    assert_eq!(error(result), SeedError::ListsNotEmpty);

    let none = rowmajor::Ref::<f32>::try_from_data(&[], 0, 1).unwrap();
    let result = Index::with_seeds(config, packed(), Flat::new(DIM), none);
    assert_eq!(error(result), SeedError::NoSeeds);

    let wide = rowmajor::Ref::row_vector(&[0.0f32, 0.0]);
    let result = Index::with_seeds(
        config,
        packed(),
        Flat::new(NonZeroUsize::new(2).unwrap()),
        wide,
    );
    assert_eq!(
        error(result),
        SeedError::DimensionMismatch(DimensionMismatch {
            expected: 1,
            actual: 2
        })
    );
}
