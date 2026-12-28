/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Drives an index alongside the points it should hold, and checks its invariants after every
//! step.

use std::collections::{BTreeMap, BTreeSet};

use diskann::ANNError;
use diskann_utils::views::rowmajor::{self, Matrix};

use crate::{
    centroids::{Assign, Flat, Router},
    lists::{AssignList, Fit, Postings},
    test::{point_ids, stored_rows, widen, Element, Steps, TestId},
    BatchError, Config, IVFIndex, InvalidBatch, ListId, Parallelism,
};

/// Every live list's centroid and members, comparable between runs.
pub(crate) type Snapshot<I> = BTreeMap<ListId, (Vec<f32>, BTreeSet<I>)>;

/// A batch for the index.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Batch<'a, E> {
    /// Insert each row as the ID beside it.
    Insert(&'a [u32], rowmajor::Ref<'a, E>),
    /// Delete each ID.
    Delete(&'a [u32]),
}

/// An index and the points it should hold, changed together and checked after every step.
///
/// The checks hold for any configuration: a list is routable if and only if its posting list
/// exists, a list's centroid never changes, every live point is in exactly one list and keeps
/// its inserted row, and every deleted point is in none.
pub(crate) struct Harness<L: Postings> {
    /// The index under test.
    pub(crate) index: IVFIndex<L>,
    /// Where every batch plans its maintenance.
    parallelism: Parallelism,
    /// The inserted row of each live point.
    points: BTreeMap<L::Id, Vec<f32>>,
    /// Every point that is currently deleted.
    deleted: BTreeSet<L::Id>,
    /// The centroid of every list that has been live.
    centroids: BTreeMap<ListId, Vec<f32>>,
    /// The number of lists that inserts split.
    pub(crate) splits: usize,
    /// The number of lists that deletes merged away.
    pub(crate) merges: usize,
    /// Numbers the steps in assertion messages.
    steps: Steps,
}

impl<L> Harness<L>
where
    L: Fit + AssignList + Sync,
    L::Element: Element,
    L::Id: TestId,
    Flat: Assign<L::Element>,
{
    /// An index over `lists` with one list per row of `seeds`, whose batches plan their
    /// maintenance with `parallelism`. `ctx` names the run in every assertion message.
    pub(crate) fn new(
        config: Config,
        parallelism: Parallelism,
        lists: L,
        seeds: rowmajor::Ref<'_, f32>,
        ctx: String,
    ) -> Self {
        let centroids = Flat::new(lists.dim());
        let mut harness = Self {
            index: IVFIndex::with_seeds(config, lists, centroids, seeds).expect(&ctx),
            parallelism,
            points: BTreeMap::new(),
            deleted: BTreeSet::new(),
            centroids: BTreeMap::new(),
            splits: 0,
            merges: 0,
            steps: Steps::new(ctx),
        };
        let ctx = harness.steps.begin(format_args!("seed"));
        harness.verify(&ctx);
        harness
    }

    pub(crate) fn live_points(&self) -> Vec<u32> {
        self.points.keys().map(|id| id.number()).collect()
    }

    /// Apply `batch`. Then check that each list it filled to the split threshold has split, that
    /// each list it left below the merge threshold has merged, unless no list outside those could
    /// take its points, and that no other list it touched is gone.
    pub(crate) fn apply(&mut self, batch: Batch<'_, L::Element>) {
        let ctx = self.steps.begin(format_args!("{batch:?}"));

        // How many points each touched list holds once the batch is in.
        let mut sizes = BTreeMap::<ListId, usize>::new();
        let size = |list| self.index.lists.members(list).map_or(0, <[_]>::len);
        let (splits, merges) = match batch {
            Batch::Insert(_, rows) => {
                // Routing the rows again predicts where the index puts them.
                let routed = self.index.centroids.assign(rows, Parallelism::Sequential);
                for list in routed.expect(&ctx) {
                    *sizes.entry(list).or_insert_with(|| size(list)) += 1;
                }
                let threshold = self.index.config().split().threshold.get();
                sizes.retain(|_, len| *len >= threshold);
                (sizes.len(), 0)
            }
            Batch::Delete(ids) => {
                for id in point_ids(ids).into_iter().collect::<BTreeSet<_>>() {
                    let list = self.index.lists.list_of(id).expect(&ctx);
                    *sizes.entry(list).or_insert_with(|| size(list)) -= 1;
                }
                let threshold = self.index.config().merge().threshold.get();
                sizes.retain(|_, len| *len < threshold);
                if sizes.len() == self.index.centroids.iter_live().len() {
                    sizes.clear();
                }
                (0, sizes.len())
            }
        };
        self.splits += splits;
        self.merges += merges;

        let before = self.snapshot();
        self.submit(batch, &ctx).expect(&ctx);
        let after = self.snapshot();
        let gone: BTreeSet<_> = before.keys().filter(|&l| !after.contains_key(l)).collect();
        assert_eq!(gone, sizes.keys().collect(), "{ctx}: split or merged");
    }

    /// Apply `batch`, and return why its maintenance failed, as it must. The points still change
    /// and the invariants still hold.
    pub(crate) fn fail(&mut self, batch: Batch<'_, L::Element>) -> ANNError {
        let ctx = self.steps.begin(format_args!("failing {batch:?}"));
        match self.submit(batch, &ctx) {
            Err(BatchError::Unfinished(cause)) => cause,
            other => panic!("{ctx}: expected unfinished maintenance, found {other:?}"),
        }
    }

    /// Attempt `batch`, and return why it was rejected, as it must be. Nothing changes.
    pub(crate) fn reject(&mut self, batch: Batch<'_, L::Element>) -> InvalidBatch<L::Id> {
        let ctx = self.steps.begin(format_args!("rejected {batch:?}"));
        let before = self.snapshot();
        let result = self.submit(batch, &ctx);
        assert_eq!(self.snapshot(), before, "{ctx}: the index changed");
        match result {
            Err(BatchError::Rejected(cause)) => cause.downcast().expect(&ctx),
            other => panic!("{ctx}: expected a rejected batch, found {other:?}"),
        }
    }

    pub(crate) fn snapshot(&self) -> Snapshot<L::Id> {
        let live = self.index.centroids.iter_live();
        live.map(|(list, centroid)| {
            let members = self.index.lists.members(list).unwrap_or_default();
            (list, (centroid.to_vec(), members.iter().copied().collect()))
        })
        .collect()
    }

    /// Submit `batch`, record its points unless it was rejected, and check the invariants.
    fn submit(&mut self, batch: Batch<'_, L::Element>, ctx: &str) -> Result<(), BatchError> {
        let result = match batch {
            Batch::Insert(ids, rows) => {
                self.index
                    .insert_batch(&point_ids(ids), rows, self.parallelism)
            }
            Batch::Delete(ids) => self.index.delete_batch(&point_ids(ids), self.parallelism),
        };
        if !matches!(result, Err(BatchError::Rejected(_))) {
            match batch {
                Batch::Insert(ids, rows) => {
                    for (id, row) in point_ids(ids).into_iter().zip(rows.rows()) {
                        self.points.insert(id, widen(row));
                        self.deleted.remove(&id);
                    }
                }
                Batch::Delete(ids) => {
                    for id in point_ids(ids) {
                        self.points.remove(&id);
                        self.deleted.insert(id);
                    }
                }
            }
        }
        self.verify(ctx);
        result
    }

    /// Check the invariants listed on [`Harness`].
    fn verify(&mut self, ctx: &str) {
        let lists = &self.index.lists;
        let live = self.snapshot();
        for (&list, (centroid, _)) in &live {
            assert!(lists.members(list).is_some(), "{ctx}: {list:?} has no list");
            let first = self
                .centroids
                .entry(list)
                .or_insert_with(|| centroid.clone());
            assert_eq!(first, centroid, "{ctx}: the centroid of {list:?} changed");
        }
        for &list in self.centroids.keys() {
            let kept = live.contains_key(&list) || lists.members(list).is_none();
            assert!(kept, "{ctx}: retired {list:?} still has a posting list");
        }

        let mut found = Vec::new();
        for &list in live.keys() {
            let members = lists.members(list).unwrap_or_default();
            for (&id, row) in members.iter().zip(stored_rows(lists, list)) {
                assert_eq!(lists.list_of(id), Some(list), "{ctx}: list of {id:?}");
                found.push((id, row));
            }
        }
        found.sort_by_key(|&(id, _)| id);
        let expected: Vec<_> = self.points.clone().into_iter().collect();
        assert_eq!(found, expected, "{ctx}: live points and their rows");
        for &id in &self.deleted {
            assert_eq!(lists.list_of(id), None, "{ctx}: {id:?} should be deleted");
        }
    }
}
