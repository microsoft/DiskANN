/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Drives an index alongside the points it should hold, and checks its invariants after every
//! step.

use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroUsize,
};

use diskann::ANNError;
use diskann_ivf::{
    centroids::{Assign, CentroidRouter, FlatCentroids},
    lists::{AssignList, Fit, PostingLists},
    BatchError, IvfConfig, IvfIndex, KMeans, ListId, Parallelism, PointId,
};
use diskann_utils::views::rowmajor::{self, Matrix};
use rand::{rngs::StdRng, SeedableRng};

use crate::common::Element;

/// Every live list's centroid and members, comparable between runs.
pub(crate) type Snapshot = BTreeMap<ListId, (Vec<f32>, BTreeSet<PointId>)>;

fn point_ids(ids: &[u32]) -> Vec<PointId> {
    ids.iter().copied().map(PointId::new).collect()
}

/// The cause of `result`, which must have left maintenance unfinished.
fn unfinished(result: Result<(), BatchError>, ctx: &str) -> ANNError {
    match result {
        Err(BatchError::Unfinished(cause)) => cause,
        other => panic!("{ctx}: expected unfinished maintenance, found {other:?}"),
    }
}

/// An index and the points it should hold, changed together and checked after every step.
///
/// The checks hold for any configuration: a list is routable if and only if its posting list
/// exists, a list's centroid never changes, every live point is in exactly one list and keeps
/// its inserted row, and every deleted point is in none. Each insert and delete also checks the
/// lists that it should have split or merged.
pub(crate) struct Harness<L: PostingLists> {
    index: IvfIndex<L>,
    /// Where every batch plans its maintenance.
    parallelism: Parallelism,
    /// The inserted row of each live point.
    points: BTreeMap<PointId, Vec<L::Element>>,
    deleted: BTreeSet<PointId>,
    /// The centroid of every list that has been live.
    centroids: BTreeMap<ListId, Vec<f32>>,
    /// Lists that inserts split and deletes merged away.
    splits: usize,
    merges: usize,
    rng: StdRng,
    ctx: String,
    step: usize,
}

impl<L> Harness<L>
where
    L: Fit + AssignList + Sync,
    L::Element: Element,
    FlatCentroids: Assign<L::Element>,
{
    /// An index over `lists` with one list per row of `seeds`, whose batches plan their
    /// maintenance with `parallelism`. `ctx` names the configuration in every assertion message.
    pub(crate) fn new(
        config: IvfConfig,
        parallelism: Parallelism,
        lists: L,
        seeds: rowmajor::Ref<'_, f32>,
        seed: u64,
        ctx: &str,
    ) -> Self {
        let centroids = FlatCentroids::new(lists.dim());
        let index = IvfIndex::with_seeds(config, lists, centroids, seeds)
            .unwrap_or_else(|err| panic!("{ctx}: {err}"));
        let mut harness = Self {
            index,
            parallelism,
            points: BTreeMap::new(),
            deleted: BTreeSet::new(),
            centroids: BTreeMap::new(),
            splits: 0,
            merges: 0,
            rng: StdRng::seed_from_u64(seed),
            ctx: format!("{ctx} ({parallelism:?}, seed {seed:#x})"),
            step: 0,
        };
        let ctx = harness.begin(format_args!("seed"));
        harness.verify(&ctx);
        harness
    }

    pub(crate) fn rng(&mut self) -> &mut StdRng {
        &mut self.rng
    }

    /// How many lists inserts have split and deletes have merged away.
    pub(crate) fn maintenance(&self) -> (usize, usize) {
        (self.splits, self.merges)
    }

    pub(crate) fn live_points(&self) -> Vec<u32> {
        self.points.keys().map(|id| id.value()).collect()
    }

    /// The members of `list`, or `None` if it is not live.
    pub(crate) fn members(&self, list: ListId) -> Option<BTreeSet<u32>> {
        let members = self.index.lists().members(list)?;
        Some(members.iter().map(|id| id.value()).collect())
    }

    pub(crate) fn centroid(&self, list: ListId) -> Option<&[f32]> {
        self.index.centroids().get(list)
    }

    pub(crate) fn sample_rows(&mut self, count: usize) -> Vec<L::Element> {
        let len = count * self.dim();
        (0..len)
            .map(|_| L::Element::sample(&mut self.rng))
            .collect()
    }

    /// Insert row `i` of `data` as `ids[i]`. Then check that each list the batch filled to the
    /// split threshold has split.
    pub(crate) fn insert(&mut self, ids: &[u32], data: &[L::Element]) {
        let ctx = self.begin(format_args!("insert {ids:?}"));
        let rows = rowmajor::Ref::try_from_data(data, ids.len(), self.dim()).unwrap();

        // The flat router routes exactly, so it predicts where the index puts each row.
        let mut sizes = BTreeMap::<ListId, usize>::new();
        for list in self.index.centroids().assign(rows).unwrap() {
            *sizes.entry(list).or_insert_with(|| self.len(list)) += 1;
        }
        let threshold = self.index.config().split().threshold.get();

        let ids = point_ids(ids);
        self.index
            .insert_batch(&ids, rows, self.parallelism)
            .unwrap_or_else(|err| panic!("{ctx}: {}", ANNError::from(err)));
        self.record_inserts(&ids, rows);
        self.verify(&ctx);

        for (list, len) in sizes {
            if len >= threshold {
                assert_eq!(
                    self.centroid(list),
                    None,
                    "{ctx}: {list:?} reached {len} points but did not split"
                );
                self.splits += 1;
            } else {
                assert!(
                    self.centroid(list).is_some(),
                    "{ctx}: {list:?} split with only {len} points"
                );
            }
        }
    }

    /// Insert row `i` of `data` as `ids[i]`, and expect maintenance to fail. The batch stays
    /// inserted and the invariants still hold.
    pub(crate) fn insert_failing(&mut self, ids: &[u32], data: &[L::Element]) -> ANNError {
        let ctx = self.begin(format_args!("failing insert of {ids:?}"));
        let rows = rowmajor::Ref::try_from_data(data, ids.len(), self.dim()).unwrap();
        let ids = point_ids(ids);
        let err = unfinished(self.index.insert_batch(&ids, rows, self.parallelism), &ctx);
        self.record_inserts(&ids, rows);
        self.verify(&ctx);
        err
    }

    /// Attempt an insert that the index must reject, and check that it changed nothing.
    pub(crate) fn insert_rejected(&mut self, ids: &[u32], data: &[L::Element]) {
        let ctx = self.begin(format_args!("rejected insert of {ids:?}"));
        let rows = rowmajor::Ref::try_from_data(data, ids.len(), self.dim()).unwrap();
        let before = self.snapshot();
        let result = self
            .index
            .insert_batch(&point_ids(ids), rows, self.parallelism);
        assert!(
            matches!(result, Err(BatchError::Rejected(_))),
            "{ctx}: expected a rejected batch, found {result:?}"
        );
        assert_eq!(
            self.snapshot(),
            before,
            "{ctx}: the rejected batch changed the index"
        );
        self.verify(&ctx);
    }

    /// Attempt an insert whose maintenance the posting lists report as broken bookkeeping. The
    /// index should then be discarded, so nothing more is checked.
    pub(crate) fn insert_broken(&mut self, ids: &[u32], data: &[L::Element]) {
        let ctx = self.begin(format_args!("broken insert of {ids:?}"));
        let rows = rowmajor::Ref::try_from_data(data, ids.len(), self.dim()).unwrap();
        let result = self
            .index
            .insert_batch(&point_ids(ids), rows, self.parallelism);
        assert!(
            matches!(result, Err(BatchError::Broken(_))),
            "{ctx}: expected broken bookkeeping, found {result:?}"
        );
    }

    /// Delete `ids`. Then check that each list the batch left below the merge threshold has
    /// merged, unless no list outside those could take its points.
    pub(crate) fn delete(&mut self, ids: &[u32]) {
        let ctx = self.begin(format_args!("delete {ids:?}"));
        let ids = point_ids(ids);

        let mut sizes = BTreeMap::<ListId, usize>::new();
        for &id in ids.iter().collect::<BTreeSet<_>>() {
            let list = self.index.lists().list_of(id).unwrap();
            *sizes.entry(list).or_insert_with(|| self.len(list)) -= 1;
        }
        let merge = *self.index.config().merge();
        let (underfull, full): (Vec<_>, Vec<_>) = sizes
            .into_iter()
            .partition(|&(_, len)| len < merge.threshold.get());
        let live = self.index.centroids().iter_live().len();
        let merges = live > underfull.len();

        self.index
            .delete_batch(&ids, self.parallelism)
            .unwrap_or_else(|err| panic!("{ctx}: {}", ANNError::from(err)));
        self.record_deletes(ids);
        self.verify(&ctx);

        for (list, len) in underfull {
            assert_eq!(
                self.centroid(list).is_none(),
                merges,
                "{ctx}: {list:?} has {len} points, so it merges if any other list can take them"
            );
            self.merges += usize::from(merges);
        }
        for (list, len) in full {
            assert!(
                self.centroid(list).is_some(),
                "{ctx}: {list:?} merged with {len} points"
            );
        }
    }

    /// Delete `ids`, and expect maintenance to fail. The points stay deleted and the invariants
    /// still hold.
    pub(crate) fn delete_failing(&mut self, ids: &[u32]) -> ANNError {
        let ctx = self.begin(format_args!("failing delete of {ids:?}"));
        let ids = point_ids(ids);
        let err = unfinished(self.index.delete_batch(&ids, self.parallelism), &ctx);
        self.record_deletes(ids);
        self.verify(&ctx);
        err
    }

    /// Attempt a delete that the index must reject, and check that it changed nothing.
    pub(crate) fn delete_rejected(&mut self, ids: &[u32]) {
        let ctx = self.begin(format_args!("rejected delete of {ids:?}"));
        let before = self.snapshot();
        let result = self.index.delete_batch(&point_ids(ids), self.parallelism);
        assert!(
            matches!(result, Err(BatchError::Rejected(_))),
            "{ctx}: expected a rejected batch, found {result:?}"
        );
        assert_eq!(
            self.snapshot(),
            before,
            "{ctx}: the rejected batch changed the index"
        );
        self.verify(&ctx);
    }

    pub(crate) fn snapshot(&self) -> Snapshot {
        self.index
            .centroids()
            .iter_live()
            .map(|(list, centroid)| {
                let members = self.index.lists().members(list).unwrap_or_default();
                (list, (centroid.to_vec(), members.iter().copied().collect()))
            })
            .collect()
    }

    /// Start a numbered step and return its context for assertion messages.
    fn begin(&mut self, step: std::fmt::Arguments<'_>) -> String {
        self.step += 1;
        format!("{}, step {}: {step}", self.ctx, self.step)
    }

    fn record_inserts(&mut self, ids: &[PointId], rows: rowmajor::Ref<'_, L::Element>) {
        for (&id, row) in ids.iter().zip(rows.rows()) {
            self.points.insert(id, row.to_vec());
            self.deleted.remove(&id);
        }
    }

    fn record_deletes(&mut self, ids: Vec<PointId>) {
        for id in ids {
            self.points.remove(&id);
            self.deleted.insert(id);
        }
    }

    fn dim(&self) -> usize {
        self.index.lists().dim().get()
    }

    fn len(&self, list: ListId) -> usize {
        self.index.lists().members(list).map_or(0, <[_]>::len)
    }

    /// Check the invariants listed on [`Harness`].
    fn verify(&mut self, ctx: &str) {
        let lists = self.index.lists();
        let live: BTreeMap<ListId, Vec<f32>> = self
            .index
            .centroids()
            .iter_live()
            .map(|(list, centroid)| (list, centroid.to_vec()))
            .collect();

        for (&list, centroid) in &live {
            assert!(
                lists.members(list).is_some(),
                "{ctx}: {list:?} is routable but has no posting list"
            );
            let first = self
                .centroids
                .entry(list)
                .or_insert_with(|| centroid.clone());
            assert_eq!(first, centroid, "{ctx}: the centroid of {list:?} changed");
        }
        for &list in self
            .centroids
            .keys()
            .filter(|list| !live.contains_key(list))
        {
            assert_eq!(
                lists.members(list),
                None,
                "{ctx}: retired {list:?} still has a posting list"
            );
        }

        let mut count = 0;
        for &list in live.keys() {
            let members = lists.members(list).unwrap_or_default();
            count += members.len();
            self.verify_rows(list, members, ctx);
        }
        assert_eq!(count, self.points.len(), "{ctx}: live points in lists");
        for &id in self.points.keys() {
            let list = lists.list_of(id);
            assert!(
                list.is_some_and(|list| live.contains_key(&list)),
                "{ctx}: {id:?} should be in a live list, not {list:?}"
            );
        }
        for &id in &self.deleted {
            assert_eq!(lists.list_of(id), None, "{ctx}: {id:?} should be deleted");
        }
    }

    /// Check that `list` holds its members' inserted rows. Fitting one center per member with no
    /// iterations returns the members' rows, in member order.
    fn verify_rows(&self, list: ListId, members: &[PointId], ctx: &str) {
        let Some(k) = NonZeroUsize::new(members.len()) else {
            return;
        };
        let expected: Vec<Vec<f32>> = members
            .iter()
            .map(|id| {
                let row = self
                    .points
                    .get(id)
                    .unwrap_or_else(|| panic!("{ctx}: {id:?} in {list:?} is not live"));
                row.iter().map(|&x| x.widen()).collect()
            })
            .collect();

        let centers = self
            .index
            .lists()
            .fit_centers(list, &KMeans::new(k, 0))
            .unwrap_or_else(|err| panic!("{ctx}: reading {list:?} failed: {err}"));
        let rows: Vec<Vec<f32>> = centers.rows().map(<[f32]>::to_vec).collect();
        assert_eq!(rows, expected, "{ctx}: rows of {list:?}");
    }
}
