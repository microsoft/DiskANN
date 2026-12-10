/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Drives a partition alongside an independent model of its expected state.

use std::{
    assert_matches,
    collections::{BTreeMap, BTreeSet},
    num::NonZeroUsize,
};

use diskann_ivf::{
    clustering::{Centers, KMeans},
    partition::{Partition, PartitionError},
    store::{Members, VectorStore},
    ListId, PointId,
};
use diskann_utils::views::rowmajor::{self, Matrix};
use rand::{rngs::StdRng, SeedableRng};

use crate::common::Element;

/// The expected state of a partition and its store, kept independently of both.
///
/// Each method mirrors an operation's contract and panics if a scenario breaks it. Retired lists
/// and deleted points are remembered so that checks can confirm they are gone.
#[derive(Debug)]
struct Reference<T> {
    /// Live lists, including empty ones, with their members.
    lists: BTreeMap<ListId, BTreeSet<PointId>>,
    /// The list and inserted row of each live point.
    points: BTreeMap<PointId, (ListId, Vec<T>)>,
    retired: BTreeSet<ListId>,
    /// Each deleted point and the list it left.
    deleted: BTreeMap<PointId, ListId>,
}

impl<T> Reference<T> {
    fn new() -> Self {
        Self {
            lists: BTreeMap::new(),
            points: BTreeMap::new(),
            retired: BTreeSet::new(),
            deleted: BTreeMap::new(),
        }
    }

    fn members(&mut self, list: ListId) -> &mut BTreeSet<PointId> {
        self.lists
            .get_mut(&list)
            .unwrap_or_else(|| panic!("{list:?} is not live"))
    }

    fn create_list(&mut self, list: ListId) {
        assert!(
            self.lists.insert(list, BTreeSet::new()).is_none(),
            "{list:?} is already live"
        );
        self.retired.remove(&list);
    }

    fn retire_list(&mut self, list: ListId) {
        let members = self.lists.remove(&list);
        assert_eq!(
            members,
            Some(BTreeSet::new()),
            "{list:?} is not live and empty"
        );
        self.retired.insert(list);
    }

    fn insert(&mut self, id: PointId, list: ListId, row: Vec<T>) {
        assert!(!self.points.contains_key(&id), "{id:?} is already live");
        self.members(list).insert(id);
        self.points.insert(id, (list, row));
        self.deleted.remove(&id);
    }

    fn relocate(&mut self, id: PointId, to: ListId) {
        let (list, _) = self
            .points
            .get_mut(&id)
            .unwrap_or_else(|| panic!("{id:?} is not live"));
        let from = std::mem::replace(list, to);
        self.members(from).remove(&id);
        self.members(to).insert(id);
    }

    fn remove(&mut self, id: PointId) -> ListId {
        let (list, _) = self
            .points
            .remove(&id)
            .unwrap_or_else(|| panic!("{id:?} is not live"));
        self.members(list).remove(&id);
        self.deleted.insert(id, list);
        list
    }
}

fn point_ids(ids: &[u32]) -> Vec<PointId> {
    ids.iter().copied().map(PointId::new).collect()
}

/// A partition and its [`Reference`], changed together and checked after every step.
///
/// Rows come from an RNG seeded by the scenario. The checks expect the store to read each row back
/// exactly, as the plain formats do; a lossy format needs its own expectation.
pub(crate) struct Harness<S: VectorStore> {
    partition: Partition<S>,
    reference: Reference<S::Element>,
    rng: StdRng,
    ctx: String,
    step: usize,
}

impl<S> Harness<S>
where
    S: VectorStore,
    S::Element: Element,
{
    /// Wrap an empty store. `ctx` names the configuration in every assertion message.
    pub(crate) fn new(store: S, seed: u64, ctx: &str) -> Self {
        Self {
            partition: Partition::new(store),
            reference: Reference::new(),
            rng: StdRng::seed_from_u64(seed),
            ctx: format!("{ctx} (seed {seed:#x})"),
            step: 0,
        }
    }

    pub(crate) fn rng(&mut self) -> &mut StdRng {
        &mut self.rng
    }

    pub(crate) fn live_lists(&self) -> Vec<ListId> {
        self.reference.lists.keys().copied().collect()
    }

    pub(crate) fn live_points(&self) -> Vec<u32> {
        self.reference.points.keys().map(|id| id.value()).collect()
    }

    pub(crate) fn members(&self, list: ListId) -> Vec<u32> {
        self.reference.lists[&list]
            .iter()
            .map(|id| id.value())
            .collect()
    }

    pub(crate) fn create_lists(&mut self, lists: &[ListId]) {
        let ctx = self.begin(format_args!("create {lists:?}"));
        for &list in lists {
            self.partition
                .create_list(list)
                .unwrap_or_else(|err| panic!("{ctx}: {err}"));
            self.reference.create_list(list);
        }
        self.verify(&ctx);
    }

    pub(crate) fn retire_list(&mut self, list: ListId) {
        let ctx = self.begin(format_args!("retire {list:?}"));
        self.partition
            .retire_empty_list(list)
            .unwrap_or_else(|err| panic!("{ctx}: {err}"));
        self.reference.retire_list(list);
        self.verify(&ctx);
    }

    /// Insert a new row from the RNG for each of `ids`, into the matching entry of `lists`.
    pub(crate) fn insert(&mut self, ids: &[u32], lists: &[ListId]) {
        let ctx = self.begin(format_args!("insert {ids:?} into {lists:?}"));
        let data = self.sample_rows(ids.len());
        let rows = rowmajor::Ref::try_from_data(data.as_slice(), ids.len(), self.dim()).unwrap();
        self.partition
            .insert_routed(&point_ids(ids), rows, lists)
            .unwrap_or_else(|err| panic!("{ctx}: {err}"));
        for ((&id, &list), row) in ids.iter().zip(lists).zip(rows.rows()) {
            self.reference.insert(PointId::new(id), list, row.to_vec());
        }
        self.verify(&ctx);
    }

    /// Attempt an insert that the partition must reject. Check that it changed nothing, and return
    /// the error.
    pub(crate) fn insert_rejected(&mut self, ids: &[u32], lists: &[ListId]) -> PartitionError {
        let ctx = self.begin(format_args!("rejected insert of {ids:?} into {lists:?}"));
        let data = self.sample_rows(ids.len());
        let rows = rowmajor::Ref::try_from_data(data.as_slice(), ids.len(), self.dim()).unwrap();
        let Err(err) = self.partition.insert_routed(&point_ids(ids), rows, lists) else {
            panic!("{ctx}: the partition accepted the batch");
        };
        self.verify(&ctx);
        err
    }

    pub(crate) fn reassign(&mut self, moves: &[(u32, ListId)]) {
        let ctx = self.begin(format_args!("reassign {moves:?}"));
        let moves: Vec<_> = moves
            .iter()
            .map(|&(id, list)| (PointId::new(id), list))
            .collect();
        self.partition
            .reassign(&moves)
            .unwrap_or_else(|err| panic!("{ctx}: {err}"));
        for &(id, to) in &moves {
            self.reference.relocate(id, to);
        }
        self.verify(&ctx);
    }

    /// Delete `ids` and check the touched lists. A repeated ID is one removal.
    pub(crate) fn delete(&mut self, ids: &[u32]) {
        let ctx = self.begin(format_args!("delete {ids:?}"));
        let mut touched = self
            .partition
            .delete_batch(&point_ids(ids))
            .unwrap_or_else(|err| panic!("{ctx}: {err}"));
        touched.sort_unstable();
        let distinct: BTreeSet<_> = point_ids(ids).into_iter().collect();
        let expected: BTreeSet<_> = distinct
            .into_iter()
            .map(|id| self.reference.remove(id))
            .collect();
        assert_eq!(touched, Vec::from_iter(expected), "{ctx}: touched lists");
        self.verify(&ctx);
    }

    /// Start a numbered step and return its context for assertion messages.
    fn begin(&mut self, step: std::fmt::Arguments<'_>) -> String {
        self.step += 1;
        format!("{}, step {}: {step}", self.ctx, self.step)
    }

    fn dim(&self) -> usize {
        self.partition.store().logical_dim().get()
    }

    fn sample_rows(&mut self, count: usize) -> Vec<S::Element> {
        let len = count * self.dim();
        (0..len)
            .map(|_| S::Element::sample(&mut self.rng))
            .collect()
    }

    /// Check everything a caller can observe against the reference:
    ///
    /// * Each live list has exactly the expected members, in any order, and each retired list is
    ///   gone.
    /// * Each live point is in its list, and each deleted point is in none and has no stored row.
    /// * Each live list's rows and nearest centers match the reference; see
    ///   [`Self::verify_rows`].
    fn verify(&self, ctx: &str) {
        let p = &self.partition;
        let r = &self.reference;
        for (&list, members) in &r.lists {
            let mut got = p
                .members(list)
                .unwrap_or_else(|| panic!("{ctx}: {list:?} should be live"))
                .to_vec();
            got.sort_unstable();
            assert_eq!(
                got,
                Vec::from_iter(members.iter().copied()),
                "{ctx}: members of {list:?}"
            );
            self.verify_rows(list, ctx);
        }
        for &list in &r.retired {
            assert_eq!(p.members(list), None, "{ctx}: {list:?} should be retired");
            assert_matches!(
                p.group_by_nearest(list, &self.origin()),
                Err(PartitionError::UnknownList(unknown)) if unknown == list,
                "{ctx}: grouping retired {list:?}"
            );
        }

        for (&id, &(list, _)) in &r.points {
            assert_eq!(p.list_of(id), Some(list), "{ctx}: list of {id:?}");
        }
        for (&id, &list) in &r.deleted {
            assert_eq!(p.list_of(id), None, "{ctx}: {id:?} should be deleted");
            assert!(
                p.store()
                    .nearest_centers(Members::new(list, &[id]), &self.origin())
                    .is_err(),
                "{ctx}: {id:?} should have no stored row"
            );
        }
    }

    /// Check a live list's stored rows through the two computations over them:
    ///
    /// * Fitting one center per member with no iterations returns the members' inserted rows,
    ///   in member order.
    /// * Grouped by those centers, each member joins the first center equal to its own row.
    fn verify_rows(&self, list: ListId, ctx: &str) {
        let p = &self.partition;
        let members = p.members(list).unwrap_or_default();
        let Some(k) = NonZeroUsize::new(members.len()) else {
            return;
        };
        let rows: Vec<Vec<f32>> = members
            .iter()
            .map(|id| {
                self.reference.points[id]
                    .1
                    .iter()
                    .map(|&x| x.widen())
                    .collect()
            })
            .collect();

        let centers = p
            .fit_centers(list, &KMeans::new(k, 0))
            .unwrap_or_else(|err| panic!("{ctx}: fitting {list:?} failed: {err}"));
        let fitted: Vec<Vec<f32>> = centers.rows().map(<[f32]>::to_vec).collect();
        assert_eq!(fitted, rows, "{ctx}: rows of {list:?}");

        let mut expected = vec![Vec::new(); members.len()];
        for (&id, row) in members.iter().zip(&rows) {
            let first = rows.iter().position(|other| other == row).unwrap();
            expected[first].push(id);
        }
        let groups = p
            .group_by_nearest(list, &centers)
            .unwrap_or_else(|err| panic!("{ctx}: grouping {list:?} failed: {err}"));
        assert_eq!(groups, expected, "{ctx}: groups of {list:?}");
    }

    /// One center at the origin, as wide as the stored rows.
    fn origin(&self) -> Centers {
        Centers::new(rowmajor::Owned::from_element(1, self.dim(), 0.0)).unwrap()
    }
}
