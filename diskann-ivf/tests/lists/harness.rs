/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Drives posting lists alongside an independent model of their expected state.

use std::{
    assert_matches,
    collections::{BTreeMap, BTreeSet},
    num::NonZeroUsize,
};

use diskann_ivf::{
    clustering::{Centers, KMeans},
    lists::{AssignList, Fit, ListError, MovesTo, PostingLists, RoutedInsert},
    ListId, PointId,
};
use diskann_utils::views::rowmajor::{self, Matrix};
use rand::{rngs::StdRng, SeedableRng};

use crate::common::Element;

/// The expected state of posting lists, kept independently of them.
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
    deleted: BTreeSet<PointId>,
}

impl<T> Reference<T> {
    fn new() -> Self {
        Self {
            lists: BTreeMap::new(),
            points: BTreeMap::new(),
            retired: BTreeSet::new(),
            deleted: BTreeSet::new(),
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
        self.deleted.insert(id);
        list
    }
}

fn point_ids(ids: &[u32]) -> Vec<PointId> {
    ids.iter().copied().map(PointId::new).collect()
}

pub(crate) fn moves_to(to: ListId, ids: &[u32]) -> MovesTo {
    MovesTo {
        to,
        points: point_ids(ids),
    }
}

/// Posting lists and their [`Reference`], changed together and checked after every step.
///
/// Rows come from an RNG seeded by the scenario. The checks expect each row to read back
/// exactly, as the plain formats do; a lossy format needs its own expectation.
pub(crate) struct Harness<L: PostingLists> {
    lists: L,
    reference: Reference<L::Element>,
    rng: StdRng,
    ctx: String,
    step: usize,
}

impl<L> Harness<L>
where
    L: Fit + AssignList,
    L::Element: Element,
{
    /// Wrap empty lists. `ctx` names the configuration in every assertion message.
    pub(crate) fn new(lists: L, seed: u64, ctx: &str) -> Self {
        assert!(lists.is_empty(), "{ctx}: the lists should start empty");
        Self {
            lists,
            reference: Reference::new(),
            rng: StdRng::seed_from_u64(seed),
            ctx: format!("{ctx} (seed {seed:#x})"),
            step: 0,
        }
    }

    pub(crate) fn rng(&mut self) -> &mut StdRng {
        &mut self.rng
    }

    pub(crate) fn dim(&self) -> usize {
        self.lists.dim().get()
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

    /// `count` rows of elements from the RNG, one after another.
    pub(crate) fn sample_rows(&mut self, count: usize) -> Vec<L::Element> {
        let len = count * self.dim();
        (0..len)
            .map(|_| L::Element::sample(&mut self.rng))
            .collect()
    }

    pub(crate) fn create_lists(&mut self, lists: &[ListId]) {
        let ctx = self.begin(format_args!("create {lists:?}"));
        for &list in lists {
            self.lists
                .create_list(list)
                .unwrap_or_else(|err| panic!("{ctx}: {err}"));
            self.reference.create_list(list);
        }
        self.verify(&ctx);
    }

    pub(crate) fn retire_list(&mut self, list: ListId) {
        let ctx = self.begin(format_args!("retire {list:?}"));
        self.lists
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
        let ids = point_ids(ids);
        let batch = RoutedInsert::try_new(&ids, rows, lists).unwrap();
        let entered = self
            .lists
            .insert(batch)
            .unwrap_or_else(|err| panic!("{ctx}: {err}"));
        let expected: BTreeSet<_> = lists.iter().copied().collect();
        assert_eq!(entered, Vec::from_iter(expected), "{ctx}: lists entered");
        for ((&id, &list), row) in ids.iter().zip(lists).zip(rows.rows()) {
            self.reference.insert(id, list, row.to_vec());
        }
        self.verify(&ctx);
    }

    /// Attempt an insert of new rows that the lists must reject, and return the error.
    pub(crate) fn insert_rejected(&mut self, ids: &[u32], lists: &[ListId]) -> ListError {
        let data = self.sample_rows(ids.len());
        let dim = self.dim();
        self.rejected(&format!("insert of {ids:?} into {lists:?}"), |l| {
            let rows = rowmajor::Ref::try_from_data(data.as_slice(), ids.len(), dim).unwrap();
            l.insert(RoutedInsert::try_new(&point_ids(ids), rows, lists)?)
        })
    }

    pub(crate) fn reassign(&mut self, groups: &[MovesTo]) {
        let ctx = self.begin(format_args!("reassign {groups:?}"));
        self.lists
            .reassign(groups)
            .unwrap_or_else(|err| panic!("{ctx}: {err}"));
        for group in groups {
            for &id in &group.points {
                self.reference.relocate(id, group.to);
            }
        }
        self.verify(&ctx);
    }

    /// Delete `ids` and check the lists they left. A repeated ID is one deletion.
    pub(crate) fn delete(&mut self, ids: &[u32]) {
        let ctx = self.begin(format_args!("delete {ids:?}"));
        let ids = point_ids(ids);
        let left = self
            .lists
            .delete(&ids)
            .unwrap_or_else(|err| panic!("{ctx}: {err}"));
        let distinct: BTreeSet<_> = ids.into_iter().collect();
        let expected: BTreeSet<_> = distinct
            .into_iter()
            .map(|id| self.reference.remove(id))
            .collect();
        assert_eq!(left, Vec::from_iter(expected), "{ctx}: lists left");
        self.verify(&ctx);
    }

    /// Attempt a call that the lists must reject. Check that it changed nothing, not even the
    /// order of a list's members, and return its error.
    pub(crate) fn rejected<T>(
        &mut self,
        call: &str,
        attempt: impl FnOnce(&mut L) -> Result<T, ListError>,
    ) -> ListError {
        let ctx = self.begin(format_args!("rejected {call}"));
        let before = self.snapshot();
        let Err(err) = attempt(&mut self.lists) else {
            panic!("{ctx}: the lists accepted the call");
        };
        assert_eq!(
            self.snapshot(),
            before,
            "{ctx}: the rejected call changed the lists"
        );
        self.verify(&ctx);
        err
    }

    /// One center at the origin, as wide as the stored rows.
    pub(crate) fn origin(&self) -> Centers {
        Centers::new(rowmajor::Owned::from_element(1, self.dim(), 0.0)).unwrap()
    }

    /// Start a numbered step and return its context for assertion messages.
    fn begin(&mut self, step: std::fmt::Arguments<'_>) -> String {
        self.step += 1;
        format!("{}, step {}: {step}", self.ctx, self.step)
    }

    /// The members of every live list, in member order.
    fn snapshot(&self) -> BTreeMap<ListId, Vec<PointId>> {
        self.reference
            .lists
            .keys()
            .map(|&list| (list, self.lists.members(list).unwrap_or_default().to_vec()))
            .collect()
    }

    /// Check everything a caller can observe against the reference:
    ///
    /// * Each live list has exactly the expected members, in any order, and each retired list is
    ///   gone.
    /// * Each live point is in its list, and each deleted point is in none.
    /// * Each live list's rows and nearest centers match the reference; see
    ///   [`Self::verify_rows`].
    fn verify(&self, ctx: &str) {
        let l = &self.lists;
        let r = &self.reference;
        assert_eq!(l.is_empty(), r.lists.is_empty(), "{ctx}: emptiness");
        for (&list, members) in &r.lists {
            let mut got = l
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
            assert_eq!(l.members(list), None, "{ctx}: {list:?} should be retired");
            assert_matches!(
                l.assign_list(list, &self.origin()),
                Err(ListError::UnknownList(unknown)) if unknown == list,
                "{ctx}: grouping retired {list:?}"
            );
        }

        for (&id, &(list, _)) in &r.points {
            assert_eq!(l.list_of(id), Some(list), "{ctx}: list of {id:?}");
        }
        for &id in &r.deleted {
            assert_eq!(l.list_of(id), None, "{ctx}: {id:?} should be deleted");
        }
    }

    /// Check a live list's stored rows through the two computations over them:
    ///
    /// * Fitting one center per member with no iterations returns the members' inserted rows,
    ///   in member order.
    /// * Grouped by those centers, each member joins the first center equal to its own row.
    fn verify_rows(&self, list: ListId, ctx: &str) {
        let l = &self.lists;
        let members = l.members(list).unwrap_or_default();
        let Some(k) = NonZeroUsize::new(members.len()) else {
            let groups = l.assign_list(list, &self.origin()).unwrap();
            assert_eq!(
                groups,
                [Vec::<PointId>::new()],
                "{ctx}: groups of empty {list:?}"
            );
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

        let centers = l
            .fit_centers(list, &KMeans::new(k, 0))
            .unwrap_or_else(|err| panic!("{ctx}: fitting {list:?} failed: {err}"));
        let fitted: Vec<Vec<f32>> = centers.rows().map(<[f32]>::to_vec).collect();
        assert_eq!(fitted, rows, "{ctx}: rows of {list:?}");

        let mut expected = vec![Vec::new(); members.len()];
        for (&id, row) in members.iter().zip(&rows) {
            let first = rows.iter().position(|other| other == row).unwrap();
            expected[first].push(id);
        }
        let groups = l
            .assign_list(list, &centers)
            .unwrap_or_else(|err| panic!("{ctx}: grouping {list:?} failed: {err}"));
        assert_eq!(groups, expected, "{ctx}: groups of {list:?}");
    }
}
