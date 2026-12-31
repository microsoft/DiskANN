/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Drives posting lists alongside an independent model of their expected state.

use std::collections::{BTreeMap, BTreeSet};

use diskann_utils::views::rowmajor::Matrix;

use crate::{
    lists::{AssignList, Fit, Postings, RoutedBatch},
    test::{centers, moves, nearest, point_ids, rows, stored_rows, widen, Element, Steps, TestId},
    ListId,
};

/// Posting lists and what they should hold, changed together and checked after every step.
///
/// The checks expect each row to read back exactly, as the plain formats do; a lossy format needs
/// its own expectation.
pub(crate) struct Harness<L: Postings> {
    /// The lists under test.
    lists: L,
    /// The members of each live list, with their inserted rows.
    live: BTreeMap<ListId, BTreeMap<L::Id, Vec<f32>>>,
    /// Lists that were live and are now retired.
    retired: BTreeSet<ListId>,
    /// Points that were live and are now deleted.
    deleted: BTreeSet<L::Id>,
    /// Numbers the steps in assertion messages.
    steps: Steps,
}

impl<L> Harness<L>
where
    L: Fit + AssignList,
    L::Element: Element,
    L::Id: TestId,
{
    /// Wrap empty lists. `ctx` names the run in every assertion message.
    pub(crate) fn new(lists: L, ctx: String) -> Self {
        assert!(lists.is_empty(), "{ctx}: the lists should start empty");
        Self {
            lists,
            live: BTreeMap::new(),
            retired: BTreeSet::new(),
            deleted: BTreeSet::new(),
            steps: Steps::new(ctx),
        }
    }

    pub(crate) fn live_lists(&self) -> Vec<ListId> {
        self.live.keys().copied().collect()
    }

    pub(crate) fn live_points(&self) -> Vec<u32> {
        let ids: BTreeSet<_> = self.live.values().flat_map(BTreeMap::keys).collect();
        ids.into_iter().map(|id| id.number()).collect()
    }

    pub(crate) fn members(&self, list: ListId) -> Vec<u32> {
        self.live[&list].keys().map(|id| id.number()).collect()
    }

    pub(crate) fn create_lists(&mut self, lists: &[ListId]) {
        let ctx = self.steps.begin(format_args!("create {lists:?}"));
        for &list in lists {
            self.lists.create_list(list).expect(&ctx);
            self.live.insert(list, BTreeMap::new());
            self.retired.remove(&list);
        }
        self.verify(&ctx);
    }

    pub(crate) fn retire_list(&mut self, list: ListId) {
        let ctx = self.steps.begin(format_args!("retire {list:?}"));
        self.lists.retire_list(list).expect(&ctx);
        self.live.remove(&list);
        self.retired.insert(list);
        self.verify(&ctx);
    }

    /// Insert row `i` of `data` as `ids[i]`, into `lists[i]`.
    pub(crate) fn insert(&mut self, ids: &[u32], lists: &[ListId], data: &[L::Element]) {
        let ctx = self
            .steps
            .begin(format_args!("insert {ids:?} into {lists:?}"));
        let rows = rows(data, self.lists.dim().get());
        let ids: Vec<L::Id> = point_ids(ids);
        let batch = RoutedBatch::new(&ids, rows, lists);
        self.lists.insert(&batch).expect(&ctx);
        for ((id, list), row) in batch.routes().zip(rows.rows()) {
            self.live.get_mut(&list).unwrap().insert(id, widen(row));
            self.deleted.remove(&id);
        }
        self.verify(&ctx);
    }

    /// Move each group of points to its list.
    pub(crate) fn reassign(&mut self, groups: &[(ListId, &[u32])]) {
        let ctx = self.steps.begin(format_args!("reassign {groups:?}"));
        let moves = moves(groups);
        self.lists.reassign(&moves).expect(&ctx);
        for (id, to) in moves.routes() {
            let row = self.live.values_mut().find_map(|list| list.remove(&id));
            self.live.get_mut(&to).unwrap().insert(id, row.unwrap());
        }
        self.verify(&ctx);
    }

    /// Delete `ids` and check the lists they left. A repeated ID is one deletion.
    pub(crate) fn delete(&mut self, ids: &[u32]) {
        let ctx = self.steps.begin(format_args!("delete {ids:?}"));
        let ids: Vec<L::Id> = point_ids(ids);
        let left = self.lists.delete(&ids).expect(&ctx);

        let mut expected = Vec::new();
        for (&list, members) in &mut self.live {
            let before = members.len();
            members.retain(|id, _| !ids.contains(id));
            expected.extend((members.len() < before).then_some(list));
        }
        self.deleted.extend(ids);
        assert_eq!(left, expected, "{ctx}: lists left");
        self.verify(&ctx);
    }

    /// Check everything a caller can observe:
    ///
    /// * Each live list has exactly the expected members, in any order, and each retired list is
    ///   gone.
    /// * Each live point is in its list, and each deleted point is in none.
    /// * Each list's rows read back in member order, and grouped by those rows as centers, each
    ///   member joins the first center equal to its own row.
    fn verify(&self, ctx: &str) {
        let l = &self.lists;
        assert_eq!(l.is_empty(), self.live.is_empty(), "{ctx}: emptiness");
        for (&list, expected) in &self.live {
            let ctx = format!("{ctx}: {list:?}");
            let members = l.members(list).expect(&ctx);
            let distinct: BTreeSet<_> = members.iter().collect();
            assert_eq!(distinct, expected.keys().collect(), "{ctx}: members");
            assert_eq!(members.len(), expected.len(), "{ctx}: repeated members");
            for &id in members {
                assert_eq!(l.list_of(id), Some(list), "{ctx}: list of {id:?}");
            }

            let rows: Vec<_> = members.iter().map(|id| expected[id].clone()).collect();
            assert_eq!(stored_rows(l, list), rows, "{ctx}: rows");

            let dim = l.dim().get();
            let mut by = rows.clone();
            if by.is_empty() {
                by.push(vec![0.0; dim]);
            }
            let mut groups = vec![Vec::new(); by.len()];
            for (&id, row) in members.iter().zip(&rows) {
                groups[nearest(by.iter().map(Vec::as_slice), row)].push(id);
            }
            let got = l.assign_list(list, &centers(by.concat(), dim)).expect(&ctx);
            assert_eq!(got, groups, "{ctx}: groups");
        }
        for &list in &self.retired {
            assert_eq!(l.members(list), None, "{ctx}: {list:?} should be retired");
        }
        for &id in &self.deleted {
            assert_eq!(l.list_of(id), None, "{ctx}: {id:?} should be deleted");
        }
    }
}
