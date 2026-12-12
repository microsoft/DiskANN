/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Inserts: route new rows, split the lists that they fill, and reassign points around the new
//! lists.

use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroUsize,
};

use diskann::{error::IntoANNResult, ANNResult};
use diskann_utils::views::rowmajor;

use super::{BatchError, Candidates, IvfIndex};
use crate::{
    centroids::{Assign, CentroidRouter},
    clustering::Centers,
    lists::{AssignList, Fit, Moves, MovesTo, RoutedInsert},
    ListId, Parallelism, PointId,
};

/// A split planned from a parent's rows: one child per center, and the members nearest each.
struct SplitPlan {
    parent: ListId,
    children: Centers,
    /// Group `i` holds the members nearest child `i`.
    members: Vec<Vec<PointId>>,
}

impl<L, C> IvfIndex<L, C>
where
    L: Fit + AssignList + Sync,
    C: CentroidRouter + Sync,
{
    /// Insert row `i` of `rows` as `ids[i]`, routed to its nearest list. Then split each list
    /// that the batch filled to the split threshold, and let points move between every new list
    /// and its neighbors. `parallelism` chooses where that maintenance is planned.
    ///
    /// # Errors
    /// [`BatchError::Rejected`] if the batch is invalid; see
    /// [`PostingLists::insert`](crate::lists::PostingLists::insert). [`BatchError::Unfinished`] if
    /// maintenance fails after the points are inserted, and [`BatchError::Broken`] if the posting
    /// lists report broken bookkeeping.
    pub fn insert_batch(
        &mut self,
        ids: &[PointId],
        rows: rowmajor::Ref<'_, L::Element>,
        parallelism: Parallelism,
    ) -> Result<(), BatchError>
    where
        C: Assign<L::Element>,
    {
        let touched = self
            .insert_points(ids, rows)
            .map_err(BatchError::rejected)?;

        let threshold = self.config.split().threshold.get();
        let parents = self.select_lists(touched, |len| len >= threshold);
        self.split(&parents, parallelism)
            .and_then(|children| match self.config.split().reassign_neighbors {
                Some(neighbors) => self.reassign_around(&children, neighbors, parallelism),
                None => Ok(()),
            })
            .map_err(BatchError::unfinished)
    }

    /// Route each row to its nearest list and insert it, and return the lists it reached.
    fn insert_points(
        &mut self,
        ids: &[PointId],
        rows: rowmajor::Ref<'_, L::Element>,
    ) -> ANNResult<Vec<ListId>>
    where
        C: Assign<L::Element>,
    {
        let destinations = self.centroids.assign(rows).into_ann_result()?;
        let batch = RoutedInsert::try_new(ids, rows, &destinations)?;
        self.lists.insert(&batch)?;
        Ok(batch.arrivals().map(|(list, _)| list).collect())
    }

    /// Split each of `parents`, in order, and return the new lists.
    fn split(&mut self, parents: &[ListId], parallelism: Parallelism) -> ANNResult<Vec<ListId>> {
        let plans = parallelism.try_map(parents, |&parent| self.plan_split(parent))?;

        let mut children = Vec::new();
        for plan in plans {
            children.extend(self.commit_split(plan)?);
        }
        Ok(children)
    }

    fn plan_split(&self, parent: ListId) -> ANNResult<SplitPlan> {
        let children = self
            .lists
            .fit_centers(parent, &self.config.split().kmeans)?;
        let members = self.lists.assign_list(parent, &children)?;
        Ok(SplitPlan {
            parent,
            children,
            members,
        })
    }

    /// Open a list per child, move each member to its child, and retire the parent. If a child
    /// can't open or the members can't move, retire the children opened so far, so that the split
    /// changes nothing.
    fn commit_split(&mut self, plan: SplitPlan) -> ANNResult<Vec<ListId>> {
        let mut children = Vec::new();
        if let Err(err) = self.open_children(plan.children, plan.members, &mut children) {
            // Nothing moved into the children unless the lists broke, so retire the empty ones.
            for &child in &children {
                if self
                    .lists
                    .members(child)
                    .is_some_and(|members| members.is_empty())
                {
                    self.retire_pair(child)?;
                }
            }
            return Err(err);
        }
        self.retire_pair(plan.parent)?;
        Ok(children)
    }

    /// Open a list per center, recording each in `children`, and move each group of members to
    /// its list.
    fn open_children(
        &mut self,
        centers: Centers,
        members: Vec<Vec<PointId>>,
        children: &mut Vec<ListId>,
    ) -> ANNResult<()> {
        let mut moves = Vec::new();
        for (center, points) in centers.rows().zip(members) {
            let child = self.open_pair(center)?;
            moves.push(MovesTo { to: child, points });
            children.push(child);
        }
        self.lists.reassign(&Moves::try_new(moves)?)?;
        Ok(())
    }

    /// Let points move between each new child and its `neighbors` nearest lists: a child's
    /// members may move to the lists it chose, and a chosen list's members may move to the
    /// children that chose it.
    fn reassign_around(
        &mut self,
        children: &[ListId],
        neighbors: NonZeroUsize,
        parallelism: Parallelism,
    ) -> ANNResult<()> {
        let chosen = parallelism.try_map(children, |&child| {
            self.centroids
                .nearest_lists(child, neighbors.get(), |_| true)
                .into_ann_result()
        })?;

        // Link each child and each list it chose, in both directions. The sets keep each list's
        // links distinct and in `ListId` order.
        let mut linked = BTreeMap::<ListId, BTreeSet<ListId>>::new();
        for (&child, neighbors) in children.iter().zip(chosen) {
            for neighbor in neighbors {
                linked.entry(child).or_default().insert(neighbor);
                linked.entry(neighbor).or_default().insert(child);
            }
        }

        // A list comes first among its own destinations, so a tie keeps a member in place.
        let candidates: Vec<Candidates> = linked
            .into_iter()
            .map(|(list, others)| Candidates {
                list,
                destinations: std::iter::once(list).chain(others).collect(),
            })
            .collect();

        let plans = parallelism.try_map(&candidates, |candidates| self.plan_moves(candidates))?;
        let moves = Moves::try_new(plans.into_iter().flatten().collect())?;
        self.lists.reassign(&moves)?;
        Ok(())
    }
}
