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

use super::{BatchError, Candidates, IVFIndex};
use crate::{
    centroids::{Assign, Router},
    clustering::Centers,
    lists::{AssignList, Fit, ListError, Moves, MovesTo, RoutedBatch},
    ListId, Parallelism,
};

/// A split planned from a parent's rows: one child per center, and the members nearest each.
struct SplitPlan<I> {
    parent: ListId,
    children: Centers,
    /// Group `i` holds the members nearest child `i`.
    members: Vec<Vec<I>>,
}

impl<L, C> IVFIndex<L, C>
where
    L: Fit + AssignList + Sync,
    C: Router + Sync,
{
    /// Insert row `i` of `rows` as point `ids[i]` into its nearest list. Then split each list
    /// that the batch filled to the split threshold, and, if
    /// [`SplitConfig::reassign_neighbors`](crate::config::SplitConfig::reassign_neighbors) is
    /// set, let points move between each new list and its nearest lists. `parallelism` chooses
    /// where the rows are routed and that maintenance is planned.
    ///
    /// # Errors
    ///
    /// Returns [`BatchError::Rejected`], and changes nothing, if the rows cannot be routed or
    /// inserted. Returns [`BatchError::Unfinished`] if maintenance fails after the points are
    /// inserted, and [`BatchError::Broken`] if the posting lists report broken bookkeeping.
    pub fn insert_batch(
        &mut self,
        ids: &[L::Id],
        rows: rowmajor::Ref<'_, L::Element>,
        parallelism: Parallelism,
    ) -> Result<(), BatchError>
    where
        C: Assign<L::Element>,
    {
        let touched = self
            .centroids
            .assign(rows, parallelism)
            .into_ann_result()
            .and_then(|destinations| {
                let batch = RoutedBatch::try_new(ids, rows, &destinations)?;
                self.lists.insert(&batch)?;

                Ok(batch
                    .arrivals_by_list()
                    .map(|(list, _)| list)
                    .collect::<Vec<_>>())
            })
            .map_err(BatchError::rejected::<L::Id>)?;

        let threshold = self.config.split().threshold.get();
        let parents = self.select_lists(touched, |len| len >= threshold);

        self.split(&parents, parallelism)
            .and_then(|children| match self.config.split().reassign_neighbors {
                Some(neighbors) => self.reassign(&children, neighbors, parallelism),
                None => Ok(()),
            })
            .map_err(BatchError::unfinished::<L::Id>)
    }

    /// Split each of `parents`, in order, and return the new lists.
    fn split(&mut self, parents: &[ListId], parallelism: Parallelism) -> ANNResult<Vec<ListId>> {
        let plans = parallelism.try_map(parents.len(), |i| self.plan_split(parents[i]))?;

        let mut children = Vec::new();
        for plan in plans {
            children.extend(self.commit_split(plan)?);
        }
        Ok(children)
    }

    /// Fit `parent`'s children and group its members by their nearest child, without changing
    /// anything.
    fn plan_split(&self, parent: ListId) -> ANNResult<SplitPlan<L::Id>> {
        let children = self.lists.fit(parent, &self.config.split().kmeans)?;
        let members = self.lists.assign_list(parent, &children)?;
        Ok(SplitPlan {
            parent,
            children,
            members,
        })
    }

    /// Open a list per child, move each member to its child, and retire the parent. If a child
    /// can't open or the members can't move, retire the children opened so far, so that the split
    /// changes nothing. If the lists report broken bookkeeping, return that error at once.
    fn commit_split(&mut self, plan: SplitPlan<L::Id>) -> ANNResult<Vec<ListId>> {
        let mut children = Vec::new();
        if let Err(err) = self.open_children(plan.children, plan.members, &mut children) {
            // Broken lists must be discarded, not cleaned up, and a failed cleanup would hide them.
            if let Some(ListError::Inconsistent(_)) = err.downcast_ref::<ListError<L::Id>>() {
                return Err(err);
            }
            // After any other error, nothing has moved, so the children are still empty.
            for &child in &children {
                self.retire_pair(child)?;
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
        members: Vec<Vec<L::Id>>,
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
    fn reassign(
        &mut self,
        children: &[ListId],
        neighbors: NonZeroUsize,
        parallelism: Parallelism,
    ) -> ANNResult<()> {
        let chosen = parallelism.try_map(children.len(), |i| {
            self.centroids
                .nearest_lists(children[i], neighbors.get(), |_| true)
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

        let plans = parallelism.try_map(candidates.len(), |i| self.plan_moves(&candidates[i]))?;
        let moves = Moves::try_new(plans.into_iter().flatten().collect())?;
        self.lists.reassign(&moves)?;
        Ok(())
    }
}
