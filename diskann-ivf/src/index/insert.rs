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

use super::{Candidates, IvfIndex};
use crate::{
    centroids::{Assign, CentroidRouter},
    clustering::Centers,
    store::VectorStore,
    ListId, Parallelism, PointId,
};

/// A split planned from a parent's rows: one child per center, and the members nearest each.
struct SplitPlan {
    parent: ListId,
    children: Centers,
    /// Group `i` holds the members nearest child `i`.
    members: Vec<Vec<PointId>>,
}

impl<P, C> IvfIndex<P, C>
where
    P: VectorStore + Sync,
    C: CentroidRouter + Sync,
{
    /// Insert row `i` of `rows` as `ids[i]`, routed to its nearest list. Then split each list
    /// that the batch filled to the split threshold, and let points move between every new list
    /// and its neighbors. `parallelism` chooses where that maintenance is planned.
    ///
    /// # Errors
    /// An invalid batch changes nothing; see
    /// [`Partition::insert_routed`](crate::partition::Partition::insert_routed). Otherwise the
    /// steps before the one that failed stay applied.
    pub fn insert_batch(
        &mut self,
        ids: &[PointId],
        rows: rowmajor::Ref<'_, P::Element>,
        parallelism: Parallelism,
    ) -> ANNResult<()>
    where
        C: Assign<P::Element>,
    {
        let destinations = self.centroids.assign(rows).into_ann_result()?;
        self.partition.insert_routed(ids, rows, &destinations)?;

        let parents = self.select_lists(&destinations, |len| {
            len >= self.config.split().threshold.get()
        });
        let children = self.split(&parents, parallelism)?;
        match self.config.split().reassign_neighbors {
            Some(neighbors) => self.reassign_around(&children, neighbors, parallelism),
            None => Ok(()),
        }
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
            .partition
            .fit_centers(parent, &self.config.split().kmeans)?;
        let members = self.partition.group_by_nearest(parent, &children)?;
        Ok(SplitPlan {
            parent,
            children,
            members,
        })
    }

    /// Open a list per child, move each member to its child, and retire the parent.
    fn commit_split(&mut self, plan: SplitPlan) -> ANNResult<Vec<ListId>> {
        let mut children = Vec::new();
        let mut moves = Vec::new();
        for (center, members) in plan.children.rows().zip(plan.members) {
            let child = self.open_pair(center)?;
            moves.extend(members.into_iter().map(|id| (id, child)));
            children.push(child);
        }

        self.partition.reassign(&moves)?;
        self.retire_pair(plan.parent)?;
        Ok(children)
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

        let moves = parallelism.try_map(&candidates, |candidates| self.plan_moves(candidates))?;
        self.partition.reassign(&moves.concat())?;
        Ok(())
    }
}
