/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Deletes: remove points, then merge the lists that they leave underfull into their neighbors.

use diskann::{error::IntoANNResult, ANNResult};

use super::{BatchError, Candidates, IvfIndex};
use crate::{
    centroids::CentroidRouter,
    lists::{AssignList, Moves},
    ListId, Parallelism, PointId,
};

/// A merge planned from a list's rows: every member moves to its nearest surviving neighbor.
struct MergePlan {
    list: ListId,
    moves: Moves,
}

impl<L, C> IvfIndex<L, C>
where
    L: AssignList + Sync,
    C: CentroidRouter + Sync,
{
    /// Delete `ids`. Then merge each list that the batch left below the merge threshold into
    /// its nearest surviving neighbors; a list with no eligible neighbor stays. `parallelism`
    /// chooses where the merges are planned.
    ///
    /// # Errors
    /// [`BatchError::Rejected`] if a point is missing; see
    /// [`PostingLists::delete`](crate::lists::PostingLists::delete). [`BatchError::Unfinished`] if
    /// a merge fails after the points are deleted, and [`BatchError::Broken`] if the posting lists
    /// report broken bookkeeping.
    pub fn delete_batch(
        &mut self,
        ids: &[PointId],
        parallelism: Parallelism,
    ) -> Result<(), BatchError> {
        let touched = self.lists.delete(ids).map_err(BatchError::rejected)?;

        let threshold = self.config.merge().threshold.get();
        let underfull = self.select_lists(touched, |len| len < threshold);
        parallelism
            .try_map(&underfull, |&list| self.plan_merge(list, &underfull))
            .and_then(|plans| {
                plans
                    .into_iter()
                    .flatten()
                    .try_for_each(|plan| self.commit_merge(plan))
            })
            .map_err(BatchError::unfinished)
    }

    /// `None` if `list` has no neighbor outside `underfull`, so it stays.
    fn plan_merge(&self, list: ListId, underfull: &[ListId]) -> ANNResult<Option<MergePlan>> {
        let count = self.config.merge().neighbors.get();
        let neighbors = self
            .centroids
            .nearest_lists(list, count, |id| !underfull.contains(&id))
            .into_ann_result()?;
        if neighbors.is_empty() {
            return Ok(None);
        }

        let moves = Moves::try_new(self.plan_moves(&Candidates {
            list,
            destinations: neighbors,
        })?)?;

        Ok(Some(MergePlan { list, moves }))
    }

    /// Move every member to its neighbor, then retire the list.
    fn commit_merge(&mut self, plan: MergePlan) -> ANNResult<()> {
        self.lists.reassign(&plan.moves)?;
        self.retire_pair(plan.list)
    }
}
