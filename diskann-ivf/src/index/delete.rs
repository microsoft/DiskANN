/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Deletes: remove points, then merge the lists that they leave underfull into their neighbors.

use diskann::ANNResult;

use super::{BatchError, Candidates, IVFIndex, InvalidBatch};
use crate::{
    centroids::Router,
    lists::{AssignList, Moves},
    ListId, Parallelism,
};

/// A merge planned from a list's rows: every member moves to its nearest surviving neighbor.
struct MergePlan<I> {
    /// The list to merge away.
    list: ListId,
    /// Where each of its members goes.
    moves: Moves<I>,
}

impl<L, C> IVFIndex<L, C>
where
    L: AssignList + Sync,
    C: Router + Sync,
{
    /// Delete the points `ids`; a repeated ID is deleted once. Then merge away each list that
    /// the batch left below the merge threshold: find the
    /// [`MergeConfig::neighbors`](crate::config::MergeConfig::neighbors) lists nearest to it
    /// that the batch did not leave below the threshold, move each member to the nearest of
    /// them, and retire the list. A list with no such neighbor stays.
    ///
    /// # Errors
    ///
    /// Returns [`BatchError::Rejected`], and changes nothing, if a point is not live or the points
    /// cannot be deleted. Returns [`BatchError::Unfinished`] if the points are deleted, but a merge
    /// then fails. The failing list keeps its members, and earlier merges stay.
    pub fn delete_batch(
        &mut self,
        ids: &[L::Id],
        parallelism: Parallelism,
    ) -> Result<(), BatchError> {
        if let Some(&id) = ids.iter().find(|&&id| self.lists.list_of(id).is_none()) {
            return Err(InvalidBatch::UnknownPoint(id).into());
        }
        let touched = self.lists.delete(ids).map_err(BatchError::Rejected)?;

        let threshold = self.config.merge().threshold.get();
        let underfull = self.select_lists(touched, |len| len < threshold);

        parallelism
            .try_map(underfull.len(), |i| {
                self.plan_merge(underfull[i], &underfull)
            })
            .and_then(|plans| {
                plans.into_iter().flatten().try_for_each(|plan| {
                    self.lists.reassign(&plan.moves)?;
                    self.retire_pair(plan.list)
                })
            })
            .map_err(BatchError::Unfinished)
    }

    /// Plan to move each member of `list` to the nearest of the `merge.neighbors` lists nearest
    /// to `list` outside `underfull`, or return `None` if there are none.
    ///
    /// # Panics
    ///
    /// Panics if `list` is not live.
    fn plan_merge(
        &self,
        list: ListId,
        underfull: &[ListId],
    ) -> ANNResult<Option<MergePlan<L::Id>>> {
        let count = self.config.merge().neighbors.get();

        let neighbors = self
            .centroids
            .nearest_lists(list, count, |id| !underfull.contains(&id))?;

        if neighbors.is_empty() {
            return Ok(None);
        }

        let moves = Moves::new(self.plan_moves(&Candidates {
            list,
            destinations: neighbors,
        })?);

        Ok(Some(MergePlan { list, moves }))
    }
}
