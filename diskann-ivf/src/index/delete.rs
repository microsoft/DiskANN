/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Deletes: remove points, then merge the lists that they leave underfull into their neighbors.

use diskann::{error::IntoANNResult, ANNResult};

use super::{Candidates, IvfIndex};
use crate::{centroids::CentroidRouter, store::VectorStore, ListId, Parallelism, PointId};

/// A merge planned from a list's rows: every member moves to its nearest surviving neighbor.
struct MergePlan {
    list: ListId,
    moves: Vec<(PointId, ListId)>,
}

impl<P, C> IvfIndex<P, C>
where
    P: VectorStore + Sync,
    C: CentroidRouter + Sync,
{
    /// Delete `ids`. Then merge each list that the batch left below the merge threshold into
    /// its nearest surviving neighbors; a list with no eligible neighbor stays. `parallelism`
    /// chooses where the merges are planned.
    ///
    /// # Errors
    /// Missing points change nothing; see
    /// [`Partition::delete_batch`](crate::partition::Partition::delete_batch). Otherwise the
    /// steps before the one that failed stay applied.
    pub fn delete_batch(&mut self, ids: &[PointId], parallelism: Parallelism) -> ANNResult<()> {
        let touched = self.partition.delete_batch(ids)?;

        let threshold = self.config.merge().threshold.get();
        let underfull = self.select_lists(&touched, |len| len < threshold);
        let plans = parallelism.try_map(&underfull, |&list| self.plan_merge(list, &underfull))?;

        for plan in plans.into_iter().flatten() {
            self.commit_merge(plan)?;
        }
        Ok(())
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

        let moves = self.plan_moves(&Candidates {
            list,
            destinations: neighbors,
        })?;
        Ok(Some(MergePlan { list, moves }))
    }

    /// Move every member to its neighbor, then retire the list.
    fn commit_merge(&mut self, plan: MergePlan) -> ANNResult<()> {
        self.partition.reassign(&plan.moves)?;
        self.retire_pair(plan.list)
    }
}
