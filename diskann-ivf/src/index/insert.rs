/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Inserts: route new rows, split the lists that they fill, and reassign points around the new
//! lists.

use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    num::NonZeroUsize,
};

use diskann::ANNResult;
use diskann_utils::views::rowmajor::{self, Matrix};

use super::{BatchError, Candidates, IVFIndex, InvalidBatch};
use crate::{
    centroids::{Assign, Router},
    clustering::{Centers, DimensionMismatch},
    lists::{AssignList, Fit, Moves, MovesTo, RoutedBatch},
    ListId, Parallelism,
};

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
    /// Returns [`BatchError::Rejected`], and changes nothing, if:
    ///
    /// * `rows` does not hold one row per ID, or is not as wide as the index's rows.
    /// * An ID repeats or is already live.
    /// * The rows cannot be routed or stored, for example because memory runs out.
    ///
    /// Returns [`BatchError::Unfinished`] if the points are inserted, but a split or reassignment
    /// then fails. Rows that are not finite, or are too large to measure distances to, are
    /// accepted, but a list that holds one fails to split; see
    /// [`KMeans::fit`](crate::KMeans::fit).
    pub fn insert_batch(
        &mut self,
        ids: &[L::Id],
        rows: rowmajor::Ref<'_, L::Element>,
        parallelism: Parallelism,
    ) -> Result<(), BatchError>
    where
        C: Assign<L::Element>,
    {
        if rows.nrows() != ids.len() {
            return Err(InvalidBatch::<L::Id>::RowCountMismatch {
                ids: ids.len(),
                rows: rows.nrows(),
            }
            .into());
        }
        DimensionMismatch::check(self.lists.dim().get(), rows.ncols())
            .map_err(InvalidBatch::<L::Id>::from)?;

        let mut seen = HashSet::with_capacity(ids.len());

        for &id in ids {
            if !seen.insert(id) {
                return Err(InvalidBatch::RepeatedPoint(id).into());
            }
            if self.lists.list_of(id).is_some() {
                return Err(InvalidBatch::AlreadyLive(id).into());
            }
        }

        let destinations = self
            .centroids
            .assign(rows, parallelism)
            .map_err(BatchError::Rejected)?;

        let batch = RoutedBatch::new(ids, rows, &destinations);
        self.lists.insert(&batch).map_err(BatchError::Rejected)?;

        let touched = batch.arrivals_by_list().map(|(list, _)| list);

        let threshold = self.config.split().threshold.get();
        let parents = self.select_lists(touched, |len| len >= threshold);

        self.split(&parents, parallelism)
            .and_then(|children| match self.config.split().reassign_neighbors {
                Some(neighbors) => self.reassign(&children, neighbors, parallelism),
                None => Ok(()),
            })
            .map_err(BatchError::Unfinished)
    }

    /// Split each of `parents`, in order, and return the new lists: fit its children, move each of
    /// its members to the nearest child, and retire it.
    ///
    /// # Errors
    ///
    /// Returns an error if a split cannot be planned, a child cannot open, or the members cannot
    /// move. The failing parent keeps its members, and earlier splits stay.
    ///
    /// # Panics
    ///
    /// Panics if a parent is not live or repeats.
    fn split(&mut self, parents: &[ListId], parallelism: Parallelism) -> ANNResult<Vec<ListId>> {
        let plans = parallelism.try_map(parents.len(), |i| -> ANNResult<_> {
            let centers = self.lists.fit(parents[i], &self.config.split().kmeans)?;
            let members = self.lists.assign_list(parents[i], &centers)?;

            Ok((centers, members))
        })?;

        let mut children = Vec::new();

        for (&parent, (centers, members)) in parents.iter().zip(plans) {
            let mut opened = Vec::new();

            if let Err(err) = self.open_children(centers, members, &mut opened) {
                // Nothing has moved, so the children are still empty.
                for child in opened {
                    self.retire_pair(child)?;
                }

                return Err(err);
            }

            self.retire_pair(parent)?;
            children.extend(opened);
        }

        Ok(children)
    }

    /// Open a list per center, recording each in `children`, and move each group of members to
    /// its list.
    ///
    /// # Errors
    ///
    /// Returns an error if a list cannot open or the members cannot move. No member has moved, and
    /// `children` holds the lists opened so far, for the caller to retire.
    ///
    /// # Preconditions
    ///
    /// `members` must hold one group per center. This is not checked.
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
        self.lists.reassign(&Moves::new(moves))
    }

    /// Let points move between each new child and its `neighbors` nearest lists: a child's
    /// members may move to the lists it chose, and a chosen list's members may move to the
    /// children that chose it.
    ///
    /// # Errors
    ///
    /// Returns an error if the moves cannot be planned or applied. No point has moved.
    ///
    /// # Panics
    ///
    /// Panics if a child is not live.
    fn reassign(
        &mut self,
        children: &[ListId],
        neighbors: NonZeroUsize,
        parallelism: Parallelism,
    ) -> ANNResult<()> {
        let chosen = parallelism.try_map(children.len(), |i| {
            self.centroids
                .nearest_lists(children[i], neighbors.get(), |_| true)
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
        let moves = Moves::new(plans.into_iter().flatten().collect());
        self.lists.reassign(&moves)
    }
}
