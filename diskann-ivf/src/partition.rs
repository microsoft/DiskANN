/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Membership of routed points in live posting lists.

use std::collections::{hash_map::Entry, HashMap, HashSet, TryReserveError};

use diskann::{error::IntoANNResult, ANNError};
use thiserror::Error;

use crate::{
    store::{Placement, Relocation, VectorStore},
    ListId, PointId,
};

/// Errors from mutating posting-list membership. Store failures retain their original cause.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PartitionError {
    #[error("{0:?} is already live")]
    ListAlreadyExists(ListId),
    #[error("unknown list {0:?}")]
    UnknownList(ListId),
    #[error("cannot retire nonempty {list:?} ({members} members)")]
    ListNotEmpty { list: ListId, members: usize },
    #[error("expected one destination per point: {ids} IDs, {destinations} destinations")]
    DestinationCountMismatch { ids: usize, destinations: usize },
    #[error("{0:?} is already present in the partition")]
    PointAlreadyPresent(PointId),
    #[error("duplicate insert for {0:?} within the same batch")]
    DuplicateInsert(PointId),
    #[error("repeated reassignment for {0:?}")]
    RepeatedReassignment(PointId),
    #[error("unknown point {0:?}")]
    UnknownPoint(PointId),
    #[error("could not reserve space for partition membership")]
    Reserve(#[from] TryReserveError),
    #[error("{0}")]
    Store(#[from] ANNError),
    /// Internal bookkeeping is broken. This is a bug, not bad input. The store may already
    /// reflect the call, so discard the partition.
    #[error("partition bookkeeping is inconsistent for {0:?}")]
    Inconsistent(PointId),
}

impl From<PartitionError> for ANNError {
    #[track_caller]
    fn from(error: PartitionError) -> Self {
        match error {
            // Forward the converted store error without wrapping it again.
            PartitionError::Store(source) => source,
            other => Self::new(other),
        }
    }
}

#[derive(Debug, Default)]
struct PostingList {
    ids: Vec<PointId>,
}

#[derive(Debug, Clone, Copy)]
struct Location {
    list: ListId,
    slot: usize,
}

impl Location {
    const fn new(list: ListId, slot: usize) -> Self {
        Self { list, slot }
    }

    const fn list(&self) -> ListId {
        self.list
    }

    const fn slot(&self) -> usize {
        self.slot
    }
}

/// Owns the live lists, their reverse lookup, and the store holding their vectors.
///
/// Every live point's location names its exact list entry. Mutations validate and reserve
/// membership changes before calling the store; they publish them only after the store succeeds.
#[derive(Debug)]
pub struct Partition<P> {
    lists: HashMap<ListId, PostingList>,
    locations: HashMap<PointId, Location>,
    vectors: P,
}

impl<P: VectorStore> Partition<P> {
    /// Begin with no lists. The supplied store must contain no points or lists.
    pub fn new(empty_store: P) -> Self {
        Self {
            lists: HashMap::new(),
            locations: HashMap::new(),
            vectors: empty_store,
        }
    }

    /// Open an empty list for an ID supplied by the index.
    ///
    /// # Errors
    /// Returns an error if the list already exists or could not be created.
    pub fn create_list(&mut self, list: ListId) -> Result<(), PartitionError> {
        if self.lists.contains_key(&list) {
            return Err(PartitionError::ListAlreadyExists(list));
        }

        self.lists.try_reserve(1)?;
        self.vectors.create_list(list).into_ann_result()?;

        self.lists.insert(list, PostingList::default());
        Ok(())
    }

    /// Retire the list without deciding whether its ID may be reused.
    ///
    /// # Errors
    /// An unknown or nonempty list, or a store error, leaves the list state unchanged.
    pub fn retire_empty_list(&mut self, list: ListId) -> Result<(), PartitionError> {
        let entry = match self.lists.entry(list) {
            Entry::Occupied(entry) => entry,
            Entry::Vacant(_) => return Err(PartitionError::UnknownList(list)),
        };

        let members = entry.get().ids.len();

        if members != 0 {
            return Err(PartitionError::ListNotEmpty { list, members });
        }

        self.vectors.retire_empty_list(list).into_ann_result()?;

        entry.remove();
        Ok(())
    }

    /// `None` means the list is not live. Member order is not stable across mutations.
    pub fn members(&self, list: ListId) -> Option<&[PointId]> {
        self.lists.get(&list).map(|list| list.ids.as_slice())
    }

    pub fn list_of(&self, id: PointId) -> Option<ListId> {
        self.locations.get(&id).map(Location::list)
    }

    pub fn contains(&self, list: ListId, id: PointId) -> bool {
        self.list_of(id) == Some(list)
    }

    pub fn store(&self) -> &P {
        &self.vectors
    }

    /// Insert one point per destination in input order. The store validates the opaque rows.
    ///
    /// # Errors
    /// Rejects inconsistent lengths, duplicate or already-live point IDs, unknown destinations,
    /// and store errors without publishing any member of this call.
    pub fn insert_routed(
        &mut self,
        ids: &[PointId],
        vectors: P::Vectors<'_>,
        destinations: &[ListId],
    ) -> Result<(), PartitionError> {
        if ids.len() != destinations.len() {
            return Err(PartitionError::DestinationCountMismatch {
                ids: ids.len(),
                destinations: destinations.len(),
            });
        }

        let mut seen = HashSet::with_capacity(ids.len());
        let mut placements = Vec::with_capacity(ids.len());

        for (&id, &list) in ids.iter().zip(destinations) {
            if self.locations.contains_key(&id) {
                return Err(PartitionError::PointAlreadyPresent(id));
            }
            if !seen.insert(id) {
                return Err(PartitionError::DuplicateInsert(id));
            }
            placements.push(Placement::new(id, list));
        }

        self.reserve_destinations(destinations.iter().copied())?;
        self.locations.try_reserve(ids.len())?;

        // Even when ids is empty, the store must check that the batch has zero rows.
        self.vectors
            .insert(&placements, vectors)
            .into_ann_result()?;

        for placement in placements {
            let id = placement.id();
            let loc = self.append(id, placement.list())?;
            self.locations.insert(id, loc);
        }
        Ok(())
    }

    /// Apply one destination per point; unchanged placements do not reach the store.
    ///
    /// # Errors
    /// Rejects repeated or missing point IDs, unknown destinations, and store errors.
    /// No memberships change on error.
    pub fn reassign(&mut self, moves: &[(PointId, ListId)]) -> Result<(), PartitionError> {
        let mut seen = HashSet::with_capacity(moves.len());
        let mut changes = Vec::with_capacity(moves.len());

        for &(id, to) in moves {
            if !seen.insert(id) {
                return Err(PartitionError::RepeatedReassignment(id));
            }
            let from = self.list_of(id).ok_or(PartitionError::UnknownPoint(id))?;
            if from != to {
                changes.push(Relocation::new(id, from, to));
            }
        }

        if changes.is_empty() {
            return Ok(());
        }

        self.reserve_destinations(changes.iter().map(Relocation::destination))?;
        self.vectors.relocate(&changes).into_ann_result()?;

        for change in changes {
            let id = change.id();
            self.unlink(id)?;
            let loc = self.append(id, change.destination())?;
            // `unlink` confirmed `id` is present, so this overwrites without allocating.
            self.locations.insert(id, loc);
        }

        Ok(())
    }

    /// Delete a set of live points, returning the distinct source lists. A repeated ID within
    /// a single delete set denotes the same removal; it is not removed or counted twice.
    ///
    /// # Errors
    /// Rejects missing points (including points deleted in a prior call) and store errors,
    /// leaving all memberships unchanged.
    pub fn delete_batch(&mut self, ids: &[PointId]) -> Result<Vec<ListId>, PartitionError> {
        let mut seen = HashSet::with_capacity(ids.len());
        let mut placements = Vec::with_capacity(ids.len());
        let mut touched = Vec::new();
        let mut seen_lists = HashSet::new();
        for &id in ids {
            if seen.insert(id) {
                let list = self.list_of(id).ok_or(PartitionError::UnknownPoint(id))?;
                placements.push(Placement::new(id, list));
                if seen_lists.insert(list) {
                    touched.push(list);
                }
            }
        }
        if !placements.is_empty() {
            self.vectors.remove(&placements).into_ann_result()?;

            for placement in placements {
                let id = placement.id();
                self.unlink(id)?;
                self.locations.remove(&id);
            }
        }
        Ok(touched)
    }

    /// Reserve for all arrivals, even if a list will also lose points in this batch.
    fn reserve_destinations(
        &mut self,
        lists: impl Iterator<Item = ListId>,
    ) -> Result<(), PartitionError> {
        let mut counts = HashMap::<ListId, usize>::new();
        for list in lists {
            *counts.entry(list).or_default() += 1;
        }
        for (list, count) in counts {
            self.lists
                .get_mut(&list)
                .ok_or(PartitionError::UnknownList(list))?
                .ids
                .try_reserve(count)?;
        }
        Ok(())
    }

    fn append(&mut self, id: PointId, list: ListId) -> Result<Location, PartitionError> {
        let ids = &mut self
            .lists
            .get_mut(&list)
            .ok_or(PartitionError::Inconsistent(id))?
            .ids;
        let slot = ids.len();
        ids.push(id);
        Ok(Location::new(list, slot))
    }

    /// Resolve the slot at commit time: an earlier removal in this batch may have moved it.
    fn unlink(&mut self, id: PointId) -> Result<(), PartitionError> {
        let location = *self
            .locations
            .get(&id)
            .ok_or(PartitionError::Inconsistent(id))?;

        let slot = location.slot();
        let ids = &mut self
            .lists
            .get_mut(&location.list())
            .ok_or(PartitionError::Inconsistent(id))?
            .ids;

        if ids.get(slot) != Some(&id) {
            return Err(PartitionError::Inconsistent(id));
        }

        ids.swap_remove(slot);

        if let Some(&displaced) = ids.get(slot) {
            *self
                .locations
                .get_mut(&displaced)
                .ok_or(PartitionError::Inconsistent(displaced))? = location;
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests;
