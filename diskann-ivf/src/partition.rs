/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Membership of routed points in live posting lists.

use std::collections::{hash_map::Entry, HashMap, HashSet, TryReserveError};

use diskann::ANNError;
use diskann_utils::views::rowmajor::{self, Matrix};
use thiserror::Error;

use crate::{
    clustering::{Centers, KMeans},
    store::{Members, Placement, Relocation, VectorStore},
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
    #[error("expected one row per point: {ids} IDs, {rows} rows")]
    RowCountMismatch { ids: usize, rows: usize },
    #[error("expected rows of {expected} elements but found {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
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
    /// The store rejected an entry. The first `applied` entries of the call stay published;
    /// list operations report 0.
    #[error("store failed after {applied} entries took effect")]
    Store { applied: usize, source: ANNError },
    /// The store's nearest centers do not match the list's members and the centers. This is a
    /// bug in the store.
    #[error("the store's nearest centers do not match the members of {0:?}")]
    NearestMismatch(ListId),
    /// Internal bookkeeping is broken. This is a bug, not bad input. The store may already
    /// reflect the call, so discard the partition.
    #[error("partition bookkeeping is inconsistent for {0:?}")]
    Inconsistent(PointId),
}

impl PartitionError {
    /// Wraps a store failure after the first `applied` entries of a call took effect.
    fn store<E: Into<ANNError>>(applied: usize) -> impl FnOnce(E) -> Self {
        move |source| Self::Store {
            applied,
            source: source.into(),
        }
    }
}

impl From<PartitionError> for ANNError {
    #[track_caller]
    fn from(error: PartitionError) -> Self {
        match error {
            // Forward the converted store error without wrapping it again. Callers that need
            // `applied` read it before converting.
            PartitionError::Store { source, .. } => source,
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
/// Every live point's location names its exact list entry. A batch mutation validates and
/// reserves for the whole batch before its first store call, then applies one point at a time,
/// publishing each membership change only after the store accepts it.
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

        self.vectors
            .create_list(list)
            .map_err(PartitionError::store(0))?;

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

        self.vectors
            .retire_empty_list(list)
            .map_err(PartitionError::store(0))?;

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

    /// Fit `kmeans` to the rows of `list`, taken in member order.
    ///
    /// # Errors
    /// An unknown list, or a store failure, which [`PartitionError::Store`] reports with
    /// `applied: 0`. A list with fewer members than `kmeans.k()` cannot be fitted.
    pub fn fit_centers(&self, list: ListId, kmeans: &KMeans) -> Result<Centers, PartitionError> {
        self.vectors
            .fit_centers(self.members_of(list)?, kmeans)
            .map_err(PartitionError::store(0))
    }

    /// The members of `list`, grouped by their nearest center: group `i` holds the members
    /// nearest center `i`, in member order. Of equally near centers, the first wins.
    ///
    /// # Errors
    /// An unknown list, a store failure, which [`PartitionError::Store`] reports with
    /// `applied: 0`, or a store answer that does not match the members and centers.
    pub fn group_by_nearest(
        &self,
        list: ListId,
        centers: &Centers,
    ) -> Result<Vec<Vec<PointId>>, PartitionError> {
        let members = self.members_of(list)?;
        let nearest = self
            .vectors
            .nearest_centers(members, centers)
            .map_err(PartitionError::store(0))?;
        if nearest.len() != members.ids().len() {
            return Err(PartitionError::NearestMismatch(list));
        }

        let mut groups = vec![Vec::new(); centers.rows().len()];
        for (&id, center) in members.ids().iter().zip(nearest) {
            groups
                .get_mut(center)
                .ok_or(PartitionError::NearestMismatch(list))?
                .push(id);
        }
        Ok(groups)
    }

    /// Insert row `i` of `rows` as `ids[i]` into `destinations[i]`, in input order.
    ///
    /// # Errors
    /// Inconsistent lengths or row widths, duplicate or already-live point IDs, and unknown
    /// destinations publish nothing. If the store rejects a row, the earlier rows stay published
    /// and [`PartitionError::Store`] reports how many.
    pub fn insert_routed(
        &mut self,
        ids: &[PointId],
        rows: rowmajor::Ref<'_, P::Element>,
        destinations: &[ListId],
    ) -> Result<(), PartitionError> {
        if ids.len() != destinations.len() {
            return Err(PartitionError::DestinationCountMismatch {
                ids: ids.len(),
                destinations: destinations.len(),
            });
        }
        if rows.nrows() != ids.len() {
            return Err(PartitionError::RowCountMismatch {
                ids: ids.len(),
                rows: rows.nrows(),
            });
        }
        let dim = self.vectors.logical_dim().get();
        if rows.ncols() != dim {
            return Err(PartitionError::DimensionMismatch {
                expected: dim,
                actual: rows.ncols(),
            });
        }

        let mut seen = HashSet::with_capacity(ids.len());
        for &id in ids {
            if self.locations.contains_key(&id) {
                return Err(PartitionError::PointAlreadyPresent(id));
            }
            if !seen.insert(id) {
                return Err(PartitionError::DuplicateInsert(id));
            }
        }

        self.reserve_destinations(destinations.iter().copied())?;
        self.locations.try_reserve(ids.len())?;

        for (applied, ((&id, &list), row)) in
            ids.iter().zip(destinations).zip(rows.rows()).enumerate()
        {
            self.vectors
                .insert(Placement::new(id, list), row)
                .map_err(PartitionError::store(applied))?;

            let loc = self.append(id, list)?;
            self.locations.insert(id, loc);
        }
        Ok(())
    }

    /// Apply one destination per point; unchanged placements do not reach the store.
    ///
    /// # Errors
    /// Repeated or missing point IDs and unknown destinations change nothing. If the store
    /// rejects a move, the earlier moves stay published and [`PartitionError::Store`] reports
    /// how many entries took effect.
    pub fn reassign(&mut self, moves: &[(PointId, ListId)]) -> Result<(), PartitionError> {
        let mut seen = HashSet::with_capacity(moves.len());
        let mut arrivals = Vec::new();

        for &(id, to) in moves {
            if !seen.insert(id) {
                return Err(PartitionError::RepeatedReassignment(id));
            }

            let from = self.list_of(id).ok_or(PartitionError::UnknownPoint(id))?;

            if from != to {
                arrivals.push(to);
            }
        }

        self.reserve_destinations(arrivals.into_iter())?;

        for (applied, &(id, to)) in moves.iter().enumerate() {
            let from = self.list_of(id).ok_or(PartitionError::Inconsistent(id))?;
            if from == to {
                continue;
            }
            self.vectors
                .relocate(Relocation::new(id, from, to))
                .map_err(PartitionError::store(applied))?;

            self.unlink(id)?;
            let loc = self.append(id, to)?;
            // `unlink` confirmed `id` is present, so this overwrites without allocating.
            self.locations.insert(id, loc);
        }

        Ok(())
    }

    /// Delete a set of live points, returning the distinct source lists. A repeated ID within
    /// a single delete set denotes the same removal; it is not removed or counted twice.
    ///
    /// # Errors
    /// Missing points (including points deleted in a prior call) change nothing. If the store
    /// rejects a removal, the earlier entries stay deleted and [`PartitionError::Store`] reports
    /// how many took effect.
    pub fn delete_batch(&mut self, ids: &[PointId]) -> Result<Vec<ListId>, PartitionError> {
        let mut touched = Vec::new();
        let mut seen_lists = HashSet::new();
        for &id in ids {
            let list = self.list_of(id).ok_or(PartitionError::UnknownPoint(id))?;
            if seen_lists.insert(list) {
                touched.push(list);
            }
        }

        for (applied, &id) in ids.iter().enumerate() {
            // A repeated ID was already removed by its first occurrence.
            let Some(list) = self.list_of(id) else {
                continue;
            };
            self.vectors
                .remove(Placement::new(id, list))
                .map_err(PartitionError::store(applied))?;

            self.unlink(id)?;
            self.locations.remove(&id);
        }
        Ok(touched)
    }

    fn members_of(&self, list: ListId) -> Result<Members<'_>, PartitionError> {
        self.members(list)
            .map(|ids| Members::new(list, ids))
            .ok_or(PartitionError::UnknownList(list))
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
mod tests {
    use std::num::NonZeroUsize;

    use super::*;
    use crate::store::{FlatStore, Plain};

    #[test]
    fn broken_bookkeeping_is_reported_instead_of_panicking() -> Result<(), PartitionError> {
        let list = ListId::new(0);
        let id = PointId::new(42);
        let mut p = Partition::new(FlatStore::new(Plain::<f32>::new(NonZeroUsize::MIN)));
        p.create_list(list)?;
        p.insert_routed(&[id], rowmajor::Ref::column_vector(&[1.0]), &[list])?;

        // Point the reverse lookup past the end of the posting list.
        p.locations.insert(id, Location::new(list, 99));
        assert!(matches!(
            p.delete_batch(&[id]),
            Err(PartitionError::Inconsistent(bad)) if bad == id
        ));
        Ok(())
    }
}
