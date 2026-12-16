/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{hash::Hash, mem::ManuallyDrop};

use crossbeam_utils::CachePadded;
use dashmap::{
    DashMap,
    mapref::entry::{self, OccupiedEntry},
};
use diskann::utils::IntoUsize;
use parking_lot::{RwLock, RwLockWriteGuard};
use thiserror::Error;

use crate::num::IdLimit;

const SHARD_SIZE: u32 = 1024;

type BackShard<I> = CachePadded<RwLock<Box<[Option<I>]>>>;

/// Bidirectional mapping between an external id `I` and a dense internal `u32` id.
#[derive(Debug)]
pub(crate) struct IdMap<I>
where
    I: Hash + Eq,
{
    // The external ID space for `I` is not guaranteed to be contiguous - use `DashMap`.
    forward: DashMap<I, u32>,

    // Since we know the internal IDs are contiguous from `[0..self.id_limit)`, we can
    // use a lighter-weight `backward` ID map than a full `DashMap`.
    backward: Vec<BackShard<I>>,

    // The maximum internal ID accepted.
    id_limit: IdLimit,
}

impl<I> IdMap<I>
where
    I: Hash + Eq,
{
    pub(crate) fn new(id_limit: IdLimit) -> Self {
        let backward = std::iter::repeat_with(|| {
            let shard = std::iter::repeat_with(|| None)
                .take(SHARD_SIZE.into_usize())
                .collect();
            CachePadded::new(RwLock::new(shard))
        })
        .take(id_limit.value().div_ceil(SHARD_SIZE).into_usize())
        .collect();

        Self {
            forward: DashMap::new(),
            backward,
            id_limit,
        }
    }

    /// Establish a mapping between `external` and `internal`.
    ///
    /// Returns an [`Insert`] that must be explicitly dismissed for the insertion to be
    /// completed with [`Insert::complete`]. Dropping an [`Insert`] will undo the mapping.
    ///
    /// # Errors
    ///
    /// Returns [`InsertError::OutOfBounds`] if `internal` is outside the table's `id_limit`.
    /// Returns [`InsertError::ExternalExists`] if `external` is already mapped.
    /// Returns [`InsertError::InternalExists`] if `internal` is already mapped.
    pub(crate) fn insert(&self, external: I, internal: u32) -> Result<Insert<'_, I>, InsertError>
    where
        I: Eq + Hash + Clone,
    {
        if internal >= self.id_limit.value() {
            return Err(InsertError::OutOfBounds);
        }

        let Shard { outer, inner } = self.shard(internal);

        // Take the forward entry first and hold it vacant until the reverse slot is
        // confirmed empty. This makes the pair-write atomic with respect to other
        // `insert` callers: another thread racing on the same `external` will block
        // on the dashmap shard, and another thread racing on the same `internal` will
        // block on the backward shard's write lock.
        let forward = match self.forward.entry(external.clone()) {
            entry::Entry::Occupied(_) => return Err(InsertError::ExternalExists),
            entry::Entry::Vacant(vacant) => vacant,
        };

        let mut shard = self.backward[outer].write();
        if shard[inner].is_some() {
            // Forward entry drops as vacant — no insertion happened.
            return Err(InsertError::InternalExists);
        }
        shard[inner] = Some(external.clone());
        forward.insert(internal);
        Ok(Insert::new(self, external))
    }

    /// Look up the external id for an internal id.
    pub(crate) fn to_external(&self, internal: u32) -> Option<I>
    where
        I: Clone,
    {
        if internal >= self.id_limit.value() {
            return None;
        }

        let Shard { outer, inner } = self.shard(internal);
        self.backward[outer].read()[inner].clone()
    }

    /// Validate that a mapping exists for `external` and return an [`Entry`] if successful.
    ///
    /// The [`Entry`] provides a means of error-free deferred deletion to enable coordinated
    /// deletion of slots among multiple stores.
    pub(crate) fn occupied_entry(&self, external: I) -> Option<Entry<'_, I>>
    where
        I: Eq + Hash,
    {
        match self.forward.entry(external) {
            entry::Entry::Vacant(_) => None,
            entry::Entry::Occupied(forward) => {
                let internal = *forward.get();
                let Shard { outer, inner } = self.shard(internal);
                let backward = self.backward[outer].write();
                assert!(
                    backward[inner].is_some(),
                    "id {} removed improperly",
                    internal
                );

                Some(Entry {
                    forward,
                    backward,
                    entry: inner,
                })
            }
        }
    }

    fn shard(&self, i: u32) -> Shard {
        let i = i.into_usize();
        let num_shards = self.backward.len();
        Shard {
            outer: i % num_shards,
            inner: i / num_shards,
        }
    }

    #[cfg(test)]
    fn id_limit(&self) -> IdLimit {
        self.id_limit
    }
}

struct Shard {
    outer: usize,
    inner: usize,
}

#[derive(Debug, Error)]
pub(crate) enum InsertError {
    #[error("internal id is out of bounds")]
    OutOfBounds,
    #[error("the external id is already mapped")]
    ExternalExists,
    #[error("the internal id is already mapped")]
    InternalExists,
}

diskann::convert_error!(InsertError);

//--------//
// Insert //
//--------//

pub(crate) struct Insert<'a, I>
where
    I: Hash + Eq,
{
    mapping: &'a IdMap<I>,
    external: ManuallyDrop<I>,
}

impl<'a, I> Insert<'a, I>
where
    I: Hash + Eq,
{
    fn new(mapping: &'a IdMap<I>, external: I) -> Self {
        Self {
            mapping,
            external: ManuallyDrop::new(external),
        }
    }

    /// Complete the insertion.
    pub(crate) fn complete(self) {
        let mut me = ManuallyDrop::new(self);
        unsafe { ManuallyDrop::drop(&mut me.external) }
    }
}

impl<I> Drop for Insert<'_, I>
where
    I: Hash + Eq,
{
    fn drop(&mut self) {
        if let Some(entry) = self
            .mapping
            .occupied_entry(unsafe { ManuallyDrop::take(&mut self.external) })
        {
            entry.delete()
        }
    }
}

//-------//
// Entry //
//-------//

/// A handle to a valid entry in a [`IdMap`].
///
/// This can be used to guarantee the presence of an entry prior to deletion to support
/// atomic deletes.
pub(crate) struct Entry<'a, I>
where
    I: Eq + Hash,
{
    forward: OccupiedEntry<'a, I, u32>,
    backward: RwLockWriteGuard<'a, Box<[Option<I>]>>,
    entry: usize,
}

impl<'a, I> Entry<'a, I>
where
    I: Eq + Hash,
{
    pub(crate) fn internal(&self) -> u32 {
        *self.forward.get()
    }

    pub(crate) fn delete(mut self) {
        self.forward.remove();
        self.backward[self.entry] = None;
    }

    #[cfg(test)]
    fn external(&self) -> &I {
        self.forward.key()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_reports_id_limit() {
        for id_limit in [
            0,
            1,
            SHARD_SIZE - 1,
            SHARD_SIZE,
            SHARD_SIZE + 1,
            3 * SHARD_SIZE,
        ]
        .map(IdLimit::new)
        {
            let map = IdMap::<u32>::new(id_limit);
            assert_eq!(map.id_limit(), id_limit);
        }
    }

    #[test]
    fn insert_round_trips() {
        let map = IdMap::<u32>::new(IdLimit::new(16));
        assert!(map.insert(100, 3).is_ok());

        assert_eq!(map.to_external(3), Some(100));
        {
            let entry = map.occupied_entry(100).unwrap();
            assert_eq!(entry.external(), &100);
            assert_eq!(entry.internal(), 3);
        }

        // Unmapped ids return nothing.
        assert_eq!(map.to_external(4), None);
        assert!(map.occupied_entry(101).is_none());
    }

    #[test]
    fn insert_rejects_out_of_bounds_internal() {
        let map = IdMap::<u32>::new(IdLimit::new(16));
        assert!(matches!(map.insert(0, 16), Err(InsertError::OutOfBounds)));
        assert!(matches!(
            map.insert(0, u32::MAX),
            Err(InsertError::OutOfBounds)
        ));

        // The largest in-bounds id is accepted.
        assert!(map.insert(0, 15).is_ok());
    }

    #[test]
    fn insert_rejects_duplicate_external_and_preserves_state() {
        let map = IdMap::<u32>::new(IdLimit::new(16));
        map.insert(7, 5).unwrap();

        assert!(matches!(map.insert(7, 6), Err(InsertError::ExternalExists)));

        // The failed insert must not have established any partial mapping.
        assert_eq!(map.occupied_entry(7).unwrap().internal(), 5);
        assert_eq!(map.to_external(6), None);
    }

    #[test]
    fn insert_rejects_duplicate_internal_and_preserves_state() {
        let map = IdMap::<u32>::new(IdLimit::new(16));
        map.insert(7, 5).unwrap();

        assert!(matches!(map.insert(8, 5), Err(InsertError::InternalExists)));

        // The failed insert must not have established any partial mapping.
        assert_eq!(map.occupied_entry(7).unwrap().internal(), 5);
        assert!(map.occupied_entry(8).is_none());
        assert_eq!(map.to_external(5), Some(7));
    }

    #[test]
    fn to_external_handles_bounds_and_empty_slots() {
        let map = IdMap::<u32>::new(IdLimit::new(16));
        // In-bounds but unmapped slot.
        assert_eq!(map.to_external(5), None);
        // Out-of-bounds slot.
        assert_eq!(map.to_external(16), None);
    }

    #[test]
    fn mappings_span_shard_boundaries() {
        let id_limit = IdLimit::new(3 * SHARD_SIZE);
        let map = IdMap::<u32>::new(id_limit);

        // Ids straddling every internal shard boundary.
        let ids: [u32; 6] = [
            0,
            SHARD_SIZE - 1,
            SHARD_SIZE,
            2 * SHARD_SIZE - 1,
            2 * SHARD_SIZE,
            id_limit.value() - 1,
        ];

        for (external, &internal) in ids.iter().enumerate() {
            map.insert(external as u32, internal).unwrap();
        }

        for (external, &internal) in ids.iter().enumerate() {
            assert_eq!(map.to_external(internal), Some(external as u32));

            let entry = map.occupied_entry(external as u32).unwrap();
            assert_eq!(entry.external(), &(external as u32));
            assert_eq!(entry.internal(), internal);
        }
    }

    #[test]
    fn strings_work() {
        let map = IdMap::<String>::new(IdLimit::new(16));
        map.insert("alpha".to_string(), 1).unwrap();

        // Borrowed `&str` lookups against `String` keys.
        assert_eq!(
            map.occupied_entry("alpha".to_string()).unwrap().internal(),
            1
        );
        assert!(map.occupied_entry("beta".to_string()).is_none());
    }

    #[test]
    fn occupied_entry_exposes_mapping() {
        let map = IdMap::<u32>::new(IdLimit::new(16));
        map.insert(42, 9).unwrap();

        let entry = map.occupied_entry(42).expect("entry should exist");
        assert_eq!(entry.internal(), 9);
        assert_eq!(*entry.external(), 42);
    }

    #[test]
    fn occupied_entry_absent_for_unmapped() {
        let map = IdMap::<u32>::new(IdLimit::new(16));
        assert!(map.occupied_entry(42).is_none());
    }

    #[test]
    fn entry_delete_clears_both_directions() {
        let map = IdMap::<u32>::new(IdLimit::new(16));
        map.insert(42, 9).unwrap();

        // Just creating and dropping an `occupied_entry` does not clear it.
        {
            assert_eq!(map.occupied_entry(42).unwrap().internal(), 9);
            assert_eq!(map.to_external(9), Some(42));
        }

        map.occupied_entry(42).expect("entry should exist").delete();

        assert!(map.occupied_entry(42).is_none());
        assert_eq!(map.to_external(9), None);

        // The freed external and internal ids can be reused.
        assert!(map.insert(42, 9).is_ok());
    }
}
