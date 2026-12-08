/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Slot ownership for [`super::FlatStore`]: which point owns which slot, and where each slot's
//! units live. Rows arrive already encoded, so this module never sees a row format.

use std::{
    cmp::Ordering,
    collections::{HashMap, TryReserveError},
    ops::Range,
};

use super::FlatStoreError;
use crate::PointId;

/// Fixed-width rows addressed by slot number. Slot `s` occupies `units[s * width..(s + 1) * width]`.
///
/// The slot count is stored rather than derived from `units`, so zero-width rows need no special
/// case.
#[derive(Debug)]
#[cfg_attr(test, derive(Clone, PartialEq))]
struct SlotRows<U> {
    units: Vec<U>,
    width: usize,
    len: usize,
}

impl<U: Copy> SlotRows<U> {
    fn new(width: usize) -> Self {
        Self {
            units: Vec::new(),
            width,
            len: 0,
        }
    }

    fn get(&self, slot: usize) -> Option<&[U]> {
        if slot >= self.len {
            return None;
        }
        self.units.get(self.range(slot)?)
    }

    /// Make room for one more slot, so that appending one does not allocate.
    fn try_reserve_one(&mut self) -> Result<(), TryReserveError> {
        self.units.try_reserve(self.width)
    }

    /// Overwrite `slot`, or append a new slot if `slot` is the slot count.
    ///
    /// Returns `None`, changing nothing, if `row` is not one slot wide or `slot` lies past the
    /// end.
    fn write(&mut self, slot: usize, row: &[U]) -> Option<()> {
        if row.len() != self.width {
            return None;
        }
        match slot.cmp(&self.len) {
            Ordering::Less => {
                let range = self.range(slot)?;
                self.units.get_mut(range)?.copy_from_slice(row);
            }
            Ordering::Equal => {
                self.units.extend_from_slice(row);
                self.len += 1;
            }
            Ordering::Greater => return None,
        }
        Some(())
    }

    /// The units of `slot`, or `None` if the range overflows.
    fn range(&self, slot: usize) -> Option<Range<usize>> {
        let start = slot.checked_mul(self.width)?;
        Some(start..start.checked_add(self.width)?)
    }
}

/// Encoded rows keyed by point ID.
///
/// Every slot in `rows` is either owned by one live point in `slot_of` or listed once in
/// `free_slots`. Each mutation completes its checks and reservations before its first change,
/// so a rejected call changes nothing.
#[derive(Debug)]
#[cfg_attr(test, derive(Clone, PartialEq))]
pub(super) struct Slots<U> {
    rows: SlotRows<U>,
    slot_of: HashMap<PointId, usize>,
    free_slots: Vec<usize>,
}

impl<U: Copy> Slots<U> {
    pub(super) fn new(width: usize) -> Self {
        Self {
            rows: SlotRows::new(width),
            slot_of: HashMap::new(),
            free_slots: Vec::new(),
        }
    }

    /// Store the encoded `row` for `id` in the most recently freed slot, or append a slot.
    pub(super) fn insert<E>(&mut self, id: PointId, row: &[U]) -> Result<(), FlatStoreError<E>> {
        if self.slot_of.contains_key(&id) {
            return Err(FlatStoreError::AlreadyStored(id));
        }
        self.slot_of.try_reserve(1)?;

        let reused = self.free_slots.last().copied();
        let slot = match reused {
            Some(slot) => slot,
            None => {
                self.rows.try_reserve_one()?;
                self.rows.len
            }
        };

        // The write is the first change; nothing after it can fail.
        self.rows
            .write(slot, row)
            .ok_or(FlatStoreError::Inconsistent(id))?;
        if reused.is_some() {
            self.free_slots.pop();
        }
        self.slot_of.insert(id, slot);
        Ok(())
    }

    /// Free the slot of `id` for a later insert. Surviving rows do not move.
    pub(super) fn remove<E>(&mut self, id: PointId) -> Result<(), FlatStoreError<E>> {
        self.free_slots.try_reserve(1)?;
        let slot = self
            .slot_of
            .remove(&id)
            .ok_or(FlatStoreError::UnknownPoint(id))?;
        self.free_slots.push(slot);
        Ok(())
    }

    pub(super) fn get<E>(&self, id: PointId) -> Result<&[U], FlatStoreError<E>> {
        let &slot = self
            .slot_of
            .get(&id)
            .ok_or(FlatStoreError::UnknownPoint(id))?;
        self.rows.get(slot).ok_or(FlatStoreError::Inconsistent(id))
    }
}

#[cfg(test)]
mod tests {
    use std::convert::Infallible;

    use super::*;

    type Error = FlatStoreError<Infallible>;

    fn id(value: u32) -> PointId {
        PointId::new(value)
    }

    /// Every slot belongs to one live point or is free exactly once, and `units` holds them all.
    fn check(slots: &Slots<f32>) {
        let count = slots.slot_of.len() + slots.free_slots.len();
        assert_eq!(slots.rows.len, count);
        assert_eq!(slots.rows.units.len(), count * slots.rows.width);
        let mut owned: Vec<usize> = slots
            .slot_of
            .values()
            .chain(&slots.free_slots)
            .copied()
            .collect();
        owned.sort_unstable();
        assert!(owned.into_iter().eq(0..count));
    }

    #[test]
    fn freed_slots_are_reused_most_recent_first() -> Result<(), Error> {
        let mut slots = Slots::new(2);
        for value in [1, 2, 3] {
            slots.insert(id(value), &[value as f32; 2])?;
        }

        // Point 4 takes the slot freed by 2, so only point 5 grows the rows.
        slots.remove(id(2))?;
        slots.insert(id(4), &[4.0; 2])?;
        slots.insert(id(5), &[5.0; 2])?;
        assert_eq!(slots.slot_of[&id(4)], 1);
        assert_eq!(slots.rows.len, 4);

        // Of two freed slots, the later one is reused first.
        slots.remove(id(1))?;
        slots.remove(id(5))?;
        slots.insert(id(6), &[6.0; 2])?;
        assert_eq!(slots.slot_of[&id(6)], 3);
        assert_eq!(slots.free_slots, [0]);
        check(&slots);

        for (value, row) in [(3, [3.0; 2]), (4, [4.0; 2]), (6, [6.0; 2])] {
            assert_eq!(slots.get::<Infallible>(id(value))?, row);
        }
        assert!(
            matches!(slots.get::<Infallible>(id(1)), Err(Error::UnknownPoint(p)) if p == id(1))
        );
        Ok(())
    }

    #[test]
    fn zero_width_slots_are_still_counted() -> Result<(), Error> {
        let mut slots = Slots::new(0);
        slots.insert(id(1), &[])?;
        slots.insert(id(2), &[])?;
        slots.remove(id(1))?;
        slots.insert(id(3), &[])?;
        assert_eq!(slots.slot_of[&id(3)], 0);
        assert_eq!(slots.rows.len, 2);
        check(&slots);
        assert!(slots.get::<Infallible>(id(3))?.is_empty());
        Ok(())
    }

    #[test]
    fn rejected_calls_change_nothing() -> Result<(), Error> {
        let mut slots = Slots::new(2);
        slots.insert(id(1), &[1.0; 2])?;
        let before = slots.clone();

        assert!(
            matches!(slots.insert::<Infallible>(id(1), &[0.0; 2]), Err(Error::AlreadyStored(p)) if p == id(1))
        );
        assert!(
            matches!(slots.remove::<Infallible>(id(9)), Err(Error::UnknownPoint(p)) if p == id(9))
        );
        // A row of the wrong width is a store bug, whether it would append or reuse a slot.
        assert!(matches!(
            slots.insert::<Infallible>(id(2), &[0.0; 3]),
            Err(Error::Inconsistent(_))
        ));
        assert_eq!(slots, before);

        slots.insert(id(2), &[2.0; 2])?;
        slots.remove(id(2))?;
        let before = slots.clone();
        assert!(matches!(
            slots.insert::<Infallible>(id(3), &[0.0; 1]),
            Err(Error::Inconsistent(_))
        ));
        assert_eq!(slots, before);
        check(&slots);
        Ok(())
    }

    #[test]
    fn broken_bookkeeping_is_reported_instead_of_panicking() -> Result<(), Error> {
        let mut slots = Slots::new(2);
        slots.insert(id(1), &[1.0; 2])?;

        // A live point whose slot lies past the end of the rows.
        slots.slot_of.insert(id(1), 99);
        assert!(
            matches!(slots.get::<Infallible>(id(1)), Err(Error::Inconsistent(p)) if p == id(1))
        );

        // A free slot past the end of the rows.
        slots.free_slots.push(99);
        let before = slots.clone();
        assert!(matches!(
            slots.insert::<Infallible>(id(2), &[2.0; 2]),
            Err(Error::Inconsistent(p)) if p == id(2)
        ));
        assert_eq!(slots, before);
        Ok(())
    }
}
