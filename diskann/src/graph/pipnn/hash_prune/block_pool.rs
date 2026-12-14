/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Storage for a group of consecutive sources. The first block of each row
//! has a fixed index. Rows claim extra blocks in order from a shared cursor.
//! This packs the used blocks into a prefix, even when most rows stay short.
//! A block never changes owners. Extraction releases a whole group at a time.

use std::{
    cell::UnsafeCell,
    sync::atomic::{AtomicU16, AtomicUsize, Ordering::Relaxed},
};

use diskann_vector::prefetch_hint_all;
use parking_lot::Mutex;

use super::{GROUP_SIZE, MAX_RESERVOIR_LEN, Reservoir};

// Eight neighbors occupy 64 bytes, including the distance keys and full-width
// IDs. One SIMD comparison checks all eight direction hashes.
pub(super) const BLOCK_LEN: usize = 8;

// Local block indices fit in u16 even when every row reaches the limit.
const _: () = assert!(GROUP_SIZE * MAX_RESERVOIR_LEN.div_ceil(BLOCK_LEN) <= 1 << u16::BITS);

// Keep the natural alignment. Over-alignment can force a separate memset
// of every block, including the unused suffix of a large allocation.
#[repr(C)]
pub(super) struct Block {
    // Equality on signed lanes compares all 16 bits of each hash.
    pub(super) hashes: [i16; BLOCK_LEN],
    pub(super) distances: [u16; BLOCK_LEN],
    pub(super) neighbors: [u32; BLOCK_LEN],
}

pub(super) struct Group {
    // One lock per data point. The small parking_lot mutex keeps the lock
    // and the frequently accessed reservoir state together.
    states: Box<[Mutex<Reservoir>]>,
    // Only prefetch reads the directory without a lock. Zero marks an
    // unclaimed slot. All extra blocks follow the fixed first blocks.
    directory: Box<[AtomicU16]>,
    extra_per_row: usize,
    capacity: u8,
    next: AtomicUsize,
    blocks: Box<[UnsafeCell<Block>]>,
}

// SAFETY: The fixed first blocks and the cursor's extra blocks do not overlap.
// A claimed block never changes owners. Only a Row with the source lock held
// can access its contents. Prefetch reads only atomic indices. Without unique
// ownership and exclusive access, the block references could race.
unsafe impl Sync for Group {}

impl Group {
    pub(super) fn new(rows: usize, capacity: usize) -> Self {
        assert!(
            (1..=GROUP_SIZE).contains(&rows) && (1..=MAX_RESERVOIR_LEN).contains(&capacity),
            "invalid HashPrune group: {rows} rows of capacity {capacity}"
        );
        let stride = capacity.div_ceil(BLOCK_LEN);
        let extra_per_row = stride - 1;
        // Reserve stable addresses for the largest possible group. A zeroed
        // allocation lets a demand-paged allocator leave unused pages untouched.
        let blocks = Box::<[UnsafeCell<Block>]>::new_zeroed_slice(rows * stride);
        // SAFETY: Block contains only arrays of integers, for which zero is
        // valid. UnsafeCell preserves that representation. A field with a
        // nonzero validity requirement would make this initialization UB.
        let blocks = unsafe { blocks.assume_init() };
        Self {
            states: (0..rows).map(|_| Mutex::default()).collect(),
            directory: (0..rows * extra_per_row)
                .map(|_| AtomicU16::new(0))
                .collect(),
            extra_per_row,
            capacity: capacity as u8,
            next: AtomicUsize::new(rows),
            blocks,
        }
    }

    pub(super) fn len(&self) -> usize {
        self.states.len()
    }

    fn extra(&self, source: usize) -> &[AtomicU16] {
        let first = source * self.extra_per_row;
        &self.directory[first..first + self.extra_per_row]
    }

    pub(super) fn prefetch_row(&self, source: usize) {
        prefetch_hint_all(std::slice::from_ref(&self.states[source]));
        if let Some(first) = self.extra(source).first() {
            prefetch_hint_all(std::slice::from_ref(first));
        }
    }

    pub(super) fn prefetch_blocks(&self, source: usize) {
        // A stale index can only omit a hint. The mutex, not the directory,
        // publishes block contents. Prefetch never borrows those contents.
        let extra = self
            .extra(source)
            .iter()
            .map(|slot| slot.load(Relaxed))
            .take_while(|&id| id != 0);
        for id in std::iter::once(source as u16).chain(extra) {
            prefetch_hint_all(std::slice::from_ref(&self.blocks[usize::from(id)]));
        }
    }

    pub(super) fn with_row<T>(&self, source: usize, f: impl FnOnce(&mut Row<'_>) -> T) -> T {
        let mut state = self.states[source].lock();
        f(&mut Row {
            state: &mut state,
            first: source as u16,
            extra: self.extra(source),
            group: self,
        })
    }
}

/// Only a locked source can borrow its blocks. The guard in `Group::with_row`
/// outlives this view, including when the operation unwinds.
pub(super) struct Row<'a> {
    pub(super) state: &'a mut Reservoir,
    first: u16,
    extra: &'a [AtomicU16],
    group: &'a Group,
}

impl Row<'_> {
    pub(super) fn capacity(&self) -> u8 {
        self.group.capacity
    }

    fn cell(&self, block: usize) -> &UnsafeCell<Block> {
        let id = if block == 0 {
            self.first
        } else {
            let id = self.extra[block - 1].load(Relaxed);
            assert_ne!(id, 0, "unclaimed HashPrune block {block}");
            id
        };
        &self.group.blocks[usize::from(id)]
    }

    pub(super) fn block(&self, block: usize) -> &Block {
        // SAFETY: The checked index identifies an initialized block of this
        // row. Its lock and the shared row borrow exclude writers. Without
        // these restrictions a write could invalidate the shared reference.
        unsafe { &*self.cell(block).get() }
    }

    pub(super) fn block_mut(&mut self, block: usize) -> &mut Block {
        // SAFETY: Only this row owns the initialized block. The row lock
        // excludes other workers. The exclusive row borrow excludes aliases
        // in this worker. An overlapping reference would be UB.
        unsafe { &mut *self.cell(block).get() }
    }

    pub(super) fn claim_overflow(&mut self, block: usize) {
        // Each directory slot can claim once. The cursor assigns distinct
        // indices even when two sources grow concurrently. The group size
        // bounds the total claims, so the cast cannot alias another block.
        let slot = &self.extra[block - 1];
        assert_eq!(
            slot.load(Relaxed),
            0,
            "duplicate claim for HashPrune block {block}"
        );
        let id = self.group.next.fetch_add(1, Relaxed);
        assert!(
            id < self.group.blocks.len(),
            "HashPrune group exhausted at block {id}"
        );
        slot.store(id as u16, Relaxed);
    }
}
