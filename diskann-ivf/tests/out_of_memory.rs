/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Growth that runs out of memory is reported as an error, and changes nothing. This target has
//! its own allocator, which fails on request.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    assert_matches,
    cell::Cell,
    num::NonZeroUsize,
};

use diskann_ivf::{
    centroids::{Change, Flat, FlatError, Router},
    lists::{ListError, Packed, Plain, Postings, RoutedBatch},
    ListId,
};
use diskann_utils::views::rowmajor;

/// Allocations of at least this many bytes can be made to fail. Rows are wider, and the
/// bookkeeping in these tests is smaller.
const LARGE: usize = 8 * 1024;
const DIM: usize = LARGE;

thread_local! {
    /// How many large allocations succeed on this thread before one fails.
    static UNTIL_FAILURE: Cell<Option<usize>> = const { Cell::new(None) };
}

struct Failing;

#[global_allocator]
static ALLOCATOR: Failing = Failing;

// SAFETY: Every call forwards to `System`, or returns null to report a failed allocation.
unsafe impl GlobalAlloc for Failing {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= LARGE {
            match UNTIL_FAILURE.take() {
                Some(0) => return std::ptr::null_mut(),
                until => UNTIL_FAILURE.set(until.map(|n| n - 1)),
            }
        }
        // SAFETY: The caller upholds `GlobalAlloc::alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `System` through `alloc`, with this `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

/// Call `f` with its large allocation number `n`, counted from 0, failing. Return its result, and
/// whether it got that far.
fn failing<T>(n: usize, f: impl FnOnce() -> T) -> (T, bool) {
    UNTIL_FAILURE.set(Some(n));
    let result = f();
    (result, UNTIL_FAILURE.take().is_none())
}

#[test]
fn a_centroid_that_does_not_fit_is_not_added() {
    let mut table = Flat::new(NonZeroUsize::new(DIM).unwrap());
    let center = vec![1.0; DIM];

    let (result, failed) = failing(0, || table.add(&center).map(Change::publish));
    assert!(failed);
    assert_matches!(result, Err(FlatError::Reserve(_)));
    assert_eq!(table.iter_live().len(), 0);

    table.add(&center).unwrap().publish();
    assert_eq!(table.get(ListId::new(0)), Some(center.as_slice()));
}

#[test]
fn a_batch_that_does_not_fit_is_not_inserted() {
    let list = ListId::new(0);
    let row = vec![1.0f32; DIM];
    let (ids, destinations) = ([7u32], [list]);
    let rows = rowmajor::Ref::row_vector(&row);
    let batch = RoutedBatch::try_new(&ids, rows, &destinations).unwrap();

    // One large allocation holds the list's rows, and another the encoded batch.
    for n in 0..2 {
        let mut lists = Packed::new(Plain::<f32>::new(NonZeroUsize::new(DIM).unwrap()));
        lists.create_list(list).unwrap();

        let (result, failed) = failing(n, || lists.insert(&batch));
        assert!(failed, "large allocation {n}");
        assert_matches!(result, Err(ListError::Reserve(_)), "large allocation {n}");
        assert_eq!(lists.members(list), Some([].as_slice()));

        lists.insert(&batch).unwrap();
        assert_eq!(lists.members(list), Some([7].as_slice()));
    }
}
