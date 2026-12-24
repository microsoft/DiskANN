/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! An allocator for the crate's tests that fails only when a thread asks for it, and only on that
//! thread.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

/// Allocations of at least this many bytes can be made to fail. A test uses rows at least this
/// large, so that its smaller bookkeeping can't fail instead.
pub(crate) const LARGE: usize = 8 * 1024;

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
pub(crate) fn failing<T>(n: usize, f: impl FnOnce() -> T) -> (T, bool) {
    UNTIL_FAILURE.set(Some(n));
    let result = f();
    (result, UNTIL_FAILURE.take().is_none())
}
