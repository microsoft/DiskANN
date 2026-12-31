/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! This module exposes "public" integration-test wrappers for the various internal store
//! mechanisms to drive larger concurrency tests.

pub mod checked;
pub mod intrusive;
pub mod packed;
pub mod simple;

/// These implementations have a similar structure. A [`boilerplate`] macro is used to ensure
/// the capabilities exposed are mostly the same.
macro_rules! boilerplate {
    (
        $slots:ty => $store:ident,
        for<$read_lt:lifetime> $read:ty => $reader:ident,
        $writer:ident,
    ) => {
        /// A test store wraper.
        #[derive(Debug)]
        pub struct $store {
            store: $crate::store::Store<$slots>,
        }

        impl $store {
            /// Return the total number of slots, including the frozen point.
            pub fn readable_slots(&self) -> usize {
                self.store.id_limit().value() as usize
            }

            /// Return the range of writable (non-frozen) slot indices.
            pub fn writable_slots(&self) -> usize {
                self.store.id_limit().value() as usize
            }

            /// Attempt to reclaim retired slots, returning the number reclaimed if any.
            pub fn reclaim(&self) -> Option<usize> {
                self.store.try_drain()
            }

            /// Acquire a slot under a fresh write guard and pass the resulting [`Writer`]
            /// to `f`, returning `f`'s result.
            ///
            /// `f` receives `None` if no slot is available or no write guard could be
            /// obtained.
            pub fn acquire<F, R>(&self, f: F) -> R
            where
                F: FnOnce(Option<$writer>) -> R,
            {
                match self.store.write_guard() {
                    Ok(g) => f(self.store.acquire(&g).map($writer::new)),
                    Err($crate::epoch::Unavailable) => f(None),
                }
            }

            /// Attempt to retire slot `i`. Returns `true` only if the slot was successfully
            /// retired.
            #[must_use = "result indicates success or failure"]
            pub fn retire(&self, i: usize) -> bool {
                match self.store.write_guard() {
                    Ok(guard) => self.store.retire(&guard, i).is_ok(),
                    Err(crate::epoch::Unavailable) => false,
                }
            }

            /// Attain a reader into the store. Returns `None` if all epoch guard slots
            /// are used.
            pub fn reader(&self) -> Option<$reader<'_>> {
                match self
                    .store
                    .with_read_guard(|slots, guard| slots.reader(guard))
                {
                    Ok(reader) => Some($reader::new(reader)),
                    Err($crate::epoch::Unavailable) => None,
                }
            }
        }

        /// A reader for the test store.
        #[derive(Debug)]
        pub struct $reader<$read_lt> {
            reader: $read,
        }

        impl<$read_lt> $reader<$read_lt> {
            fn new(reader: $read) -> Self {
                Self { reader }
            }
        }

        /// A writer for the test store.
        #[derive(Debug)]
        pub struct $writer<'a> {
            slot: $crate::store::Exclusive<'a, $slots>,
        }

        impl<'a> $writer<'a> {
            fn new(slot: $crate::store::Exclusive<'a, $slots>) -> Self {
                Self { slot }
            }

            /// Publish the slot - making it accessible to readers.
            pub fn publish(self) {
                self.slot.protect().publish();
            }
        }
    };
}

use boilerplate;
