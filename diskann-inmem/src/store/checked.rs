/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! # Pedantically testing the EBR protocol
//!
//! The goal here is to detect violations of the state machine outlined in [`slots`].
//! This is accomplished by using a [`RwLock`] to protect internal [`State`] with guards
//! **only** acquired via [`RwLock::try_read`] and [`RwLock::try_write`]. A correct EBR
//! protocol should ensure that:
//!
//! 1. States where exclusive access is needed have no readers or other concurrent exclusive
//!    accesses.
//!
//! 2. States where read access is allowed have no attempts at exclusive access.
//!
//! The "try" interfaces provide us with these checks:
//!
//! 1. [`RwLock::try_write`] will fail if there is any concurrent reader or writer.
//! 2. [`RwLock::try_read`] will fail if there is a writer.
//!
//! Importantly, we *only* use these non-blocking APIs.
//!
//! Reads from the store return a [`Value`], which contains a [`RwLockReadGuard`] for the
//! corresponding slot. Many such guards can coexist. Providing long-lived guards like this
//! improves our chances of catching a bug in the EBR scheme where exclusive access is
//! attempted too early. [`Reader::read`] constrains each [`Value`] to the borrow of the
//! [`Reader`]. Since [`Reader`]s own an [`epoch::ReadGuard`], [`Value`]s are guaranteed to
//! be dropped before their protecting [`epoch::ReadGuard`] is dropped.
//!
//! ## Lifecycle Details
//!
//! Lifecycle transitions are carefully designed to allow readers of the slots to avoid any
//! accesses to the authoritative [`crate::store::Store`] for read-only operations. The
//! [`Checked`] test code follows this pattern, but this does introduce a subtle detail that
//! is worth highlighting. [`Reader::read`] needs to be able to check a slot for readability
//! **without** trying to acquire a [`RwLockReadGuard`] for that slot. Doing so even briefly
//! will cause a [`RwLock::try_write`] on an otherwise correct [`slots::Slots`] state
//! transition to fail.
//!
//! To circumvent this, an additional [`AtomicBool`] is bundled with [`Entry`] to broadcast
//! readability. This must be checked first on an optimistic read before attempting to
//! acquire the [`RwLockReadGuard`]. This boolean flag is toggled on the following transitions:
//!
//! * "slot" -> "published"/"frozen": Publish as readable. Note that this transition goes
//!   from an "exclusive" owned (with a [`RwLockWriteGuard`]) to a shared readable state.
//!
//!   As such, it's necessary to release the guard before toggling the "readable" flag to
//!   ensure that if [`Reader::read`] observes the "published" state it is guaranteed to
//!   succeed in [`RwLockReadGuard`] acquisition.
//!
//! * "published" -> "retiring": This switches to non-readable. Note that there is a race
//!   condition where:
//!
//!   - (Thread A) [`Reader::read`] observes "readable" and decides to acquire the read guard.
//!   - (Thread B) Toggles the "readable" flag.
//!   - (Thread A) Finishes acquiring the read guard, even though the "readable" state is no
//!     longer broadcasted.
//!
//!   This is **exactly** what the EBR protocol makes safe. These races are perfectly fine
//!   because the protected [`State::Published`] value remains valid for existing readers
//!   while the lifecycle state is "retiring". The EBR protocol ensures that a slot does
//!   **not** transition away from "retiring" until thread `A` (and all other concurrent
//!   threads that could have observed the slot while it was published) have dropped their
//!   read guards, and thus any data accessed while under the guard, since these are
//!   outlived by a proper [`epoch::ReadGuard`].

#![expect(clippy::panic, reason = "integration-test code is not production code")]

use std::{
    assert_matches,
    sync::atomic::{AtomicBool, Ordering},
};

use diskann::utils::IntoUsize;
use parking_lot::{RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::{epoch, num::IdLimit, tag};

use super::{Lifecycle, slots};

/// The state of a slot.
#[derive(Debug, Default)]
enum State {
    #[default]
    Available,
    Exclusive,
    Published {
        value: u64,
    },
    Frozen {
        value: u64,
    },
}

/// A slot entry. See the [module level docs](self) for a discussion on the contents of this
/// struct. The table below describes how the combination of fields in this struct maps to
/// the lifecycle states.
/// ```text
/// +-----------------+----------+-----------+------------------------+
/// | Lifecycle state | readable | State     | Lock Expectation       |
/// +=================+==========+===========+========================+
/// |       Available |  false   | Available | unlocked               |
/// +-----------------+----------+-----------+------------------------+
/// |            Slot |  false   | Exclusive | write-locked           |
/// +-----------------+----------+-----------+------------------------+
/// |       Published |  true    | Published | shared reads allowed   |
/// +-----------------+----------+-----------+------------------------+
/// |        Retiring |  false   | Published | existing reads allowed |
/// +-----------------+----------+-----------+------------------------+
/// |          Frozen |  true    | Frozen    | shared reads allowed   |
/// +-----------------+----------+-----------+------------------------+
/// ```
#[derive(Debug, Default)]
struct Entry {
    readable: AtomicBool,
    state: RwLock<State>,
}

impl Entry {
    /// Return whether or not this [`Entry`] is broadcasted as readable.
    #[must_use]
    fn is_readable(&self) -> bool {
        self.readable.load(Ordering::Acquire)
    }

    /// Attempt to acquire a [`ReadEntry`], failing if the [`Entry`] is not marked as
    /// readable without attempting to acquire any locks.
    fn try_read(&self) -> Option<ReadEntry<'_>> {
        if self.is_readable() {
            // We are relying on EBR to avoid problems with the TOCTOU/ABA race between
            // checking the `bool` and attempting to acquire the read guard.
            //
            // EBR prevents the slot from being reclaimed and reused during the race interval.
            //
            // See the module level docs.
            Some(self.expect_read())
        } else {
            None
        }
    }

    /// Acquire a [`ReadEntry`].
    ///
    /// # Panics
    ///
    /// Panics if the [`RwLockReadGuard`] cannot be immediately acquired.
    fn expect_read(&self) -> ReadEntry<'_> {
        // NOTE: we *DO NOT* check for `entry.is_readable()` because there is a race where
        // the slot is retired after checking the readable state but before this function
        // is called. We still expect to acquire the `RwLockReadGuard` in this situation.

        let Some(guard) = self.state.try_read() else {
            panic!("concurrency violation when acquiring read guard");
        };

        ReadEntry {
            readable: &self.readable,
            guard,
        }
    }

    /// Acquire a [`WriteEntry`].
    ///
    /// # Panics
    ///
    /// Panics if the [`RwLockWriteGuard`] cannot be immediately acquired.
    fn expect_write(&self) -> WriteEntry<'_> {
        assert!(
            !self.is_readable(),
            "concurrency violation - entry should not be readable"
        );

        // Correct usage of the concurrency protocol means that this `try_write` failing
        // is a bug.
        let Some(guard) = self.state.try_write() else {
            panic!("concurrency violation when acquiring write guard");
        };

        WriteEntry {
            readable: &self.readable,
            guard,
        }
    }
}

/// A readable version of [`Entry`].
#[derive(Debug)]
struct ReadEntry<'a> {
    readable: &'a AtomicBool,
    guard: RwLockReadGuard<'a, State>,
}

impl ReadEntry<'_> {
    /// Mark this slot as "retired".
    fn retire(self) {
        assert_matches!(
            *self.guard,
            State::Published { .. },
            "\"retire\" should transition out of the \"published\" state",
        );

        // The ordering of dropping the guard vs clearing the "readable" flag doesn't
        // really matter because the EBR protocol ensures that final reclamation is
        // sufficiently deferred.
        let old = self.readable.swap(false, Ordering::Release);
        assert!(
            old,
            "\"retire\" should transition out of the \"published\" state"
        );
    }

    fn state(&self) -> &State {
        &self.guard
    }
}

/// A writable version of [`Entry`].
#[derive(Debug)]
struct WriteEntry<'a> {
    readable: &'a AtomicBool,
    guard: RwLockWriteGuard<'a, State>,
}

impl WriteEntry<'_> {
    /// Transition this slot to "published".
    fn publish(mut self, value: u64) {
        let old = self.replace(State::Published { value });
        assert_matches!(
            old,
            State::Exclusive,
            "\"publish\" must transition out of the \"exclusive\" state",
        );

        // The ordering here matters. `Reader` must be guaranteed to acquire the read guard
        // if it observes `readable = true`. We must drop the guard before broadcasting.
        drop(self.guard);
        self.readable.store(true, Ordering::Release);
    }

    /// Transition this slot to "frozen".
    fn freeze(mut self, value: u64) {
        let old = self.replace(State::Frozen { value });
        assert_matches!(
            old,
            State::Exclusive,
            "\"freeze\" must transition out of the \"exclusive\" state",
        );

        // See `Self::publish` for ordering details.
        drop(self.guard);
        self.readable.store(true, Ordering::Release);
    }

    /// Transition this slot to "available".
    fn reclaim(mut self) {
        let old = self.replace(State::Available);

        // Note: The combination of `!readable` and `State::Published` implies "retiring".
        // We check that here.
        assert!(
            !self.readable.load(Ordering::Relaxed),
            "\"reclaim\" must transition out of \"retired\"",
        );

        assert_matches!(
            old,
            State::Published { .. },
            "\"reclaim\" must transition out of \"retired\"",
        );
    }

    /// Replace the protected state with `state`, returning the old state.
    fn replace(&mut self, mut state: State) -> State {
        std::mem::swap(&mut *self.guard, &mut state);
        state
    }
}

/// A [`slots::SlotsConfig`] for [`Checked`].
#[derive(Debug)]
pub(crate) struct Config(());

impl Config {
    pub(crate) fn new() -> Self {
        Self(())
    }
}

impl slots::SlotsConfig for Config {
    type Slots = Checked;
    type Error = diskann::error::Infallible;

    unsafe fn build(
        self,
        handle: epoch::RegistryHandle,
        tags: &tag::Authoritative,
    ) -> Result<Checked, diskann::error::Infallible> {
        Ok(Checked::new(handle, tags.id_limit()))
    }
}

/// A correctness checking [`slots::Slots`]. See the [module level docs](self) for details.
#[derive(Debug)]
pub(crate) struct Checked {
    entries: Vec<Entry>,
    handle: epoch::RegistryHandle,
}

impl Checked {
    /// Create a new [`Checked`] with `id_limit` slots.
    pub(crate) fn new(handle: epoch::RegistryHandle, id_limit: IdLimit) -> Self {
        Self {
            entries: std::iter::repeat_with(Entry::default)
                .take(id_limit.as_usize())
                .collect(),
            handle,
        }
    }

    /// Return the [`slots::SlotsConfig`] for [`Self`].
    pub(crate) fn config() -> Config {
        Config::new()
    }

    /// Return the [`IdLimit`] for this store.
    pub(crate) fn id_limit(&self) -> IdLimit {
        IdLimit::new(self.entries.len() as u32)
    }

    /// Return an epoch-protected [`Reader`] into [`Self`].
    ///
    /// # Panics
    ///
    /// Panics if `guard` does not belong to `self`'s [`epoch::Registry`].
    pub(crate) fn reader<'a>(&'a self, guard: epoch::ReadGuard<'a>) -> Reader<'a> {
        self.handle.assert_guard_belongs(&guard);
        Reader {
            parent: self,
            _guard: guard,
        }
    }

    /// Return whether slot `i` is in the "available" state.
    ///
    /// # Panics
    ///
    /// Panics if `i` is out-of-bounds or the slot is currently locked.
    #[cfg(all(test, feature = "quantization"))]
    pub(crate) fn is_available(&self, i: u32) -> bool {
        let Some(state) = self.entries[i.into_usize()].state.try_read() else {
            panic!("slot {i} should not be locked");
        };
        matches!(*state, State::Available)
    }
}

/// A valid, readable entry of [`Checked`].
#[derive(Debug)]
pub(crate) struct Value<'a> {
    value: u64,
    _entry: ReadEntry<'a>,
}

impl Value<'_> {
    /// Return the payload for this [`Value`].
    pub(crate) fn get(&self) -> u64 {
        self.value
    }
}

/// A reader for [`Checked`].
#[derive(Debug)]
pub(crate) struct Reader<'a> {
    parent: &'a Checked,
    _guard: epoch::ReadGuard<'a>,
}

impl Reader<'_> {
    /// Attempt to read the value at slot `i`.
    ///
    /// Fails if `i` is out-of-bounds, or the slot is not in a readable state.
    pub(crate) fn read(&self, i: u32) -> Option<Value<'_>> {
        if let Some(entry) = self.parent.entries.get(i.into_usize())?.try_read() {
            let value = match entry.state() {
                State::Frozen { value } | State::Published { value } => value,
                State::Available | State::Exclusive => panic!("concurrency violation"),
            };

            Some(Value {
                value: *value,
                _entry: entry,
            })
        } else {
            None
        }
    }
}

impl slots::Slots for Checked {
    type Exclusive<'a> = Exclusive<'a>;

    fn id_limit(&self) -> IdLimit {
        <Checked>::id_limit(self)
    }

    unsafe fn acquire(&self, i: u32, _: Lifecycle) -> Self::Exclusive<'_> {
        Exclusive::new(self.entries[i.into_usize()].expect_write())
    }

    unsafe fn retire(&self, i: u32, _: Lifecycle) {
        self.entries[i.into_usize()].expect_read().retire();
    }

    unsafe fn reclaim(&self, i: u32, _: Lifecycle) {
        self.entries[i.into_usize()].expect_write().reclaim();
    }
}

//----------------//
// Panic Messages //
//----------------//

/// Panic message when [`Exclusive::set`] was not called before staging.
const VALUE_NOT_SET: &str = "`value` was not set";

/// Panic message when [`Exclusive::panic_on_commit`] is armed.
#[cfg(test)]
const PANIC_ON_COMMIT: &str = "panicking on commit";

/// Assert that `payload` came from staging an [`Exclusive`] without a value.
#[cfg(test)]
#[track_caller]
pub(crate) fn assert_value_not_set(payload: Box<dyn std::any::Any + Send>) {
    assert_panic_message(payload, VALUE_NOT_SET);
}

/// Assert that `payload` came from an armed [`Exclusive::panic_on_commit`].
#[cfg(test)]
#[track_caller]
pub(crate) fn assert_panic_on_commit(payload: Box<dyn std::any::Any + Send>) {
    assert_panic_message(payload, PANIC_ON_COMMIT);
}

#[cfg(test)]
#[track_caller]
fn assert_panic_message(payload: Box<dyn std::any::Any + Send>, expected: &str) {
    let message = if let Some(message) = payload.downcast_ref::<&str>() {
        message
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.as_str()
    } else {
        panic!("panic payload is not a string");
    };

    assert_eq!(message, expected);
}

//-----------//
// Exclusive //
//-----------//

/// A writable [`slots::Exclusive`] for [`Checked`].
#[derive(Debug)]
pub(crate) struct Exclusive<'a> {
    entry: WriteEntry<'a>,
    value: Option<u64>,

    // We expect staged operations to never fail. However, if they manage to fail, we want
    // to make sure we fail in as-safe a way as possible.
    //
    // Arming this flag will panic during commits to let us exercise our fail-closed logic.
    #[cfg(test)]
    panic_on_commit: bool,
}

impl<'a> Exclusive<'a> {
    fn new(mut entry: WriteEntry<'a>) -> Self {
        let old = entry.replace(State::Exclusive);

        assert_matches!(
            old,
            State::Available,
            "\"exclusive\" must transition out of the \"available\" state",
        );

        Self {
            entry,
            value: None,
            #[cfg(test)]
            panic_on_commit: false,
        }
    }

    /// Write `value` into the slot on a successful state transition.
    pub(crate) fn set(&mut self, value: u64) {
        self.value = Some(value)
    }

    #[cfg(test)]
    pub(crate) fn panic_on_commit(&mut self) {
        self.panic_on_commit = true;
    }
}

impl<'a> slots::Exclusive for Exclusive<'a> {
    type ToPublish = ToPublish<'a>;
    type ToFreeze = ToFreeze<'a>;

    fn publish(mut self, _: Lifecycle) -> ToPublish<'a> {
        // If the value was not set, we're committed to rolling back the change.
        let value = match self.value {
            Some(value) => value,
            None => {
                let _ = self.entry.replace(State::Available);
                panic!("{VALUE_NOT_SET}");
            }
        };

        ToPublish {
            entry: self.entry,
            value,
            #[cfg(test)]
            panic_on_commit: self.panic_on_commit,
        }
    }

    fn freeze(mut self, _: Lifecycle) -> ToFreeze<'a> {
        // If the value was not set, we're committed to rolling back the change.
        let value = match self.value {
            Some(value) => value,
            None => {
                let _ = self.entry.replace(State::Available);
                panic!("{VALUE_NOT_SET}");
            }
        };

        ToFreeze {
            entry: self.entry,
            value,
            #[cfg(test)]
            panic_on_commit: self.panic_on_commit,
        }
    }

    fn abort(mut self, _: Lifecycle) {
        let _ = self.entry.replace(State::Available);
    }
}

//-----------//
// ToPublish //
//-----------//

#[derive(Debug)]
pub(crate) struct ToPublish<'a> {
    entry: WriteEntry<'a>,
    value: u64,
    #[cfg(test)]
    panic_on_commit: bool,
}

impl slots::Staged for ToPublish<'_> {
    fn commit(self, _: Lifecycle) {
        #[cfg(test)]
        if self.panic_on_commit {
            panic!("{PANIC_ON_COMMIT}");
        }
        self.entry.publish(self.value);
    }

    fn abort(mut self, _: Lifecycle) {
        let old = self.entry.replace(State::Available);
        assert_matches!(old, State::Exclusive);
    }
}

//----------//
// ToFreeze //
//----------//

#[derive(Debug)]
pub(crate) struct ToFreeze<'a> {
    entry: WriteEntry<'a>,
    value: u64,
    #[cfg(test)]
    panic_on_commit: bool,
}

impl slots::Staged for ToFreeze<'_> {
    fn commit(self, _: Lifecycle) {
        #[cfg(test)]
        if self.panic_on_commit {
            panic!("{PANIC_ON_COMMIT}");
        }

        self.entry.freeze(self.value);
    }

    fn abort(mut self, _: Lifecycle) {
        let old = self.entry.replace(State::Available);
        assert_matches!(old, State::Exclusive);
    }
}
