/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! A [`slots::Slots`] that combines two other [`slots::Slots`].
//!
//! See: <https://en.wikipedia.org/wiki/Cons>

use thiserror::Error;

use crate::{
    drop_guard::DropGuard,
    epoch,
    num::IdLimit,
    store::{Lifecycle, slots},
    tag,
};

/// A [`slots::SlotsConfig`] for [`Cons`].
#[derive(Debug)]
pub(crate) struct Config<F, S> {
    first: F,
    second: S,
}

impl<F, S> Config<F, S> {
    /// Create a new [`Config`] containing the `first` and `second` configs.
    pub(crate) fn new(first: F, second: S) -> Self {
        Self { first, second }
    }
}

impl<F, S> slots::SlotsConfig for Config<F, S>
where
    F: slots::SlotsConfig,
    S: slots::SlotsConfig,
{
    type Slots = Cons<F::Slots, S::Slots>;
    type Error = ConsError<F::Error, S::Error>;

    unsafe fn build(
        self,
        handle: epoch::RegistryHandle,
        tags: &tag::Authoritative,
    ) -> Result<Self::Slots, Self::Error> {
        // SAFETY: Inherited from caller.
        let first = unsafe { self.first.build(handle.clone(), tags) }.map_err(ConsError::First)?;
        // SAFETY: Inherited from caller.
        let second = unsafe { self.second.build(handle, tags) }.map_err(ConsError::Second)?;

        let first_limit = slots::Slots::id_limit(&first);
        let second_limit = slots::Slots::id_limit(&second);
        if first_limit != second_limit {
            return Err(ConsError::MismatchLimits {
                first: first_limit,
                second: second_limit,
            });
        }

        Ok(Cons::new(first, second))
    }
}

#[derive(Debug, Error)]
pub(crate) enum ConsError<F, S> {
    #[error("couldn't construct first slots")]
    First(#[source] F),
    #[error("couldn't construct second slots")]
    Second(#[source] S),
    #[error(
        "id-limit for first ({}) not equal to the id-limit for second ({})",
        first,
        second
    )]
    MismatchLimits { first: IdLimit, second: IdLimit },
}

/// A [`slots::Slots`] that combines two other [`slots::Slots`].
///
/// Lifecycle operations will first be applied to `first`, then to `second`.
#[derive(Debug)]
pub(crate) struct Cons<F, S> {
    first: F,
    second: S,
}

impl<F, S> Cons<F, S> {
    fn new(first: F, second: S) -> Self {
        Self { first, second }
    }

    /// Return the first entry in `self`.
    pub(crate) fn first(&self) -> &F {
        &self.first
    }

    /// Return the second entry in `self`.
    pub(crate) fn second(&self) -> &S {
        &self.second
    }
}

impl<F, S> slots::Slots for Cons<F, S>
where
    F: slots::Slots,
    S: slots::Slots,
{
    type Exclusive<'a> = Exclusive<F::Exclusive<'a>, S::Exclusive<'a>>;

    fn id_limit(&self) -> IdLimit {
        self.first.id_limit()
    }

    unsafe fn acquire(&self, i: u32, _: Lifecycle) -> Self::Exclusive<'_> {
        // SAFETY: Inherited from caller.
        unsafe {
            Exclusive::new(
                self.first.acquire(i, Lifecycle::new()),
                self.second.acquire(i, Lifecycle::new()),
            )
        }
    }

    unsafe fn retire(&self, i: u32, _: Lifecycle) {
        // SAFETY: Inherited from caller.
        unsafe {
            self.first.retire(i, Lifecycle::new());
            self.second.retire(i, Lifecycle::new());
        }
    }

    unsafe fn reclaim(&self, i: u32, _: Lifecycle) {
        // SAFETY: Inherited from caller.
        unsafe {
            self.first.reclaim(i, Lifecycle::new());
            self.second.reclaim(i, Lifecycle::new());
        }
    }
}

//-----------//
// Exclusive //
//-----------//

/// A [`slots::Exclusive`] for [`Cons`].
///
/// The exclusive for [`Cons::first`] is available via [`Exclusive::first`]. Similarly,
/// [`Cons::second`]'s is available via [`Exclusive::second`].
#[derive(Debug)]
pub(crate) struct Exclusive<F, S> {
    first: F,
    second: S,
}

impl<F, S> Exclusive<F, S> {
    fn new(first: F, second: S) -> Self {
        Self { first, second }
    }

    /// Return the [`slots::Exclusive`] for the first entry in `self`.
    pub(crate) fn first(&mut self) -> &mut F {
        &mut self.first
    }

    /// Return the [`slots::Exclusive`] for the second entry in `self`.
    pub(crate) fn second(&mut self) -> &mut S {
        &mut self.second
    }
}

impl<F, S> slots::Exclusive for Exclusive<F, S>
where
    F: slots::Exclusive,
    S: slots::Exclusive,
{
    type ToPublish = Staged<F::ToPublish, S::ToPublish>;
    type ToFreeze = Staged<F::ToFreeze, S::ToFreeze>;

    fn publish(self, _: Lifecycle) -> Self::ToPublish {
        // We need to be careful and ensure that if `first.publish()` panics that we still
        // abort `second`.
        let second = DropGuard::new(self.second, |exclusive| exclusive.abort(Lifecycle::new()));

        // After publishing `first`, wrap it in an aborting `DropGuard` so if `second` panics,
        // it gets aborted.
        let first = DropGuard::new(self.first.publish(Lifecycle::new()), |stage_publish| {
            <_ as slots::Staged>::abort(stage_publish, Lifecycle::new())
        });

        let second = DropGuard::dismiss(second).publish(Lifecycle::new());
        let first = DropGuard::dismiss(first);

        Staged { first, second }
    }

    fn freeze(self, _: Lifecycle) -> Self::ToFreeze {
        let second = DropGuard::new(self.second, |exclusive| exclusive.abort(Lifecycle::new()));
        let first = DropGuard::new(self.first.freeze(Lifecycle::new()), |to_freeze| {
            <_ as slots::Staged>::abort(to_freeze, Lifecycle::new())
        });

        let second = DropGuard::dismiss(second).freeze(Lifecycle::new());
        let first = DropGuard::dismiss(first);
        Staged { first, second }
    }

    fn abort(self, _: Lifecycle) {
        self.first.abort(Lifecycle::new());
        self.second.abort(Lifecycle::new());
    }
}

//--------//
// Staged //
//--------//

/// A [`slots::Staged`] for [`Cons`].
#[derive(Debug)]
pub(crate) struct Staged<F, S> {
    first: F,
    second: S,
}

impl<F, S> slots::Staged for Staged<F, S>
where
    F: slots::Staged,
    S: slots::Staged,
{
    fn commit(self, _: Lifecycle) {
        // Abort `second` if `first` decides to panic.
        let second = DropGuard::new(self.second, |staged| staged.abort(Lifecycle::new()));
        self.first.commit(Lifecycle::new());
        DropGuard::dismiss(second).commit(Lifecycle::new());
    }

    fn abort(self, _: Lifecycle) {
        self.first.abort(Lifecycle::new());
        self.second.abort(Lifecycle::new());
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    use std::{
        num::{NonZeroU32, NonZeroUsize},
        panic::AssertUnwindSafe,
    };

    use diskann::utils::IntoUsize;

    use crate::{
        num::{IdLimit, MaxDegree, Range},
        store::{
            self, Store,
            checked::{self, Checked},
        },
        tag::Tag,
    };

    fn cons_store() -> Store<Cons<Checked, Checked>> {
        let slots = Config::new(checked::Config::new(), checked::Config::new());
        let config =
            store::Config::__exhaustive(NonZeroUsize::new(4).unwrap(), NonZeroU32::new(8).unwrap());

        let id_limit = IdLimit::new(10);
        let layout = store::Layout::new(id_limit, MaxDegree::new(0));
        let store = Store::new(layout, config, slots).unwrap();
        assert_eq!(store.id_limit(), id_limit);

        store
    }

    // To test the publishing, freezing, and staging, we use [`Checked`].
    //
    // By selectively not setting values, we can induce panics during staging and thus check
    // for proper recovery.
    #[test]
    fn cons_staging() {
        let store = cons_store();

        let ids = Range::new(0, store.id_limit().value()).unwrap();
        let guard = store.write_guard().unwrap();

        // Get the two `Checked` slots.
        //
        // Initially, all slots should not be readable.
        let first = store.slots().first().reader(guard.read_guard().share());
        let second = store.slots().second().reader(guard.read_guard().share());

        let assert_all_unreadable = || {
            for id in ids {
                assert!(first.read(id).is_none());
                assert!(second.read(id).is_none());
                assert_eq!(store.can_read_approximate(id.into_usize()), Some(false));
            }
        };

        assert_all_unreadable();

        // Exclusive::drop

        // Now, acquire a slot and drop it without publishing.
        //
        // Everything should remain unreadable.
        let exclusive = store.slot(0).unwrap();
        drop(exclusive);

        assert_all_unreadable();

        // ToPublish::drop
        let mut exclusive = store.slot(0).unwrap();
        exclusive.data().first().set(10);
        exclusive.data().second().set(20);
        drop(exclusive.stage_publish());

        assert_all_unreadable();

        // Now the fun begins!
        //
        // First for freeze - we write the first slot but not the second slot.
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(0).unwrap();
            exclusive.data().first().set(10);

            exclusive.freeze();
        }))
        .unwrap_err();

        checked::assert_value_not_set(result);
        assert_all_unreadable();

        // Now freeze the second slot but not the first.
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(0).unwrap();
            exclusive.data().second().set(10);

            exclusive.freeze();
        }))
        .unwrap_err();

        checked::assert_value_not_set(result);
        assert_all_unreadable();

        // Now try publish - skip the `second`.
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(0).unwrap();
            exclusive.data().first().set(10);
            let _ = exclusive.stage_publish();
        }))
        .unwrap_err();

        checked::assert_value_not_set(result);
        assert_all_unreadable();

        // Finally, skip `first`.
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(0).unwrap();
            exclusive.data().second().set(10);
            let _ = exclusive.stage_publish();
        }))
        .unwrap_err();

        checked::assert_value_not_set(result);
        assert_all_unreadable();

        // After all this, the slot should still be usable.
        let mut exclusive = store.slot(0).unwrap();
        exclusive.data().first().set(10);
        exclusive.data().second().set(20);
        exclusive.stage_publish().publish();

        assert_eq!(first.read(0).unwrap().get(), 10);
        assert_eq!(second.read(0).unwrap().get(), 20);
        assert!(store.can_read_approximate(0).unwrap());
    }

    // Test fail-safe for commit panics.
    //
    // For these tests, we enable the `panic_on_commit` flag in our `cons` stores to
    // verify that *IF* we get a panic there, the corresponding slots get left in the `OWNED`
    // state and are effectively leaked.
    #[test]
    fn test_store_fails_safish() {
        let store = cons_store();
        assert!(store.id_limit().value() > 2);

        let guard = store.write_guard().unwrap();
        let first = store.slots().first().reader(guard.read_guard().share());
        let second = store.slots().second().reader(guard.read_guard().share());

        // Panic during `freeze` //

        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(0).unwrap();
            let data = exclusive.data();
            data.first().set(10);
            data.second().set(20);
            data.second().panic_on_commit();
            exclusive.freeze();
        }))
        .unwrap_err();

        checked::assert_panic_on_commit(result);

        // Here, we're in a partially complete state, the write:
        //
        // * Is visible on the first `Checked`.
        // * Is invisible on the second `Checked`.
        // * Leave the tag in the `OWNED` state.
        assert_eq!(first.read(0).unwrap().get(), 10);
        assert!(second.read(0).is_none());
        assert_eq!(store.tag_for(0), Tag::OWNED);

        // We cannot reacquire this slot.
        //
        // This persists across reclamations.
        assert!(store.slot(0).is_none(), "slot should be effectively leaked");

        // Panic during `publish` //

        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(1).unwrap();
            let data = exclusive.data();
            data.first().set(10);
            data.second().set(20);
            data.second().panic_on_commit();
            let _ = exclusive.stage_publish().publish();
        }))
        .unwrap_err();

        checked::assert_panic_on_commit(result);

        assert_eq!(first.read(1).unwrap().get(), 10);
        assert!(second.read(1).is_none());
        assert_eq!(store.tag_for(1), Tag::OWNED);
        assert!(store.slot(1).is_none(), "slot should be effectively leaked");

        // We also check that this leaked state persists across epoch reclamations.
        //
        // TO do this, we need to drop all active guards.
        drop(first);
        drop(second);
        drop(guard);

        for _ in 0..epoch::Registry::RECLAIM_DEPTH {
            assert_eq!(store.try_drain(), Some(0));
        }

        let guard = store.read_guard().unwrap();
        let first = store.slots().first().reader(guard.share());
        let second = store.slots().second().reader(guard);

        assert_eq!(first.read(0).unwrap().get(), 10);
        assert_eq!(first.read(1).unwrap().get(), 10);
        assert!(second.read(0).is_none());
        assert!(second.read(1).is_none());
        assert_eq!(store.tag_for(0), Tag::OWNED);
        assert_eq!(store.tag_for(1), Tag::OWNED);
        assert_eq!(store.tag_for(2), Tag::AVAILABLE);
    }

    // If `first` panics during commit, nothing becomes readable and `second` is aborted
    // rather than committed. The slot is still leaked.
    #[test]
    fn commit_panic_in_first_aborts_second() {
        let store = cons_store();

        let guard = store.write_guard().unwrap();
        let first = store.slots().first().reader(guard.read_guard().share());
        let second = store.slots().second().reader(guard.read_guard().share());

        // Panic during `freeze` //

        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(0).unwrap();
            let data = exclusive.data();
            data.first().set(10);
            data.second().set(20);
            data.first().panic_on_commit();
            exclusive.freeze();
        }))
        .unwrap_err();

        checked::assert_panic_on_commit(result);

        assert!(first.read(0).is_none());
        assert!(second.read(0).is_none());

        // `first` was left mid-commit while `second` was aborted.
        assert!(!store.slots().first().is_available(0));
        assert!(store.slots().second().is_available(0));

        assert_eq!(store.tag_for(0), Tag::OWNED);
        assert!(store.slot(0).is_none(), "slot should be effectively leaked");

        // Panic during `publish` //

        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(1).unwrap();
            let data = exclusive.data();
            data.first().set(10);
            data.second().set(20);
            data.first().panic_on_commit();
            exclusive.stage_publish().publish();
        }))
        .unwrap_err();

        checked::assert_panic_on_commit(result);

        assert!(first.read(1).is_none());
        assert!(second.read(1).is_none());

        assert!(!store.slots().first().is_available(1));
        assert!(store.slots().second().is_available(1));

        assert_eq!(store.tag_for(1), Tag::OWNED);
        assert!(store.slot(1).is_none(), "slot should be effectively leaked");
    }
}
