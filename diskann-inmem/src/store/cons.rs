/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! [`slots::Slots`] for tuples!
//!
//! The outer shell is generated using a macro, but the heavy lifting is done by [`Apply`],
//! [`TryApply`], and [`Map`].
//!
//! See [`ops`] for the individual operations.

use diskann::{ANNError, ANNResult};
use diskann_utils::lazy_format;

use crate::{
    epoch,
    num::IdLimit,
    store::{Lifecycle, slots},
    tag,
    tuple::{Apply, Map, TryApply},
};

macro_rules! cons {
    // Base case
    ($T0:ident, $T1:ident $(,)?) => {
        cons!(@impl $T0, $T1);
    };
    // Recursive case
    ($T:ident, $($Ts:ident),* $(,)?) => {
        cons!($($Ts,)*);
        cons!(@impl $T, $($Ts,)*);
    };
    // Impl
    (@impl $($Ts:ident),+ $(,)?) => {
        /// Tuple slots-config.
        impl<$($Ts,)+> slots::SlotsConfig for ($($Ts,)+)
        where
            $($Ts: slots::SlotsConfig,)+
        {
            type Slots = ($($Ts::Slots,)+);
            type Error = ANNError;

            unsafe fn build(
                self,
                handle: epoch::RegistryHandle,
                tags: &tag::Authoritative,
            ) -> Result<Self::Slots, Self::Error> {
                // Build all the sub-slots.
                let cons = Map::new(self).try_apply(
                    // SAFETY: Inherited from caller.
                    &unsafe { ops::Build::new(handle, tags) }
                )?;

                // Verify that all slots return the same `IdLimit`.
                let limits: [IdLimit; _] = cons
                    .as_ref()
                    .apply(&ops::GetIdLimit)
                    .into_inner()
                    .into();

                ops::check_limits(&limits)?;
                Ok(cons.into_inner())
            }
        }

        impl<$($Ts,)+> slots::Slots for ($($Ts,)+)
        where
            $($Ts: slots::Slots,)+
        {
            type Exclusive<'a> = ($($Ts::Exclusive<'a>,)+);

            fn id_limit(&self) -> IdLimit {
                // We verified that all slots have the same limit.
                //
                // Assume that the first one speaks for all.
                self.0.id_limit()
            }

            unsafe fn acquire(&self, i: u32, _: Lifecycle) -> Self::Exclusive<'_> {
                // SAFETY: Inherited from caller.
                Map::new(self).apply(&unsafe { ops::Acquire::new(i) }).into_inner()
            }

            unsafe fn retire(&self, i: u32, _: Lifecycle) {
                // SAFETY: Inherited from caller.
                Map::new(self).apply(&unsafe { ops::Retire::new(i) });
            }

            unsafe fn reclaim(&self, i: u32, _: Lifecycle) {
                // SAFETY: Inherited from caller.
                Map::new(self).apply(&unsafe { ops::Reclaim::new(i) });
            }
        }

        impl<$($Ts,)+> slots::Exclusive for ($($Ts,)+)
        where
            $($Ts: slots::Exclusive,)+
        {
            type ToPublish = ($($Ts::ToPublish,)+);
            type ToFreeze = ($($Ts::ToFreeze,)+);

            fn publish(self, _: Lifecycle) -> Self::ToPublish {
                // What's happening here is subtle:
                //
                // 1. All members get wrapped in `TxExclusive`. This operation is infallible
                //    and arms automatic "abort on drop".
                //
                // 2. The first stage of the publishing transaction runs. This executes
                //    member by member. Each processed member is wrapped in a `TxStaged`.
                //
                //    At any point if a panic occurs, the processed members will be aborted
                //    by `TxStaged`'s drop logic while the unprocessed members are still in
                //    `TxExclusive` and thus will be aborted as well.
                //
                // 3. Once all members have staged successfully, the entire stack is dismissed
                //    which is an infallible operation.
                Map::new(self)
                    .apply(&ops::NewTxExclusive)
                    .apply(&ops::Publish)
                    .apply(&ops::Dismiss)
                    .into_inner()
            }

            fn freeze(self, _: Lifecycle) -> Self::ToFreeze {
                // See the description in `publish` for what's happening.
                Map::new(self)
                    .apply(&ops::NewTxExclusive)
                    .apply(&ops::Freeze)
                    .apply(&ops::Dismiss)
                    .into_inner()
            }

            fn abort(self, _: Lifecycle) {
                // Use the `Drop` in `slots::TxExclusive`.
                Map::new(self).apply(&ops::NewTxExclusive);
            }
        }

        impl<$($Ts,)+> slots::Staged for ($($Ts,)+)
        where
            $($Ts: slots::Staged,)+
        {
            fn commit(self, _: Lifecycle) {
                // Like `Exclusive::publish`, this is a multi-step process with rollback.
                //
                // 1. Arm all members with a `TxStaged` to abort when dropped.
                // 2. Call `TxStaged::commit` one by one. If a panic occurs, all remaining
                //    unprocessed members will be aborted.
                Map::new(self)
                    .apply(&ops::NewTxStaged)
                    .apply(&ops::Commit);
            }

            fn abort(self, _: Lifecycle) {
                // Use the `Drop` in `slots::TxStaged`.
                Map::new(self).apply(&ops::NewTxStaged);
            }
        }
    };
}

cons!(T0, T1, T2);

//-----------//
// Operators //
//-----------//

mod ops {
    use super::*;

    /// Operator for [`slots::SlotsConfig::build`]
    pub(super) struct Build<'a> {
        handle: epoch::RegistryHandle,
        tags: &'a tag::Authoritative,
    }

    impl<'a> Build<'a> {
        /// # Safety
        ///
        /// This has the same safety conditions as [`slots::SlotsConfig::build`].
        pub(super) unsafe fn new(
            handle: epoch::RegistryHandle,
            tags: &'a tag::Authoritative,
        ) -> Self {
            Self { handle, tags }
        }
    }

    impl<T> TryApply<Build<'_>> for T
    where
        T: slots::SlotsConfig,
    {
        type Output = T::Slots;
        type Error = T::Error;

        fn try_apply(self, op: &Build<'_>) -> Result<T::Slots, T::Error> {
            // SAFETY: Inherited from `Self::new`
            unsafe { self.build(op.handle.clone(), op.tags) }
        }
    }

    /// Operator for [`slots::Slots::id_limit`]
    pub(super) struct GetIdLimit;

    impl<T> Apply<GetIdLimit> for &T
    where
        T: slots::Slots,
    {
        type Output = IdLimit;

        fn apply(self, _: &GetIdLimit) -> IdLimit {
            self.id_limit()
        }
    }

    /// Operator for [`slots::Slots::acquire`].
    pub(super) struct Acquire(u32);

    impl Acquire {
        /// # Safety
        ///
        /// This has the same pre-conditions as [`slots::Slots::acquire`] and may only be
        /// applied to slots managed by the same [`crate::store::Store`].
        pub(super) unsafe fn new(slot: u32) -> Self {
            Self(slot)
        }
    }

    impl<'a, T> Apply<Acquire> for &'a T
    where
        T: slots::Slots,
    {
        type Output = T::Exclusive<'a>;

        fn apply(self, op: &Acquire) -> T::Exclusive<'a> {
            // SAFETY: Inherited from `Self::new`.
            unsafe { self.acquire(op.0, Lifecycle::new()) }
        }
    }

    /// Operator for [`slots::Slots::retire`].
    pub(super) struct Retire(u32);

    impl Retire {
        /// # Safety
        ///
        /// This has the same pre-conditions as [`slots::Slots::retire`] and may only be
        /// applied to slots managed by the same [`crate::store::Store`].
        pub(super) unsafe fn new(slot: u32) -> Self {
            Self(slot)
        }
    }

    impl<T> Apply<Retire> for &T
    where
        T: slots::Slots,
    {
        type Output = ();

        fn apply(self, op: &Retire) {
            // SAFETY: Inherited from `Self::new`.
            unsafe { self.retire(op.0, Lifecycle::new()) }
        }
    }

    /// Operator for [`slots::Slots::reclaim`].
    pub(super) struct Reclaim(u32);

    impl Reclaim {
        /// # Safety
        ///
        /// This has the same pre-conditions as [`slots::Slots::reclaim`] and may only be
        /// applied to slots managed by the same [`crate::store::Store`].
        pub(super) unsafe fn new(slot: u32) -> Self {
            Self(slot)
        }
    }

    impl<T> Apply<Reclaim> for &T
    where
        T: slots::Slots,
    {
        type Output = ();

        fn apply(self, op: &Reclaim) {
            // SAFETY: Inherited from `Self::new`.
            unsafe { self.reclaim(op.0, Lifecycle::new()) }
        }
    }

    /// Operator for [`slots::TxExclusive::new`].
    pub(super) struct NewTxExclusive;

    impl<T> Apply<NewTxExclusive> for T
    where
        T: slots::Exclusive,
    {
        type Output = slots::TxExclusive<T>;

        fn apply(self, _: &NewTxExclusive) -> slots::TxExclusive<T> {
            slots::TxExclusive::new(self)
        }
    }

    /// Operator for [`slots::TxExclusive::publish`].
    pub(super) struct Publish;

    impl<T> Apply<Publish> for slots::TxExclusive<T>
    where
        T: slots::Exclusive,
    {
        type Output = slots::TxStaged<T::ToPublish>;

        fn apply(self, _: &Publish) -> slots::TxStaged<T::ToPublish> {
            self.publish(Lifecycle::new())
        }
    }

    /// Operator for [`slots::TxExclusive::freeze`].
    pub(super) struct Freeze;

    impl<T> Apply<Freeze> for slots::TxExclusive<T>
    where
        T: slots::Exclusive,
    {
        type Output = slots::TxStaged<T::ToFreeze>;

        fn apply(self, _: &Freeze) -> slots::TxStaged<T::ToFreeze> {
            self.freeze(Lifecycle::new())
        }
    }

    /// Operator for [`slots::TxStaged::new`].
    pub(super) struct NewTxStaged;

    impl<T> Apply<NewTxStaged> for T
    where
        T: slots::Staged,
    {
        type Output = slots::TxStaged<T>;

        fn apply(self, _: &NewTxStaged) -> slots::TxStaged<T> {
            slots::TxStaged::new(self)
        }
    }

    /// Operator for [`slots::TxStaged::dismiss`].
    pub(super) struct Dismiss;

    impl<T> Apply<Dismiss> for slots::TxStaged<T>
    where
        T: slots::Staged,
    {
        type Output = T;

        fn apply(self, _: &Dismiss) -> T {
            self.dismiss()
        }
    }

    /// Operator for [`slots::TxStaged::commit`].
    pub(super) struct Commit;

    impl<T> Apply<Commit> for slots::TxStaged<T>
    where
        T: slots::Staged,
    {
        type Output = ();

        fn apply(self, _: &Commit) {
            self.commit(Lifecycle::new())
        }
    }

    pub(super) fn check_limits(limits: &[IdLimit]) -> ANNResult<()> {
        if let Some((first, rest)) = limits.split_first() {
            for (i, item) in rest.iter().enumerate() {
                if item != first {
                    let first = *first;
                    let item = *item;
                    let index = i + 1;

                    return Err(ANNError::message(lazy_format!(
                        move,
                        "first slots have {first} but entry {index} has {item}"
                    )));
                }
            }
        }
        Ok(())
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

    // For these tests, we use a three-layer store since it provides better coverage of the
    // transactional portion of staging and committing.
    fn cons_store() -> Store<(Checked, Checked, Checked)> {
        let slots = (
            checked::Config::new(),
            checked::Config::new(),
            checked::Config::new(),
        );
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

        // Get the three `Checked` slots.
        //
        // Initially, all slots should not be readable.
        let first = store.slots().0.reader(guard.read_guard().share());
        let second = store.slots().1.reader(guard.read_guard().share());
        let third = store.slots().2.reader(guard.read_guard().share());

        let assert_all_unreadable = || {
            for id in ids {
                assert!(first.read(id).is_none());
                assert!(second.read(id).is_none());
                assert!(third.read(id).is_none());
                assert_eq!(store.can_read_approximate(id.into_usize()), Some(false));
            }
        };

        assert_all_unreadable();

        // Exclusive::drop

        // Now, acquire a slot and drop it without publishing.
        //
        // Everything should remain unreadable.
        let exclusive = store.slot(&guard, 0).unwrap();
        drop(exclusive);

        assert_all_unreadable();

        let mut exclusive = store.slot(&guard, 0).unwrap();
        exclusive.data().0.set(10);
        exclusive.data().1.set(20);
        exclusive.data().2.set(30);
        drop(exclusive);

        assert_all_unreadable();

        // Now the fun begins!
        //
        // First for freeze - we write the first slot but not the second slot.
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(&guard, 0).unwrap();
            exclusive.data().0.set(10);

            exclusive.freeze();
        }))
        .unwrap_err();

        checked::assert_value_not_set(result);
        assert_all_unreadable();

        // Later stages should be cleared if an earlier one panics.
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(&guard, 0).unwrap();
            exclusive.data().0.set(10);
            exclusive.data().2.set(30);

            exclusive.freeze();
        }))
        .unwrap_err();

        checked::assert_value_not_set(result);
        assert_all_unreadable();

        // Now - set data into the second slot.
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(&guard, 0).unwrap();
            exclusive.data().1.set(20);

            exclusive.freeze();
        }))
        .unwrap_err();

        checked::assert_value_not_set(result);
        assert_all_unreadable();

        // Finally, write to the last slot.
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(&guard, 0).unwrap();
            exclusive.data().2.set(30);

            exclusive.freeze();
        }))
        .unwrap_err();

        checked::assert_value_not_set(result);
        assert_all_unreadable();

        // Now try publish - skip the `second`.
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(&guard, 0).unwrap();
            exclusive.data().0.set(10);
            exclusive.data().2.set(30);
            let _ = exclusive.protect();
        }))
        .unwrap_err();

        checked::assert_value_not_set(result);
        assert_all_unreadable();

        // Skip `first`.
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(&guard, 0).unwrap();
            exclusive.data().1.set(20);
            let _ = exclusive.protect();
        }))
        .unwrap_err();

        checked::assert_value_not_set(result);
        assert_all_unreadable();

        // Skip the `third`.
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(&guard, 0).unwrap();
            exclusive.data().2.set(30);
            let _ = exclusive.protect();
        }))
        .unwrap_err();

        checked::assert_value_not_set(result);
        assert_all_unreadable();

        // After all this, the slot should still be usable.
        let mut exclusive = store.slot(&guard, 0).unwrap();
        exclusive.data().0.set(10);
        exclusive.data().1.set(20);
        exclusive.data().2.set(30);
        exclusive.protect().publish();

        assert_eq!(first.read(0).unwrap().get(), 10);
        assert_eq!(second.read(0).unwrap().get(), 20);
        assert_eq!(third.read(0).unwrap().get(), 30);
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
        assert!(store.id_limit().value() > 4);

        let guard = store.write_guard().unwrap();
        let first = store.slots().0.reader(guard.read_guard().share());
        let second = store.slots().1.reader(guard.read_guard().share());
        let third = store.slots().2.reader(guard.read_guard().share());

        // Panic during `freeze` //

        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(&guard, 0).unwrap();
            let data = exclusive.data();
            data.0.set(10);
            data.1.set(20);
            data.2.set(30);
            data.1.panic_on_commit();
            exclusive.freeze();
        }))
        .unwrap_err();

        checked::assert_panic_on_commit(result);

        // Here, we're in a partially complete state, the write:
        //
        // * Is visible on the first `Checked`.
        // * Is invisible on the second `Checked`.
        // * Leaves the tag in the `OWNED` state.
        assert_eq!(first.read(0).unwrap().get(), 10);
        assert!(second.read(0).is_none());
        assert!(third.read(0).is_none());

        assert!(!store.slots().0.is_available(0), "first slot was committed",);
        assert!(
            !store.slots().1.is_available(0),
            "second slot was left mid-commit",
        );
        assert!(store.slots().2.is_available(0), "third slot was aborted",);

        assert_eq!(store.tag_for(0), Tag::OWNED);

        // We cannot reacquire this slot.
        //
        // This persists across reclamations.
        assert!(
            store.slot(&guard, 0).is_none(),
            "slot should be effectively leaked"
        );

        // Panic during `publish` //

        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(&guard, 1).unwrap();
            let data = exclusive.data();
            data.0.set(10);
            data.1.set(20);
            data.2.set(30);
            data.1.panic_on_commit();
            let _ = exclusive.protect().publish();
        }))
        .unwrap_err();

        checked::assert_panic_on_commit(result);

        assert_eq!(first.read(1).unwrap().get(), 10);
        assert!(second.read(1).is_none());
        assert!(third.read(1).is_none());

        assert!(!store.slots().0.is_available(1), "first slot was committed",);
        assert!(
            !store.slots().1.is_available(1),
            "second slot was left mid-commit",
        );
        assert!(store.slots().2.is_available(1), "third slot was aborted",);

        assert_eq!(store.tag_for(1), Tag::OWNED);
        assert!(
            store.slot(&guard, 1).is_none(),
            "slot should be effectively leaked"
        );

        // We also check that this leaked state persists across epoch reclamations.
        //
        // To do this, we need to drop all active guards.
        drop(first);
        drop(second);
        drop(third);
        drop(guard);

        for _ in 0..epoch::Registry::RECLAIM_DEPTH {
            assert_eq!(store.try_drain(), Some(0));
        }

        let guard = store.read_guard().unwrap();
        let first = store.slots().0.reader(guard.share());
        let second = store.slots().1.reader(guard.share());
        let third = store.slots().2.reader(guard);

        assert_eq!(first.read(0).unwrap().get(), 10);
        assert_eq!(first.read(1).unwrap().get(), 10);
        assert!(second.read(0).is_none());
        assert!(second.read(1).is_none());
        assert!(third.read(0).is_none());
        assert!(third.read(1).is_none());
        assert_eq!(store.tag_for(0), Tag::OWNED);
        assert_eq!(store.tag_for(1), Tag::OWNED);
        assert_eq!(store.tag_for(2), Tag::AVAILABLE);
    }

    // Dropping a `Protected` must retire every component of a composite store, and each
    // component must be reclaimable afterwards.
    #[test]
    fn cons_protected_drop_retires() {
        let store = cons_store();

        {
            let guard = store.write_guard().unwrap();
            let first = store.slots().0.reader(guard.read_guard().share());
            let second = store.slots().1.reader(guard.read_guard().share());
            let third = store.slots().2.reader(guard.read_guard().share());

            let mut exclusive = store.slot(&guard, 0).unwrap();
            exclusive.data().0.set(10);
            exclusive.data().1.set(20);
            exclusive.data().2.set(30);
            let protected = exclusive.protect();

            // All components are readable while protected.
            assert_eq!(store.tag_for(0), Tag::PROTECTED);
            assert_eq!(first.read(0).unwrap().get(), 10);
            assert_eq!(second.read(0).unwrap().get(), 20);
            assert_eq!(third.read(0).unwrap().get(), 30);

            drop(protected);

            // All components are retired.
            assert_eq!(store.tag_for(0), Tag::RETIRING);
            assert!(first.read(0).is_none());
            assert!(second.read(0).is_none());
            assert!(third.read(0).is_none());
        }

        assert_eq!(store.drain_all(), 1);
        assert_eq!(store.tag_for(0), Tag::AVAILABLE);
        assert!(store.slots().0.is_available(0));
        assert!(store.slots().1.is_available(0));
        assert!(store.slots().2.is_available(0));

        // The slot can be reused. `Checked` verifies the full lifecycle on acquisition.
        let guard = store.write_guard().unwrap();
        let mut exclusive = store.slot(&guard, 0).unwrap();
        exclusive.data().0.set(11);
        exclusive.data().1.set(21);
        exclusive.data().2.set(31);
        exclusive.protect().publish();
        assert_eq!(store.tag_for(0), Tag::PUBLISHED);
    }
}
