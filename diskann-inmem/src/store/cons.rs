/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! A [`slots::Slots`] that combines two other [`slots::Slots`].
//!
//! See: <https://en.wikipedia.org/wiki/Cons>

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
    ($($Ts:ident),+ $(,)?) => {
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
                let build = ops::Build { handle, tags };

                let cons = Map::new(self).try_apply(&build)?;

                let limits: [IdLimit; _] = cons
                    .by_ref()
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
                self.0.id_limit()
            }

            unsafe fn acquire(&self, i: u32, _: Lifecycle) -> Self::Exclusive<'_> {
                Map::new(self).apply(&unsafe { ops::Acquire::new(i) }).into_inner()
            }

            unsafe fn retire(&self, i: u32, _: Lifecycle) {
                Map::new(self).apply(&unsafe { ops::Retire::new(i) });
            }

            unsafe fn reclaim(&self, i: u32, _: Lifecycle) {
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
                    .apply(&ops::WrapTxExclusive)
                    .apply(&ops::Publish)
                    .apply(&ops::Dismiss)
                    .into_inner()
            }

            fn freeze(self, _: Lifecycle) -> Self::ToFreeze {
                // See the description in `publish` for what's happening.
                Map::new(self)
                    .apply(&ops::WrapTxExclusive)
                    .apply(&ops::Freeze)
                    .apply(&ops::Dismiss)
                    .into_inner()
            }

            fn abort(self, _: Lifecycle) {
                Map::new(self).apply(&ops::WrapTxExclusive);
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
                    .apply(&ops::WrapTxStaged)
                    .apply(&ops::Commit);
            }

            fn abort(self, _: Lifecycle) {
                Map::new(self).apply(&ops::WrapTxStaged);
            }
        }
    }
}

cons!(T0, T1);
cons!(T0, T1, T2);

//-----------//
// Operators //
//-----------//

mod ops {
    use super::*;

    /// Operator for [`slots::SlotsConfig::build`]
    pub(super) struct Build<'a> {
        pub(super) handle: epoch::RegistryHandle,
        pub(super) tags: &'a tag::Authoritative,
    }

    impl<T> TryApply<Build<'_>> for T
    where
        T: slots::SlotsConfig,
    {
        type Output = T::Slots;
        type Error = T::Error;

        fn try_apply(self, op: &Build<'_>) -> Result<T::Slots, T::Error> {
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
            unsafe { self.acquire(op.0, Lifecycle::new()) }
        }
    }

    /// Operator for [`slots::Slots::retire`].
    pub(super) struct Retire(u32);

    impl Retire {
        pub(super) unsafe fn new(slot: u32) -> Self {
            Self(slot)
        }
    }

    impl<'a, T> Apply<Retire> for &'a T
    where
        T: slots::Slots,
    {
        type Output = ();

        fn apply(self, op: &Retire) {
            unsafe { self.retire(op.0, Lifecycle::new()) }
        }
    }

    /// Operator for [`slots::Slots::reclaim`].
    pub(super) struct Reclaim(u32);

    impl Reclaim {
        pub(super) unsafe fn new(slot: u32) -> Self {
            Self(slot)
        }
    }

    impl<'a, T> Apply<Reclaim> for &'a T
    where
        T: slots::Slots,
    {
        type Output = ();

        fn apply(self, op: &Reclaim) {
            unsafe { self.reclaim(op.0, Lifecycle::new()) }
        }
    }

    /// Operator for [`slots::TxExclusive::new`].
    pub(super) struct WrapTxExclusive;

    impl<T> Apply<WrapTxExclusive> for T
    where
        T: slots::Exclusive,
    {
        type Output = slots::TxExclusive<T>;

        fn apply(self, _: &WrapTxExclusive) -> slots::TxExclusive<T> {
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
    pub(super) struct WrapTxStaged;

    impl<T> Apply<WrapTxStaged> for T
    where
        T: slots::Staged,
    {
        type Output = slots::TxStaged<T>;

        fn apply(self, _: &WrapTxStaged) -> slots::TxStaged<T> {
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

        fn apply(self, _: &Commit) -> () {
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
                        "first slots has {first} but entry {index} as {item}"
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

    fn cons_store() -> Store<(Checked, Checked)> {
        let slots = (checked::Config::new(), checked::Config::new());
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
        let first = store.slots().0.reader(guard.read_guard().share());
        let second = store.slots().1.reader(guard.read_guard().share());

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
        exclusive.data().0.set(10);
        exclusive.data().1.set(20);
        drop(exclusive.stage_publish());

        assert_all_unreadable();

        // Now the fun begins!
        //
        // First for freeze - we write the first slot but not the second slot.
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(0).unwrap();
            exclusive.data().0.set(10);

            exclusive.freeze();
        }))
        .unwrap_err();

        checked::assert_value_not_set(result);
        assert_all_unreadable();

        // Now freeze the second slot but not the first.
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(0).unwrap();
            exclusive.data().1.set(10);

            exclusive.freeze();
        }))
        .unwrap_err();

        checked::assert_value_not_set(result);
        assert_all_unreadable();

        // Now try publish - skip the `second`.
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(0).unwrap();
            exclusive.data().0.set(10);
            let _ = exclusive.stage_publish();
        }))
        .unwrap_err();

        checked::assert_value_not_set(result);
        assert_all_unreadable();

        // Finally, skip `first`.
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(0).unwrap();
            exclusive.data().1.set(10);
            let _ = exclusive.stage_publish();
        }))
        .unwrap_err();

        checked::assert_value_not_set(result);
        assert_all_unreadable();

        // After all this, the slot should still be usable.
        let mut exclusive = store.slot(0).unwrap();
        exclusive.data().0.set(10);
        exclusive.data().1.set(20);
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
        let first = store.slots().0.reader(guard.read_guard().share());
        let second = store.slots().1.reader(guard.read_guard().share());

        // Panic during `freeze` //

        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(0).unwrap();
            let data = exclusive.data();
            data.0.set(10);
            data.1.set(20);
            data.1.panic_on_commit();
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
            data.0.set(10);
            data.1.set(20);
            data.1.panic_on_commit();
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
        let first = store.slots().0.reader(guard.share());
        let second = store.slots().1.reader(guard);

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
        let first = store.slots().0.reader(guard.read_guard().share());
        let second = store.slots().1.reader(guard.read_guard().share());

        // Panic during `freeze` //

        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(0).unwrap();
            let data = exclusive.data();
            data.0.set(10);
            data.1.set(20);
            data.0.panic_on_commit();
            exclusive.freeze();
        }))
        .unwrap_err();

        checked::assert_panic_on_commit(result);

        assert!(first.read(0).is_none());
        assert!(second.read(0).is_none());

        // `first` was left mid-commit while `second` was aborted.
        assert!(!store.slots().0.is_available(0));
        assert!(store.slots().1.is_available(0));

        assert_eq!(store.tag_for(0), Tag::OWNED);
        assert!(store.slot(0).is_none(), "slot should be effectively leaked");

        // Panic during `publish` //

        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(1).unwrap();
            let data = exclusive.data();
            data.0.set(10);
            data.1.set(20);
            data.0.panic_on_commit();
            exclusive.stage_publish().publish();
        }))
        .unwrap_err();

        checked::assert_panic_on_commit(result);

        assert!(first.read(1).is_none());
        assert!(second.read(1).is_none());

        assert!(!store.slots().0.is_available(1));
        assert!(store.slots().1.is_available(1));

        assert_eq!(store.tag_for(1), Tag::OWNED);
        assert!(store.slot(1).is_none(), "slot should be effectively leaked");
    }
}
