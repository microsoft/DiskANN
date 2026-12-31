/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Slots for internal to external ID mapping.
//!
//! Currently only externally supplied data has an internal to external ID mapping. This
//! means that "frozen" points have no such mapping and it is only safe to read a stored
//! external ID if its tag is [`tag::Tag::PUBLISHED`].
//!
//! When tearing down IDs in drop, slots in the [`tag::Tag::PUBLISHED`] or
//! [`tag::Tag::RETIRING`] state are dropped. The latter is needed because retirement does
//! not eagerly reclaim memory. If the parent store is dropped while slots are still retiring,
//! it is both safe and necessary to drop these slots.
//!
//! As a handy map:
//!
//! * [`Ids`]: Concretely typed ID translation protected by EBR. Use [`Ids::reader`] to
//!   access the stored IDs.
//!
//! * [`Untyped`]: The implementation of [`slots::Slots`] for use in data stores. Use
//!   [`Untyped::typed`] to get a typed [`Ids`] handle.
//!
//! * [`Inner`]: The backend type shared by [`Ids`] and [`Untyped`] where the IDs actually
//!   live.
//!
//! * [`Config`]: A [`slots::SlotsConfig`] for making [`Untyped`].
//!
//! * [`Exclusive`]: A [`slots::Exclusive`] that enforces that IDs are correctly provided
//!   when publishing and IDs are *not* provided when freezing.

use std::{any::Any, cell::UnsafeCell, mem::MaybeUninit, sync::Arc};

use diskann::{error::Infallible, utils::IntoUsize};
use thiserror::Error;

use crate::{
    epoch,
    num::IdLimit,
    store::{Lifecycle, slots},
    tag,
};

/// A mapping from internal slot IDs to external IDs of type `I`.
///
/// This is managed by a [`crate::store::Store`] but indirectly through [`Untyped`].
/// Use [`Untyped::typed`] to reify the type parameter.
#[derive(Debug)]
pub(crate) struct Ids<I> {
    inner: Arc<Inner<I>>,
}

impl<I> Ids<I> {
    /// Return a [`Reader`] over [`Self`]. The reader is keyed by slot IDs and returns
    /// the external ID if one is mapped.
    ///
    /// # Panics
    ///
    /// Panics if `guard` does not belong to `self`'s [`epoch::Registry`].
    pub(crate) fn reader<'a>(&'a self, guard: epoch::ReadGuard<'a>) -> Reader<'a, I> {
        self.inner.handle.assert_guard_belongs(&guard);
        Reader {
            inner: &self.inner,
            _guard: guard,
        }
    }
}

/// The shared inner layer of [`Ids`] and [`Untyped`].
pub(crate) struct Inner<I> {
    /// The IDs themselves.
    ///
    /// Access to `ids` is gated by [`tag::ReadOnly`]: a slot may only be read while its
    /// tag is [`tag::Tag::PUBLISHED`].
    ids: Vec<UnsafeCell<MaybeUninit<I>>>,

    /// The parent registry.
    ///
    /// This **must** be a handle to the [`epoch::Registry`] in the [`crate::store::Store`]
    /// driving `self`.
    handle: epoch::RegistryHandle,

    /// The parent tags.
    ///
    /// This **must** be a handle to the [`tag::Authoritative`] in the [`crate::store::Store`]
    /// driving `self`.
    tags: tag::ReadOnly,
}

impl<I> Inner<I> {
    fn new(handle: epoch::RegistryHandle, tags: tag::ReadOnly) -> Self {
        let limit = tags.id_limit().value();
        Self {
            ids: std::iter::repeat_with(|| UnsafeCell::new(MaybeUninit::uninit()))
                .take(limit.into_usize())
                .collect(),
            handle,
            tags,
        }
    }
}

// SAFETY: IDs written into [`Inner`] by one thread are read by other threads and potentially
// dropped by other threads, so `I` must be `Send`.
//
// Likewise, multiple threads may read from an [`Inner`], so `I` must be `Sync`.
//
// The `Slots` protocol ensures accesses to the `Ids` is properly synchronized, so `Inner`
// can be `Sync`.
unsafe impl<I> Sync for Inner<I> where I: Send + Sync {}

impl<I> Drop for Inner<I> {
    fn drop(&mut self) {
        use tag::Exhaustive;

        if std::mem::needs_drop::<I>() {
            for (i, slot) in self.ids.iter_mut().enumerate() {
                if let Some(tag) = self.tags.get_acquire(i) {
                    match Exhaustive::new(tag) {
                        Exhaustive::Published | Exhaustive::Retiring | Exhaustive::Protected => {
                            let init = slot.get_mut();

                            // SAFETY: Following the `Slots` protocol, any slot tagged as
                            // `published` has been initialized and is safe to drop.
                            //
                            // Slots tagged as `retiring` are likewise valid. Since we are
                            // in `drop`, these slots will not be drained for full reclamation
                            // so it's our responsibility to drop them.
                            //
                            // Finally, slots tagged as `protected` should not occur, but if
                            // they do, they have been fully written and thus need to be
                            // dropped.
                            unsafe { init.assume_init_drop() };
                        }
                        Exhaustive::Frozen
                        | Exhaustive::Available
                        | Exhaustive::Owned
                        | Exhaustive::Invalid(_) => {}
                    }
                }
            }
        }
    }
}

/// We need to be careful to not touch the internal data at all.
impl<I> std::fmt::Debug for Inner<I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ids::Inner").finish_non_exhaustive()
    }
}

/// A reader into [`Ids`].
#[derive(Debug)]
pub(crate) struct Reader<'a, I> {
    inner: &'a Inner<I>,
    _guard: epoch::ReadGuard<'a>,
}

impl<'a, I> Reader<'a, I> {
    /// Attempt to read the value at index `i`. This can fail for any of the
    /// following reasons:
    ///
    /// 1. Index `i` is out-of-bounds.
    /// 2. The read cannot be guaranteed to be race-free.
    #[inline]
    pub(crate) fn read(&self, i: u32) -> Option<&I> {
        let i = i.into_usize();

        // It's very important that we only check `Tag::PUBLISHED` ids.
        //
        // Frozen points do not have IDs and thus it would be invalid to read from them.
        if let Some(tag) = self.inner.tags.get_acquire(i)
            && tag == tag::Tag::PUBLISHED
            && let Some(slot) = self.inner.ids.get(i)
        {
            let ptr = slot.get().cast_const();

            // SAFETY: `i` is in-bounds. For a slot to be in the `published` state, it must
            // have gone through a successful `acquire -> publish` sequence. Since we hold
            // an `epoch::ReadGuard`, this slot will not be mutated by any other thread.
            //
            // Additionally, the `Acquire` read on `ReadOnly` synchronizes with publish, so
            // we are guaranteed to see the results of that publish.
            //
            // So forming a reference is safe.
            let init = unsafe { ptr.as_ref_unchecked() };

            // SAFETY: Following above, our `Exclusive` guarantees that a successful
            // `acquire -> publish` sequence initializes this slot.
            Some(unsafe { init.assume_init_ref() })
        } else {
            None
        }
    }
}

/// Internal trait interface bridging [`Inner`] to [`Untyped`].
trait Interface: Send + Sync + std::fmt::Debug {
    /// Return the [`IdLimit`].
    ///
    /// See: [`slots::Slots::id_limit`].
    fn id_limit(&self) -> IdLimit;

    /// Acquire slot `i`.
    ///
    /// # Safety
    ///
    /// This has the same safety requirements as [`slots::Slots::acquire`].
    unsafe fn acquire(&self, i: u32) -> Exclusive<'_>;

    /// Reclaim slot `i`. At this stage, it's safe to drop the ID in this slot.
    ///
    /// # Safety
    ///
    /// This has the same safety requirements as [`slots::Slots::reclaim`].
    unsafe fn reclaim(&self, i: u32);

    /// Return `self` as an [`Any`] in preparation for reification.
    ///
    /// See: [`Untyped::typed`].
    fn into_any(self: Arc<Self>) -> Arc<dyn Any + Send + Sync>;
}

impl<I> Interface for Inner<I>
where
    I: Send + Sync + 'static,
{
    fn id_limit(&self) -> IdLimit {
        self.tags.id_limit()
    }

    unsafe fn acquire(&self, i: u32) -> Exclusive<'_> {
        let ptr = UnsafeCell::get(&self.ids[i.into_usize()]);

        // SAFETY: The `Slots` protocol requires this only be called when no thread can be
        // reading this value and guarantees the callee has exclusive ownership over the slot.
        //
        // Our implementation of `Reader` is consistent with the parent protocol so won't
        // attempt to read this slot.
        //
        // Thus, it's safe to acquire exclusive ownership but not to read (which we don't)
        // because the value is uninitialized.
        //
        // `Exclusive` will ensure that either a safe initialized value gets written, or a
        // graceful rollback happens.
        let slot = unsafe { ptr.as_mut_unchecked() };
        Exclusive::new(slot)
    }

    unsafe fn reclaim(&self, i: u32) {
        let ptr = UnsafeCell::get(&self.ids[i.into_usize()]);

        // SAFETY: The `Slots` protocol requires this only be called when no other
        // thread can be reading from this value and guarantees the callee has exclusive
        // ownership for drop.
        //
        // Our implementation of `Reader` is consistent with the parent protocol so won't
        // attempt to read this slot.
        //
        // As such, it is safe to form a mutable reference.
        let init = unsafe { ptr.as_mut_unchecked() };

        // SAFETY: The `Slots` protocol requires that `reclaim` is paired with a successful
        // preceding `acquire -> publish` transition. Since `Exclusive` guarantees that a
        // successful `acquire -> publish` writes into the slot, the value is initialized.
        unsafe { init.assume_init_drop() }
    }

    fn into_any(self: Arc<Self>) -> Arc<dyn Any + Send + Sync> {
        self
    }
}

//--------//
// Config //
//--------//

/// A [`slots::SlotsConfig`] for [`Untyped`].
#[derive(Debug)]
pub(crate) struct Config {
    create: fn(epoch::RegistryHandle, tag::ReadOnly) -> Untyped,
}

impl Config {
    /// Create a new [`Config`].
    ///
    /// This will create an [`Untyped`] that reifies to [`Ids<I>`].
    ///
    /// See: [`Untyped::typed`].
    pub(crate) const fn new<I>() -> Self
    where
        I: Send + Sync + 'static,
    {
        Self {
            create: |handle, tags| Untyped(Arc::new(Inner::<I>::new(handle, tags))),
        }
    }
}

impl slots::SlotsConfig for Config {
    type Slots = Untyped;
    type Error = Infallible;

    unsafe fn build(
        self,
        handle: epoch::RegistryHandle,
        tags: &tag::Authoritative,
    ) -> Result<Untyped, Infallible> {
        Ok((self.create)(handle, tags.read_only()))
    }
}

//---------//
// Untyped //
//---------//

/// An untyped [`slots::Slots`] for internal to external ID translation.
///
/// This is untyped in an attempt to avoid unnecessary monomorphizations in
/// [`crate::store::Store`]s driving a series of [`slots::Slots`].
///
/// [`Untyped::typed`] can be used to retrieve a concrete [`Ids`].
#[derive(Debug)]
pub(crate) struct Untyped(Arc<dyn Interface>);

impl Untyped {
    /// Return an [`Ids`] if `I` is the correct type parameter for the concrete backing store.
    ///
    /// This will succeed if `I` is the same type as was provided to [`Config::new`].
    pub(crate) fn typed<I>(&self) -> Option<Ids<I>>
    where
        I: Send + Sync + 'static,
    {
        self.0
            .clone()
            .into_any()
            .downcast::<Inner<I>>()
            .ok()
            .map(|inner| Ids { inner })
    }
}

impl slots::Slots for Untyped {
    type Exclusive<'a> = Exclusive<'a>;

    fn id_limit(&self) -> IdLimit {
        self.0.id_limit()
    }

    unsafe fn acquire(&self, i: u32, _: Lifecycle) -> Exclusive<'_> {
        // SAFETY: Inherited from caller.
        unsafe { self.0.acquire(i) }
    }

    unsafe fn retire(&self, _i: u32, _: Lifecycle) {
        // Since we mirror the authoritative tag store, there is nothing to do in `retire`.
    }

    unsafe fn reclaim(&self, i: u32, _: Lifecycle) {
        // SAFETY: Inherited from caller.
        unsafe { self.0.reclaim(i) }
    }
}

//-----------//
// Exclusive //
//-----------//

/// The ids implementation of [`slots::Exclusive`].
///
/// The goal with this implementation is to avoid allocating despite writing into a
/// dynamically typed ID slot.
///
/// To do this, we eagerly write the ID value provided (if it's the correct type) at most
/// once to the backing slot even before transitioning to a staged commit to keep from
/// needing to buffer the ID locally.
///
/// On aborts, it's our responsibility to drop the ID in its slot.
///
/// Even though this is running potentially untrusted code, it's the same as if we buffered
/// the ID locally: it would still need to get dropped somehow.
pub(crate) struct Exclusive<'a> {
    /// The actual slot where the ID is stored.
    slot: &'a mut dyn ErasedId,

    /// Whether the Id has been written.
    ///
    /// This is used to ensure that IDs are written at most once and that during publishing,
    /// the ID was indeed written.
    written: bool,
}

impl<'a> Exclusive<'a> {
    /// Create a new `Exclusive` directly over `slot`.
    fn new<I>(slot: &'a mut MaybeUninit<I>) -> Self
    where
        I: Send + 'static,
    {
        Self {
            slot,
            written: false,
        }
    }

    /// Write `id` into the backing store.
    ///
    /// # Errors
    ///
    /// Returns [`WriteError::IncorrectType`] if `I` is not the configured ID type, or
    /// [`WriteError::AlreadyWritten`] if an ID has already been written.
    pub(crate) fn write<I>(&mut self, id: I) -> Result<(), WriteError>
    where
        I: 'static,
    {
        if self.written {
            std::hint::cold_path();
            Err(WriteError::AlreadyWritten)
        } else if self.slot.write(&mut Some(id)) {
            self.written = true;
            Ok(())
        } else {
            Err(WriteError::IncorrectType)
        }
    }
}

#[derive(Debug, Error)]
pub(crate) enum WriteError {
    #[error("and ID was already written")]
    AlreadyWritten,
    #[error("incorrect type")]
    IncorrectType,
}

diskann::convert_error!(WriteError);

/// A dynamically typed ID slot.
///
/// # Safety
///
/// Implementations must ensure that if [`Self::write`] returns `true` that a single following
/// call to [`Self::drop_written`] is safe.
unsafe trait ErasedId: Send {
    /// Try to write an ID into the slot. Argument `id` is expected to be `Some(I)`.
    ///
    /// The callee is under no obligation to drop any existing data in the slot.
    #[must_use]
    fn write(&mut self, id: &mut dyn Any) -> bool;

    /// Drop the value in the slot.
    ///
    /// # Safety
    ///
    /// This must be directly preceded by a call to [`Self::write`] that returned `true`
    /// with no intervening calls to [`Self::drop_written`].
    unsafe fn drop_written(&mut self);
}

// SAFETY: `write` returns `true` only if the slot was initialized.
unsafe impl<I> ErasedId for MaybeUninit<I>
where
    I: Send + 'static,
{
    fn write(&mut self, id: &mut dyn Any) -> bool {
        match id.downcast_mut::<Option<I>>().and_then(Option::take) {
            Some(id) => {
                MaybeUninit::write(self, id);
                true
            }
            None => false,
        }
    }

    unsafe fn drop_written(&mut self) {
        // SAFETY: Inherited from caller.
        unsafe { self.assume_init_drop() };
    }
}

impl<'a> slots::Exclusive for Exclusive<'a> {
    type ToPublish = Staged<'a>;
    type ToFreeze = Noop;

    #[expect(
        clippy::panic,
        reason = "it is an internal bug to forget to write an ID"
    )]
    fn publish(self, _: Lifecycle) -> Staged<'a> {
        if !self.written {
            panic!("attempting to publish an unwritten ID");
        }

        // SAFETY: `self.written` is true, so the slot holds an initialized ID and it is safe
        // to call `ErasedId::drop_written` on `slot`.
        unsafe { Staged::new(self.slot) }
    }

    #[expect(
        clippy::panic,
        reason = "it is an internal to try to assign an ID to a frozen point"
    )]
    fn freeze(self, _: Lifecycle) -> Noop {
        if self.written {
            // SAFETY: We've written to the slot, so it's valid.
            //
            // We are aborting the transaction so no one should try to read the dropped slot.
            unsafe { self.slot.drop_written() };
            panic!("external IDs should not be associated with frozen points");
        }
        Noop
    }

    fn abort(self, _: Lifecycle) {
        if self.written {
            // SAFETY: We've written to the slot, so it's valid.
            //
            // The transaction is being aborted so no one should try to read the dropped slot.
            unsafe { self.slot.drop_written() };
        }
    }
}

impl std::fmt::Debug for Exclusive<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Exclusive")
            .field("written", &self.written)
            .finish_non_exhaustive()
    }
}

//--------//
// Staged //
//--------//

/// A [`slots::Staged`] write.
///
/// # Invariants
///
/// It must be safe to call [`ErasedId::drop_written`] on the contained slot.
pub(crate) struct Staged<'a> {
    slot: &'a mut dyn ErasedId,
}

impl<'a> Staged<'a> {
    /// # Safety
    ///
    /// It must be safe to call [`ErasedId::drop_written`] on `slot`.
    unsafe fn new(slot: &'a mut dyn ErasedId) -> Self {
        Self { slot }
    }
}

impl slots::Staged for Staged<'_> {
    // Nothing to do on commit - the ID is already written.
    fn commit(self, _: Lifecycle) {}

    // Since the slot is already written, we need to drop it when aborting.
    fn abort(self, _: Lifecycle) {
        // SAFETY: Inherited from `Self::new`.
        unsafe { self.slot.drop_written() }
    }
}

impl std::fmt::Debug for Staged<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Staged").finish_non_exhaustive()
    }
}

//------//
// Noop //
//------//

#[derive(Debug)]
pub(crate) struct Noop;

impl slots::Staged for Noop {
    fn commit(self, _: Lifecycle) {}
    fn abort(self, _: Lifecycle) {}
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    use std::{
        assert_matches,
        num::{NonZeroU32, NonZeroUsize},
        panic::AssertUnwindSafe,
        sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    };

    use diskann::utils::IntoUsize;
    use hashbrown::{HashMap, HashSet};

    use crate::{
        num::{IdLimit, MaxDegree, Range},
        store::{self, Store},
        test::panic_message,
    };

    fn create_store<T>(id_limit: IdLimit) -> Store<Untyped>
    where
        T: Send + Sync + 'static,
    {
        let slots = Config::new::<T>();
        let config = store::Config::__exhaustive(
            NonZeroUsize::new(16).unwrap(),
            NonZeroU32::new(4).unwrap(),
        );

        let layout = store::Layout::new(id_limit, MaxDegree::new(0));
        Store::new(layout, config, slots).unwrap()
    }

    #[test]
    fn test_invariants() {
        let store = create_store::<Box<usize>>(IdLimit::new(6));

        let guard = store.write_guard().unwrap();

        // Trying to publish without writing an ID should panic but leave everything in
        // a valid state.
        let err = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let exclusive = store.slot(&guard, 0).unwrap();

            // Panics!
            let _ = exclusive.protect();
        }))
        .unwrap_err();

        assert_eq!(panic_message(&err), "attempting to publish an unwritten ID",);

        // Try to reuse the slot. In this case, trying to freeze a point with a written ID
        // should panic and still leave us in a valid state.
        let err = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let mut exclusive = store.slot(&guard, 0).unwrap();
            exclusive.data().write(Box::new(42usize)).unwrap();

            // Panics!
            exclusive.freeze();
        }))
        .unwrap_err();

        assert_eq!(
            panic_message(&err),
            "external IDs should not be associated with frozen points",
        );

        // Now we set the store with a frozen point, a published point, a retired point,
        // and an owned point. Make sure the `Reader` agrees and importantly, `Drop` will
        // clean up retired points.
        store.slot(&guard, 0).unwrap().freeze();

        let mut e = store.slot(&guard, 1).unwrap();
        e.data().write(Box::new(1usize)).unwrap();
        e.protect().publish();

        let mut e = store.slot(&guard, 2).unwrap();
        e.data().write(Box::new(2usize)).unwrap();
        e.protect().publish();

        store.retire(&guard, 2).unwrap();

        let _held = store.slot(&guard, 3);

        assert!(store.slots().typed::<String>().is_none());

        let ids = store.slots().typed::<Box<usize>>().unwrap();
        let reader = ids.reader(guard.read_guard().share());

        assert!(reader.read(0).is_none());
        assert_eq!(**reader.read(1).unwrap(), 1);
        assert!(reader.read(2).is_none());
        assert!(reader.read(3).is_none());

        // drop `ids` last so that `Ids` outlives the store.
        drop(_held);
        drop(guard);
        drop(reader);
        drop(store);
        drop(ids);
    }

    // External IDs must only be visible once a slot is fully published. A `PROTECTED`
    // slot's data is readable, but its ID must not be. Dropping the `Protected` must retire
    // the slot and eventually drop its ID.
    #[test]
    fn protected_ids_are_not_readable() {
        let store = create_store::<Arc<usize>>(IdLimit::new(2));
        let ids = store.slots().typed::<Arc<usize>>().unwrap();

        let published = Arc::new(0usize);
        let dropped = Arc::new(1usize);

        {
            let guard = store.write_guard().unwrap();
            let reader = ids.reader(guard.read_guard().share());

            // Protect then publish.
            let mut e = store.slot(&guard, 0).unwrap();
            e.data().write(published.clone()).unwrap();
            let protected = e.protect();

            assert_eq!(store.tag_for(0), tag::Tag::PROTECTED);
            assert!(
                reader.read(0).is_none(),
                "protected IDs must not be readable"
            );

            protected.publish();
            assert_eq!(**reader.read(0).unwrap(), 0);

            // Protect then drop.
            let mut e = store.slot(&guard, 1).unwrap();
            e.data().write(dropped.clone()).unwrap();
            drop(e.protect());

            assert_eq!(store.tag_for(1), tag::Tag::RETIRING);
            assert!(reader.read(1).is_none());
        }

        assert_eq!(
            Arc::strong_count(&dropped),
            2,
            "retired IDs live until reclaimed"
        );
        assert_eq!(store.drain_all(), 1);
        assert_eq!(store.tag_for(1), tag::Tag::AVAILABLE);
        assert_eq!(Arc::strong_count(&dropped), 1, "reclamation drops the ID");
        assert_eq!(Arc::strong_count(&published), 2);

        drop(store);
        drop(ids);
        assert_eq!(Arc::strong_count(&published), 1);
    }

    // A pathological struct that panics on drop.
    //
    // This tests our handling of IDs whose `Drop` panics during reclamation.
    struct PanicOnDrop {
        armed: Arc<AtomicBool>,
        _payload: Box<u32>,
    }

    impl PanicOnDrop {
        fn new(armed: Arc<AtomicBool>, payload: u32) -> Self {
            Self {
                armed,
                _payload: Box::new(payload),
            }
        }
    }

    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            if self.armed.load(Ordering::Relaxed) {
                panic!("panicking on drop");
            }
        }
    }

    // Here - we test a nasty situation where an ID panics when dropped, particularly when
    // being reclaimed.
    //
    // If a panic happens during drop in reclamation, we need to:
    //
    // 1. Leak the slot. For multi-stage drops, we don't know what has completed and what
    //    has not. To be conservative, we have to treat the entire slot as dead.
    //
    // 2. Leave the leaked slot in such a state that we don't double-drop in `Inner`.
    #[test]
    fn no_double_drop() {
        let armed = Arc::new(AtomicBool::new(true));
        let store = create_store::<PanicOnDrop>(IdLimit::new(10));

        {
            let guard = store.write_guard().unwrap();
            for i in 0..4 {
                let mut slot = store.slot(&guard, i).unwrap();
                slot.data()
                    .write(PanicOnDrop::new(armed.clone(), i))
                    .unwrap();
                slot.protect().publish();
            }

            store.retire(&guard, 0).unwrap();
            store.retire(&guard, 1).unwrap();
        }

        // Attempt to reclaim IDs, panicking when reclaiming.
        assert_eq!(store.try_drain(), Some(0));
        assert_eq!(store.try_drain(), Some(0));
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let _ = store.try_drain();
        }))
        .unwrap_err();

        armed.store(false, Ordering::Relaxed);

        assert_eq!(panic_message(&result), "panicking on drop");

        // We expect slot 0 to have panicked and thus be left in the `OWNED` state.
        assert_eq!(
            store.tag_for(0),
            tag::Tag::OWNED,
            "slots that panic during reclamation should be leaked"
        );

        assert_eq!(
            store.tag_for(1),
            tag::Tag::RETIRING,
            "remaining slots stay queued in the drain and are left as `RETIRING`"
        );

        // Slot 1 is not leaked: it will either be reclaimed by a later drain or dropped by
        // `Inner::drop`. Dropping the store here exercises the latter.
    }

    // Test that debug prints don't dump the entire container.
    //
    // The only safe way to do so would be to acquire an epoch guard, which a raw
    // container cannot do.
    #[test]
    fn test_debug() {
        let store = create_store::<Box<usize>>(IdLimit::new(10));
        let Untyped(inner) = store.slots();

        let dbg = format!("{:?}", inner);
        assert_eq!(dbg, "ids::Inner { .. }",);

        let guard = store.write_guard().unwrap();
        let mut exclusive = store.slot(&guard, 0).unwrap();
        let dbg = format!("{:?}", exclusive.data());
        assert_eq!(dbg, "Exclusive { written: false, .. }");
    }

    // This test uses a combination of readers, writers, and retirers in a loop with
    // non-trivial IDs. With a high preemption rate, Miri will catch many concurrency issues.
    #[test]
    fn concurrent_miri() {
        let id_limit = if cfg!(miri) {
            IdLimit::new(10)
        } else {
            IdLimit::new(100)
        };
        let store = create_store::<Box<usize>>(id_limit);

        let range = Range::new(0, id_limit.value()).unwrap();
        let ids = store.slots().typed::<Box<usize>>().unwrap();

        // Verify our default state.
        {
            let guard = store.write_guard().unwrap();
            let reader = ids.reader(guard.read_guard().share());
            for i in range {
                assert!(reader.read(i).is_none());
            }

            assert!(
                reader.read(id_limit.value() + 1000).is_none(),
                "out of bounds reads should not panic"
            );

            // freeze some IDs.
            let mut frozen = Vec::new();
            for _ in 0..3 {
                let exclusive = store.acquire(&guard).unwrap();
                frozen.push(exclusive.slot());
                exclusive.freeze();
            }

            for f in frozen {
                assert!(
                    reader.read(f).is_none(),
                    "frozen points do not have an external ID"
                );
            }
        }

        let done = AtomicBool::new(false);

        let reads = AtomicUsize::new(0);
        let writes = AtomicUsize::new(0);

        struct Bounds {
            reads: usize,
            writes: usize,
            retires: usize,
        }

        let bounds = if cfg!(miri) {
            Bounds {
                reads: 50,
                writes: 50,
                retires: 10,
            }
        } else {
            Bounds {
                reads: 10000,
                writes: 10000,
                retires: 100,
            }
        };

        // Begin the concurrent loop.
        let (reads, writes) = std::thread::scope(|s| {
            // Reader.
            let reader = s.spawn(|| {
                let mut seen = HashMap::<u32, HashSet<usize>>::new();
                while !done.load(Ordering::Relaxed) {
                    let reader = ids.reader(store.read_guard().unwrap());
                    for i in range {
                        if let Some(value) = reader.read(i) {
                            seen.entry(i).or_insert_with(HashSet::new).insert(**value);
                        }
                    }

                    reads.fetch_add(1, Ordering::Relaxed);
                }

                seen
            });

            let writer = s.spawn(|| {
                let mut count = 0;
                let mut set = HashMap::<u32, HashSet<usize>>::new();

                enum State {
                    Succeed,
                    Fail0,
                    Fail1,
                    Fail2,
                }

                let mut state = State::Succeed;

                while !done.load(Ordering::Relaxed) {
                    let write_guard = store.write_guard().unwrap();
                    if let Some(mut data) = store.acquire(&write_guard) {
                        match state {
                            State::Succeed => {
                                // Providing the incorrect type should fail non-catastrophically.
                                assert_matches!(
                                    data.data().write(()),
                                    Err(WriteError::IncorrectType)
                                );

                                data.data().write(Box::new(count)).unwrap();
                                set.entry(data.slot())
                                    .or_insert_with(HashSet::new)
                                    .insert(count);

                                // Try several bad writes to ensure that we don't corrupt
                                // the state on invalid operations.
                                assert_matches!(
                                    data.data().write(()),
                                    Err(WriteError::AlreadyWritten)
                                );

                                count += 1;
                                data.protect().publish();
                                writes.fetch_add(1, Ordering::Relaxed);
                                state = State::Fail0;
                            }
                            // Fail via drop in `Exclusive` before writing anything
                            State::Fail0 => {
                                // Do nothing - dropping the slot and aborting the operation.
                                state = State::Fail1;
                            }
                            // Fail via drop in `Exclusive` after writing something
                            State::Fail1 => {
                                data.data().write(Box::new(count)).unwrap();
                                state = State::Fail2;
                            }
                            State::Fail2 => {
                                // Stage the publish but don't commit.
                                data.data().write(Box::new(count)).unwrap();
                                let _protected = data.protect();
                                state = State::Succeed;
                            }
                        }
                    }
                }

                set
            });

            s.spawn(|| {
                let mut retires = 0;
                let mut cursor = 0;
                loop {
                    {
                        let guard = store.write_guard().unwrap();

                        let _ = store.retire(&guard, cursor);
                        cursor += 1;
                        if cursor == store.id_limit().value().into_usize() {
                            cursor = 0;
                        }
                    }

                    if let Some(retired) = store.try_drain()
                        && retired != 0
                    {
                        retires += 1;
                    }

                    let reads = reads.load(Ordering::Relaxed);
                    let writes = writes.load(Ordering::Relaxed);

                    if reads > bounds.reads && writes > bounds.writes && retires > bounds.retires {
                        done.store(true, Ordering::Relaxed);
                        break;
                    }

                    std::thread::yield_now();
                }
            });

            let reads = reader.join().unwrap();
            let writes = writer.join().unwrap();

            (reads, writes)
        });

        for (slot, observations) in reads {
            let written = &writes[&slot];
            assert!(observations.is_subset(written));
        }

        let mut retired = 0;

        // Now we retire everything that is still published, reclaim everything, and ensure
        // that all slots are still reusable.
        {
            let guard = store.write_guard().unwrap();
            for id in 0..id_limit.value() {
                match tag::Exhaustive::new(store.tag_for(id)) {
                    tag::Exhaustive::Frozen | tag::Exhaustive::Available => { /* nothing to do */ }
                    tag::Exhaustive::Retiring => {
                        retired += 1;
                    }
                    tag::Exhaustive::Published => {
                        store.retire(&guard, id.into_usize()).unwrap();
                        retired += 1;
                    }
                    tag::Exhaustive::Owned => panic!("no tag should be left in the Owned state"),
                    tag::Exhaustive::Protected => {
                        panic!("even during failure, a slot should not be left as \"protected\"")
                    }
                    tag::Exhaustive::Invalid(code) => panic!("invalid tag: {}", code),
                }
            }
        }

        let mut reclaimed = 0;
        for _ in 0..epoch::Registry::RECLAIM_DEPTH {
            reclaimed += store.try_drain().expect("epoch advancement should succeed");
        }

        assert_eq!(reclaimed, retired);

        // Make sure that all slots can be reused.
        let write_guard = store.write_guard().unwrap();
        for id in 0..id_limit.value() {
            match tag::Exhaustive::new(store.tag_for(id)) {
                tag::Exhaustive::Frozen => {}
                tag::Exhaustive::Available => {
                    let mut exclusive = store.slot(&write_guard, id).unwrap();
                    exclusive.data().write(Box::new(id as usize)).unwrap();
                    exclusive.protect().publish();
                }
                other => panic!("invalid state: {:?}", other),
            }
        }
    }
}
