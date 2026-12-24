/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! A [`slots::Slots`] for internal to external ID translation.
//!
//! This uses a concretely typed layer held by [`crate::Index`] and a generic layer exposed
//! to the various [`crate::repr::Representation`]s.

use std::{any::Any, cell::UnsafeCell, mem::MaybeUninit, sync::Arc};

use diskann::{error::Infallible, utils::IntoUsize};

use crate::{
    epoch,
    num::IdLimit,
    store::{Lifecycle, slots},
    tag,
};

/// A mapping from internal slot IDs to external IDs of type `I`.
#[derive(Debug)]
pub(crate) struct Ids<I> {
    inner: Arc<Inner<I>>,
}

impl<I> Ids<I> {
    /// Return a [`Reader`] over [`Self`].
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

pub(crate) struct Inner<I> {
    /// THe IDs them-selves.
    ///
    /// Access to the `ids` is gated by [`tag::ReadOnly`] and we rely *heavily* on the
    /// synchronization of [`tags::ReadOnly`] to ensure access is safe.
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

unsafe impl<I> Sync for Inner<I> where I: Sync + Send {}

impl<I> Drop for Inner<I> {
    fn drop(&mut self) {
        use tag::Exhaustive;

        if std::mem::needs_drop::<I>() {
            for (i, slot) in self.ids.iter_mut().enumerate() {
                if let Some(tag) = self.tags.get(i) {
                    match Exhaustive::new(tag) {
                        Exhaustive::Published | Exhaustive::Retiring => {
                            let init = slot.get_mut();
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
        f.debug_struct("Inner").finish_non_exhaustive()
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
        if let Some(tag) = self.inner.tags.get(i)
            && tag == tag::Tag::PUBLISHED
            && let Some(slot) = self.inner.ids.get(i)
        {
            // SAFETY: `i` is in-bounds and is protected by our `epoch::ReadGuard` from
            // concurrent mutation.
            Some(unsafe { slot.get().cast_const().as_ref_unchecked().assume_init_ref() })
        } else {
            None
        }
    }

    /// Return `true` if the index `i` is in-bounds.
    #[inline]
    #[must_use = "this function has no side-effects"]
    pub(crate) fn is_in_bounds(&self, i: usize) -> bool {
        i < self.inner.ids.len()
    }
}

trait Interface: Send + Sync + std::fmt::Debug {
    fn id_limit(&self) -> IdLimit;

    unsafe fn acquire(&self, i: u32) -> Exclusive<'_>;
    unsafe fn reclaim(&self, i: u32);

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
        let slot = unsafe { UnsafeCell::get(&self.ids[i.into_usize()]).as_mut_unchecked() };
        Exclusive::new(slot)
    }

    unsafe fn reclaim(&self, i: u32) {
        unsafe {
            UnsafeCell::get(&self.ids[i.into_usize()])
                .as_mut_unchecked()
                .assume_init_drop()
        };
    }

    fn into_any(self: Arc<Self>) -> Arc<dyn Any + Send + Sync> {
        self
    }
}

//--------//
// Config //
//--------//

#[derive(Debug)]
pub(crate) struct Config {
    create: fn(epoch::RegistryHandle, tag::ReadOnly) -> Slots,
}

impl Config {
    pub(crate) const fn new<I>() -> Self
    where
        I: Send + Sync + 'static,
    {
        Self {
            create: |handle, tags| Slots(Arc::new(Inner::<I>::new(handle, tags))),
        }
    }
}

impl slots::SlotsConfig for Config {
    type Slots = Slots;
    type Error = Infallible;

    unsafe fn build(
        self,
        handle: epoch::RegistryHandle,
        tags: &tag::Authoritative,
    ) -> Result<Slots, Infallible> {
        Ok((self.create)(handle, tags.read_only()))
    }
}

#[derive(Debug)]
pub(crate) struct Slots(Arc<dyn Interface>);

impl Slots {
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

impl slots::Slots for Slots {
    type Exclusive<'a> = Exclusive<'a>;

    fn id_limit(&self) -> IdLimit {
        self.0.id_limit()
    }

    unsafe fn acquire(&self, i: u32, _: Lifecycle) -> Exclusive<'_> {
        unsafe { self.0.acquire(i) }
    }

    unsafe fn retire(&self, _i: u32, _: Lifecycle) {}

    unsafe fn reclaim(&self, i: u32, _: Lifecycle) {
        unsafe { self.0.reclaim(i) }
    }
}

//-----------//
// Exclusive //
//-----------//

trait ErasedId: Send {
    #[must_use]
    fn write(&mut self, id: &mut dyn Any) -> bool;
    unsafe fn drop_written(&mut self);
}

impl<I> ErasedId for MaybeUninit<I>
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
        unsafe { self.assume_init_drop() };
    }
}

pub(crate) struct Exclusive<'a> {
    slot: &'a mut dyn ErasedId,
    written: bool,
}

impl<'a> Exclusive<'a> {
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
    /// # Panics
    ///
    /// Panics if `I` is not the correct id type or if an id has already been written.
    pub(crate) fn write<I>(&mut self, id: I)
    where
        I: 'static,
    {
        if !self.written && self.slot.write(&mut Some(id)) {
            self.written = true;
        } else {
            panic!("invalid ID write");
        }
    }
}

impl<'a> slots::Exclusive for Exclusive<'a> {
    type ToPublish = Staged<'a>;
    type ToFreeze = Noop;

    fn publish(self, _: Lifecycle) -> Staged<'a> {
        if !self.written {
            panic!("attempting to publish an unwritten ID");
        }

        Staged { slot: self.slot }
    }

    fn freeze(self, _: Lifecycle) -> Noop {
        if self.written {
            unsafe { self.slot.drop_written() };
            panic!("external IDs should not be associated with frozen points");
        }
        Noop
    }

    fn abort(self, _: Lifecycle) {
        if self.written {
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

pub(crate) struct Staged<'a> {
    slot: &'a mut dyn ErasedId,
}

impl slots::Staged for Staged<'_> {
    // Nothing to do on commit - the ID is already written.
    fn commit(self, _: Lifecycle) {}

    // Since the slot is already written, we need to drop it when aborting.
    fn abort(self, _: Lifecycle) {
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

    #[test]
    fn concurrent_miri() {
        let store =
    }
}
