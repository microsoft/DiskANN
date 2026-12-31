/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! # EBR lifecycle hooks for [`super::Store`]
//!
//! Please read this section carefully - the protocol is not difficult, but it *is* subtle.
//!
//! The transitions are a simplified version of the protocol described in [`crate::tag`]
//! that storage slots need to implement to be compatible. A state diagram is shown below:
//!
//! ```text
//!         +------------------- `reclaim` ----------------+
//!         |                                              |
//!         V                                              |
//!   +-----------+                                  +----------+
//!   | Available |<---+--------------------+        | Retiring |
//!   +-----------+    |                    |        +----------+
//!     ^   |          |                    |              ^
//!   +-+   |          |                    |              |
//!   |     |       `abort`                 |           `retire`
//!   | `acquire`      |                    |              |
//!   |     |          |                    |              |
//!   |     |    +---------------+          |        +-----------+
//!   |     +--->| Exclusive<'_> |          |        | Published |
//!   |          +---------------+          |        +-----------+
//!   |             |         |             |              ^
//! `abort`      `freeze`  `publish`        |              ∥
//!   |             |         |             |           `commit`
//!   |             V         |    +------------------+    ∥
//!   |  +-----------------+  +--->| Staged (Publish) |====+
//!   +--| Staged (Freeze) |       +------------------+
//!      +-----------------+
//!              ∥
//!           `commit`
//!              ∥
//!              V
//!         +--------+
//!         | Frozen |
//!         +--------+
//! ```
//!
//! ## Readable States
//!
//! * `published`: **New** references to slots may be given out in the "published" state. It is
//!   possible for a transition to go from "published" to "retiring" while references are lent
//!   out. This is fine as long as the lifetime of these references is bounded by a
//!   [`crate::epoch::ReadGuard`]. Using [`super::Store::read_guard`] will provide such a guard.
//!
//! * `frozen`: Since "frozen" is a terminal state, it is safe to give out references to
//!   frozen slots.
//!
//!   Note that "frozen" points differ from normal points in that they are protected from
//!   being retired by the [`super::Store`]. This enables potential optimizations like
//!   pre-loading and then freezing all data to be inserted, allowing safe, concurrency-free
//!   read-only index builds. But for now, it mainly helps with algorithm correctness.
//!
//! ## Writable States
//!
//! * [`Exclusive`]: The exclusive state is a little spooky. Slots can assume that an
//!   [`Exclusive`] for an index `i` is exclusive for its duration. This means that
//!   [`Exclusive`] implementations can lend out mutable references to its contents (for
//!   example, [`super::intrusive::Exclusive::as_mut_slice`]).
//!
//!   Code in [`super`] is very careful to maintain this invariant and all users of
//!   [`Exclusive`] must carefully maintain this as well.
//!
//! * `reclaim`: On a call to [`Slots::reclaim`], implementations may assume exclusive access
//!   to the indicated slot for the duration of the function call.
//!
//! ## Staging States
//!
//! A [`Slots`] may be composed of several sub-slots that cannot change state atomically.
//! Publishing and freezing therefore use a two-phase commit:
//!
//! 1. [`Exclusive::publish`] / [`Exclusive::freeze`] do potentially fallible work and
//!    return a [`Staged`]. Nothing may become readable in this phase since [`Staged::abort`]
//!    returns the slot to "available" immediately without an epoch boundary.
//!
//!    If this phase panics, the implementation must first return its slot to "available"
//!    since [`super::Store`] will hand it out again.
//!
//! 2. [`Staged::commit`] makes data readable and must not panic. If it does, the store leaks
//!    a slot: it remains "owned" forever, sub-slots may be partially readable, and uncommitted
//!    sub-stages are aborted on a best-effort basis. This must remain memory safe.
//!
//! All `abort` methods may run from `Drop` and must not panic.
//!
//! ## Contracts
//!
//! Users of [`Slots`] must ensure that the lifecycle shown above is strictly observed.
//! Furthermore, for [`Exclusive`]s, exactly one of [`Exclusive::publish`],
//! [`Exclusive::freeze`], or [`Exclusive::abort`] is called. For [`Staged`], exactly one
//! of [`Staged::commit`] or [`Staged::abort`] is called except after a commit panic.
//!
//! State transitions are driven by the authoritative [`super::Store`]. Before invoking a
//! transition, the store ensures the slot is not externally available in its previous
//! state. Further, the store commits the destination state only after the lifecycle API call
//! completes.
//!
//! ## Safety Considerations
//!
//! [`SlotsConfig::build`] is expected to receive two additional arguments:
//!
//! * [`epoch::RegistryHandle`]: A handle into the [`epoch::Registry`] used to protect the
//!   constructed [`Slots`]. This allows implementations to check the validity of
//!   [`epoch::ReadGuard`]s via [`epoch::RegistryHandle::assert_guard_belongs`].
//!
//!   Unsafe code may rely on this check and all reader construction paths should use it
//!   as it is cheap.
//!
//! * [`tag::Authoritative`]: A reference to the authoritative tag source for the constructed
//!   [`Slots`]. Implementations can use [`tag::Authoritative::read_only`] to obtain a
//!   read-only, synchronizing view into the authoritative tag collection.

use std::{fmt::Debug, mem::ManuallyDrop};

use crate::{epoch, num::IdLimit, tag};

use super::Lifecycle;

/// A configuration for a [`Slots`].
pub(crate) trait SlotsConfig: Debug {
    /// The type of the resulting [`Slots`].
    type Slots: Slots;

    /// Construction errors.
    type Error: std::error::Error + Send + Sync + 'static;

    /// Construct [`Self::Slots`].
    ///
    /// The [`IdLimit`] for the resulting store can be obtained from `tags.id_limit()`.
    ///
    /// # Safety
    ///
    /// This assumes that the resulting [`Slots`] is embedded in a [`crate::store::Store`]
    /// and that the following hold:
    ///
    /// * `handle` is an [`epoch::RegistryHandle`] into the [`epoch::Registry`] in the
    ///   containing `Store`.
    ///
    /// * `tags` is the [`tag::Authoritative`] collection in the containing `Store`.
    unsafe fn build(
        self,
        handle: epoch::RegistryHandle,
        tags: &tag::Authoritative,
    ) -> Result<Self::Slots, Self::Error>;
}

/// A lifecycle backend for [`super::Store`]'s EBR scheme.
///
/// See the [module level documentation](self) for details.
pub(crate) trait Slots: Debug + 'static {
    /// The writable [`Exclusive`] slot.
    type Exclusive<'a>: Exclusive;

    /// Return the exclusive upper bound for indices provided to this API.
    ///
    /// Callers should ensure that indices are in the range `[0..self.id_limit())`.
    fn id_limit(&self) -> IdLimit;

    /// Immediately transition slot `i` from the "available" state to the "exclusive" state.
    ///
    /// Implementations may panic when `i` is out-of-bounds, but must not rely on
    /// `i < Self::id_limit` for memory safety.
    ///
    /// # Safety
    ///
    /// Callers must ensure **all** of the following:
    ///
    /// 1. The slot is in the implicit "available" state according to the [module docs](self).
    ///
    /// 2. Access to slot `i` is exclusive before invoking this method and that exclusivity
    ///    is maintained until a final terminal method ([`Exclusive::abort`],
    ///    [`Staged::commit`], or [`Staged::abort`]) returns, or forever if the slot is
    ///    leaked per (4).
    ///
    /// 3. Exactly one of the [`Exclusive`] terminal methods is called. The [`Exclusive`]
    ///    **may not** be dropped or forgotten without one of these methods being called.
    ///
    /// 4. Either exactly one of the [`Staged`] terminal methods is called on a staged
    ///    [`Exclusive::ToPublish`] / [`Exclusive::ToFreeze`] or this slot gets permanently
    ///    removed from recycling.
    ///
    ///    The latter must only occur if a [`Staged::commit`] panics.
    unsafe fn acquire(&self, i: u32, _: Lifecycle) -> Self::Exclusive<'_>;

    /// Transition slot `i` from the "published" state to the "retiring" state.
    ///
    /// Implementations may panic when `i` is out-of-bounds, but must not rely on
    /// `i < Self::id_limit` for memory safety.
    ///
    /// # Safety
    ///
    /// The slot is in the implicit "published" state.
    unsafe fn retire(&self, i: u32, _: Lifecycle);

    /// Transition slot `i` from the "retiring" state to the "available" state.
    ///
    /// Implementations may panic when `i` is out-of-bounds, but must not rely on
    /// `i < Self::id_limit` for memory safety.
    ///
    /// # Safety
    ///
    /// Callers must ensure **all** of the following:
    ///
    /// 1. The slot is in the implicit "retiring" state.
    ///
    /// 2. All [`crate::epoch::ReadGuard`]s for this [`Slots`] that could have obtained a
    ///    reference while this slot was in the "published" state have been dropped.
    ///
    /// # Panics
    ///
    /// The authoritative tag for slot `i` is [`tag::Tag::OWNED`] for the duration of this
    /// call. If this method panics, the slot is permanently leaked and its tag remains
    /// `OWNED`. Implementations must remain memory safe in this case and must not treat
    /// `OWNED` slots as initialized when cleaning up.
    unsafe fn reclaim(&self, i: u32, _: Lifecycle);
}

/// A writable slot for [`Slots`].
///
/// [`Exclusive`]s may assume that they have exclusive ownership of their slots for their
/// duration in accordance with [`Slots::acquire`].
pub(crate) trait Exclusive: Debug {
    /// The [`Staged`] for publishing.
    type ToPublish: Staged;

    /// The [`Staged`] for freezing.
    type ToFreeze: Staged;

    /// Perform the first stage of publishing and return a [`Staged`] commit.
    ///
    /// Data must not yet be marked as "published".
    #[must_use = "one of the `Staged` terminal methods must be called"]
    fn publish(self, _: Lifecycle) -> Self::ToPublish;

    /// Perform the first stage of freezing and return a [`Staged`] commit.
    ///
    /// Data must not yet be marked as "frozen".
    #[must_use = "one of the `Staged` terminal methods must be called"]
    fn freeze(self, _: Lifecycle) -> Self::ToFreeze;

    /// Abort any action, returning the slot to "available".
    fn abort(self, _: Lifecycle);
}

/// The first stage in a two-stage commit.
///
/// See the [Staging States](self#staging-states) section of the module docs for the panic
/// requirements on [`Self::commit`] and [`Self::abort`].
pub(crate) trait Staged: Debug {
    /// Commit the stage, marking the slot as readable.
    fn commit(self, _: Lifecycle);

    /// Abort the staged commit, leaving slots in an "available" state.
    fn abort(self, _: Lifecycle);
}

//---------------------//
// Transaction Support //
//---------------------//

/// The [`Exclusive`] trait requires one of the terminal methods to be called and does not
/// require that implementation to take action on `Drop`, making it tricky to use for
/// multi-stage operations.
///
/// This struct comes to the rescue: it works as both a drop-guard for an [`Exclusive`]
/// and a safe way to transition to [`Staged`] with its friend [`TxStaged`].
#[derive(Debug)]
pub(super) struct TxExclusive<T: Exclusive>(ManuallyDrop<T>);

impl<T> TxExclusive<T>
where
    T: Exclusive,
{
    /// Create a new `TxExclusive` around `exclusive`.
    ///
    /// When dropped, [`Exclusive::abort`] will be called.
    pub(super) fn new(exclusive: T) -> Self {
        Self(ManuallyDrop::new(exclusive))
    }

    /// Complete the first commit phase, handing `Drop` responsibility to [`TxStaged`].
    pub(super) fn publish(self, lifecycle: Lifecycle) -> TxStaged<T::ToPublish> {
        TxStaged::new(self.dismiss().publish(lifecycle))
    }

    /// Complete the first commit phase, handing `Drop` responsibility to [`TxStaged`].
    pub(super) fn freeze(self, lifecycle: Lifecycle) -> TxStaged<T::ToFreeze> {
        TxStaged::new(self.dismiss().freeze(lifecycle))
    }

    fn dismiss(self) -> T {
        // Suppress drop.
        let mut me = ManuallyDrop::new(self);

        // SAFETY: This is safe because we've taken ownership of the `TxExclusive`.
        unsafe { ManuallyDrop::take(&mut me.0) }
    }
}

impl<T> std::ops::Deref for TxExclusive<T>
where
    T: Exclusive,
{
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> std::ops::DerefMut for TxExclusive<T>
where
    T: Exclusive,
{
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

impl<T> Drop for TxExclusive<T>
where
    T: Exclusive,
{
    fn drop(&mut self) {
        // SAFETY: `TxExclusive` is in the process of being dropped.
        <_ as Exclusive>::abort(unsafe { ManuallyDrop::take(&mut self.0) }, Lifecycle::new())
    }
}

/// A drop guard for [`Staged`].
///
/// See also: [`TxExclusive`].
#[derive(Debug)]
pub(super) struct TxStaged<T: Staged>(ManuallyDrop<T>);

impl<T> TxStaged<T>
where
    T: Staged,
{
    /// Create a new `TxStaged` around `staged`.
    ///
    /// When dropped, [`Staged::abort`] will be called.
    pub(super) fn new(staged: T) -> Self {
        Self(ManuallyDrop::new(staged))
    }

    /// Complete the transaction.
    pub(super) fn commit(self, lifecycle: Lifecycle) {
        <_ as Staged>::commit(self.dismiss(), lifecycle)
    }

    /// Dismiss the guard, returning the inner [`Staged`].
    pub(super) fn dismiss(self) -> T {
        // Suppress drop.
        let mut me = ManuallyDrop::new(self);

        // SAFETY: `me` is never dropped, so the inner value is taken exactly once.
        unsafe { ManuallyDrop::take(&mut me.0) }
    }
}

impl<T> Drop for TxStaged<T>
where
    T: Staged,
{
    fn drop(&mut self) {
        // SAFETY: `TxStaged` is in the process of being dropped.
        <_ as Staged>::abort(unsafe { ManuallyDrop::take(&mut self.0) }, Lifecycle::new())
    }
}
