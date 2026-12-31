/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{
    num::NonZeroUsize,
    sync::atomic::{AtomicUsize, Ordering},
};

use super::{Error, Kind, Site};

/// A pause or fault to inject into an operation.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Haunt<'a> {
    /// Fire on the `after`-th distance computed by the search accessor.
    ///
    /// For inserts, this fires during the initial candidate search, before any edges
    /// are formed. The count restarts for each search accessor that is created.
    FaultQueryDistance { after: NonZeroUsize, kind: Kind },

    /// Fire on the `after`-th distance computed by the prune accessor.
    ///
    /// The count restarts for each prune accessor that is created.
    FaultPruneDistance { after: NonZeroUsize, kind: Kind },

    /// Pause at [`Site::SetPreAcquisition`], then resume or fire `fault`.
    PauseSetPreAcquisition {
        pause: &'a Pause,
        fault: Option<Kind>,
    },

    /// Pause at [`Site::SetPostAcquisition`], then resume or fire `fault`.
    PauseSetPostAcquisition {
        pause: &'a Pause,
        fault: Option<Kind>,
    },

    /// Pause at [`Site::SetPostProtection`], then resume or fire `fault`.
    PauseSetPostProtection {
        pause: &'a Pause,
        fault: Option<Kind>,
    },

    /// Pause at [`Site::CreateSearchAccessor`], then resume or fire `fault`.
    PauseCreateSearchAccessor {
        pause: &'a Pause,
        fault: Option<Kind>,
    },
}

impl Haunt<'_> {
    /// Convenience constructor for [`Haunt::FaultQueryDistance`].
    pub(crate) fn fault_query_distance(after: NonZeroUsize, kind: Kind) -> Self {
        Self::FaultQueryDistance { after, kind }
    }

    /// Convenience constructor for [`Haunt::FaultPruneDistance`].
    pub(crate) fn fault_prune_distance(after: NonZeroUsize, kind: Kind) -> Self {
        Self::FaultPruneDistance { after, kind }
    }

    /// If `self` targets `site`, pause and then resume or fault.
    pub(super) fn pause(&self, site: Site) -> Result<(), Error> {
        match (self, site) {
            (Self::PauseSetPreAcquisition { pause, fault }, Site::SetPreAcquisition)
                | (Self::PauseSetPostAcquisition { pause, fault }, Site::SetPostAcquisition)
                | (Self::PauseSetPostProtection { pause, fault }, Site::SetPostProtection)
                | (Self::PauseCreateSearchAccessor { pause, fault }, Site::CreateSearchAccessor)
                => {
                pause.wait(*fault, site)
            },
            _ => Ok(())
        }
    }

    /// Create a [`Trigger`] if `self` targets `site`.
    pub(super) fn trigger(&self, site: Site) -> Option<Trigger> {
        match (self, site) {
            (Self::FaultQueryDistance { after, kind }, Site::QueryDistance)
            | (Self::FaultPruneDistance { after, kind }, Site::PruneDistance) => {
                Some(Trigger::new(*after, *kind, site))
            },
            _ => None,
        }
    }
}

//---------//
// Trigger //
//---------//

/// An armed countdown that fires a fault of a given [`Kind`] at a given [`Site`].
#[derive(Debug)]
pub(super) struct Trigger {
    countdown: Countdown,
    kind: Kind,
    site: Site,
}

impl Trigger {
    /// Create an armed [`Trigger`] that fires on the `after`-th call to [`Self::check`].
    pub(super) fn new(after: NonZeroUsize, kind: Kind, site: Site) -> Self {
        Self {
            countdown: Countdown::new(after),
            kind,
            site,
        }
    }

    /// Count one event, returning an error (or panicking) if this event fires the fault.
    pub(super) fn check(&self) -> Result<(), Error> {
        if self.countdown.decrement() {
            Err(self.kind.fire(self.site))
        } else {
            Ok(())
        }
    }
}

/// An atomic countdown that notifies the caller once when it hits zero and then remains
/// disabled.
#[derive(Debug)]
pub(super) struct Countdown(AtomicUsize);

impl Countdown {
    /// Create a countdown that fires on the `count`-th decrement.
    pub(super) fn new(count: NonZeroUsize) -> Self {
        Self(AtomicUsize::new(count.get()))
    }

    /// Permanently disable the countdown.
    pub(super) fn disable(&self) {
        self.0.store(0, Ordering::Relaxed);
    }

    /// Decrement the countdown.
    ///
    /// Returns `true` only if this decrement causes the countdown to hit 0.
    #[must_use = "countdowns are meant to trigger an error deep in call stack"]
    pub(super) fn decrement(&self) -> bool {
        let mut current = self.0.load(Ordering::Relaxed);
        loop {
            if current == 0 {
                return false;
            }

            match self.0.compare_exchange(
                current,
                current - 1,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return current == 1,
                Err(actual) => current = actual,
            }
        }
    }
}

//---------//
// Pausing //
//---------//

/// A single-use rendezvous between a haunted operation and the test controlling it.
#[derive(Debug)]
pub(crate) struct Pause(crate::test::Sequencer);

impl Pause {
    pub(crate) fn new() -> Self {
        Self(crate::test::Sequencer::new())
    }

    /// Operation side: block until released, then resume or fire `fault` at `site`.
    pub(super) fn wait(&self, fault: Option<Kind>, site: Site) -> Result<(), Error> {
        self.0.wait_for(0);
        if let Some(fault) = fault {
            Err(fault.fire(site))
        } else {
            Ok(())
        }
    }

    /// Test side: block until the operation is paused at this [`Pause`].
    pub(crate) fn until_paused(&self) -> Unpause<'_> {
        self.0.until_waiting_for(0);
        Unpause(&self.0)
    }
}

/// Releases a paused operation when dropped or when [`Self::unpause`] is called.
pub(crate) struct Unpause<'a>(&'a crate::test::Sequencer);

impl Unpause<'_> {
    /// Release the paused operation.
    pub(crate) fn unpause(self) {
        /* implemented in `Drop` */
    }
}

impl Drop for Unpause<'_> {
    fn drop(&mut self) {
        self.0.advance_past(0);
    }
}
