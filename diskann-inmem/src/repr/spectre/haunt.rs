/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{
    assert_matches,
    num::NonZeroUsize,
    sync::atomic::{AtomicUsize, Ordering},
};

use super::{Error, Kind, Site};

/// A pause or fault to inject into an operation.
///
/// Each variant only admits the faults its site supports. See the module documentation.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Haunt<'a> {
    /// Error or panic on the `after`-th distance computed by the search accessor.
    ///
    /// For inserts, this fires during the initial candidate search, before any edges
    /// are formed. The count restarts for each search accessor that is created.
    QueryDistance { after: NonZeroUsize, kind: Kind },

    /// Panic on the `after`-th distance computed by the prune accessor.
    ///
    /// Errors are not possible here because `diskann` does not support fallible prune.
    /// The count restarts for each prune accessor that is created.
    PruneDistance { after: NonZeroUsize },

    /// At `site`, optionally wait on `pause`, then resume or fire `fault`.
    ///
    /// Construct with [`Haunt::at`], which checks that `site` supports this.
    At {
        site: Site,
        pause: Option<&'a Pause>,
        fault: Option<Kind>,
    },
}

impl<'a> Haunt<'a> {
    /// Construct a [`Haunt::At`].
    ///
    /// # Panics
    ///
    /// Panics if `site` is not one of the fixed points in control flow (the `Set*` sites
    /// or [`Site::CreateSearchAccessor`]).
    #[track_caller]
    pub(crate) fn at(site: Site, pause: Option<&'a Pause>, fault: Option<Kind>) -> Self {
        assert_matches!(
            site,
            Site::SetPreAcquisition
                | Site::SetPostAcquisition
                | Site::SetPostProtection
                | Site::CreateSearchAccessor,
            "{site:?} does not support `Haunt::At`",
        );

        Self::At { site, pause, fault }
    }

    /// If `self` targets `site`, optionally pause and then resume or fault.
    pub(super) fn visit(&self, site: Site) -> Result<(), Error> {
        match *self {
            Self::At {
                site: target,
                pause,
                fault,
            } if target == site => {
                if let Some(pause) = pause {
                    pause.wait();
                }

                match fault {
                    Some(kind) => Err(kind.fire(site)),
                    None => Ok(()),
                }
            }
            _ => Ok(()),
        }
    }

    /// Create a [`Trigger`] if `self` targets the distance computation at `site`.
    pub(super) fn trigger(&self, site: Site) -> Option<Trigger> {
        match (*self, site) {
            (Self::QueryDistance { after, kind }, Site::QueryDistance) => {
                Some(Trigger::new(after, kind, site))
            }
            (Self::PruneDistance { after }, Site::PruneDistance) => {
                Some(Trigger::new(after, Kind::Panic, site))
            }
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

    /// Operation side: block until released.
    fn wait(&self) {
        self.0.wait_for(0);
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
