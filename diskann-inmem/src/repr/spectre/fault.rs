/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::any::Any;

use diskann::{ANNError, ANNResult};

//------//
// Site //
//------//

/// Where a fault originated from.
///
/// See the [module documentation](super) for which faults each site supports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Site {
    /// Query distance computation during search or insert.
    QueryDistance,
    /// Prune distance computation.
    PruneDistance,
    /// Cloning an external ID.
    IdClone,
    /// In [`crate::repr::private::Insert::set`] before an internal slot is acquired.
    SetPreAcquisition,
    /// In [`crate::repr::private::Insert::set`] after an internal slot is acquired but
    /// before it is protected.
    SetPostAcquisition,
    /// In [`crate::repr::private::Insert::set`] after the internal slot is protected.
    SetPostProtection,
    /// Creation of a [`crate::index::accessors::Search`].
    CreateSearchAccessor,
}

//------//
// Kind //
//------//

/// How a fault manifests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Return an error that converts to an [`ANNError`] downcastable to [`Error`].
    Error,
    /// Panic with a [`Panic`] payload.
    Panic,
}

impl Kind {
    /// Fire a fault tagged with `site`.
    pub(super) fn fire(self, site: Site) -> Error {
        match self {
            Self::Error => Error::new(site),
            Self::Panic => Panic::yeet(site),
        }
    }
}

//-------//
// Error //
//-------//

/// The error produced by a [`Kind::Error`] fault. The resulting [`ANNError`] downcasts to
/// this type.
#[derive(Debug, thiserror::Error, Clone, Copy, PartialEq, Eq)]
#[error("operation failed at {:?}", self.site)]
#[must_use]
pub(crate) struct Error {
    site: Site,
}

impl Error {
    /// Construct an [`Error`] for `site`.
    ///
    /// This is mainly useful for comparing against downcast error values.
    pub(crate) fn new(site: Site) -> Self {
        Self { site }
    }
}

diskann::convert_error!(Error);

//-------//
// Panic //
//-------//

/// The payload of every injected panic.
///
/// Use [`Self::site`] to recover where the panic was injected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Panic {
    site: Site,
}

impl Panic {
    /// Generate a panic tagged with `site`.
    #[track_caller]
    pub(super) fn yeet(site: Site) -> ! {
        std::panic::panic_any(Self { site });
    }

    /// Return the [`Site`] if `payload` came from a [`Kind::Panic`] fault.
    pub(crate) fn site(payload: &(dyn std::any::Any + Send)) -> Option<Site> {
        payload.downcast_ref::<Self>().map(|p| p.site)
    }
}

//---------//
// Outcome //
//---------//

/// The result of an operation that may return an error or panic.
#[derive(Debug)]
pub(crate) enum Outcome {
    Ok,
    Err(ANNError),
    Panic(Box<dyn Any + Send>),
}

impl Outcome {
    /// Run `f`, capturing both errors and panics.
    pub(crate) fn run(f: impl FnOnce() -> ANNResult<()>) -> Self {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
            Ok(Ok(())) => Self::Ok,
            Ok(Err(err)) => Self::Err(err),
            Err(payload) => Self::Panic(payload),
        }
    }

    /// Return `true` only if `self` is [`Self::Ok`].
    pub(crate) fn is_ok(&self) -> bool {
        matches!(self, Self::Ok)
    }

    /// Assert that this outcome is a fault of `kind` fired at `site`.
    #[track_caller]
    pub(crate) fn assert_fault(&self, site: Site, kind: Kind, remark: std::fmt::Arguments<'_>) {
        match (self, kind) {
            (Self::Err(err), Kind::Error) => assert_eq!(
                err.downcast_ref::<Error>(),
                Some(&Error::new(site)),
                "expected an injected error at {site:?}, got: {err} -- {remark}",
            ),
            (Self::Panic(payload), Kind::Panic) => assert_eq!(
                Panic::site(payload.as_ref()),
                Some(site),
                "expected an injected panic at {site:?}, got: {payload:?} -- {remark}",
            ),
            (other, kind) => {
                panic!("expected a {kind:?} fault at {site:?}, got {other:?} -- {remark}")
            }
        }
    }
}
