/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Test interactions between between:
//!
//! * Inserts and Inserts:
//!
//!   - While an insert is running, its ID will not be returned from search even if it is
//!     reachable in the graph.
//!
//!   - Attempts to insert the same external ID while another insert is running results in
//!     an error.
//!
//! * Inserts and Deletes:
//!
//!   - An ID cannot be deleted while it's still being inserted. This extends to early in
//!     the insert process where the internal ID hasn't been allocated yet.

use diskann_utils::{assert_contains, lazy_format};

use crate::{
    index::test::{assert_consistent, assert_is_clique, search, test_index},
    repr::spectre::{Haunt, Id, Kind, Outcome, Pause, Site, Vector},
};

/// Pause sites to test during
#[derive(Debug, Clone, Copy)]
enum InsertPauses {
    SetPreAcquisition,
    SetPostAcquisition,
    SetPostProtection,
    CreateSearchAccessor,
}

impl InsertPauses {
    fn haunt<'a>(&self, pause: &'a Pause, fault: Option<Kind>) -> Haunt<'a> {
        match self {
            Self::SetPreAcquisition => Haunt::PauseSetPreAcquisition { pause, fault },
            Self::SetPostAcquisition => Haunt::PauseSetPostAcquisition { pause, fault },
            Self::SetPostProtection => Haunt::PauseSetPostProtection { pause, fault },
            Self::CreateSearchAccessor => Haunt::PauseCreateSearchAccessor { pause, fault },
        }
    }

    fn site(&self) -> Site {
        match self {
            Self::SetPreAcquisition => Site::SetPreAcquisition,
            Self::SetPostAcquisition => Site::SetPostAcquisition,
            Self::SetPostProtection => Site::SetPostProtection,
            Self::CreateSearchAccessor => Site::CreateSearchAccessor,
        }
    }
}

///////////////////////
// Insert and Delete //
///////////////////////

/// This tests that once insert starts (defined as the external ID has been reserved), a
/// delete cannot proceed until the insert completes.
#[test]
fn test_interactions() {
    let sites = [
        InsertPauses::SetPreAcquisition,
        InsertPauses::SetPostAcquisition,
        InsertPauses::SetPostProtection,
        InsertPauses::CreateSearchAccessor,
    ];

    let id = Id::new("a");
    let data = &[1.0, 1.0];
    let conflict = Vector::new(&[0.5, 0.5]);

    let faults = [
        None,
        Some(Kind::Error),
        Some(Kind::Panic),
    ];

    for fault in faults {
        for site in sites {
            let mut index = test_index();

            let ctx = lazy_format!("fault = {fault:?}, site = {site:?}");
            assert_is_clique(&index.representation.inspect_store().neighbors());

            let pause = Pause::new();
            std::thread::scope(|s| {
                // This is the thread that runs and gets paused.
                let inserter = s.spawn(|| {
                    Outcome::run(|| {
                        let vector = Vector::haunted(data, site.haunt(&pause, fault));
                        index.write().unwrap().insert(vector, id.clone())
                    })
                });

                // Wait until the inserter is at the pause point.
                let unpause = pause.until_paused();

                let write = index.write().unwrap();

                // Attempting to insert the same ID is an error.
                //
                // FIXME: Unique error type for this condition.
                match write.insert(conflict, id.clone()) {
                    Ok(()) => panic!("Operation succeeded when it shouldn't: {ctx}"),
                    Err(err) => {
                        let msg = err.to_string();
                        assert_contains!(msg, "external ID already exists", "{ctx}");
                    }
                }

                // Attempting to delete the same ID is an error.
                //
                // FIXME: Unique error type for this condition and return the same kind
                // of error regardless of phase.
                match write.delete(&id) {
                    Ok(()) => panic!("Operation succeeded when it shouldn't: {ctx}"),
                    Err(err) => {
                        let msg = err.to_string();
                        assert!(
                            msg.contains("ID is busy") || msg.contains("PROTECTED"),
                            "msg = {msg}, {ctx}",
                        );
                    }
                }

                // Searching does not yield the ID being inserted.
                assert!(
                    search(&index, data).is_empty(),
                    "ID being inserted should not be returned - {ctx}"
                );

                // Make sure that the error we expected showed up.
                unpause.unpause();
                let outcome = inserter.join().unwrap();

                match fault {
                    None => {
                        assert!(outcome.is_ok(), "{ctx}");
                        assert_eq!(&*search(&index, data), ["a"], "{ctx}");
                    },
                    Some(kind) => {
                        outcome.assert_fault(site.site(), kind, format_args!("{ctx}"));
                    }
                };
            });

            assert_consistent(&mut index);
            index.try_reclaim_all();
            assert_consistent(&mut index);
        }
    }
}
