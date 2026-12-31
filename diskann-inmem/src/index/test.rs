/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Tests for [`Index`] driven by [`Spectre`].
//!
//! These cover two areas:
//!
//! * Fault recovery: an insert that errors or panics at any injected [`Site`] must leave
//!   the index consistent, with no trace of the failed insert.
//! * Interactions: while an insert is paused at a [`Site`], a conflicting insert or a
//!   delete of the same external ID is rejected, and search does not return the ID.
//!
//! The infrastructure here is meant to keep individual cases short:
//!
//! * [`test_index`] builds a tiny, deterministic fixture whose graph is a clique.
//! * [`Outcome::run`] runs an operation, capturing errors and panics.
//! * [`assert_consistent`] checks every invariant that must hold between operations.

use std::num::{NonZeroU32, NonZeroUsize};

use diskann::utils::IntoUsize;
use diskann_utils::{assert_contains, lazy_format, views::rowmajor};
use diskann_vector::distance::Metric;
use hashbrown::HashSet;

use crate::{
    Index,
    num::{Capacity, IdLimit, MaxDegree},
    repr::spectre::{self, Haunt, Id, Kind, Outcome, Pause, Site, Spectre, Vector},
    store::{self, checked::Checked, ids, optional::Optional, packed::Packed},
    tag::{self, Tag},
};

type TestIndex = Index<Spectre, spectre::Id>;

/// This creates a very small index with the start point at `(0.0, 0.0)` and 4 additional
/// points. Internally, we pre-seed the graph to be a full clique. The clique is important
/// for testing various insert conditions: we want all nodes to be reachable via edges
/// (though not returned because initially these points are invalid) without needing to guess
/// too much about the structure of the graph after several inserts.
fn test_index() -> TestIndex {
    let spectre = Spectre::config(
        Capacity::new(4),
        MaxDegree::new(5),
        Metric::L2,
        rowmajor::Owned::row_vector(Box::new([0.0, 0.0])),
        store::Config::__exhaustive(NonZeroUsize::new(4).unwrap(), NonZeroU32::new(2).unwrap()),
    )
    .unwrap();

    let graph = diskann::graph::config::Builder::new(
        5,
        diskann::graph::config::MaxDegree::new(5),
        10,
        (Metric::L2).into(),
    )
    .build()
    .unwrap();

    let index = Index::<_, spectre::Id>::new(spectre, graph).unwrap();

    // Make sure the `Store` is in the configuration we think it should be.
    let store = index.representation.inspect_store();
    assert_eq!(store.id_limit(), IdLimit::new(5));

    assert_eq!(store.tag_for(0), Tag::FROZEN);
    assert_eq!(store.tag_for(1), Tag::AVAILABLE);
    assert_eq!(store.tag_for(2), Tag::AVAILABLE);
    assert_eq!(store.tag_for(3), Tag::AVAILABLE);
    assert_eq!(store.tag_for(4), Tag::AVAILABLE);

    // Set up the graph as a clique.
    let neighbors = store.neighbors();
    neighbors.set(0, &[1, 2, 3, 4]).unwrap();
    neighbors.set(1, &[0, 2, 3, 4]).unwrap();
    neighbors.set(2, &[0, 1, 3, 4]).unwrap();
    neighbors.set(3, &[0, 1, 2, 4]).unwrap();
    neighbors.set(4, &[0, 1, 2, 3]).unwrap();

    assert_is_clique(neighbors);
    index
}

// Verify that the graph is a clique
fn assert_is_clique(neighbors: &crate::neighbors::Neighbors) {
    let entries = neighbors.entries();
    let mut seen = vec![false; entries.into_usize()];
    for i in 0..entries {
        seen.fill(false);
        seen[i.into_usize()] = true;

        for &j in neighbors.lock(i).unwrap().as_slice() {
            let seen = &mut seen[j.into_usize()];

            assert!(!*seen, "entry {j} seen more than once!");
            *seen = true;
        }

        assert!(
            seen.iter().all(|x| *x),
            "not a clique for node {i}: {seen:?}"
        );
    }
}

/// Generous upper bound on the number of results any search in these tests can return.
const SEARCH_K: usize = 16;

//---------//
// Helpers //
//---------//

/// Search for `data` and return the external IDs of the results.
fn search(index: &TestIndex, data: &[f32]) -> Vec<String> {
    let mut output = Vec::<diskann::neighbor::Neighbor<spectre::Id>>::new();
    let knn = diskann::graph::search::Knn::new(SEARCH_K, None).unwrap();
    index
        .read()
        .unwrap()
        .search(spectre::Vector::new(data), knn, &mut output)
        .unwrap();

    output.iter().map(|n| n.id().as_str().to_owned()).collect()
}

//-------------//
// Consistency //
//-------------//

#[track_caller]
fn assert_consistent(index: &mut TestIndex) {
    let store = index.representation.inspect_store();
    let id_limit = store.id_limit().value();

    // Construct readers to each of the dependent stores.
    let read_guard = store.read_guard().unwrap();
    let (data, checked, _): &(Packed, Checked, Optional<ids::Untyped>) = store.slots();
    let data = data.reader(read_guard.share());
    let checked = checked.reader(read_guard.share());
    let ids = index.to_external.reader(read_guard.share());

    // The internal IDs that are seen during a scan of the external to internal ID map.
    let mut seen = HashSet::new();

    for kv in index.to_internal.iter() {
        let (external, &internal) = kv.pair();
        assert!(
            seen.insert(internal),
            "internal id {internal} mapped to more than one external ID"
        );

        let exhaustive = tag::Exhaustive::new(store.tag_for(internal));
        match exhaustive {
            tag::Exhaustive::Published => {
                assert!(data.read(internal).is_some(), "{internal}");
                assert_eq!(
                    checked.read(internal).map(|v| v.get()),
                    Some(u64::from(internal)),
                    "{internal}"
                );
                assert_eq!(
                    ids.read(internal),
                    Some(external),
                    "ID mapping inconsistent: {internal}"
                );
            }
            tag::Exhaustive::Retiring
            | tag::Exhaustive::Available
            | tag::Exhaustive::Owned
            | tag::Exhaustive::Protected
            | tag::Exhaustive::Invalid(_)
            | tag::Exhaustive::Frozen => {
                panic!("invalid state for a mapped external ID: {exhaustive:?}")
            }
        }
    }

    // Now that we've processed all the IDs we have a mapping for, we do another pass over
    // the rest.
    for internal in (0..id_limit).filter(|i| !seen.contains(i)) {
        let exhaustive = tag::Exhaustive::new(store.tag_for(internal));
        match exhaustive {
            tag::Exhaustive::Frozen => {
                assert!(data.read(internal).is_some(), "{internal}");
                assert_eq!(
                    checked.read(internal).map(|v| v.get()),
                    Some(u64::from(internal)),
                    "{internal}"
                );
                assert!(ids.read(internal).is_none(), "frozen slots are unmapped");
            }
            tag::Exhaustive::Available | tag::Exhaustive::Retiring => {
                assert!(data.read(internal).is_none(), "{internal}");
                assert!(checked.read(internal).is_none(), "{internal}");
                assert!(ids.read(internal).is_none(), "{internal}");
            }
            tag::Exhaustive::Published
            | tag::Exhaustive::Owned
            | tag::Exhaustive::Protected
            | tag::Exhaustive::Invalid(_) => {
                panic!("invalid state for an unmapped internal ID: {exhaustive:?}")
            }
        }
    }
}

//-------------//
// Scaffolding //
//-------------//

/// This is a baseline test.
///
/// Even though the graph is set up in a clique, because there is nothing in it, searches
/// should yield no results.
#[test]
fn empty_search_returns_nothing() {
    let index = test_index();

    let mut neighbors = Vec::<diskann::neighbor::Neighbor<spectre::Id>>::new();
    let knn = diskann::graph::search::Knn::new(10, None).unwrap();

    let read = index.read().unwrap();
    let vector = spectre::Vector::new(&[0.0, 0.0]);
    read.search(vector, knn, &mut neighbors).unwrap();

    assert!(
        neighbors.is_empty(),
        "empty indexes should return no results"
    );
}

/// A simple insert + delete + insert leaves the index in a consistent state.
#[test]
fn insert_then_delete_is_consistent() {
    let mut index = test_index();
    assert_consistent(&mut index);

    {
        let write = index.write().unwrap();
        write
            .insert(Vector::new(&[1.0, 0.0]), Id::new("a"))
            .unwrap();
        write
            .insert(Vector::new(&[0.0, 1.0]), Id::new("b"))
            .unwrap();
    }

    assert_consistent(&mut index);
    assert_eq!(&*search(&index, &[1.0, 0.0]), ["a", "b"]);

    index.write().unwrap().delete(&Id::new("a")).unwrap();
    assert_consistent(&mut index);
    assert_eq!(&*search(&index, &[1.0, 0.0]), &["b"]);

    index.try_reclaim_all().unwrap();
    index
        .write()
        .unwrap()
        .insert(Vector::new(&[1.0, 0.0]), Id::new("a"))
        .unwrap();

    assert_consistent(&mut index);
}

/// A [`TestIndex`] seeded with a point `[0.5, 0.5]` with ID "b".
fn seeded_test_index() -> TestIndex {
    let index = test_index();
    index
        .write()
        .unwrap()
        .insert(Vector::new(&[0.5, 0.5]), Id::new("b"))
        .unwrap();
    index
}

#[test]
fn haunted_distances() {
    #[derive(Debug, Clone, Copy)]
    enum Haunting {
        Query(Kind),
        // `diskann` does not support fallible prune, so prune distances can only panic.
        Prune,
    }

    impl Haunting {
        fn haunt(self, after: NonZeroUsize) -> Haunt<'static> {
            match self {
                Self::Query(kind) => Haunt::QueryDistance { after, kind },
                Self::Prune => Haunt::PruneDistance { after },
            }
        }

        fn site(self) -> Site {
            match self {
                Self::Query(_) => Site::QueryDistance,
                Self::Prune => Site::PruneDistance,
            }
        }

        fn kind(self) -> Kind {
            match self {
                Self::Query(kind) => kind,
                Self::Prune => Kind::Panic,
            }
        }
    }

    let query_first_success = NonZeroUsize::new(4).unwrap();
    let prune_first_success = NonZeroUsize::new(2).unwrap();

    let cases = [
        (Haunting::Query(Kind::Error), query_first_success),
        (Haunting::Query(Kind::Panic), query_first_success),
        (Haunting::Prune, prune_first_success),
    ];

    let data = &[1.0, 1.0];
    let id = Id::new("a");

    for (haunting, first_success) in cases {
        let kind = haunting.kind();
        let vector = |after| Vector::haunted(data, haunting.haunt(after));

        for after in 1..first_success.get() {
            let after = NonZeroUsize::new(after).unwrap();

            let mut index = seeded_test_index();
            Outcome::run(|| index.write().unwrap().insert(vector(after), id.clone())).assert_fault(
                haunting.site(),
                kind,
                format_args!("after = {after}, kind = {kind:?}, haunting = {haunting:?}"),
            );

            assert_consistent(&mut index);
            assert_eq!(
                &*search(&index, data),
                ["b"],
                "after = {after}, kind = {kind:?}, haunting = {haunting:?}",
            );
        }

        let mut index = seeded_test_index();

        assert!(
            Outcome::run(|| index
                .write()
                .unwrap()
                .insert(vector(first_success), id.clone()))
            .is_ok(),
            "first success = {first_success}, kind = {kind:?}, haunting = {haunting:?}"
        );

        assert_consistent(&mut index);
        assert_eq!(&*search(&index, data), ["a", "b"]);
    }
}

#[test]
fn haunted_ids() {
    let first_success = NonZeroUsize::new(4).unwrap();
    let vector = Vector::new(&[1.0, 1.0]);

    for after in 1..first_success.get() {
        let after = NonZeroUsize::new(after).unwrap();
        let mut index = seeded_test_index();
        let (id, exorcism) = Id::haunted("a", after);

        Outcome::run(|| index.write().unwrap().insert(vector, id)).assert_fault(
            Site::IdClone,
            Kind::Panic,
            format_args!("after = {after}"),
        );
        exorcism.exorcise();

        assert_consistent(&mut index);
        assert_eq!(&*search(&index, vector.data()), ["b"], "after = {after}",);
    }

    let mut index = seeded_test_index();
    let (id, exorcism) = Id::haunted("a", first_success);

    assert!(
        Outcome::run(|| index.write().unwrap().insert(vector, id)).is_ok(),
        "first success = {first_success}",
    );
    exorcism.exorcise();

    assert_consistent(&mut index);
    assert_eq!(
        &*search(&index, vector.data()),
        ["a", "b"],
        "first success = {first_success}"
    );
}

///////////////////////
// Insert and Delete //
///////////////////////

/// The sites that support [`Haunt::at`] during insert.
const INSERT_SITES: [Site; 4] = [
    Site::SetPreAcquisition,
    Site::SetPostAcquisition,
    Site::SetPostProtection,
    Site::CreateSearchAccessor,
];

/// This tests that once insert starts (defined as the external ID has been reserved):
///
/// * A delete cannot proceed until the insert completes.
/// * Another insert cannot happen for the same ID concurrently.
#[test]
fn test_interactions() {
    let id = Id::new("a");
    let data = &[1.0, 1.0];
    let conflict = Vector::new(&[0.5, 0.5]);

    let faults = [None, Some(Kind::Error), Some(Kind::Panic)];

    for fault in faults {
        for site in INSERT_SITES {
            let mut index = test_index();

            let ctx = lazy_format!("fault = {fault:?}, site = {site:?}");
            assert_is_clique(index.representation.inspect_store().neighbors());

            let pause = Pause::new();
            std::thread::scope(|s| {
                // This is the thread that runs and gets paused.
                let inserter = s.spawn(|| {
                    Outcome::run(|| {
                        let vector = Vector::haunted(data, Haunt::at(site, Some(&pause), fault));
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
                    }
                    Some(kind) => {
                        outcome.assert_fault(site, kind, format_args!("{ctx}"));
                    }
                };
            });

            assert_consistent(&mut index);
            index.try_reclaim_all();
            assert_consistent(&mut index);
        }
    }
}
