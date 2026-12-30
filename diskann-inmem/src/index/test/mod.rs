/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Error-path tests for [`Index`] driven by [`Spectre`].
//!
//! The infrastructure here is meant to keep individual cases short:
//!
//! * [`test_index`] builds a tiny, deterministic fixture.
//! * [`Outcome::run`] runs an operation, capturing errors and panics.
//! * [`assert_consistent`] checks every invariant that must hold between operations.
//! * [`sweep`] walks a fault through every reachable injection point of an operation,
//!   checking consistency after each attempt on a fresh fixture.

use std::{
    any::Any,
    collections::HashSet,
    num::{NonZeroU32, NonZeroUsize},
    panic::AssertUnwindSafe,
};

use diskann::{ANNError, ANNResult};
use diskann_utils::views::rowmajor;
use diskann_vector::distance::Metric;

use crate::{
    Index,
    num::{Capacity, IdLimit, MaxDegree},
    repr::spectre::{self, Fault, Kind, Site, Spectre, SpectrePanic},
    store,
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

    index
}

/// Generous upper bound on the number of results any search in these tests can return.
const SEARCH_K: usize = 16;

/// Upper bound on [`sweep`] iterations. Hitting this indicates the operation never succeeds.
const MAX_SWEEP: usize = 10_000;

//---------//
// Helpers //
//---------//

/// Insert `data` with `id`, optionally injecting `fault`, using a fresh [`Write`](super::Write).
fn insert(index: &TestIndex, id: spectre::Id, data: &[f32], fault: Option<Fault>) -> ANNResult<()> {
    let vector = match fault {
        Some(fault) => spectre::Vector::with_fault(data, fault),
        None => spectre::Vector::new(data),
    };
    index.write()?.insert(vector, id)
}

/// Delete `id` using a fresh [`Write`](super::Write).
fn delete(index: &TestIndex, id: &str) -> ANNResult<()> {
    index.write()?.delete(&spectre::Id::new(id))
}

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

/// Reclaim all retired slots. Panics if the epoch cannot be advanced, which indicates a
/// leaked guard.
fn reclaim_all(index: &TestIndex) -> usize {
    index
        .try_reclaim_all()
        .expect("epoch advancement should not be blocked between operations")
}

//---------//
// Outcome //
//---------//

/// The result of an operation that may error or panic.
#[derive(Debug)]
enum Outcome {
    Ok,
    Err(ANNError),
    Panic(Box<dyn Any + Send>),
}

impl Outcome {
    /// Run `f`, capturing both errors and panics.
    fn run(f: impl FnOnce() -> ANNResult<()>) -> Self {
        match std::panic::catch_unwind(AssertUnwindSafe(f)) {
            Ok(Ok(())) => Self::Ok,
            Ok(Err(err)) => Self::Err(err),
            Err(payload) => Self::Panic(payload),
        }
    }

    fn is_ok(&self) -> bool {
        matches!(self, Self::Ok)
    }

    /// Assert that this outcome is the result of a [`Fault`] with `kind` firing at `site`.
    #[track_caller]
    fn assert_fault(&self, site: Site, kind: Kind) {
        match (self, kind) {
            (Self::Err(err), Kind::Error) => assert!(
                err.downcast_ref::<spectre::Boom>().is_some(),
                "expected a `Boom` error, got: {err}",
            ),
            (Self::Panic(payload), Kind::Panic) => assert_eq!(
                SpectrePanic::site(payload.as_ref()),
                Some(site),
                "unexpected panic payload: {payload:?}",
            ),
            (other, kind) => panic!("expected a {kind:?} fault at {site:?}, got {other:?}"),
        }
    }

    /// Assert that this outcome is a panic from a trapped [`spectre::Id`] clone.
    #[track_caller]
    fn assert_clone_panic(&self) {
        match self {
            Self::Panic(payload) => assert!(
                spectre::Id::is_panic_on_clone(payload.as_ref()),
                "unexpected panic payload: {payload:?}",
            ),
            other => panic!("expected a clone panic, got {other:?}"),
        }
    }
}

//-------------//
// Consistency //
//-------------//

/// Expected exceptions to the invariants checked by [`assert_consistent`].
#[derive(Debug, Default, Clone, Copy)]
struct Expect {
    /// Number of slots intentionally leaked in the `OWNED` state (e.g. by
    /// [`Fault::CommitPanic`]).
    leaked: usize,
}

/// Check every invariant that must hold while no operation is in flight.
///
/// # Deadlock
///
/// This acquires a worker exclusion guard and will block forever if the calling thread
/// (or any other thread) is holding a [`Read`](super::Read) or [`Write`](super::Write).
#[track_caller]
fn assert_consistent(index: &TestIndex) {
    assert_consistent_with(index, Expect::default())
}

/// See [`assert_consistent`].
#[track_caller]
fn assert_consistent_with(index: &TestIndex, expect: Expect) {
    let store = index.representation.inspect_store();
    let id_limit = store.id_limit().value();

    // Structural checks. Excluding workers guarantees no operation is in flight.
    let live: Vec<(String, u32)> = {
        let _exclusion = store
            .try_exclude_workers()
            .expect("no other control-side operation should be running");

        let mut owned = 0;
        let mut published = 0;
        for slot in 0..id_limit {
            match tag::Exhaustive::new(store.tag_for(slot)) {
                tag::Exhaustive::Frozen
                | tag::Exhaustive::Available
                | tag::Exhaustive::Retiring => {}
                tag::Exhaustive::Published => published += 1,
                tag::Exhaustive::Owned => owned += 1,
                tag::Exhaustive::Protected => {
                    panic!("slot {slot} is PROTECTED with no operation in flight")
                }
                tag::Exhaustive::Invalid(code) => panic!("slot {slot} has invalid tag {code}"),
            }
        }

        assert_eq!(owned, expect.leaked, "unexpected number of OWNED slots");

        let live: Vec<_> = index
            .to_internal
            .iter()
            .map(|entry| (entry.key().as_str().to_owned(), *entry.value()))
            .collect();

        for (id, slot) in &live {
            assert_ne!(
                *slot,
                IdLimit::SENTINEL.value(),
                "id {id:?} was left reserved",
            );
            assert_eq!(
                store.tag_for(*slot),
                Tag::PUBLISHED,
                "id {id:?} maps to slot {slot}, which is not PUBLISHED",
            );
        }

        assert_eq!(
            published,
            live.len(),
            "every PUBLISHED slot should have exactly one external ID",
        );

        live
    };

    // Reader checks.
    let read = index.read().unwrap();
    let to_external = index.to_external.reader(read.guard.share());
    let checked = store.slots().1.reader(read.guard.share());
    let packed = store.slots().0.reader(read.guard.share());

    let mut vectors = Vec::new();
    for (id, slot) in &live {
        assert_eq!(
            to_external.read(*slot).map(|i| i.as_str()),
            Some(id.as_str()),
            "internal to external translation for slot {slot} disagrees",
        );

        let value = checked
            .read(*slot)
            .unwrap_or_else(|| panic!("slot {slot} should be readable"))
            .get();
        assert_eq!(value, u64::from(*slot), "checked value for slot {slot}");

        let bytes = packed
            .read(*slot)
            .unwrap_or_else(|| panic!("slot {slot} should be readable"));
        vectors.push(
            bytes
                .chunks_exact(std::mem::size_of::<f32>())
                .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
                .collect::<Vec<_>>(),
        );
    }

    drop((to_external, checked, packed, read));

    // Search checks: results may only contain live IDs, and every live vector must be
    // findable by its own ID.
    let ids: HashSet<&str> = live.iter().map(|(id, _)| id.as_str()).collect();
    for ((id, _), vector) in std::iter::zip(&live, &vectors) {
        let results = search(index, vector);
        for result in &results {
            assert!(
                ids.contains(result.as_str()),
                "search returned non-live id {result:?}",
            );
        }
        assert!(
            results.iter().any(|r| r == id),
            "id {id:?} is not findable by its own vector",
        );
    }
}

//-------//
// Sweep //
//-------//

/// Walk an injection point through an operation.
///
/// For `n = 1, 2, ...`, build a fresh [`test_index`], run `op(&index, n)`, and then:
///
/// * If the operation failed, call `check(&outcome)` to validate the failure and
///   [`assert_consistent`] on the index.
/// * If the operation succeeded, the injection point is past the end of the operation.
///   Call [`assert_consistent`] and stop.
///
/// Returns the number of injection points that caused a failure. Callers should assert
/// this is non-zero, otherwise the sweep never exercised a failure.
#[track_caller]
fn sweep(
    mut op: impl FnMut(&TestIndex, NonZeroUsize) -> Outcome,
    mut check: impl FnMut(&Outcome),
) -> usize {
    for n in 1..MAX_SWEEP {
        let index = test_index();
        let outcome = op(&index, NonZeroUsize::new(n).unwrap());
        if outcome.is_ok() {
            assert_consistent(&index);
            return n - 1;
        }

        check(&outcome);
        assert_consistent(&index);
    }

    panic!("operation did not succeed within {MAX_SWEEP} injection points");
}

/// This is used as a baseline test.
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

//-------------//
// Scaffolding //
//-------------//

// These exercise the infrastructure above and double as templates for new cases.

#[test]
fn insert_then_delete_is_consistent() {
    let index = test_index();
    assert_consistent(&index);

    insert(&index, spectre::Id::new("a"), &[1.0, 0.0], None).unwrap();
    insert(&index, spectre::Id::new("b"), &[0.0, 1.0], None).unwrap();
    assert_consistent(&index);
    assert!(search(&index, &[1.0, 0.0]).contains(&"a".to_owned()));

    delete(&index, "a").unwrap();
    assert_consistent(&index);
    assert!(!search(&index, &[1.0, 0.0]).contains(&"a".to_owned()));

    reclaim_all(&index);
    insert(&index, spectre::Id::new("a"), &[1.0, 0.0], None).unwrap();
    assert_consistent(&index);
}

/// Sweep a fault at `site` with `kind` through a single insert into an index that already
/// contains one point.
fn sweep_insert(site: Site, kind: Kind) -> usize {
    sweep(
        |index, n| {
            insert(index, spectre::Id::new("a"), &[1.0, 0.0], None).unwrap();
            let fault = match site {
                Site::QueryDistance => Fault::query_distance(n, kind),
                Site::PruneDistance => Fault::prune_distance(n, kind),
            };
            Outcome::run(|| insert(index, spectre::Id::new("b"), &[0.0, 1.0], Some(fault)))
        },
        |outcome| outcome.assert_fault(site, kind),
    )
}

#[test]
fn sweep_insert_query_distance_error() {
    let points = sweep_insert(Site::QueryDistance, Kind::Error);
    assert_ne!(points, 0, "no injection points were exercised");
}

#[test]
fn sweep_insert_query_distance_panic() {
    let points = sweep_insert(Site::QueryDistance, Kind::Panic);
    assert_ne!(points, 0, "no injection points were exercised");
}

#[test]
#[ignore = "diskann does not support fallible prune yet: prune errors become panics in `repr::internal::packed`"]
fn sweep_insert_prune_distance_error() {
    let points = sweep_insert(Site::PruneDistance, Kind::Error);
    assert_ne!(points, 0, "no injection points were exercised");
}

#[test]
fn sweep_insert_prune_distance_panic() {
    let points = sweep_insert(Site::PruneDistance, Kind::Panic);
    assert_ne!(points, 0, "no injection points were exercised");
}

#[test]
fn sweep_insert_clone_panic() {
    let points = sweep(
        |index, n| {
            let id = spectre::Id::panic_on_clone("a", n);
            let outcome = Outcome::run(|| insert(index, id.clone(), &[1.0, 0.0], None));
            id.disarm();
            outcome
        },
        Outcome::assert_clone_panic,
    );
    assert_ne!(points, 0, "no injection points were exercised");
}

#[test]
fn insert_commit_panic_leaks_one_slot() {
    let index = test_index();
    let outcome = Outcome::run(|| {
        insert(
            &index,
            spectre::Id::new("a"),
            &[1.0, 0.0],
            Some(Fault::CommitPanic),
        )
    });

    match outcome {
        Outcome::Panic(payload) => store::checked::assert_panic_on_commit(payload),
        other => panic!("expected a commit panic, got {other:?}"),
    }

    assert_consistent_with(&index, Expect { leaked: 1 });

    // The ID reservation must have been released.
    insert(&index, spectre::Id::new("a"), &[1.0, 0.0], None).unwrap();
    assert_consistent_with(&index, Expect { leaked: 1 });
}
