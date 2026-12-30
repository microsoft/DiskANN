/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! This test module is largely dedicated to testing error paths in [`Index`].

use std::num::{NonZeroU32, NonZeroUsize};

use diskann_utils::views::rowmajor;
use diskann_vector::distance::Metric;

use crate::{
    Index,
    num::{Capacity, IdLimit, MaxDegree},
    repr::{
        self,
        spectre::{self, Spectre},
    },
    store,
    tag::Tag,
};

/// This creates a very small index with the start point at `(0.0, 0.0)` and 4 additional
/// points. Internally, we pre-seed the graph to be a full clique. The clique is important
/// for testing various insert conditions: we want all nodes to be reachable via edges
/// (though not returned because initially these points are invalid) without needing to guess
/// too much about the structure of the graph after several inserts.
fn test_index() -> Index<Spectre, spectre::Id> {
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

fn assert_consistent(index: &Index<Spectre, spectre::Id>) {
    // Acquire the worker exclusion guard
}

// Common list of error reports received for different scenarios.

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
    let vector = spectre::Vector::new(&[0.0, 0.0], spectre::InjectedError::None);
    read.search(vector, knn, &mut neighbors).unwrap();

    assert!(
        neighbors.is_empty(),
        "empty indexes should return no results"
    );
}
