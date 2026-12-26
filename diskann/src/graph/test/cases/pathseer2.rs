/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::collections::HashSet;

use crate::{
    graph::{
        AdjacencyList,
        ext::labeled,
        search::{Knn, filtered::PathSeer2},
        test::index::Index,
    },
    neighbor::Neighbor,
    test::tokio::current_thread_runtime,
};

use super::multihop::build_1d_index;

#[derive(Debug)]
struct MatchIds(HashSet<u32>);

impl labeled::QueryLabelProvider<u32> for MatchIds {
    fn is_match(&self, id: u32) -> bool {
        self.0.contains(&id)
    }

    fn match_count(&self) -> Option<usize> {
        Some(self.0.len())
    }
}

fn run(
    index: &Index,
    matches: &[u32],
    l: usize,
) -> (crate::graph::algorithms::SearchStats, Vec<Neighbor<u32>>) {
    let query = [0.0f32];
    let filter = MatchIds(matches.iter().copied().collect());
    current_thread_runtime()
        .block_on(index.filtered(
            PathSeer2::new(Knn::new_default(l).unwrap()),
            &query,
            &filter,
            None,
        ))
        .map(|(neighbors, stats)| (stats, neighbors))
        .unwrap()
}

#[test]
fn phase_two_rejected_parent_prefilters_neighbors() {
    let index = build_1d_index(
        0,
        10.0,
        AdjacencyList::from_iter_untrusted([1, 2]),
        vec![
            (1, vec![1.0], AdjacencyList::from_iter_untrusted([3, 4])),
            (2, vec![2.0], AdjacencyList::new()),
            (3, vec![0.5], AdjacencyList::new()),
            (4, vec![0.2], AdjacencyList::new()),
        ],
        4,
    );

    let (stats, results) = run(&index, &[0], 2);

    assert!(results.is_empty());
    assert_eq!(stats.cmps, 2);
}
