/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::num::NonZeroUsize;

use super::helpers::{generate_2d_square_adjacency_list, setup_2d_square};
use crate::graph::{AdjacencyList, algorithms, glue::NeighborAccessor, test};

#[tokio::test(flavor = "current_thread")]
async fn test_count_reachable_nodes() {
    let adjacency_list = generate_2d_square_adjacency_list();
    let index = setup_2d_square(adjacency_list, 4);
    let mut accessor = index.neighbors();
    let starting_point = [4];

    let initial_result = algorithms::measure::reachable_from(&mut accessor, &starting_point)
        .await
        .unwrap();

    assert_eq!(initial_result, 5);

    let strat = test::index::Options::new();

    let deleted = index
        .delete(
            3,
            algorithms::inplace_delete::OneHop {
                replacements: NonZeroUsize::new(3).unwrap(),
            }
            .into(),
            &strat,
        )
        .await
        .unwrap();

    assert!(deleted.get(), "expected deletion to succeed");

    let post_delete_result = algorithms::measure::reachable_from(&mut accessor, &starting_point)
        .await
        .unwrap();

    assert_eq!(post_delete_result, 4);
}

#[tokio::test(flavor = "current_thread")]
async fn test_count_unreachable_isolated_nodes() {
    let adjacency_list = vec![
        AdjacencyList::from_iter_untrusted([]),
        AdjacencyList::from_iter_untrusted([]),
        AdjacencyList::from_iter_untrusted([]),
        AdjacencyList::from_iter_untrusted([]),
        AdjacencyList::from_iter_untrusted([]),
    ];
    let index = setup_2d_square(adjacency_list, 1);
    let mut accessor = index.neighbors();
    let starting_point = [4];

    let count = algorithms::measure::reachable_from(&mut accessor, &starting_point)
        .await
        .unwrap();

    assert_eq!(count, 1);
}

#[test]
fn test_get_degree_stats() {
    let adjacency_list = generate_2d_square_adjacency_list();
    let index = setup_2d_square(adjacency_list, 4);
    let stats = index.degree_stats();

    assert_eq!(stats.maximum(), 4);
    assert_eq!(stats.average(), 2.4);
    assert_eq!(stats.minimum(), 2);
    assert_eq!(stats.count_less_than_two(), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn test_prune_range() {
    let adjacency_list = generate_2d_square_adjacency_list();
    let index = setup_2d_square(adjacency_list, 1);

    for i in 0..4 {
        index.prune_id(i).await.unwrap();
    }

    let mut accessor = index.neighbors();
    let mut list = AdjacencyList::new();
    for node in 0u32..4 {
        accessor.get_neighbors(node, list.as_empty()).await.unwrap();
        assert!(
            list.len() <= 1,
            "node {node} should have degree <= 1 after prune, got {}",
            list.len()
        );
    }

    // Start node (4) is outside the pruned range — should be unchanged.
    accessor.get_neighbors(4, list.as_empty()).await.unwrap();
    assert_eq!(
        list.len(),
        4,
        "start node should be untouched by prune_range(0..4)"
    );
}

/// Multiple start points should union their reachable sets.
#[tokio::test(flavor = "current_thread")]
async fn test_count_reachable_nodes_multiple_starts() {
    // Two disconnected components: nodes 0,1 connected to each other via start (4),
    // nodes 2,3 connected to each other but not to 0,1 or start.
    let adjacency_list = vec![
        AdjacencyList::from_iter_untrusted([1, 4]),
        AdjacencyList::from_iter_untrusted([0, 4]),
        AdjacencyList::from_iter_untrusted([3]),
        AdjacencyList::from_iter_untrusted([2]),
        AdjacencyList::from_iter_untrusted([0, 1]),
    ];
    let index = setup_2d_square(adjacency_list, 4);
    let mut accessor = index.neighbors();

    // From start (4) alone: reaches 4, 0, 1 = 3
    let from_start = algorithms::measure::reachable_from(&mut accessor, &[4])
        .await
        .unwrap();

    assert_eq!(from_start, 3);

    // From node 2 alone: reaches 2, 3 = 2
    let from_two = algorithms::measure::reachable_from(&mut accessor, &[2])
        .await
        .unwrap();
    assert_eq!(from_two, 2);

    // From both: union = all 5
    let from_both = algorithms::measure::reachable_from(&mut accessor, &[4, 2])
        .await
        .unwrap();
    assert_eq!(from_both, 5);
}

/// Degree stats with mixed degrees exercises min/max/avg/cnt_less_than_two independently.
#[tokio::test(flavor = "current_thread")]
async fn test_get_degree_stats_mixed() {
    // Node 0: degree 0 (isolated), Node 1: degree 1, Node 2: degree 2, Node 3: degree 2
    // Node 4 (start): degree 3
    let adjacency_list = vec![
        AdjacencyList::from_iter_untrusted([]),
        AdjacencyList::from_iter_untrusted([4]),
        AdjacencyList::from_iter_untrusted([3, 4]),
        AdjacencyList::from_iter_untrusted([2, 4]),
        AdjacencyList::from_iter_untrusted([1, 2, 3]),
    ];
    let index = setup_2d_square(adjacency_list, 4);
    let stats = index.degree_stats();

    assert_eq!(stats.maximum(), 3);
    assert_eq!(stats.average(), 1.6);
    assert_eq!(stats.minimum(), 0);
    assert_eq!(stats.count_less_than_two(), 2);
}
