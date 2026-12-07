/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Algorithms for measuring graph statistics.

use std::collections::VecDeque;

use hashbrown::HashSet;

use crate::{
    ANNResult,
    graph::{AdjacencyList, glue::NeighborAccessor},
};

/// Count the number of distinct nodes reachable from the given list of start points.
///
/// The count includes the start points themselves. Duplicate start ids are ignored, and an
/// empty `start` returns zero.
///
/// Let `N` be the number of reachable nodes. This algorithm uses `O(N)` auxiliary memory
/// and retrieves each reachable node's neighbors once.
///
/// Unless `accessor` provides a consistent snapshot, concurrent graph mutations may cause
/// the result to differ from the reachable-node count at any single point in time.
///
/// # Errors
///
/// Returns the first error from [`NeighborAccessor::get_neighbors`].
pub async fn reachable_from<A>(accessor: &mut A, start: &[A::Id]) -> ANNResult<usize>
where
    A: NeighborAccessor,
{
    // Filter out redundant start points and use the deduplicated set as the start seed.
    let mut seen: HashSet<_> = start.iter().copied().collect();
    let mut queue: VecDeque<_> = seen.iter().copied().collect();

    let mut neighbors = AdjacencyList::new();
    while let Some(node) = queue.pop_front() {
        accessor.get_neighbors(node, neighbors.as_empty()).await?;
        for &neighbor in neighbors.iter() {
            if seen.insert(neighbor) {
                queue.push_back(neighbor)
            }
        }
    }

    Ok(seen.len())
}
