/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Pre-pruning connectivity repair for PiPNN candidate graphs.
//!
//! # Motivation
//!
//! PiPNN generates candidate edges strictly inside local partition leaves
//! (`leaf_k` nearest neighbors per leaf, added symmetrically). Even with random
//! leader replacement during partitioning, very small near-duplicate clusters
//! can occasionally remain disconnected from the main component. If the search
//! entry point (medoid) lands inside an isolated component, greedy search
//! exhausts it immediately and recall drops toward zero.
//!
//! # Placement before final pruning
//!
//! This pass runs on the symmetric leaf `candidates` immediately **before**
//! [`super::finalization::prune_overfull`]:
//! - Added bridge candidates are pruned once by the shared RobustPrune pass,
//!   avoiding duplicate pruning or custom pruning logic inside this module.
//! - Because [`super::leaf_build::build_leaf_candidates`] inserts every pair in
//!   both directions, the input candidate graph is undirected. Every
//!   disconnected component is therefore identified in a single DFS pass, and
//!   bridging one representative per component connects the entire candidate
//!   graph in one round.
//!
//! # Algorithm
//!
//! 1. **Direction-optimizing BFS** ([`mark_reachable`]): anchor at the
//!    highest-degree vertex and mark its component in a compact `Vec<u64>`
//!    bitset (1 bit per vertex). Small frontiers run sequential top-down push;
//!    large frontiers switch to parallel bottom-up pull over disjoint `u64`
//!    words with early exit on the first visited neighbor (zero atomics, zero
//!    frontier allocations). Connected graphs return immediately without
//!    modifying `candidates`.
//! 2. **Single-pass component bridging** ([`bridge_unreachable`]): if any
//!    vertices remain unmarked, collect one representative per unreachable
//!    component via bitset DFS, run bounded greedy search (`L = 16`) inside
//!    the reachable subgraph in parallel via [`NeighborPriorityQueue`], and
//!    insert bidirectional bridge candidates to the closest reachable
//!    neighbors.

use std::collections::{HashMap, HashSet};

use rayon::prelude::*;

use crate::{
    graph::AdjacencyList,
    neighbor::{Neighbor, NeighborPriorityQueue},
};

use super::dataset::inner::Dataset;

/// Beam width (`L`) for bridging greedy searches inside the reachable subgraph.
const BRIDGE_SEARCH_LIST_SIZE: usize = 16;

/// Minimum frontier size before switching from top-down push to parallel
/// bottom-up pull BFS.
const MIN_PULL_FRONTIER: usize = 4096;

/// Summary of connectivity repair work for debug instrumentation and tests.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct RepairStats {
    pub(super) before_unreachable: usize,
    pub(super) bridged_components: usize,
}

/// Bridges disconnected candidate components prior to final RobustPrune.
///
/// On already-connected candidate graphs, this performs only one
/// direction-optimizing bitset BFS and leaves `candidates` untouched.
pub(super) fn repair_connectivity(
    candidates: &mut [AdjacencyList<u32>],
    data: &dyn Dataset,
) -> RepairStats {
    let n = candidates.len();
    if n <= 1 {
        return RepairStats::default();
    }

    // Anchor at the highest-degree vertex so the initial reachable set is the
    // giant component rather than a tiny isolated clique.
    let anchor = candidates
        .par_iter()
        .enumerate()
        .max_by_key(|(_, adj)| adj.len())
        .map_or(0, |(i, _)| i as u32);

    let (visited, reached) = mark_reachable(candidates, anchor);
    let before_unreachable = n - reached;
    if before_unreachable == 0 {
        return RepairStats::default();
    }

    let bridged_components = bridge_unreachable(candidates, data, &visited, anchor);
    RepairStats {
        before_unreachable,
        bridged_components,
    }
}

/// Compact 1-bit-per-vertex bitset backed by `Vec<u64>`.
struct Bitset(Vec<u64>);

impl Bitset {
    fn new(n: usize) -> Self {
        Self(vec![0u64; n.div_ceil(64)])
    }

    #[inline]
    fn is_set(&self, i: usize) -> bool {
        (self.0[i >> 6] & (1u64 << (i & 63))) != 0
    }

    /// Sets bit `i`, returning `true` only on the `0 -> 1` transition.
    #[inline]
    fn set(&mut self, i: usize) -> bool {
        let word = &mut self.0[i >> 6];
        let mask = 1u64 << (i & 63);
        let was_unset = (*word & mask) == 0;
        *word |= mask;
        was_unset
    }

    #[inline]
    fn word_mask(n: usize, wi: usize) -> u64 {
        let limit = (n - (wi << 6)).min(64);
        if limit < 64 {
            (1u64 << limit) - 1
        } else {
            u64::MAX
        }
    }

    /// Iterates over every unset bit in `0..n`, skipping 64 set bits per
    /// `u64::MAX` word.
    fn for_each_unset(&self, n: usize, mut f: impl FnMut(u32)) {
        for (wi, &val) in self.0.iter().enumerate() {
            if val == u64::MAX {
                continue;
            }
            let base = wi << 6;
            let mut inv = !val & Self::word_mask(n, wi);
            while inv != 0 {
                f((base + inv.trailing_zeros() as usize) as u32);
                inv &= inv - 1;
            }
        }
    }
}

/// Runs one parallel bottom-up pull BFS level, writing newly discovered bits
/// into `pull_buf` and returning how many vertices were newly reached.
fn pull_step(graph: &[AdjacencyList<u32>], visited: &Bitset, pull_buf: &mut [u64]) -> usize {
    const WORDS_PER_TASK: usize = 64;
    let n = graph.len();
    pull_buf
        .par_chunks_mut(WORDS_PER_TASK)
        .enumerate()
        .map(|(chunk_idx, chunk)| {
            let mut added = 0usize;
            for (offset, out) in chunk.iter_mut().enumerate() {
                let wi = chunk_idx * WORDS_PER_TASK + offset;
                let vis_word = visited.0[wi];
                if vis_word == u64::MAX {
                    *out = 0;
                    continue;
                }
                let base = wi << 6;
                let mut newly = 0u64;
                let mut inv = !vis_word & Bitset::word_mask(n, wi);
                while inv != 0 {
                    let bit = inv.trailing_zeros() as usize;
                    inv &= inv - 1;
                    if graph[base + bit]
                        .iter()
                        .any(|&v| visited.is_set(v as usize))
                    {
                        newly |= 1u64 << bit;
                    }
                }
                *out = newly;
                added += newly.count_ones() as usize;
            }
            added
        })
        .sum()
}

/// Direction-optimizing BFS (Beamer) from `start`, returning the visited bitset
/// and total reachable vertex count.
///
/// Small frontiers expand top-down (push) sequentially. Once the frontier
/// exceeds `max(n / 128, 4096)`, traversal switches to parallel bottom-up pull
/// where each Rayon worker scans disjoint 64-word chunks and stops at the first
/// already-visited neighbor — avoiding atomic contention, frontier allocations,
/// and full adjacency scans on dense mid-BFS levels.
fn mark_reachable(graph: &[AdjacencyList<u32>], start: u32) -> (Bitset, usize) {
    let n = graph.len();
    let pull_threshold = (n / 128).max(MIN_PULL_FRONTIER);
    let mut visited = Bitset::new(n);
    visited.set(start as usize);

    let mut reached = 1usize;
    let mut frontier = vec![start];
    let mut next_frontier = Vec::new();
    let mut pull_buf = Vec::new();

    while !frontier.is_empty() {
        if frontier.len() >= pull_threshold {
            frontier.clear();
            pull_buf.resize(visited.0.len(), 0u64);
            loop {
                let added = pull_step(graph, &visited, &mut pull_buf);
                if added == 0 {
                    break;
                }
                reached += added;
                visited
                    .0
                    .par_iter_mut()
                    .zip(pull_buf.par_iter())
                    .for_each(|(v, &w)| *v |= w);

                if added < pull_threshold {
                    frontier.reserve(added);
                    for (wi, &w) in pull_buf.iter().enumerate() {
                        let mut bits = w;
                        let base = wi << 6;
                        while bits != 0 {
                            frontier.push((base + bits.trailing_zeros() as usize) as u32);
                            bits &= bits - 1;
                        }
                    }
                    break;
                }
            }
        } else {
            next_frontier.clear();
            for &u in &frontier {
                for &v in graph[u as usize].iter() {
                    if visited.set(v as usize) {
                        next_frontier.push(v);
                    }
                }
            }
            reached += next_frontier.len();
            std::mem::swap(&mut frontier, &mut next_frontier);
        }
    }

    (visited, reached)
}

/// Bridges every unreachable component to the reachable component in one pass:
///
/// 1. Walk unmarked vertices by local DFS and pick one representative per
///    component (exact on the undirected leaf candidate graph).
/// 2. Run bounded greedy search inside `visited` in parallel for each
///    representative to find its closest reachable neighbors (`<= L`).
/// 3. Insert bidirectional bridge candidates between each representative and
///    those neighbors (skipping unrankable/NaN pairs to match `leaf_build`).
fn bridge_unreachable(
    candidates: &mut [AdjacencyList<u32>],
    data: &dyn Dataset,
    visited: &Bitset,
    start_id: u32,
) -> usize {
    let n = candidates.len();
    let mut covered = Bitset::new(n);
    let mut reps = Vec::new();
    let mut stack = Vec::new();

    visited.for_each_unset(n, |u| {
        if !covered.set(u as usize) {
            return;
        }
        reps.push(u);
        stack.push(u);
        while let Some(x) = stack.pop() {
            for &y in candidates[x as usize].iter() {
                if !visited.is_set(y as usize) && covered.set(y as usize) {
                    stack.push(y);
                }
            }
        }
    });

    let links: Vec<(u32, Vec<u32>)> = reps
        .par_iter()
        .map_init(
            || {
                (
                    NeighborPriorityQueue::new(BRIDGE_SEARCH_LIST_SIZE),
                    HashSet::new(),
                )
            },
            |(queue, seen), &u| {
                let best =
                    greedy_search_reachable(candidates, data, start_id, u, visited, queue, seen);
                (u, best)
            },
        )
        .collect();

    let mut reverse: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut scratch = Vec::new();
    let mut bridged = 0usize;
    for (u, best) in links {
        if best.is_empty() {
            continue;
        }
        // `u` is outside `visited` and every `v` in `best` is a distinct vertex
        // inside `visited`, while `reps` itself is duplicate-free, so neither
        // direction introduces a duplicate edge.
        for &v in &best {
            reverse.entry(v).or_default().push(u);
        }
        candidates[u as usize].swap_with(&mut scratch);
        scratch.extend_from_slice(&best);
        candidates[u as usize].replace_from_iter_trusted(scratch.drain(..));
        bridged += 1;
    }
    for (v, added) in reverse {
        candidates[v as usize].swap_with(&mut scratch);
        scratch.extend(added);
        candidates[v as usize].replace_from_iter_trusted(scratch.drain(..));
    }
    bridged
}

/// Runs a synchronous greedy beam search from `start_id` toward `query_id`
/// strictly inside `visited`, returning the closest `<= L` reachable vertices
/// with finite distance.
fn greedy_search_reachable(
    graph: &[AdjacencyList<u32>],
    data: &dyn Dataset,
    start_id: u32,
    query_id: u32,
    visited: &Bitset,
    queue: &mut NeighborPriorityQueue<u32>,
    seen: &mut HashSet<u32>,
) -> Vec<u32> {
    let start_dist = data.distance(query_id, start_id);
    if !start_dist.is_finite() {
        return Vec::new();
    }
    queue.clear();
    seen.clear();

    seen.insert(start_id);
    queue.insert(Neighbor::new(start_id, start_dist));

    while let Some(curr) = queue.closest_notvisited() {
        for &nbr in graph[*curr.id() as usize].iter() {
            if !visited.is_set(nbr as usize) || !seen.insert(nbr) {
                continue;
            }
            let dist = data.distance(query_id, nbr);
            if dist.is_finite() {
                queue.insert(Neighbor::new(nbr, dist));
            }
        }
    }
    queue
        .iter()
        .map(|n| *n.id())
        .filter(|&v| v != query_id)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ANNResult;
    use crate::graph::pipnn::Dataset as _;
    use diskann_utils::views::rowmajor;
    use diskann_vector::distance::Metric;

    fn cliques(n: usize, size: usize) -> Vec<AdjacencyList<u32>> {
        (0..n as u32)
            .map(|u| {
                let mut adj = AdjacencyList::new();
                let base = (u / size as u32) * size as u32;
                let nbrs: Vec<u32> = (base..base + size as u32).filter(|&v| v != u).collect();
                adj.extend_from_slice(&nbrs);
                adj
            })
            .collect()
    }

    #[derive(Debug)]
    struct Line(usize);
    impl crate::graph::pipnn::Dataset for Line {
        fn nrows(&self) -> usize {
            self.0
        }
        fn dimensions(&self) -> usize {
            1
        }
        fn metric(&self) -> Metric {
            Metric::L2
        }
        fn gather(&self, _: &[u32], _: rowmajor::Mut<'_, f32>) -> ANNResult<()> {
            unreachable!()
        }
        fn distance(&self, a: u32, b: u32) -> f32 {
            (a as f32 - b as f32).powi(2)
        }
    }

    #[test]
    fn bridges_disconnected_cliques_and_leaves_connected_graph_unchanged() {
        let mut disconnected = cliques(40, 4);
        let line40 = Line(40);
        let stats = repair_connectivity(&mut disconnected, line40.backend().dataset());
        assert_eq!(stats.before_unreachable, 36);
        assert_eq!(stats.bridged_components, 9);
        assert_eq!(mark_reachable(&disconnected, 0).1, 40);
        assert_eq!(mark_reachable(&disconnected, 39).1, 40);

        let mut connected = cliques(8, 8);
        let before: Vec<Vec<u32>> = connected.iter().map(|a| a.to_vec()).collect();
        let line8 = Line(8);
        let stats = repair_connectivity(&mut connected, line8.backend().dataset());
        assert_eq!(stats, RepairStats::default());
        assert_eq!(
            connected.iter().map(|a| a.to_vec()).collect::<Vec<_>>(),
            before
        );
    }

    #[test]
    fn direction_optimizing_bfs_switches_to_pull_and_reaches_all_vertices() {
        // Large star-plus-ring graph whose level-1 frontier exceeds MIN_PULL_FRONTIER.
        let n = MIN_PULL_FRONTIER * 3;
        let mut g = vec![AdjacencyList::new(); n];
        for i in 1..=MIN_PULL_FRONTIER + 64 {
            g[0].push(i as u32);
            g[i].push(0);
        }
        for i in 1..n {
            let next = if i + 1 < n { i + 1 } else { 1 };
            g[i].push(next as u32);
            g[next].push(i as u32);
        }
        let (_, reached) = mark_reachable(&g, 0);
        assert_eq!(reached, n);
    }
}
