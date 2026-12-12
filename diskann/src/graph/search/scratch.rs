/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

#![warn(missing_debug_implementations, missing_docs)]

//! Scratch space for in-memory index based search

use hashbrown::HashSet;

use crate::{neighbor::NeighborPriorityQueue, utils::VectorId};

/// In-mem index related limits
pub(crate) const GRAPH_SLACK_FACTOR: f64 = 1.3_f64;

/// The largest ID tracked by the dense bitset of [`VisitedSet`].
const MAX_DENSE_VISITED_ID: usize = (1 << 20) - 1;

/// Scratch space used during graph search.
#[derive(Debug)]
pub(crate) struct SearchScratch<I, Q = NeighborPriorityQueue<I>> {
    /// A priority queue of the best candidates seen during search. This data structure is
    /// also responsible for determining the best unvisited candidate.
    ///
    /// Used by both sync and async.
    ///
    /// When used in a paged search context, this queue is unbounded.
    pub(crate) best: Q,

    /// A record of all ids visited during a search.
    ///
    /// Used by both sync and async.
    ///
    /// This is used to prevent multiple requests to the same `id` from the vector providers.
    pub(crate) visited: VisitedSet<I>,

    /// A buffer for adjacency lists.
    ///
    /// Only used by sync.
    ///
    /// Adjacency lists in the sync provider are guarded by read/write locks. The
    /// `id_scratch` is used to copy out the contents of an adjacency list to minimize the
    /// duration the lock is held.
    pub(crate) id_scratch: Vec<I>,

    /// A list of beam search nodes used during search. This is used when beam search is enabled
    /// to temporarily hold beam of nodes in each hop.
    pub(crate) beam_nodes: Vec<I>,

    /// A tracker for how many hops we have taken during the current search
    pub(crate) hops: u32,

    /// A tracker for how many comparisons we have made during the current search
    pub(crate) cmps: u32,
}

/// The priority queue in `SearchScratch` operates in two modes:
///
/// * Fixed: The queue has a fixed capacity and discards the worst members. This is used by
///   the standard nearest-neighbor search methods.
///
/// * Resizable: Allows the priority queue to be unbounded in size. This is used by paged
///   search to allow multiple rounds of searching.
#[derive(Debug, Clone, Copy)]
pub(crate) enum PriorityQueueConfiguration {
    /// Configure the priority queue in fixed-L mode with the provided `search_l`.
    Fixed(usize),
    /// Configure the priority queue in resizeable mode with the provided `search_l`.
    Resizable(usize),
}

impl<I> SearchScratch<I, NeighborPriorityQueue<I>>
where
    I: VectorId,
{
    /// Create a new `SearchScratch` with an uninitializd `dim`-dimensional query.
    ///
    /// This method is used when pre-allocating many scratch spaces and should not be used
    /// for general searching (use [`Self::new`] instead.
    ///
    /// # Parameters
    ///
    /// * `nbest`: The number of best candidates to track.
    /// * `size_hint`: If provided, hints at the capacity for preallocating the `visited` set.
    pub(crate) fn new(nbest: PriorityQueueConfiguration, size_hint: Option<usize>) -> Self {
        let visited = match size_hint {
            Some(size_hint) => VisitedSet::with_capacity(size_hint),
            None => VisitedSet::new(),
        };

        let best = match nbest {
            PriorityQueueConfiguration::Fixed(capacity) => NeighborPriorityQueue::new(capacity),
            PriorityQueueConfiguration::Resizable(capacity) => {
                NeighborPriorityQueue::auto_resizable_with_search_param_l(capacity)
            }
        };

        Self {
            best,
            visited,
            id_scratch: Vec::new(),
            beam_nodes: Vec::new(),
            hops: 0,
            cmps: 0,
        }
    }

    /// Reconfigures the queue lengths of `self` for a longer or shorter search.
    ///
    /// # Parameters
    ///
    /// * `nbest`: The new number of candidates to track.
    pub(crate) fn resize(&mut self, nbest: usize) {
        self.best.reconfigure(nbest);
    }

    /// Clear internal data structures.
    ///
    /// This allows `self` to be used for another search.
    pub(crate) fn clear(&mut self) {
        self.best.clear();
        self.visited.clear();
        self.id_scratch.clear();
        self.beam_nodes.clear();

        self.hops = 0;
        self.cmps = 0;
    }

    /// Return the currently configured `search_l`: the number of best candidates to track.
    #[cfg(test)]
    pub(crate) fn search_l(&self) -> usize {
        self.best.search_l()
    }
}

/// A set of visited IDs used to deduplicate candidates during graph search.
///
/// `u32` and `u64` IDs up to 2^20 - 1 are stored in a dense bitset that grows on demand to
/// cover the largest such ID inserted, using at most 128 KiB. All other IDs, including IDs
/// of other types, are stored in a hash set.
///
/// Clearing the set retains the allocated storage, and capacity reserved for the hash set is
/// only allocated once an ID is actually stored there.
#[derive(Debug)]
pub struct VisitedSet<I> {
    dense: Vec<u64>,
    sparse: HashSet<I>,
    sparse_reserve: Option<usize>,
}

impl<I> VisitedSet<I> {
    /// Create a new empty set without allocating.
    pub fn new() -> Self {
        Self {
            dense: Vec::new(),
            sparse: HashSet::new(),
            sparse_reserve: None,
        }
    }

    /// Create a new empty set that reserves space for at least `capacity` hashed IDs once
    /// the first ID that does not fit in the bitset is inserted.
    pub fn with_capacity(capacity: usize) -> Self {
        let mut this = Self::new();
        this.reserve(capacity);
        this
    }

    /// Reserve space for at least `additional` more hashed IDs.
    ///
    /// Like [`Self::with_capacity`], the reservation is deferred until the first ID that does
    /// not fit in the bitset is inserted.
    pub fn reserve(&mut self, additional: usize) {
        self.sparse_reserve = Some(self.sparse_reserve.unwrap_or(0).max(additional));
    }

    /// Remove all IDs while retaining allocated storage.
    pub fn clear(&mut self) {
        self.dense.clear();
        self.sparse.clear();
    }

    /// Return whether the set contains no IDs.
    pub fn is_empty(&self) -> bool {
        // `insert` only grows `dense` when setting a bit, and `clear` truncates it.
        self.dense.is_empty() && self.sparse.is_empty()
    }
}

impl<I> VisitedSet<I>
where
    I: Eq + std::hash::Hash + 'static,
{
    fn dense_index(id: &I) -> Option<usize> {
        let id = id as &dyn std::any::Any;
        let index = if let Some(id) = id.downcast_ref::<u32>() {
            usize::try_from(*id).ok()?
        } else {
            usize::try_from(*id.downcast_ref::<u64>()?).ok()?
        };
        (index <= MAX_DENSE_VISITED_ID).then_some(index)
    }

    /// Insert `id`, returning whether it was not already present.
    pub fn insert(&mut self, id: I) -> bool {
        let Some(index) = Self::dense_index(&id) else {
            if let Some(capacity) = self.sparse_reserve.take() {
                self.sparse.reserve(capacity);
            }
            return self.sparse.insert(id);
        };
        let word_index = index / 64;
        if word_index >= self.dense.len() {
            self.dense.resize(word_index + 1, 0);
        }
        let (word, mask) = (&mut self.dense[word_index], 1 << (index % 64));
        if *word & mask != 0 {
            return false;
        }
        *word |= mask;
        true
    }

    /// Return whether `id` is present.
    pub fn contains(&self, id: &I) -> bool {
        match Self::dense_index(id) {
            Some(index) => self
                .dense
                .get(index / 64)
                .is_some_and(|word| word & (1 << (index % 64)) != 0),
            None => self.sparse.contains(id),
        }
    }
}

impl<I> Default for VisitedSet<I> {
    fn default() -> Self {
        Self::new()
    }
}

impl<I> Extend<I> for VisitedSet<I>
where
    I: Eq + std::hash::Hash + 'static,
{
    fn extend<T: IntoIterator<Item = I>>(&mut self, iter: T) {
        iter.into_iter().for_each(|id| {
            self.insert(id);
        });
    }
}

/// Estimate the size of the node visited set. This needs to be upper bound of the number of
/// nodes visited during search. The formula is based on initial theoretical analysis and
/// adjusted with MARGIN_FACTOR obtained from empirical data.
///
/// The formula is:
/// ```math
/// MARGIN_FACTOR * max_degree * GRAPH_SLACK_FACTOR * search_list_size
/// ```
///
/// ## Explanation
///
/// * `visited_nodes <= number_of_hops * max_degree`.
/// * `number_of_hops` is generally `MARGIN_FACTOR * L`.
/// * `MAX_DEGREE` is adjusted with `GRAPH_SLACK_FACTOR`.
///
/// In future, this could be more precisely computed by either of two approaches:
///
/// 1. Analyzing data in index build time based on theory
/// 2. At run time by analyzing about 1000 queries and taking maximum size
pub(crate) fn estimate_node_visited_set_size(max_degree: usize, search_list_size: usize) -> usize {
    // The `MARGIN_FACTOR` is obtained by running search queries on the Sift 1M and
    // OpenAI datasets, checking maximum visited nodes, and comparing it with the formula.
    const MARGIN_FACTOR: f64 = 1.1;

    (MARGIN_FACTOR * max_degree as f64 * GRAPH_SLACK_FACTOR * search_list_size as f64).ceil()
        as usize
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neighbor::Neighbor;

    #[test]
    fn test_new() {
        {
            let x = SearchScratch::<u64, NeighborPriorityQueue<u64>>::new(
                PriorityQueueConfiguration::Fixed(10),
                None,
            );

            assert!(!x.best.is_resizable());
            assert_eq!(x.search_l(), 10);
            assert_eq!(x.best.search_l(), 10);
            assert_eq!(x.visited.dense.capacity(), 0);
            assert_eq!(x.visited.sparse.capacity(), 0);

            assert!(x.visited.is_empty());
            assert!(x.id_scratch.is_empty());

            assert!(x.hops == 0);
            assert!(x.cmps == 0);
        }

        {
            let x = SearchScratch::<u64, NeighborPriorityQueue<u64>>::new(
                PriorityQueueConfiguration::Resizable(10),
                None,
            );

            assert!(x.best.is_resizable());
            assert_eq!(x.search_l(), 10);
            assert_eq!(x.best.search_l(), 10);
            assert_eq!(x.visited.dense.capacity(), 0);
            assert_eq!(x.visited.sparse.capacity(), 0);

            assert!(x.visited.is_empty());
            assert!(x.id_scratch.is_empty());

            assert!(x.hops == 0);
            assert!(x.cmps == 0);
        }
    }

    #[test]
    fn test_resize() {
        let mut x = SearchScratch::<u64, _>::new(PriorityQueueConfiguration::Fixed(5), None);
        assert_eq!(x.search_l(), 5);
        x.resize(10);
        assert_eq!(x.search_l(), 10);
    }

    #[test]
    fn test_reconfigure() {
        let mut x = SearchScratch::<u64, NeighborPriorityQueue<u64>>::new(
            PriorityQueueConfiguration::Fixed(5),
            None,
        );
        assert_eq!(x.search_l(), 5);

        x.resize(10);
        assert_eq!(x.search_l(), 10);
    }

    #[test]
    fn test_clear() {
        let mut x = SearchScratch::<u64, NeighborPriorityQueue<u64>>::new(
            PriorityQueueConfiguration::Fixed(5),
            None,
        );

        x.visited.insert(1);
        x.visited.insert(10);

        x.id_scratch.push(1);
        x.id_scratch.push(10);

        x.best.insert(Neighbor::new(1, 1.0));
        x.best.insert(Neighbor::new(10, 2.0));
        assert_eq!(x.best.size(), 2);

        // Do the clear.
        x.clear();
        assert!(x.visited.is_empty());
        assert!(x.id_scratch.is_empty());
        assert_eq!(x.best.size(), 0);

        assert!(x.hops == 0);
        assert!(x.cmps == 0);
    }

    #[test]
    fn visited_set_handles_dense_and_full_width_ids() {
        let mut visited = VisitedSet::<u64>::new();

        for id in [0, 63, 64, MAX_DENSE_VISITED_ID as u64] {
            assert!(!visited.contains(&id));
            assert!(visited.insert(id));
            assert!(visited.contains(&id));
            assert!(!visited.insert(id));
        }

        for id in [MAX_DENSE_VISITED_ID as u64 + 1, u32::MAX as u64, u64::MAX] {
            assert!(!visited.contains(&id));
            assert!(visited.insert(id));
            assert!(visited.contains(&id));
            assert!(!visited.insert(id));
        }

        assert!(!visited.contains(&1));
        assert!(!visited.contains(&65));
        assert!(!visited.is_empty());
        assert_eq!(visited.dense.len(), (MAX_DENSE_VISITED_ID + 1) / 64);
        assert_eq!(visited.sparse.len(), 3);

        visited.clear();
        assert!(visited.is_empty());
        for id in [0, MAX_DENSE_VISITED_ID as u64 + 1, u64::MAX] {
            assert!(!visited.contains(&id));
            assert!(visited.insert(id));
        }
    }

    #[test]
    fn visited_set_handles_u32_ids() {
        let mut visited = VisitedSet::<u32>::new();
        for id in [5, MAX_DENSE_VISITED_ID as u32, u32::MAX] {
            assert!(visited.insert(id));
            assert!(visited.contains(&id));
            assert!(!visited.insert(id));
        }
        assert_eq!(visited.sparse.len(), 1);
    }

    #[test]
    fn visited_set_uses_hashing_for_other_id_types() {
        let mut visited = VisitedSet::<i32>::new();
        assert!(visited.is_empty());
        for id in [-1, 0, 1] {
            assert!(visited.insert(id));
            assert!(!visited.insert(id));
            assert!(visited.contains(&id));
        }
        assert!(!visited.is_empty());
        assert!(visited.dense.is_empty());
        assert_eq!(visited.sparse.len(), 3);

        visited.clear();
        assert!(visited.is_empty());
        assert!(!visited.contains(&-1));
    }

    #[test]
    fn visited_set_reserves_hash_set_lazily() {
        let mut visited = VisitedSet::<u64>::with_capacity(100);
        assert_eq!(visited.sparse.capacity(), 0);

        visited.insert(1);
        assert_eq!(visited.sparse.capacity(), 0);

        visited.insert(u64::MAX);
        assert!(visited.sparse.capacity() >= 100);

        visited.clear();
        visited.reserve(1000);
        assert!(visited.sparse.capacity() < 1000);
        visited.insert(u64::MAX - 1);
        assert!(visited.sparse.capacity() >= 1000);
    }

    #[test]
    fn visited_set_clear_retains_storage() {
        let mut visited = VisitedSet::<u32>::default();
        visited.extend([3, 1000, 3]);
        assert!(visited.contains(&3));
        assert!(visited.contains(&1000));

        let capacity = visited.dense.capacity();
        visited.clear();
        assert!(visited.is_empty());
        assert!(!visited.contains(&3));
        assert!(!visited.contains(&1000));
        assert_eq!(visited.dense.capacity(), capacity);

        // Smaller IDs after a clear must not observe stale bits.
        assert!(visited.insert(1000));
        assert!(!visited.contains(&3));
    }

    #[test]
    fn not_in_mut_suppresses_duplicates_for_dense_and_sparse_ids() {
        use crate::graph::glue::{Accept, NotInMut, Predicate, PredicateMut};

        let mut visited = VisitedSet::<u64>::new();
        let mut predicate = NotInMut::new(&mut visited);

        for id in [7, u64::MAX] {
            assert!(predicate.eval(&id));
            assert!(predicate.eval_mut(&id));
            assert!(!predicate.eval(&id));
            assert!(!predicate.eval_mut(&id));
        }

        let accepted = Accept::new(8);
        assert!(predicate.eval_mut(&accepted));
        assert!(!predicate.eval_mut(&accepted));
        assert!(!predicate.eval(&8));
    }
}
