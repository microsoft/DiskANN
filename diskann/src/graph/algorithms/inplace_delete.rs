/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! # Inplace Delete
//!
//! The inplace deletion algorithm is meant to be run on a node `v` that is either about
//! to be deleted or was recently deleted. It is particularly useful when deletion of a
//! node `v` removes the data for this node, blocking navigation through `v`. The algorithm
//! patches around `v` in an attempt to preserve navigability.
//!
//! It consists of several logical phases:
//!
//! 1. Construct three collections of nodes:
//!
//!   - A "replacement" set `R`.
//!   - A collection of "in neighbors" `I` where each entry in `I` (at the time of sampling)
//!     contains an edge to `v`.
//!   - A collection of "out neighbors" `O` consisting of all nodes `u` such that there is
//!     an edge `(v, u)`.
//!
//! 2. Given a scalar number of replacements `r`, compute a set of pending graph
//!    modifications `G` by
//!    ```math
//!    G = { (a, b) | a in I, b in R, distance(a, b) is within the top r for b in R }
//!                                           union
//!        { (b, a) | a in O, b in R, distance(a, b) is within the top r for b in R }
//!    ```
//!
//! 3. Add all edges in `G` to the graph, grouped by source node, pruning whenever the
//!    resulting adjacency list would exceed [`Config::max_degree`].
//!
//!    Note that `v` is removed from the destination of any adjacency list.
//!
//! 4. Clear the adjacency list for `v`.
//!
//! Candidate discovery is computed in one of the following ways:
//!
//! * [`OneHop`]: The sets `O` and `R` are computed as the live members of `v`'s adjacency
//!   list. `I` is the subset of `O` with an edge to `v`.
//!
//! * [`TwoHopAndOneHop`]: `O` and `R` contain the live members of `v`'s adjacency list.
//!   The incoming-neighbor candidates `C` are computed as
//!   ```math
//!   C = O union { b | there exists an edge (a, b) where a in O and b is live }
//!   ```
//!   Finally, `I` is the subset of `C` with an edge to `v`.
//!
//! * [`VisitedAndTopK`]: The set `O` contains the live members of `v`'s adjacency list.
//!   `R` is computed via the top [`VisitedAndTopK::k_value`] candidates after conducting
//!   a graph search using the data for `v` with [`VisitedAndTopK::l_value`] for the search L.
//!   `I` is sampled from up to `l_value` live search results before truncation to `k_value`,
//!   retaining those with an edge to `v`.
//!
//!   Note that unlike the other methods, [`VisitedAndTopK`] requires access to `v`'s data
//!   in order to perform the graph search.
//!

use std::{borrow::BorrowMut, fmt::Debug, num::NonZeroUsize};

use diskann_utils::{Reborrow, future::SendFuture};
use diskann_vector::DistanceFunction;
use hashbrown::{HashMap, HashSet};

use crate::{
    ANNResult, HasId,
    error::IntoANNResult,
    graph::{
        AdjacencyList, Config, algorithms,
        glue::{NeighborAccessor, NeighborAccessorMut, PruneAccessor, SearchAccessor},
        internal::{BackedgeBuffer, prune},
        search::record::NoopSearchRecord,
        workingset::View,
    },
    internal,
    neighbor::{self, Neighbor},
    utils::VectorId,
};

pub trait Access: HasId + Send {
    type PruneAccessor<'a>: PruneAccessor<Id = Self::Id>
    where
        Self: 'a;

    fn prune_accessor(&mut self) -> impl std::borrow::BorrowMut<Self::PruneAccessor<'_>> + Send;

    /// Keep only the non-deleted entries of `ids` without changing relative ordering.
    ///
    /// It is important that order of the non-deleted entries is preserved. Use
    /// [`AdjacencyList::retain`] for this purpose.
    ///
    /// Out-of-bounds IDs may be considered as deleted.
    ///
    /// # Errors
    ///
    /// Returns an error if liveness cannot be determined due to an infrastructure failure.
    fn keep_live(&mut self, ids: &mut AdjacencyList<Self::Id>) -> impl SendFuture<ANNResult<()>>;
}

pub trait TopKAccess: Access {
    type SearchAccessor<'a>: SearchAccessor<Id = Self::Id>
    where
        Self: 'a;

    fn search_accessor(&mut self) -> impl std::borrow::BorrowMut<Self::SearchAccessor<'_>> + Send;

    //----------//
    // Provided //
    //----------//

    /// Return `true` if [`Self::SearchAccessor`] already removes deleted items from its results.
    ///
    /// When in doubt, do not extend this method. Incorrectly implementing it can severely
    /// degrade the quality of the deletion algorithms.
    fn hint_deleted_already_excluded(&self) -> bool {
        false
    }
}

#[derive(Debug)]
pub struct Workspace<I>
where
    I: VectorId,
{
    /// Output: The delta to apply as a result of running the algorithm.
    edges: HashMap<I, BackedgeBuffer<I>>,

    prune: prune::Scratch<I>,
    pool: Vec<Neighbor<I>>,
    out_neighbors: AdjacencyList<I>,
    in_neighbors: AdjacencyList<I>,
    replace: AdjacencyList<I>,
    // Algorithm specific
    set: HashSet<I>,
}

impl<I> Workspace<I>
where
    I: VectorId,
{
    pub fn new() -> Self {
        Self {
            edges: HashMap::new(),
            prune: prune::Scratch::new(),
            pool: Vec::new(),
            out_neighbors: AdjacencyList::new(),
            in_neighbors: AdjacencyList::new(),
            replace: AdjacencyList::new(),
            set: HashSet::new(),
        }
    }

    pub fn one_hop<A>(
        &mut self,
        one_hop: &OneHop,
        accessor: &mut A,
        id: A::Id,
        config: &Config,
    ) -> impl SendFuture<ANNResult<()>>
    where
        A: Access<Id = I>,
    {
        async move {
            one_hop.discover(accessor, id, self).await?;

            add_edges_and_drop(
                accessor.prune_accessor().borrow_mut(),
                id,
                config,
                &self.edges,
                &mut self.prune,
            )
            .await?;

            Ok(())
        }
    }

    pub fn two_hop_and_one_hop<A>(
        &mut self,
        two_hop: &TwoHopAndOneHop,
        accessor: &mut A,
        id: A::Id,
        config: &Config,
    ) -> impl SendFuture<ANNResult<()>>
    where
        A: Access<Id = I>,
    {
        async move {
            two_hop.discover(accessor, id, self).await?;

            add_edges_and_drop(
                accessor.prune_accessor().borrow_mut(),
                id,
                config,
                &self.edges,
                &mut self.prune,
            )
            .await?;

            Ok(())
        }
    }

    pub fn visited_and_topk<A>(
        &mut self,
        visited_and_topk: &VisitedAndTopK,
        accessor: &mut A,
        id: A::Id,
        config: &Config,
    ) -> impl SendFuture<ANNResult<()>>
    where
        A: TopKAccess<Id = I>,
    {
        async move {
            visited_and_topk
                .discover(accessor, id, config, self)
                .await?;

            add_edges_and_drop(
                accessor.prune_accessor().borrow_mut(),
                id,
                config,
                &self.edges,
                &mut self.prune,
            )
            .await?;

            Ok(())
        }
    }

    pub(crate) fn delta(&self) -> &HashMap<I, BackedgeBuffer<I>> {
        &self.edges
    }

    pub(crate) fn prune(&mut self) -> &mut prune::Scratch<I> {
        &mut self.prune
    }
}

#[derive(Debug, Clone)]
pub enum InplaceDeleteMethod {
    OneHop(OneHop),
    TwoHopAndOneHop(TwoHopAndOneHop),
    VisitedAndTopK(VisitedAndTopK),
}

impl From<OneHop> for InplaceDeleteMethod {
    fn from(one_hop: OneHop) -> Self {
        Self::OneHop(one_hop)
    }
}

impl From<TwoHopAndOneHop> for InplaceDeleteMethod {
    fn from(two_hop: TwoHopAndOneHop) -> Self {
        Self::TwoHopAndOneHop(two_hop)
    }
}

impl From<VisitedAndTopK> for InplaceDeleteMethod {
    fn from(visited_and_topk: VisitedAndTopK) -> Self {
        Self::VisitedAndTopK(visited_and_topk)
    }
}

//--------//
// OneHop //
//--------//

#[derive(Debug, Clone)]
pub struct OneHop {
    pub replacements: NonZeroUsize,
}

impl OneHop {
    pub fn new(replacements: NonZeroUsize) -> Self {
        Self { replacements }
    }

    pub(crate) async fn discover<A>(
        &self,
        accessor: &mut A,
        id: A::Id,
        scratch: &mut Workspace<A::Id>,
    ) -> ANNResult<()>
    where
        A: Access,
    {
        let Self { replacements } = self.clone();

        accessor
            .prune_accessor()
            .borrow_mut()
            .neighbors()
            .borrow_mut()
            .get_neighbors(id, scratch.out_neighbors.as_empty())
            .await?;

        accessor.keep_live(&mut scratch.out_neighbors).await?;

        scratch.in_neighbors.clear();
        scratch
            .in_neighbors
            .overwrite_trusted(&scratch.out_neighbors);

        let temp = &mut scratch.replace;
        keep_items_referencing(
            &mut scratch.in_neighbors,
            id,
            accessor
                .prune_accessor()
                .borrow_mut()
                .neighbors()
                .borrow_mut(),
            temp,
        )
        .await?;

        // The candidates are just the filtered `out_neighbors`.
        //
        // We can reuse `buf` as the target to save an allocation.
        scratch.replace.overwrite_trusted(&scratch.out_neighbors);

        let mut prune = accessor.prune_accessor();
        FilterCandidates { replacements }
            .filter_candidates(prune.borrow_mut(), scratch)
            .await?;

        Ok(())
    }
}

//--------//
// TwoHop //
//--------//

#[derive(Debug, Clone)]
pub struct TwoHopAndOneHop {
    pub replacements: NonZeroUsize,
}

impl TwoHopAndOneHop {
    pub fn new(replacements: NonZeroUsize) -> Self {
        Self { replacements }
    }

    pub(crate) async fn discover<A>(
        &self,
        accessor: &mut A,
        id: A::Id,
        scratch: &mut Workspace<A::Id>,
    ) -> ANNResult<()>
    where
        A: Access,
    {
        let Self { replacements } = self.clone();
        accessor
            .prune_accessor()
            .borrow_mut()
            .neighbors()
            .borrow_mut()
            .get_neighbors(id, scratch.out_neighbors.as_empty())
            .await?;

        accessor.keep_live(&mut scratch.out_neighbors).await?;

        let set = &mut scratch.set;
        set.clear();

        {
            let mut prune = accessor.prune_accessor();
            let mut neighbors = prune.borrow_mut().neighbors();
            for neighbor in scratch.out_neighbors.iter() {
                set.insert(*neighbor);
                neighbors
                    .borrow_mut()
                    .get_neighbors(*neighbor, scratch.in_neighbors.as_empty())
                    .await?;
                set.extend(scratch.in_neighbors.iter().copied());
            }
        }

        set.remove(&id);
        scratch
            .in_neighbors
            .replace_from_iter_unique(set.iter().copied());
        accessor.keep_live(&mut scratch.in_neighbors).await?;

        let mut prune = accessor.prune_accessor();
        keep_items_referencing(
            &mut scratch.in_neighbors,
            id,
            prune.borrow_mut().neighbors().borrow_mut(),
            &mut scratch.replace,
        )
        .await?;

        scratch.replace.overwrite_trusted(&scratch.out_neighbors);

        FilterCandidates { replacements }
            .filter_candidates(prune.borrow_mut(), scratch)
            .await?;

        Ok(())
    }
}

//----------------//
// VisitedAndTopK //
//----------------//

#[derive(Debug, Clone)]
pub struct VisitedAndTopK {
    pub replacements: NonZeroUsize,
    pub l_value: NonZeroUsize,
    pub k_value: NonZeroUsize,
}

impl VisitedAndTopK {
    pub(crate) async fn discover<A>(
        &self,
        accessor: &mut A,
        id: A::Id,
        config: &Config,
        scratch: &mut Workspace<A::Id>,
    ) -> ANNResult<()>
    where
        A: TopKAccess,
    {
        let Self {
            replacements,
            l_value,
            k_value,
        } = self;

        // Find the replacement candidates using graph search.
        {
            let mut search_accessor = accessor.search_accessor();
            let num_start_points = search_accessor.borrow_mut().num_starting_points().await?;

            let mut search_scratch =
                algorithms::search_scratch(config.max_degree(), l_value.get(), num_start_points);

            algorithms::search(
                search_accessor.borrow_mut(),
                NonZeroUsize::MIN,
                &mut search_scratch,
                &mut NoopSearchRecord::new(),
            )
            .await?;

            scratch
                .replace
                .replace_from_iter_trusted(search_scratch.best.iter().map(|n| *n.id()));
        }

        // Get the current out-neighbors and filter out deleted points from the candidate
        // stream (if needed) as well as the out-neighbors.
        accessor
            .prune_accessor()
            .borrow_mut()
            .neighbors()
            .borrow_mut()
            .get_neighbors(id, scratch.out_neighbors.as_empty())
            .await?;

        if !accessor.hint_deleted_already_excluded() {
            accessor.keep_live(&mut scratch.replace).await?;
        }
        scratch.replace.truncate(l_value.get());

        accessor.keep_live(&mut scratch.out_neighbors).await?;

        scratch.in_neighbors.clear();
        scratch.in_neighbors.overwrite_trusted(&scratch.replace);

        let mut prune = accessor.prune_accessor();

        // The in-neighbors are those in the replacement stream that have an edge `id`.
        keep_items_referencing(
            &mut scratch.in_neighbors,
            id,
            prune.borrow_mut().neighbors().borrow_mut(),
            &mut AdjacencyList::with_capacity(config.max_degree().get()),
        )
        .await?;

        scratch.replace.truncate(k_value.get());
        FilterCandidates {
            replacements: *replacements,
        }
        .filter_candidates(prune.borrow_mut(), scratch)
        .await?;

        Ok(())
    }
}

/////////////
// Helpers //
/////////////

#[derive(Debug, Clone, Copy)]
struct FilterCandidates {
    replacements: NonZeroUsize,
}

impl FilterCandidates {
    async fn filter_candidates<A>(
        &self,
        prune: &mut A,
        scratch: &mut Workspace<A::Id>,
    ) -> ANNResult<()>
    where
        A: PruneAccessor,
    {
        // This is the total union of elements that we consider for neighbors.
        // It's possible there is some repitition, but implementations of `Fill` should
        // already properly handle that.
        let (view, computer) = prune
            .fill(internal::chain(
                internal::chain(
                    scratch.replace.iter().copied(),
                    scratch.in_neighbors.iter().copied(),
                ),
                scratch.out_neighbors.iter().copied(),
            ))
            .await
            .into_ann_result()?;

        self.filter_candidates_inner::<A::View<'_>, A::Id, _>(view, &computer, scratch);

        Ok(())
    }

    fn filter_candidates_inner<M, I, C>(&self, view: M, computer: &C, scratch: &mut Workspace<I>)
    where
        I: VectorId,
        M: View<I>,
        C: for<'a, 'b> DistanceFunction<M::ElementRef<'a>, M::ElementRef<'b>, f32>,
    {
        let Self { replacements } = self;

        // For each candidate `c` with an edge to `p`, compute the closest nodes to `c`
        // from the `best_k_candidates`.
        let edges = &mut scratch.edges;
        let pool = &mut scratch.pool;

        let in_neighbors = &scratch.in_neighbors;
        let out_neighbors = &scratch.out_neighbors;
        let replace = &scratch.replace;

        edges.clear();
        for neighbor in in_neighbors.iter() {
            pool.clear();
            let candidate = match view.get(*neighbor) {
                Some(candidate) => candidate,
                None => continue,
            };

            for other_id in replace.iter() {
                // Don't add a self edge.
                if other_id == neighbor {
                    continue;
                }

                let other = match view.get(*other_id) {
                    Some(other) => other,
                    None => continue,
                };

                pool.push(Neighbor::new(
                    *other_id,
                    computer.evaluate_similarity(candidate.reborrow(), other.reborrow()),
                ));
            }

            pool.sort_unstable_by(neighbor::ord::fast_distance);
            let best = pool
                .iter()
                .take(replacements.get())
                .map(|x| *x.id())
                .collect();
            edges.insert(*neighbor, best);
        }

        for &neighbor in out_neighbors.iter() {
            pool.clear();

            let candidate = match view.get(neighbor) {
                Some(candidate) => candidate,
                None => continue,
            };

            for other_id in replace.iter() {
                // Don't add a self edge.
                if other_id == &neighbor {
                    continue;
                }

                let other = match view.get(*other_id) {
                    Some(other) => other,
                    None => continue,
                };

                pool.push(Neighbor::new(
                    *other_id,
                    computer.evaluate_similarity(candidate.reborrow(), other.reborrow()),
                ));
            }

            pool.sort_unstable_by(neighbor::ord::fast_distance);
            pool.iter().take(replacements.get()).for_each(|n| {
                edges
                    .entry(*n.id())
                    .or_insert_with(BackedgeBuffer::default)
                    .push(neighbor);
            });
        }
    }
}

async fn add_edges_and_drop<A>(
    prune: &mut A,
    id: A::Id,
    config: &Config,
    edges: &HashMap<A::Id, BackedgeBuffer<A::Id>>,
    scratch: &mut prune::Scratch<A::Id>,
) -> ANNResult<()>
where
    A: PruneAccessor,
{
    for (src, dsts) in edges {
        algorithms::insert::add_edge_and_prune(
            prune,
            dsts,
            *src,
            scratch,
            Some(&algorithms::insert::Exclude::new(&id)),
            config,
        )
        .await?;
    }

    prune.neighbors().borrow_mut().clear(id).await?;
    Ok(())
}

/// Keep only the elements in `candidates` whose adjacency lists contain `id`.
async fn keep_items_referencing<A>(
    candidates: &mut AdjacencyList<A::Id>,
    id: A::Id,
    accessor: &mut A,
    buf: &mut AdjacencyList<A::Id>,
) -> ANNResult<()>
where
    A: NeighborAccessor,
{
    let mut i = 0;
    while let Some(candidate) = candidates.get(i).copied() {
        accessor.get_neighbors(candidate, buf.as_empty()).await?;

        if buf.contains(id) {
            // Keep this item, move the index.
            i += 1;
        } else {
            // Remove this item, replacing it with the item at the end which hasn't been
            // checked yet. So no need to increment the index.
            candidates.swap_remove(i);
        }
    }

    Ok(())
}
