/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! A pedantic index implementation used for testing alorithmic logic.

use std::{
    collections::{HashMap, HashSet},
    mem::ManuallyDrop,
    num::NonZeroUsize,
    sync::Arc,
};

use dashmap::{DashMap, mapref::entry::Entry};
use diskann_utils::{
    lazy_format,
    views::rowmajor::{self, Matrix},
};
use diskann_vector::distance::Metric;
use thiserror::Error;

use crate::{
    ANNResult, convert_error,
    error::message,
    graph::{
        self, AdjacencyList, SearchOutputBuffer, adjacencylist::Empty, ext::labeled, glue,
        search::PagedSearch, test::synthetic, workingset,
    },
    internal::counter::Counter,
    neighbor::Neighbor,
    utils::Bool,
};

#[cfg(any(test, feature = "testing"))]
use crate::ANNError;

//-------------//
// Sub-modules //
//-------------//

pub mod accessors;
pub(super) mod alg;

//------//
// Impl //
//------//

/// A starting point for graph search algorithms.
///
/// # Examples
///
/// ```rust
/// use diskann::graph::test::index::StartPoint;
///
/// // Create a starting point with ID 1 and a 3-dimensional vector
/// let start_point = StartPoint::new(1, vec![0.5, 1.2, -0.8]);
///
/// assert_eq!(start_point.id(), 1);
/// assert_eq!(start_point.vector(), &[0.5, 1.2, -0.8]);
/// ```
#[derive(Debug)]
pub struct StartPoint {
    id: u32,
    vector: Vec<f32>,
}

impl StartPoint {
    /// Construct a new start point with the given ID and vector.
    pub fn new(id: u32, vector: Vec<f32>) -> Self {
        Self { id, vector }
    }

    //// Return the ID of the start point.
    pub fn id(&self) -> u32 {
        self.id
    }

    /// Return the vector of the start point.
    pub fn vector(&self) -> &[f32] {
        &self.vector
    }
}

impl IntoIterator for StartPoint {
    type Item = Self;
    type IntoIter = std::iter::Once<Self>;

    fn into_iter(self) -> Self::IntoIter {
        std::iter::once(self)
    }
}

/// Configuration for the test index.
///
/// # Examples
///
/// ```rust
/// use diskann::graph::{self, test::index::{Config, StartPoint}};
/// use diskann_vector::distance::Metric;
///
/// let graph = graph::config::Builder::new(
///    8,
///    graph::config::MaxDegree::new(10),
///    100,
///    (Metric::L2).into(),
/// ).build().unwrap();
///
/// let start_points = vec![
///     StartPoint::new(0, vec![1.0, 2.0, 3.0]),
///     StartPoint::new(1, vec![4.0, 5.0, 6.0]),
/// ];
///
/// let config = Config::new(graph, Metric::L2, start_points).unwrap();
/// ```
#[derive(Debug, Clone)]
pub struct Config {
    start_points: HashMap<u32, Vec<f32>>,
    graph: graph::Config,
    dim: NonZeroUsize,
    metric: Metric,
}

impl Config {
    /// Create a new [`Config`] instance.
    ///
    /// # Errors
    ///
    /// Returns an error in the following cases:
    ///
    /// * No start points are provided.
    /// * The dimensions of the provided start points do not match or are zero.
    /// * The provided start points are not unique.
    pub fn new<I>(
        graph: graph::Config,
        metric: Metric,
        start_points: I,
    ) -> Result<Self, ConfigError>
    where
        I: IntoIterator<Item = StartPoint>,
    {
        let mut dim: Option<NonZeroUsize> = None;
        let mut count = 0;
        let start_points = start_points
            .into_iter()
            .map(|point| {
                match dim {
                    None => match NonZeroUsize::new(point.vector.len()) {
                        Some(d) => dim = Some(d),
                        None => return Err(ConfigError::DimCannotBeZero),
                    },
                    Some(dim) => {
                        if dim.get() != point.vector.len() {
                            return Err(ConfigError::MismatchedDims);
                        }
                    }
                }
                count += 1;
                Ok((point.id, point.vector))
            })
            .collect::<Result<HashMap<u32, Vec<f32>>, ConfigError>>()?;

        if start_points.is_empty() {
            return Err(ConfigError::NeedStartPoint);
        }

        if start_points.len() != count {
            return Err(ConfigError::StartPointsNotUnique);
        }

        let dim = match dim {
            None => return Err(ConfigError::DimCannotBeZero),
            Some(dim) => dim,
        };

        Ok(Self {
            start_points,
            graph,
            dim,
            metric,
        })
    }
}

/// Error conditions for [`Config::new`].
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("at least one start point must be specified")]
    NeedStartPoint,
    #[error("start points must be unique")]
    StartPointsNotUnique,
    #[error("not all start points have the same dimension")]
    MismatchedDims,
    #[error("start point dimension must be non-zero")]
    DimCannotBeZero,
}

convert_error!(ConfigError);

/// A test data index for validating DiskANN API guarantees.
///
/// The following is a list of properties this index seeks to maintain:
///
/// * Start points provided at construction time are immutable and cannot be deleted or modified.
/// * All calls to [`crate::graph::glue::NeighborAccessorMut::set_neighbors`] do not contain
///   duplicates.
/// * All calls to [`crate::graph::glue::NeighborAccessorMut::append_vector`] do not contain
///   duplicates and are disjoint with the current adjacency list.
/// * Vectors can be marked as deleted, removing access to their data but keeping access to
///   their adjacency lists.
/// * Scoped operatios to protect IDs during critical sections.
/// * Attempting to retrieve and ID that is not present is an error.
/// * All attempts to mutate the graph via [`crate::graph::glue::NeighborAccessorMut`] must
///   be preceeded by a successful insertion.
///
/// This index allows for some amount of concurrent access, but is not optimized for performance.
#[derive(Debug)]
pub struct Index {
    terms: DashMap<u32, Term>,
    config: Config,

    // Counters
    pub(crate) get_vector: Counter,
    pub(crate) set_vector: Counter,
    pub(crate) get_neighbors: Counter,
    pub(crate) set_neighbors: Counter,
    pub(crate) append_neighbors: Counter,
}

impl Index {
    //--------------//
    // Constructors //
    //--------------//

    /// Create a new [`Index`].
    pub fn new(config: Config) -> Self {
        let this = Self {
            terms: DashMap::new(),
            config,
            get_vector: Counter::new(),
            set_vector: Counter::new(),
            get_neighbors: Counter::new(),
            set_neighbors: Counter::new(),
            append_neighbors: Counter::new(),
        };

        for (id, value) in this.config.start_points.iter() {
            this.terms.insert(
                *id,
                Term {
                    data: Vector::Valid(value.clone()),
                    neighbors: AdjacencyList::new(),
                },
            );
        }

        this
    }

    /// Create a new [`Index`] from the given configuration, start points, and points.
    ///
    /// This method is used to pre-initialize an index to assist with search-only tests
    /// and performs the following checks:
    ///
    /// * All IDs yielded by the `start_points` iterator must indeed be start points in `config`.
    /// * The IDs in the `points` iterator must not overlap with the start points.
    /// * All data vectors in the `points` iterator must be equal to the dimension in `config`.
    /// * All adjacency lists must be within the maximum degree specified in `config`.
    ///
    /// After initialization, all adjacency lists are verified to ensure that they only
    /// contain either start point IDs or IDs yielded by the `points` iterator.
    pub fn new_from<I, T>(config: Config, start_points: I, points: T) -> ANNResult<Self>
    where
        I: IntoIterator<Item = (u32, AdjacencyList<u32>)>,
        T: IntoIterator<Item = (u32, Vec<f32>, AdjacencyList<u32>)>,
    {
        let this = Self::new(config);
        let max_degree = this.config.graph.max_degree().get();

        // Add the start points.
        for (id, neighbors) in start_points {
            if neighbors.len() > max_degree {
                return Err(message!(
                    "start point {} has neighbors with length {} when max degree is {}",
                    id,
                    neighbors.len(),
                    max_degree
                ));
            }

            if let Some(mut term) = this.terms.get_mut(&id) {
                term.neighbors = neighbors;
            } else {
                return Err(message!("id {} is not a valid start point", id));
            }
        }

        // Add the remaining points.
        for (id, data, neighbors) in points {
            if this.is_start_point(id) {
                return Err(message!(
                    "cannot assign start point {} through a regular point",
                    id
                ));
            }

            if neighbors.len() > max_degree {
                return Err(message!(
                    "point {} has neighbors with length {} when max degree is {}",
                    id,
                    neighbors.len(),
                    max_degree
                ));
            }

            if data.len() != this.dim() {
                return Err(message!(
                    "data for id {} has length {} but the index is expecting dim {}",
                    id,
                    data.len(),
                    this.dim(),
                ));
            }

            let term = Term {
                data: Vector::Valid(data),
                neighbors,
            };

            this.terms.insert(id, term);
        }

        // Now that we have inserted all the points - ensure our graph is consistent.
        this.is_consistent()?;
        Ok(this)
    }

    /// Return a fully-formed index with a grid of points.
    ///
    /// The start point will have internal ID `u32::MAX`.
    ///
    /// See the documentation for [`synthetic::Grid`] and [`synthetic::Grid::data`] for
    /// more details.
    pub fn grid(grid: synthetic::Grid, size: usize) -> ANNResult<Self> {
        let max_degree: usize = (grid.dim() * 2).into();
        let start_id = u32::MAX;

        let setup = grid.setup(size, start_id);

        let graph_config = graph::config::Builder::new(
            max_degree,
            graph::config::MaxDegree::same(),
            100,
            (Metric::L2).into(),
        )
        .build()?;

        // Create the index config with the grid start point.
        let index_config = Config::new(
            graph_config,
            Metric::L2,
            StartPoint::new(setup.start_id(), setup.start_point()),
        )?;

        // Initialize the index.
        Self::new_from(index_config, setup.start_neighbors(), setup.setup())
    }

    //---------//
    // Queries //
    //---------//

    /// Return the dimensionality of data contained by this index.
    pub fn dim(&self) -> usize {
        self.config.dim.get()
    }

    /// Return the largest degree this index is capable of holding.
    pub fn max_degree(&self) -> usize {
        self.config.graph.max_degree().get()
    }

    /// Return the [`Metric`] used by this index.
    pub fn distance_metric(&self) -> Metric {
        self.config.metric
    }

    /// Return the current [`graph::stats::DegreeStats`].
    pub fn degree_stats(&self) -> graph::stats::DegreeStats {
        self.terms
            .iter()
            .map(|ref_multi| ref_multi.value().neighbors.len())
            .collect()
    }

    /// Return `true` is `id` is a start point. Otherwise, return `false`.
    pub(crate) fn is_start_point(&self, id: u32) -> bool {
        self.config.start_points.contains_key(&id)
    }

    /// Return an iterator over all IDs, including soft deleted points and fixed start points.
    pub fn all_ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.terms.iter().map(|ref_multi| *ref_multi.key())
    }

    /// Return an iterator over all non-start-point IDs, including soft deleted points.
    pub fn non_start_points_ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.terms
            .iter()
            .map(|ref_multi| *ref_multi.key())
            .filter(|id| !self.is_start_point(*id))
    }

    /// Return an iterator over the start point IDs.
    pub fn start_point_ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.config.start_points.keys().copied()
    }

    /// Return an approximation of the collection of internal IDs currently in the index.
    ///
    /// This is approximate as it is not atomic. Thus, it is possible for other threads to
    /// update the collection of internal IDs while this operation is executing.
    pub fn all_internal_ids(&self) -> HashSet<u32> {
        self.terms
            .iter()
            .map(|ref_multi| *ref_multi.key())
            .collect()
    }

    /// Check whether all adjacency lists in `self` point to valid IDs.
    pub fn is_consistent(&self) -> ANNResult<()> {
        let all = self.all_internal_ids();
        for ref_multi in self.terms.iter() {
            let id = ref_multi.key();
            let term = ref_multi.value();
            for neighbor in term.neighbors.iter() {
                if !all.contains(neighbor) {
                    return Err(message!(
                        "term with id {} has neighbors {:?} \
                         but neighbor {} is not in the index",
                        id,
                        term.neighbors,
                        neighbor,
                    ));
                }
            }
        }

        Ok(())
    }

    /// Return `true` if `id` is present in the index but marked as deleted.
    ///
    /// If `id` is present but not marked deleted, returns `false`.
    ///
    /// An error is returned if `id` is not present in the index.
    fn is_deleted(&self, id: u32) -> Result<bool, InvalidId> {
        if let Some(term) = self.terms.get(&id) {
            Ok(term.is_deleted())
        } else {
            Err(InvalidId::Internal(id))
        }
    }

    /// Return the metrics recorded in the index.
    pub fn metrics(&self) -> Metrics {
        Metrics {
            get_vector: self.get_vector.value(),
            set_vector: self.set_vector.value(),
            get_neighbors: self.get_neighbors.value(),
            set_neighbors: self.set_neighbors.value(),
            append_neighbors: self.append_neighbors.value(),
        }
    }

    //-----------//
    // Neighbors //
    //-----------//

    /// Return a [`accessors::Neighbors`] for this index.
    pub fn neighbors(&self) -> accessors::Neighbors<'_> {
        accessors::Neighbors::new(self)
    }

    /// Get the neighbors for `id`.
    ///
    /// Return `true` if the `id` is undeleted - otherwise return false.
    pub(crate) fn get_neighbors(
        &self,
        id: u32,
        neighbors: Empty<'_, u32>,
    ) -> Result<bool, AccessedInvalidId> {
        match self.terms.get(&id) {
            Some(v) => {
                self.get_neighbors.increment();
                neighbors.take().overwrite_trusted(&v.neighbors);
                Ok(!v.data.is_deleted())
            }
            None => Err(AccessedInvalidId(id)),
        }
    }

    fn set_neighbors(&self, id: u32, neighbors: &[u32]) -> ANNResult<()> {
        if neighbors.len() > self.max_degree() {
            return Err(message!(
                "trying to assign neighbors with length {} when max degree is {}",
                neighbors.len(),
                self.max_degree()
            ));
        }

        match self.terms.get_mut(&id) {
            Some(mut term) => {
                term.neighbors.clear();
                term.neighbors.extend_from_slice(neighbors);

                // Even if we return an error due to duplicate neighbors, the assignment
                // still sticks. Since it doesn't exceed the graph degree, it's still a valid
                // assignment.
                self.set_neighbors.increment();

                // Check whether or not the input slice was unique. We can do this with
                // a length check because `extend_from_slice` deduplicates.
                //
                // If `neighbors` did have duplicates, then the final length of `v` will
                // be smaller.
                if term.neighbors.len() != neighbors.len() {
                    Err(message!("duplicate neighbors detected"))
                } else {
                    Ok(())
                }
            }
            None => Err(ANNError::new(AccessedInvalidId(id))),
        }
    }

    fn append_vector(&self, id: u32, neighbors: &[u32]) -> ANNResult<()> {
        match self.terms.get_mut(&id) {
            Some(mut term) => {
                // Do not allow `append_vector` to exceed the max degree.
                if let Some(estimate) = term.neighbors.len().checked_add(neighbors.len()) {
                    if estimate > self.max_degree() {
                        return Err(message!(
                            "append neighbors to {} will exceed the max degree",
                            id
                        ));
                    }
                } else {
                    return Err(message!("the number of neighbors is way too high"));
                }

                let added = term.neighbors.extend_from_slice(neighbors);
                self.append_neighbors.increment();
                if added != neighbors.len() {
                    Err(message!("duplicate ids in append-vector"))
                } else {
                    Ok(())
                }
            }
            None => Err(ANNError::new(AccessedInvalidId(id))),
        }
    }

    /// Return the adjacency lists in `self` as `source -> { destinations ... }` pairs.
    ///
    /// If `sort == true` then:
    ///
    /// * The returned vector will be ordered with the `source` entry increasing.
    /// * Each `destination` adjacency list will be sorted by increasing ID.
    pub fn dump_neighbors(&self, sort: bool) -> Vec<(u32, AdjacencyList<u32>)> {
        let mut neighbors: Vec<_> = self
            .terms
            .iter()
            .map(|ref_multi| {
                let mut neighbors = ref_multi.value().neighbors.clone();
                if sort {
                    neighbors.sort();
                }
                (*ref_multi.key(), neighbors)
            })
            .collect();

        if sort {
            // Unstable sort is fine: `DashMap` ensures the keys are unique.
            neighbors.sort_unstable_by_key(|(id, _)| *id);
        }

        neighbors
    }

    /// Remove all deleted items from the graph, modifying the adjacency lists of the
    /// remaining terms to guarantee that the items deleted have no incoming edges.
    ///
    /// This function receives by mutable reference to guarantee freedom from concurrent
    /// mutation which could otherwise reform edges to the purged items.
    ///
    /// Returns the number of items reclaimed.
    pub fn purge(&mut self) -> usize {
        let mut deleted = HashSet::new();
        self.terms.retain(|id, term| {
            if term.is_deleted() {
                deleted.insert(*id);
                false
            } else {
                true
            }
        });

        self.terms.iter_mut().for_each(|mut multi| {
            multi
                .value_mut()
                .neighbors
                .retain(|id| !deleted.contains(id));
        });

        deleted.len()
    }

    /// Run the provided closure on the associated term.
    fn get<F, R>(&self, id: u32, f: F) -> Result<Option<R>, AccessedInvalidId>
    where
        F: FnOnce(&[f32]) -> R,
    {
        match self.terms.get(&id) {
            Some(term) => Ok(term.data.get().map(f)),
            None => Err(AccessedInvalidId(id)),
        }
    }

    fn set(&self, vector: &[f32], id: u32) -> ANNResult<SetGuard<'_>> {
        #[derive(Debug, Clone, Copy, Error)]
        enum SetError {
            #[error("vector id {0} is already assigned")]
            AlreadyAssigned(u32),
            #[error("wrong dim - got {0}, expected {1}")]
            WrongDim(usize, usize),
        }

        convert_error!(SetError);

        // Ensure that the assigned vector has the correct length.
        if vector.len() != self.dim() {
            return Err(SetError::WrongDim(vector.len(), self.dim()).into());
        }

        let new_term = move || Term {
            neighbors: AdjacencyList::new(),
            data: Vector::Protected(vector.into()),
        };

        let result = match self.terms.entry(id) {
            Entry::Occupied(mut o) => match o.get().data {
                Vector::Valid(_) | Vector::Protected(_) => {
                    Err(SetError::AlreadyAssigned(id).into())
                }
                Vector::Deleted => {
                    o.insert(new_term());
                    Ok(())
                }
            },
            Entry::Vacant(term) => {
                term.insert(new_term());
                Ok(())
            }
        };

        result.map(|_: ()| {
            self.set_vector.increment();
            SetGuard::new(self, id)
        })
    }

    /// Attempt to protect the `id`.
    pub(super) fn try_protect(&self, id: u32) -> Result<Option<Protected<'_>>, InvalidId> {
        if self.is_start_point(id) {
            return Err(InvalidId::IsStartPoint(id));
        }

        match self.terms.entry(id) {
            Entry::Occupied(mut occupied) => {
                if occupied.get_mut().try_protect() {
                    #[expect(
                        clippy::expect_used,
                        reason = "we just marked the item as protected - so it's data is available"
                    )]
                    Ok(Some(Protected::new(
                        self,
                        occupied
                            .get_mut()
                            .get()
                            .expect("data is in the protected state"),
                        id,
                    )))
                } else {
                    Ok(None)
                }
            }
            Entry::Vacant(_) => Err(InvalidId::External(id)),
        }
    }

    fn partition_live(&self, ids: &mut AdjacencyList<u32>, deleted: Option<Empty<'_, u32>>) {
        let mut deleted = deleted.map(Empty::take);

        ids.retain(|i| {
            let retain = match self.is_deleted(*i) {
                Ok(true) => false,
                Ok(false) => true,
                Err(_) => false,
            };

            if !retain && let Some(deleted) = deleted.as_mut() {
                deleted.push(*i);
            }

            retain
        });
    }

    //--------//
    // Search //
    //--------//

    /// Return a search accesor for `query`.
    ///
    /// Returns an error if `query.len() != self.dim()`.
    pub fn search_accessor(&self, query: &[f32]) -> Result<accessors::Search<'_>, DimMismatch> {
        accessors::Search::new(self, query)
    }

    /// Conduct a search over `self` using [`graph::Search`], returning the neighbors.
    ///
    /// If `knn.is_some()`, the number of returned neighbors will be capped at `knn`.
    /// Otherwise, the results are unbounded.
    pub async fn search<'a, P>(
        &'a self,
        search: P,
        vector: &'a [f32],
        knn: Option<NonZeroUsize>,
    ) -> ANNResult<(Vec<Neighbor<u32>>, P::Output)>
    where
        P: graph::Search<u32>,
    {
        let mut accessor = self.search_accessor(vector)?;
        let mut buf = MaybeCapped::new(knn);
        let post_processor = glue::DefaultPostProcessor::default_post_processor(&accessor);
        let output = search
            .search(&mut accessor, post_processor, &mut buf)
            .await?;
        Ok((buf.into_inner(), output))
    }

    /// Construct a [`PagedSearch`] with `query`.
    pub async fn paged<'a>(
        &'a self,
        query: &'a [f32],
        l_value: NonZeroUsize,
    ) -> ANNResult<PagedSearch<accessors::Search<'a>>> {
        let accessor = self.search_accessor(query)?;
        PagedSearch::new(accessor, l_value).await
    }

    /// Conduct a search over `self` using [`graph::FilteredSearch`], returning the neighbors.
    ///
    /// If `knn.is_some()`, the number of returned neighbors will be capped at `knn`.
    /// Otherwise, the results are unbounded.
    pub async fn filtered<'a, P>(
        &'a self,
        search: P,
        vector: &'a [f32],
        predicate: &'a dyn labeled::QueryLabelProvider<u32>,
        knn: Option<NonZeroUsize>,
    ) -> ANNResult<(Vec<Neighbor<u32>>, P::Output)>
    where
        P: graph::FilteredSearch<u32>,
    {
        let mut accessor = labeled::FilteredAccessor::new(self.search_accessor(vector)?, predicate);

        let mut buf = MaybeCapped::new(knn);
        let post_processor = glue::DefaultPostProcessor::default_post_processor(&accessor);
        let output = search
            .filtered_search(&mut accessor, post_processor, &mut buf)
            .await?;
        Ok((buf.into_inner(), output))
    }

    //--------//
    // Insert //
    //--------//

    /// Return a prune accessor.
    fn prune_accessor<'a>(
        &'a self,
        options: &'a Options,
        overlay: Option<&workingset::map::Overlay<u32, workingset::map::Ref<[f32]>>>,
    ) -> accessors::Prune<'a> {
        let cap = if options.working_set_reuse {
            workingset::map::Capacity::Default
        } else {
            workingset::map::Capacity::None
        };

        let builder = workingset::map::Builder::new(cap);
        let builder = if let Some(overlay) = overlay {
            builder.with_overlay(overlay.clone())
        } else {
            builder
        };

        let set = builder.build(self.config.graph.max_occlusion_size().get());
        accessors::Prune::new(self, set)
    }

    fn insert_accessor<'a>(
        &'a self,
        vector: &'a [f32],
        options: &'a Options,
        overlay: Option<&workingset::map::Overlay<u32, workingset::map::Ref<[f32]>>>,
    ) -> Result<alg::Insert<'a>, DimMismatch> {
        Ok(alg::Insert::new(
            self.search_accessor(vector)?,
            self.prune_accessor(options, overlay),
        ))
    }

    /// Insert `vector` into the index with the given `id`.
    ///
    /// This function will fail if `id` is already in the index and is not deleted.
    /// Additionally, `id` is protected against concurrent inserts or deletes for the duration.
    pub async fn insert(&self, vector: &[f32], id: u32, options: &Options) -> ANNResult<()> {
        // Step 1 - try to insert the vector.
        let guard = self.set(vector, id)?;

        // Step 2 - run the insertion algorithm.
        graph::algorithms::insert::insert(
            &mut self.insert_accessor(vector, options, None)?,
            id,
            &self.config.graph,
        )
        .await?;

        guard.finish();
        Ok(())
    }

    /// Insert all elements of `dat` into the index, associating each row with its entry in `ids`.
    ///
    /// This function will fail if:
    ///
    /// * The `ids` are not unique.
    /// * Any `id` is already present in the index and is not deleted.
    /// * The number of unique `ids` and `data` rows do not match.
    ///
    /// Additionally, all `ids` are protected against concurrent inserts or deletes for the
    /// duration.
    ///
    /// Returns the number of tokio tasks spawns made through `handle`.
    ///
    /// # Cancel Safety
    ///
    /// This function is not cancel safe. The returned future must be polled to completion.
    pub async fn batch_insert(
        self: &Arc<Self>,
        data: Arc<rowmajor::Owned<f32>>,
        ids: Arc<[u32]>,
        options: &Options,
        handle: &tokio::runtime::Handle,
    ) -> ANNResult<SpawnCount> {
        // Did the provide us with sensible number of values.
        if data.nrows() != ids.len() {
            return Err(ANNError::message(
                "number of data rows does not match the number of ids",
            ));
        }

        // Ensure that all ids are unique.
        let mut seen = HashSet::new();
        for &id in ids.iter() {
            if !seen.insert(id) {
                return Err(ANNError::message(lazy_format!(
                    move,
                    "id {id} seen more than once"
                )));
            }
        }

        // Insert all IDs.
        let mut guards = Vec::new();
        for (vector, id) in std::iter::zip(data.rows(), ids.iter()) {
            guards.push(self.set(vector, *id)?);
        }

        let counter = Counter::new();
        let spawner = CountSpawns::new(&counter, handle);
        let overlay = workingset::map::Overlay::from_batch(data.clone(), ids.iter().cloned());
        graph::algorithms::batch::insert::standard(
            &spawner,
            ids.iter().copied(),
            &self.config.graph,
            || alg::BatchInsert::new(self.clone(), overlay.clone(), options.clone()),
        )
        .await?;

        // Release our protection on the items we've inserted.
        guards.into_iter().for_each(|guard| guard.finish());
        Ok(SpawnCount(counter.value()))
    }

    //--------//
    // Delete //
    //--------//

    /// Delete `id` and run the specified inplace delete algorithm to repair the graph.
    ///
    /// Returns [`Bool::TRUE`] if the inplace delete algorithm was run and `id` was marked
    /// as deleted. If `id` is already deleted or is protected, returns [`Bool::FALSE`].
    ///
    /// If an error is returned, `id` will not be marked as deleted.
    pub async fn delete(
        &self,
        id: u32,
        kind: graph::algorithms::inplace_delete::InplaceDeleteMethod,
        options: &Options,
    ) -> ANNResult<Bool> {
        use graph::algorithms::inplace_delete::{self, InplaceDeleteMethod as IDM};

        // Try to protect the item we are going to delete.
        let Some(guard) = self.try_protect(id)? else {
            return Ok(false.into());
        };

        let mut access = alg::InplaceDelete::new(self.prune_accessor(options, None));
        let mut workspace = inplace_delete::Workspace::new();

        match kind {
            IDM::OneHop(kind) => {
                workspace
                    .one_hop(&kind, &mut access, id, &self.config.graph)
                    .await?;
            }
            IDM::TwoHopAndOneHop(kind) => {
                workspace
                    .two_hop_and_one_hop(&kind, &mut access, id, &self.config.graph)
                    .await?;
            }
            IDM::VisitedAndTopK(kind) => {
                let search = self.search_accessor(guard.data())?;
                let mut accessor = alg::TopKInplaceDelete::new(access, search);
                workspace
                    .visited_and_topk(&kind, &mut accessor, id, &self.config.graph)
                    .await?;
            }
        }

        guard.delete();
        Ok(true.into())
    }

    /// Delete `ids` and run the specified inplace delete algorithm to repair the graph.
    ///
    /// This function will fail if any `id` does not exist, is already deleted, or is being
    /// protected by another concurrent operation. Additionally, all `ids` should be unique.
    ///
    /// One success, all `ids` will be marked as deleted. If an error is returned, no ids
    /// are marked as such.
    ///
    /// # Cancel Safety
    ///
    /// This function is not cancel safe. The returned future must be polled to completion.
    pub async fn batch_delete(
        self: &Arc<Self>,
        ids: Arc<[u32]>,
        kind: graph::algorithms::inplace_delete::InplaceDeleteMethod,
        options: &Options,
        handle: &tokio::runtime::Handle,
    ) -> ANNResult<SpawnCount> {
        // Attempt to protect all the IDs we are about to delete.
        //
        // This will both ensure that the IDs exist and that they are unique. However, the
        // resulting error message is less than great.
        let guards: Vec<_> = ids
            .iter()
            .map(|&i| -> ANNResult<_> {
                match self.try_protect(i)? {
                    Some(guard) => Ok(guard),
                    None => Err(ANNError::message(lazy_format!(
                        move,
                        "internal ID {i} is already protected"
                    ))),
                }
            })
            .collect::<ANNResult<_>>()?;

        // With all the guards now held, run the batch algorithm.
        let counter = Counter::new();
        let spawner = CountSpawns::new(&counter, handle);
        graph::algorithms::batch::inplace_delete::standard(
            &spawner,
            ids.clone(),
            &self.config.graph,
            || alg::BatchInplaceDelete::new(self.clone(), kind.clone(), options.clone()),
        )
        .await?;

        // Mark all the protected data as deleted.
        guards.into_iter().for_each(|g| g.delete());

        Ok(SpawnCount(counter.value()))
    }

    //-------------//
    // Consolidate //
    //-------------//

    /// Run consolidation on the `id`.
    pub async fn consolidate(
        &self,
        id: u32,
        options: &Options,
    ) -> ANNResult<graph::algorithms::consolidate::ConsolidateKind> {
        // FIXME: We do not aquire any kind of protection guard because the consolidate
        // algorithm needs to be tested in the presence of trying to access a deleted ID.

        let mut consolidate = self.consolidator(options);

        graph::algorithms::consolidate::consolidate(&mut consolidate, id, &self.config.graph).await
    }

    /// Return the consolidate implementation.
    ///
    /// This is used to test some error behaviors related to consolidation that cannot
    /// be reached through normal channels.
    pub(super) fn consolidator<'a>(&'a self, options: &'a Options) -> alg::Consolidate<'a> {
        alg::Consolidate::new(self, self.prune_accessor(options, None))
    }

    //------//
    // Test //
    //------//

    /// Run robust prune on `id`.
    #[cfg(test)]
    pub(super) async fn prune_id(&self, id: u32) -> ANNResult<()> {
        let mut workspace = graph::algorithms::insert::Workspace::new();
        let options = Options::default();
        let mut accessor = self.prune_accessor(&options, None);
        workspace
            .prune_node(&mut accessor, id, &self.config.graph)
            .await
    }

    #[cfg(test)]
    pub(crate) fn graph_config(&self) -> &graph::Config {
        &self.config.graph
    }
}

//--------//
// Guards //
//--------//

/// A guard used with [`Index::set`] that protects the newly inserted ID for the duration
/// of an insertion. If not explicitly finished, it will mark the newly inserted data as
/// deleted.
#[derive(Debug)]
struct SetGuard<'a> {
    index: &'a Index,
    id: u32,
}

impl<'a> SetGuard<'a> {
    fn new(index: &'a Index, id: u32) -> Self {
        Self { index, id }
    }

    #[expect(clippy::panic, reason = "failure represents an unrecoverable error")]
    fn finish(self) {
        let me = ManuallyDrop::new(self);

        // Intentionally panic for out-of-bounds IDs.
        match me.index.terms.get_mut(&me.id) {
            Some(mut term) => term.protected_to_valid(),
            None => panic!("id {} should have been properly protected", me.id),
        }
    }
}

impl Drop for SetGuard<'_> {
    #[expect(clippy::panic, reason = "failure represents an unrecoverable error")]
    fn drop(&mut self) {
        match self.index.terms.get_mut(&self.id) {
            Some(mut term) => term.protected_to_deleted(),
            None => panic!("id {} should have been properly protected", self.id),
        }
    }
}

/// Protect data associated with `id` in `index`.
///
/// If dropped outside of [`Self::delete`], then `id` will be restored to [`Vector::Valid`].
#[derive(Debug)]
pub(super) struct Protected<'a> {
    index: &'a Index,
    data: Vec<f32>,
    id: u32,
}

impl<'a> Protected<'a> {
    /// Protect `id`.
    ///
    /// This requires the data associated with `id` to be [`Vector::Protected`] in `index`.
    /// We cannot assert this because this is constructed while under a `DashMap` lock
    /// in `index`. Trying to check leads to a deadlock.
    fn new(index: &'a Index, data: &[f32], id: u32) -> Self {
        Self {
            index,
            data: data.into(),
            id,
        }
    }

    pub(super) fn data(&self) -> &[f32] {
        &self.data
    }

    /// Mark the protected item as deleted.
    #[expect(clippy::panic, reason = "failure represents an unrecoverable error")]
    pub(super) fn delete(mut self) {
        // Free the data before blocking the rest of the `Drop` logic.
        //
        // This relies on `Vec::new()` not allocating - so when we suppress its `Drop`, no
        // one minds.
        let _ = std::mem::take(&mut self.data);
        let me = ManuallyDrop::new(self);

        match me.index.terms.get_mut(&me.id) {
            Some(mut term) => term.protected_to_deleted(),
            None => panic!("id {} should have been properly protected", me.id),
        }
    }
}

impl Drop for Protected<'_> {
    #[expect(clippy::panic, reason = "failure represents an unrecoverable error")]
    fn drop(&mut self) {
        match self.index.terms.get_mut(&self.id) {
            Some(mut term) => term.protected_to_valid(),
            None => panic!("id {} should have been properly protected", self.id),
        }
    }
}

//---------//
// Spawner //
//---------//

#[derive(Debug, Clone, Copy, Default)]
#[cfg_attr(test, derive(serde::Serialize, serde::Deserialize))]
pub struct SpawnCount(usize);

impl std::ops::AddAssign for SpawnCount {
    fn add_assign(&mut self, rhs: Self) {
        self.0 += rhs.0
    }
}

#[cfg(test)]
impl crate::test::cmp::VerboseEq for SpawnCount {
    fn verbose_eq(&self, other: &Self) -> ANNResult<()> {
        self.0.verbose_eq(&other.0)
    }
}

#[derive(Debug)]
struct CountSpawns<'a> {
    counter: &'a Counter,
    handle: &'a tokio::runtime::Handle,
}

impl<'a> CountSpawns<'a> {
    fn new(counter: &'a Counter, handle: &'a tokio::runtime::Handle) -> Self {
        Self { counter, handle }
    }
}

impl crate::tokio::Spawn for CountSpawns<'_> {
    fn spawn<F>(&self, future: F) -> tokio::task::JoinHandle<F::Output>
    where
        F: std::future::Future<Output: Send + 'static> + Send + 'static,
    {
        self.counter.increment();
        self.handle.spawn(future)
    }
}

#[derive(Debug)]
struct MaybeCapped {
    data: Vec<Neighbor<u32>>,
    max: Option<NonZeroUsize>,
}

impl MaybeCapped {
    fn new(max: Option<NonZeroUsize>) -> Self {
        Self {
            data: Vec::with_capacity(max.unwrap_or(NonZeroUsize::MIN).get()),
            max,
        }
    }

    fn into_inner(self) -> Vec<Neighbor<u32>> {
        self.data
    }
}

impl SearchOutputBuffer<u32> for MaybeCapped {
    fn size_hint(&self) -> Option<usize> {
        self.max
            .map(|max| max.get().saturating_sub(self.data.len()))
    }

    fn push(&mut self, neighbor: Neighbor<u32>) -> graph::BufferState {
        match self.size_hint() {
            Some(remaining) => {
                if remaining != 0 {
                    self.data.push(neighbor);
                }
                if remaining > 1 {
                    graph::BufferState::Available
                } else {
                    graph::BufferState::Full
                }
            }
            None => {
                self.data.push(neighbor);
                graph::BufferState::Available
            }
        }
    }

    fn current_len(&self) -> usize {
        self.data.len()
    }

    fn extend<Itr>(&mut self, itr: Itr) -> usize
    where
        Itr: IntoIterator<Item = Neighbor<u32>>,
    {
        let start = self.data.len();
        let mut itr = itr.into_iter();
        while let Some(neighbor) = itr.next()
            && self.push(neighbor) == graph::BufferState::Available
        {}

        self.data.len() - start
    }
}

/// Index level metrics.
#[derive(Debug, Clone)]
#[cfg_attr(test, derive(serde::Serialize, serde::Deserialize))]
pub struct Metrics {
    pub get_vector: usize,
    pub set_vector: usize,
    pub get_neighbors: usize,
    pub set_neighbors: usize,
    pub append_neighbors: usize,
}

#[cfg(test)]
crate::test::cmp::verbose_eq!(Metrics {
    get_vector,
    set_vector,
    get_neighbors,
    set_neighbors,
    append_neighbors
});

#[derive(Debug)]
struct Term {
    neighbors: AdjacencyList<u32>,
    data: Vector,
}

impl Term {
    #[must_use]
    fn try_protect(&mut self) -> bool {
        self.data.try_protect()
    }

    fn protected_to_deleted(&mut self) {
        self.data.protected_to_deleted()
    }

    fn protected_to_valid(&mut self) {
        self.data.protected_to_valid()
    }

    fn get(&self) -> Option<&[f32]> {
        self.data.get()
    }

    fn is_deleted(&self) -> bool {
        self.data.is_deleted()
    }
}

/// A data vector that records whether or not it has been deleted.
#[derive(Debug)]
enum Vector {
    /// Vector data is valid and available for reading and deleting.
    Valid(Vec<f32>),

    /// Vector data is valid for reading, but a task is protecting it against mutation.
    ///
    /// Only the task that set the data to `Protected` is allowed to move this out of the
    /// `Protected` state.
    Protected(Vec<f32>),

    /// Vector data is deleted.
    Deleted,
}

impl Vector {
    /// Move `self` from [`Self::Valid`] to [`Self::Protected`] state. Return `true` only if
    /// the transition was successful.
    #[must_use]
    fn try_protect(&mut self) -> bool {
        let (replacement, success) = match std::mem::replace(self, Self::Deleted) {
            Self::Valid(data) => (Self::Protected(data), true),
            Self::Protected(data) => (Self::Protected(data), false),
            Self::Deleted => (Self::Deleted, false),
        };
        *self = replacement;

        success
    }

    /// Transition from the [`Self::Protected`] state to the [`Self::Deleted`] state.
    ///
    /// # Panics
    ///
    /// Panics if `self` is not protected.
    #[expect(clippy::panic, reason = "failure represents an unrecoverable error")]
    fn protected_to_deleted(&mut self) {
        if matches!(self, Self::Protected(_)) {
            *self = Self::Deleted;
        } else {
            panic!("invalid state: {:?}", self)
        }
    }

    /// Transition from the [`Self::Protected`] state to the [`Self::Valid`] state.
    ///
    /// # Panics
    ///
    /// Panics if `self` is not protected.
    #[expect(clippy::panic, reason = "failure represents an unrecoverable error")]
    fn protected_to_valid(&mut self) {
        let (replacement, success) = match std::mem::replace(self, Self::Deleted) {
            Self::Valid(data) => (Self::Valid(data), false),
            Self::Protected(data) => (Self::Valid(data), true),
            Self::Deleted => (Self::Deleted, false),
        };
        *self = replacement;

        if !success {
            panic!("invalid state: {:?}", self)
        }
    }

    /// Return `true` if `self` has been marked as deleted. Otherwise, return `false`.
    fn is_deleted(&self) -> bool {
        matches!(self, Self::Deleted)
    }

    /// Return the contained data if possible.
    fn get(&self) -> Option<&[f32]> {
        match self {
            Self::Valid(data) => Some(data),
            Self::Protected(data) => Some(data),
            Self::Deleted => None,
        }
    }
}

/// Light-weight error type for reporting access to an invalid ID.
#[derive(Debug, Clone, Copy, Error)]
pub enum InvalidId {
    #[error("internal id {0} is not initialized")]
    Internal(u32),
    #[error("external id {0} is not initialized")]
    External(u32),
    #[error("cannot delete start point {0}")]
    IsStartPoint(u32),
}

crate::always_escalate!(InvalidId);
convert_error!(InvalidId);

#[derive(Debug, Clone, Copy, Error)]
#[error("query has dim {} but the index expected {}", self.got, self.expected)]
pub struct DimMismatch {
    got: usize,
    expected: usize,
}

convert_error!(DimMismatch);

#[derive(Debug, Clone, Copy, Error)]
#[error("Attempt to access an invalid id: {0}")]
pub struct AccessedInvalidId(u32);

crate::always_escalate!(AccessedInvalidId);
convert_error!(AccessedInvalidId);

/////////////
// Options //
/////////////

#[derive(Debug, Clone)]
pub struct Options {
    // Set this flag to enable reuse within the [`workingset::Map`]. For multi-threaded
    // baseline tests, this must be set to `false` to obtain repeatable `get_vector` calls.
    working_set_reuse: bool,
}

impl Options {
    pub fn new() -> Self {
        Self {
            working_set_reuse: true,
        }
    }

    pub fn with_options(working_set_reuse: bool) -> Self {
        Self { working_set_reuse }
    }
}

impl Default for Options {
    fn default() -> Self {
        Self::new()
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    use std::assert_matches;

    use crate::test::tokio::current_thread_runtime;
    use diskann_utils::assert_contains;

    #[test]
    fn test_start_point() {
        let start_point = StartPoint::new(42, vec![1.0, 2.0, 3.0]);

        assert_eq!(start_point.id(), 42);
        assert_eq!(start_point.vector(), &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_config_new() {
        let metric = Metric::L2;
        let graph =
            graph::config::Builder::new(10, graph::config::MaxDegree::same(), 100, metric.into())
                .build()
                .unwrap();

        // Happy path - valid configuration
        {
            let start_points = [
                StartPoint::new(0, vec![1.0, 2.0, 3.0]),
                StartPoint::new(1, vec![4.0, 5.0, 6.0]),
            ];
            let config = Config::new(graph.clone(), metric, start_points).unwrap();
            assert_eq!(config.dim.get(), 3);
            assert_eq!(config.metric, metric);
            assert_eq!(config.start_points.len(), 2);
        }

        // Error: no start points provided
        {
            let err = Config::new(graph.clone(), metric, []).unwrap_err();
            assert_matches!(err, ConfigError::NeedStartPoint);
        }

        // Error: mismatched dimensions
        {
            let start_points = [
                StartPoint::new(0, vec![1.0, 2.0, 3.0]),
                StartPoint::new(1, vec![4.0, 5.0]), // Different dimension
            ];
            let err = Config::new(graph.clone(), metric, start_points).unwrap_err();
            assert_matches!(err, ConfigError::MismatchedDims);
        }

        // Error: zero dimension (empty vectors)
        {
            let err = Config::new(graph.clone(), metric, StartPoint::new(0, vec![])).unwrap_err();
            assert_matches!(err, ConfigError::DimCannotBeZero);
        }

        // Error: duplicate start point IDs
        {
            let start_points = [
                StartPoint::new(0, vec![1.0, 2.0]),
                StartPoint::new(0, vec![3.0, 4.0]), // Same ID
            ];
            let err = Config::new(graph.clone(), metric, start_points).unwrap_err();
            assert_matches!(err, ConfigError::StartPointsNotUnique);
        }

        // Error: zero leading dimension but valid second dimension
        {
            let start_points = [
                StartPoint::new(0, vec![]), // Empty
                StartPoint::new(1, vec![3.0, 4.0]),
            ];
            let err = Config::new(graph.clone(), metric, start_points).unwrap_err();
            assert_matches!(err, ConfigError::DimCannotBeZero);
        }
    }

    #[test]
    fn test_vector() {
        let data = [1.0, 2.0, 3.0];
        let mut v = Vector::Valid(data.to_vec());
        assert!(!v.is_deleted());
        assert_eq!(v.get(), Some(data.as_slice()));

        assert!(v.try_protect());
        assert!(!v.try_protect());
        assert!(!v.is_deleted());
        assert_eq!(v.get(), Some(data.as_slice()));

        v.protected_to_valid();
        assert!(!v.is_deleted());
        assert_eq!(v.get(), Some(data.as_slice()));
        assert!(v.try_protect());

        v.protected_to_deleted();
        assert!(v.is_deleted());
        assert_eq!(v.get(), None);
        assert!(!v.try_protect());
        assert!(v.is_deleted());
        assert_eq!(v.get(), None);
    }

    #[test]
    #[should_panic(expected = "invalid state")]
    fn test_vector_valid_to_valid_panics() {
        let mut vector = Vector::Valid(vec![1.0, 2.0, 3.0]);
        vector.protected_to_valid();
    }

    #[test]
    #[should_panic(expected = "invalid state")]
    fn test_vector_deleted_to_valid_panics() {
        let mut vector = Vector::Deleted;
        vector.protected_to_valid();
    }

    #[test]
    #[should_panic(expected = "invalid state")]
    fn test_vector_valid_to_deleted_panics() {
        let mut vector = Vector::Valid(vec![1.0, 2.0, 3.0]);
        vector.protected_to_deleted();
    }

    #[test]
    #[should_panic(expected = "invalid state")]
    fn test_vector_deleted_to_deleted_panics() {
        let mut vector = Vector::Deleted;
        vector.protected_to_deleted();
    }

    #[test]
    fn test_term() {
        let data = [1.0, 2.0, 3.0];
        let neighbors = [4, 5];
        let mut term = Term {
            neighbors: AdjacencyList::from_iter_untrusted(neighbors),
            data: Vector::Valid(data.to_vec()),
        };

        assert!(term.try_protect());
        assert!(!term.try_protect());
        assert!(!term.is_deleted());
        assert_eq!(term.get(), Some(data.as_slice()));
        assert_eq!(&*term.neighbors, &neighbors);

        term.protected_to_valid();
        assert!(term.try_protect());
        assert_eq!(term.get(), Some(data.as_slice()));
        assert_eq!(&*term.neighbors, &neighbors);

        term.protected_to_deleted();
        assert!(term.is_deleted());
        assert_eq!(term.get(), None);
        assert!(!term.try_protect());
        assert_eq!(&*term.neighbors, &neighbors);
    }

    #[test]
    fn test_index_new_from() {
        // A dummy graph config.
        let graph = graph::config::Builder::new(
            2,
            graph::config::MaxDegree::same(),
            100,
            (Metric::L2).into(),
        )
        .build()
        .unwrap();

        // Happy path - valid index with start points and additional points
        {
            let config = Config::new(
                graph.clone(),
                Metric::L2,
                [
                    StartPoint::new(0, vec![1.0, 0.0]),
                    StartPoint::new(1, vec![0.0, 1.0]),
                ],
            )
            .unwrap();

            let start_points = [(0, AdjacencyList::from_iter_untrusted([1, 2]))];
            let points = [(
                2,
                vec![1.0, 1.0],
                AdjacencyList::from_iter_untrusted([0, 1]),
            )];

            let index = Index::new_from(config, start_points, points).unwrap();
            assert_eq!(index.dim(), 2);
            assert_eq!(index.max_degree(), 2);
        }

        // Happy Path: empty iterators (only start points from config)
        {
            let config =
                Config::new(graph.clone(), Metric::L2, [StartPoint::new(0, vec![1.0])]).unwrap();
            let index = Index::new_from(config, [], []).unwrap();
            assert_eq!(index.dim(), 1);
        }

        // Error: start point neighbors exceed max degree
        {
            let config =
                Config::new(graph.clone(), Metric::L2, [StartPoint::new(0, vec![1.0])]).unwrap();
            // Exceeds max degree of 5
            let start_points = [(0, AdjacencyList::from_iter_untrusted([1, 2, 3]))];
            let err = Index::new_from(config, start_points, []).unwrap_err();
            assert_contains!(err.to_string(), "max degree");
        }

        // Error: invalid start point ID
        {
            let config =
                Config::new(graph.clone(), Metric::L2, [StartPoint::new(0, vec![1.0])]).unwrap();
            let start_points = [(999, AdjacencyList::new())]; // 999 is not a valid start point
            let err = Index::new_from(config, start_points, []).unwrap_err();
            assert_contains!(err.to_string(), "not a valid start point");
        }

        // Error: regular point neighbors exceed max degree
        {
            let config =
                Config::new(graph.clone(), Metric::L2, [StartPoint::new(0, vec![1.0])]).unwrap();

            // Exceeds max degree
            let points = [(1, vec![2.0], AdjacencyList::from_iter_untrusted([0, 2, 3]))];
            let err = Index::new_from(config, [], points).unwrap_err();
            assert_contains!(err.to_string(), "max degree");
        }

        // Error: trying to assign start point through regular points
        {
            let config =
                Config::new(graph.clone(), Metric::L2, [StartPoint::new(0, vec![1.0])]).unwrap();
            let points = [(0, vec![2.0], AdjacencyList::new())]; // 0 is already a start point
            let err = Index::new_from(config, [], points).unwrap_err();
            assert_contains!(err.to_string(), "cannot assign start point");
        }

        // Error: dimension mismatch in regular points
        {
            let config = Config::new(
                graph.clone(),
                Metric::L2,
                [StartPoint::new(0, vec![1.0, 2.0])],
            )
            .unwrap();
            let points = [(1, vec![3.0], AdjacencyList::new())]; // Wrong dimension (1 instead of 2)
            let err = Index::new_from(config, [], points).unwrap_err();
            assert_contains!(err.to_string(), "expecting dim");
        }

        // Error: inconsistent graph (neighbor points to non-existent ID)
        {
            let config =
                Config::new(graph.clone(), Metric::L2, [StartPoint::new(0, vec![1.0])]).unwrap();
            let points = [(
                1,
                vec![2.0],
                AdjacencyList::from_iter_unique(std::iter::once(999)),
            )]; // 999 doesn't exist
            let err = Index::new_from(config, [], points).unwrap_err();
            assert_contains!(err.to_string(), "not in the index");
        }
    }

    fn create_test_index() -> Index {
        let graph_config = graph::config::Builder::new(
            4,
            graph::config::MaxDegree::same(),
            100,
            (Metric::L2).into(),
        )
        .build()
        .unwrap();

        // Edge case: complex valid graph
        let config = Config::new(
            graph_config,
            Metric::L2,
            [
                StartPoint::new(0, vec![1.0, 0.0]),
                StartPoint::new(1, vec![0.0, 1.0]),
            ],
        )
        .unwrap();

        let start_points = [
            (0, AdjacencyList::from_iter_untrusted([1, 2, 3])),
            (1, AdjacencyList::from_iter_untrusted([0, 3])),
        ];

        let points = [
            (
                2,
                vec![0.5, 0.5],
                AdjacencyList::from_iter_untrusted([0, 3]),
            ),
            (
                3,
                vec![-1.0, 1.0],
                AdjacencyList::from_iter_untrusted([0, 1, 2]),
            ),
        ];
        let index = Index::new_from(config, start_points, points).unwrap();

        assert_eq!(index.dim(), 2);
        assert_eq!(index.max_degree(), 4);
        assert_eq!(index.distance_metric(), Metric::L2);

        index
    }

    #[test]
    fn test_purge() {
        let mut index = create_test_index();
        index.set(&[2.0, 2.0], 4).unwrap().finish();
        index.set_neighbors(4, &[1, 2]).unwrap();

        // Leave incoming edges and the cycle between 2 and 3 for purge to clean up.
        for id in [2, 3] {
            index.try_protect(id).unwrap().unwrap().delete();
        }

        assert_eq!(index.purge(), 2);
        assert!(index.get(2, |_| ()).is_err());
        assert!(index.get(3, |_| ()).is_err());
        index.is_consistent().unwrap();

        let expected = vec![
            (0, AdjacencyList::from_iter_untrusted([1])),
            (1, AdjacencyList::from_iter_untrusted([0])),
            (4, AdjacencyList::from_iter_untrusted([1])),
        ];
        assert_eq!(index.dump_neighbors(true), expected);

        assert_eq!(index.purge(), 0);
        assert_eq!(index.dump_neighbors(true), expected);
    }

    #[test]
    fn test_set() {
        let index = create_test_index();

        let query = vec![0.0; index.dim()];
        let mut accessor = index.search_accessor(&query).unwrap();
        let id = 5;

        assert!(accessor.get_distance(5).is_err());

        // Setting with the wrong dimension is an error.
        {
            let v = vec![1.0f32; index.dim() + 1];
            let err = index.set(&v, id).unwrap_err();
            let msg = err.to_string();
            assert_contains!(msg, "wrong dim");
            assert!(accessor.get_distance(id).is_err());
        }

        // Setting with the correct dimension is successful.
        {
            let v = vec![1.0f32; index.dim()];
            let guard = index.set(&v, id).unwrap();

            let expected = index.dim() as f32;

            // Before the guard completes, the change should be visible.
            //
            // This ensures that prunes can access this data.
            assert_eq!(accessor.get_distance(id).unwrap().unwrap(), expected,);

            // Dropping the guard before deleting should leave it unreachable.
            drop(guard);
            assert!(accessor.get_distance(id).unwrap().is_none());

            // Let's try again, but this time let's make it succeed.
            let guard = index.set(&v, id).unwrap();
            assert_eq!(accessor.get_distance(id).unwrap().unwrap(), expected);
            guard.finish();

            assert_eq!(accessor.get_distance(id).unwrap().unwrap(), expected);
        }

        // Setting again is an error.
        {
            let v = vec![1.0f32; index.dim()];
            let err = index.set(&v, id).unwrap_err();
            let msg = err.to_string();
            assert_contains!(msg, "vector id 5 is already assigned");
        }
    }

    #[test]
    fn test_protection_released_on_drop() {
        let index = create_test_index();
        let expected = [0.5, 0.5];
        let guard = index.try_protect(2).unwrap().unwrap();

        assert_eq!(guard.data(), &expected);
        assert_eq!(
            index.get(2, |data| data.to_vec()).unwrap(),
            Some(expected.to_vec()),
        );
        assert!(index.try_protect(2).unwrap().is_none());
        assert!(index.set(&[2.0, 2.0], 2).is_err());
        assert_eq!(
            index.get(2, |data| data.to_vec()).unwrap(),
            Some(expected.to_vec()),
        );

        drop(guard);

        let guard = index.try_protect(2).unwrap().unwrap();
        assert_eq!(guard.data(), &expected);
        drop(guard);
        assert!(!index.is_deleted(2).unwrap());
        assert_eq!(
            index.get(2, |data| data.to_vec()).unwrap(),
            Some(expected.to_vec()),
        );
    }

    #[test]
    fn test_protection_delete_preserves_neighbors() {
        let index = create_test_index();
        index.try_protect(2).unwrap().unwrap().delete();

        assert!(index.is_deleted(2).unwrap());
        assert_eq!(index.get(2, |data| data.to_vec()).unwrap(), None);
        assert!(index.try_protect(2).unwrap().is_none());

        let mut neighbors = AdjacencyList::new();
        assert!(!index.get_neighbors(2, neighbors.as_empty()).unwrap());
        assert_eq!(&*neighbors, &[0, 3]);
        index.is_consistent().unwrap();
    }

    #[test]
    fn test_neighbor_accessor() {
        use glue::NeighborAccessor;

        let index = create_test_index();
        let mut accessor = index.neighbors();
        let mut v = AdjacencyList::new();

        let rt = current_thread_runtime();

        // The following accesses should all be successful and reflact the initialization
        // performed in `create_test_index`.
        rt.block_on(accessor.get_neighbors(0, v.as_empty()))
            .unwrap();
        assert_eq!(&*v, &[1, 2, 3]);

        rt.block_on(accessor.get_neighbors(1, v.as_empty()))
            .unwrap();
        assert_eq!(&*v, &[0, 3]);

        rt.block_on(accessor.get_neighbors(2, v.as_empty()))
            .unwrap();
        assert_eq!(&*v, &[0, 3]);

        rt.block_on(accessor.get_neighbors(3, v.as_empty()))
            .unwrap();
        assert_eq!(&*v, &[0, 1, 2]);

        // Accessing an uninitialized vector is an error.
        let err = rt
            .block_on(accessor.get_neighbors(4, v.as_empty()))
            .unwrap_err();
        assert_contains!(err.to_string(), "Attempt to access an invalid id");
    }

    #[test]
    fn test_set_neighbors() {
        use crate::graph::glue::{NeighborAccessor, NeighborAccessorMut};

        let index = create_test_index();
        let mut accessor = index.neighbors();
        let mut v = AdjacencyList::new();

        let rt = current_thread_runtime();

        // Test that emptying neighbors works.
        rt.block_on(accessor.set_neighbors(2, &[])).unwrap();
        rt.block_on(accessor.get_neighbors(2, v.as_empty()))
            .unwrap();
        assert!(v.is_empty());
        assert_eq!(index.set_neighbors.value(), 1);

        // Adding a few neighbors behaves well.
        rt.block_on(accessor.set_neighbors(2, &[1, 3])).unwrap();
        rt.block_on(accessor.get_neighbors(2, v.as_empty()))
            .unwrap();
        assert_eq!(&*v, &[1, 3]);
        assert_eq!(index.set_neighbors.value(), 2);

        // Adding too many neighbors is an error.
        {
            assert_eq!(
                index.max_degree(),
                4,
                "if this changes - update this mini test"
            );
            let err = rt
                .block_on(accessor.set_neighbors(2, &[1, 2, 3, 4, 5]))
                .unwrap_err();
            rt.block_on(accessor.get_neighbors(2, v.as_empty()))
                .unwrap();
            assert_eq!(&*v, &[1, 3], "original neighbors should be unchanged");

            let msg = err.to_string();
            assert_contains!(msg, "trying to assign neighbors with length 5");

            assert_eq!(
                index.set_neighbors.value(),
                2,
                "number of successful `set_neighbors` should not change"
            );
        }

        // Assigning duplicates is an error.
        {
            let err = rt
                .block_on(accessor.set_neighbors(2, &[1, 2, 3, 2]))
                .unwrap_err();

            rt.block_on(accessor.get_neighbors(2, v.as_empty()))
                .unwrap();
            assert_eq!(
                &*v,
                &[1, 2, 3],
                "final neighbors should still be deduplicated"
            );
            let msg = err.to_string();
            assert_contains!(msg, "duplicate neighbors detected");

            assert_eq!(
                index.set_neighbors.value(),
                3,
                "number of successful `set_neighbors` should change"
            );
        }

        // Invalid ID is caught
        {
            let err = rt
                .block_on(accessor.set_neighbors(10, &[1, 2]))
                .unwrap_err();

            let msg = err.to_string();
            assert_contains!(msg, "access an invalid id");
        }
    }

    #[test]
    fn test_append_vector() {
        use crate::graph::glue::{NeighborAccessor, NeighborAccessorMut};

        let index = create_test_index();
        let mut accessor = index.neighbors();
        let mut v = AdjacencyList::new();

        let rt = current_thread_runtime();

        rt.block_on(accessor.get_neighbors(2, v.as_empty()))
            .unwrap();
        assert_eq!(&*v, &[0, 3]);

        // We can successfully add neighbors.
        rt.block_on(accessor.append_vector(2, &[1])).unwrap();
        rt.block_on(accessor.get_neighbors(2, v.as_empty()))
            .unwrap();
        assert_eq!(&*v, &[0, 3, 1]);
        assert_eq!(index.append_neighbors.value(), 1);

        // We can add multiple neighbors.
        {
            rt.block_on(accessor.set_neighbors(2, &[])).unwrap();
            rt.block_on(accessor.append_vector(2, &[1, 3, 4])).unwrap();
            rt.block_on(accessor.get_neighbors(2, v.as_empty()))
                .unwrap();
            assert_eq!(&*v, &[1, 3, 4]);
            assert_eq!(index.append_neighbors.value(), 2);
        }

        // Appending duplicates is an error.
        {
            let err = rt.block_on(accessor.append_vector(2, &[1])).unwrap_err();
            rt.block_on(accessor.get_neighbors(2, v.as_empty()))
                .unwrap();
            assert_eq!(&*v, &[1, 3, 4]);

            let msg = err.to_string();
            assert_contains!(msg, "duplicate ids in append-vector");
            assert_eq!(
                index.append_neighbors.value(),
                3,
                "number of append calls should still increase",
            );
        }

        // Appending fully deduplicates.
        {
            rt.block_on(accessor.set_neighbors(2, &[])).unwrap();
            let err = rt
                .block_on(accessor.append_vector(2, &[1, 1, 1]))
                .unwrap_err();
            rt.block_on(accessor.get_neighbors(2, v.as_empty()))
                .unwrap();
            assert_eq!(&*v, &[1]);

            let msg = err.to_string();
            assert_contains!(msg, "duplicate ids in append-vector");
            assert_eq!(
                index.append_neighbors.value(),
                4,
                "number of append calls should still increase",
            );
        }

        // Adding too many neighbors is an error.
        {
            let err = rt
                .block_on(accessor.append_vector(2, &[2, 3, 4, 5]))
                .unwrap_err();
            rt.block_on(accessor.get_neighbors(2, v.as_empty()))
                .unwrap();
            assert_eq!(&*v, &[1]);

            let msg = err.to_string();
            assert_contains!(msg, "will exceed the max degree");
            assert_eq!(index.append_neighbors.value(), 4);
        }

        // Invalid IDs are caught.
        {
            let err = rt
                .block_on(accessor.append_vector(10, &[1, 2]))
                .unwrap_err();

            let msg = err.to_string();
            assert_contains!(msg, "access an invalid id");
        }
    }

    #[test]
    fn test_start_points_cannot_be_deleted() {
        let index = create_test_index();

        assert!(index.is_start_point(0));
        assert!(index.is_start_point(1));

        assert!(index.try_protect(0).is_err());
        assert!(index.try_protect(1).is_err());
    }
}
