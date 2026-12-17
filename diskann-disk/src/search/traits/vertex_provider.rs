/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use crate::data_model::GraphDataType;
use diskann::{ANNError, ANNResult};

/// Outcome of submitting a vertex to an asynchronous pipelined [`VertexProvider`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitOutcome<Id> {
    /// Vertex was served directly from an in-memory cache; no disk I/O was queued and the
    /// vertex's vector/adjacency list can be read immediately via `get_*`.
    Cached(Id),
    /// An asynchronous disk read was queued; the vertex will be returned by a subsequent
    /// [`VertexProvider::wait_next_vertex`] call.
    Pending,
}

/// `VertexProvider` is a trait that abstracts the access to Vertex data.
///
/// This trait provides an interface to interact with vertex provider structures such as `DiskVertexProvider`.
///
/// # Types
///
/// * `Data`: A generic type that represents the data on the graph.
///
pub trait VertexProvider<Data: GraphDataType>: Send + Sync {
    /// Fetches the vector associated with a given vertex id.
    ///
    /// The `get_vector` function attempts to retrieve the vector related to the specified
    /// `vertex_id`. This function returns an `ANNResult` wrapping
    /// a reference to the vector data.
    ///
    /// # Parameters
    ///
    /// * `vertex_id`: An id of the vertex for which the vector is being fetched.
    ///
    /// # Returns
    ///
    /// `ANNResult<&[Data::VectorDataType]>`: An `ANNResult` that wraps the reference to the vector data.
    fn get_vector(&self, vertex_id: &Data::VectorIdType) -> ANNResult<&[Data::VectorDataType]>;

    /// Retrieves the adjacency list of a given vertex id.
    ///
    /// The `get_adjacency_list` function attempts to fetch the adjacency list related to the
    /// specified `vertex_id`. This function returns an `ANNResult` that wraps a reference to the adjacency list
    ///
    /// # Parameters
    ///
    /// * `vertex_id`: An id of the vertex for which the adjacency list is being fetched.
    ///
    /// # Returns
    ///
    /// `ANNResult<&[Data::VectorIdType]>`: An `ANNResult` that wraps the reference to the adjacency list.
    fn get_adjacency_list(
        &self,
        vertex_id: &Data::VectorIdType,
    ) -> ANNResult<&[Data::VectorIdType]>;

    /// Gets the associated data for a given vertex id.
    ///
    /// The `get_associated_data` function attempts to retrieve the associated data for the
    /// specified `vertex_id`. This function returns an `ANNResult` that wraps a reference to the associated data.
    ///
    /// # Parameters
    ///
    /// * `vertex_id`: An id of the vertex for which the associated data is being fetched.
    ///
    /// # Returns
    ///
    /// `ANNResult<&[Data::AssociatedDataType]>`: An `ANNResult` that wraps the reference to the associated data.
    fn get_associated_data(
        &self,
        vertex_id: &Data::VectorIdType,
    ) -> ANNResult<&Data::AssociatedDataType>;

    /// This function loads a batch of vertices for a given set of vertex ids and cache it in the `VertexProvider` instance. It is a mutable operation so it takes a mutable self.
    ///
    /// This API is designed to load graph nodes from storage during the search process. As its usage is limited to a single
    /// thread context, each thread should have its own `VertexProvider` instance to load data.
    ///
    /// # Parameters
    ///
    /// * `vertex_ids`: A slice of Data::VectorIdType values representing the ids of vertices for which to retrieve `VertexAndNeighbors`.
    ///
    /// # Returns
    ///
    /// * `ANNResult<()>`: If the operation is successful, returns Ok.
    ///
    /// If it fails, returns an `ANNError`.
    fn load_vertices(&mut self, vertex_ids: &[Data::VectorIdType]) -> ANNResult<()>;

    /// Processes a vertex previously loaded by `load_vertices`, materializing its full-precision vector and adjacency list from the raw on-disk record so they can be served by the `get_*` accessors.
    /// # Parameters
    ///
    /// * `vertex_id`: A Data::VectorIdType value representing the id of the vertex to process.
    /// * `idx`: A usize value representing the index of the vertex in the slice passed to the preceding `load_vertices` call.
    ///
    /// # Returns
    /// * `ANNResult<()>`: If the operation is successful, returns Ok.
    ///
    /// If it fails, returns an `ANNError`.
    fn process_loaded_node(&mut self, vertex_id: &Data::VectorIdType, idx: usize) -> ANNResult<()>;

    /// Returns the number of IO operations performed by the vertex provider.
    fn io_operations(&self) -> u32;

    /// Returns the number of vertices loaded by the vertex provider.
    fn vertices_loaded_count(&self) -> u32;

    /// Clears the members of the vertex provider.
    fn clear(&mut self);

    /// Prepare internal slot buffers for up to `max_in_flight` concurrent pipelined reads.
    ///
    /// Must be called before [`Self::submit_vertex`]. Any previously in-flight reads are drained
    /// before reconfiguring buffers.
    fn prepare_pipeline(&mut self, _max_in_flight: usize) -> ANNResult<()> {
        Err(ANNError::message(
            "pipelined search is not supported by this VertexProvider",
        ))
    }

    /// Submit a single vertex for asynchronous pipelined loading.
    ///
    /// Returns [`SubmitOutcome::Cached`] when the vertex is already present in an in-memory cache
    /// (consuming zero I/O slots), or [`SubmitOutcome::Pending`] when a disk read was queued.
    fn submit_vertex(
        &mut self,
        _vertex_id: Data::VectorIdType,
    ) -> ANNResult<SubmitOutcome<Data::VectorIdType>> {
        Err(ANNError::message(
            "pipelined search is not supported by this VertexProvider",
        ))
    }

    /// Flush queued pipelined reads to the underlying submission queue.
    fn flush_pipeline(&mut self) -> ANNResult<()> {
        Ok(())
    }

    /// Pop a vertex whose data has already completed and is ready in the provider's buffer
    /// without blocking on I/O, or `None` if no completed vertex is currently buffered.
    fn try_pop_ready_vertex(&mut self) -> ANNResult<Option<Data::VectorIdType>> {
        Ok(None)
    }

    /// Block until any one in-flight pipelined vertex read completes, decode its vector and
    /// adjacency list so they are immediately accessible via `get_*`, free its I/O slot, and
    /// return its vertex ID.
    fn wait_next_vertex(&mut self) -> ANNResult<Data::VectorIdType> {
        Err(ANNError::message(
            "pipelined search is not supported by this VertexProvider",
        ))
    }

    /// Drain all currently in-flight pipelined reads to completion.
    ///
    /// Callers should invoke this on early termination or error paths to guarantee no reads
    /// remain pending against internal buffers.
    fn drain_pipeline(&mut self) -> ANNResult<()> {
        Ok(())
    }

    /// Return the number of reads currently in flight in the pipeline.
    fn in_flight_count(&self) -> usize {
        0
    }
}
