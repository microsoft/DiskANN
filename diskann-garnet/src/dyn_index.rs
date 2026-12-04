/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::num::NonZeroUsize;

use crate::{
    SearchResults,
    garnet::{Context, GarnetError, GarnetId, Term},
    provider::{GarnetProvider, GarnetProviderError},
};
use diskann::{
    ANNResult,
    graph::{
        algorithms::{self, SearchStats},
        glue::DefaultPostProcessor,
        search,
    },
    neighbor::Neighbor,
    utils::VectorRepr,
};

/// Type-erased version of `DiskANNIndex<GarnetProvider>`.
/// All vector data is passed as untyped byte slices.
pub(crate) trait DynIndex: Send + Sync {
    /// Inserts a vector with id into the index
    fn insert(&self, context: &Context, id: &GarnetId, data: &[u8], attrs: &[u8]) -> ANNResult<()>;

    /// Sets the attributes for a vector
    fn set_attributes(&self, context: &Context, id: &GarnetId, data: &[u8]) -> ANNResult<()>;

    /// Deletes the attributes for a vector
    fn delete_attributes(&self, context: &Context, id: &GarnetId) -> ANNResult<()>;

    /// Searches for the nearest neighbors of a vector
    fn search_vector(
        &self,
        context: &Context,
        data: &[u8],
        params: search::Knn,
        output: &mut SearchResults<'_>,
    ) -> ANNResult<SearchStats>;

    /// Searches for the nearest neighbors of an existing vector in the index
    fn search_element(
        &self,
        context: &Context,
        id: &GarnetId,
        params: search::Knn,
        output: &mut SearchResults<'_>,
    ) -> ANNResult<SearchStats>;

    /// Filtered search for a vector
    fn filtered_search_vector(
        &self,
        context: &Context,
        data: &[u8],
        params: search::filtered::InlineFilterSearch,
        output: &mut SearchResults<'_>,
    ) -> ANNResult<SearchStats>;

    /// Filtered search for an existing vector in the index
    fn filtered_search_element(
        &self,
        context: &Context,
        id: &GarnetId,
        params: search::filtered::InlineFilterSearch,
        output: &mut SearchResults<'_>,
    ) -> ANNResult<SearchStats>;

    /// Delete a vector from the index
    fn remove(&self, context: &Context, id: &GarnetId) -> ANNResult<()>;

    /// Return an approximate count of vectors in the index
    fn approximate_count(&self, context: &Context) -> ANNResult<u64>;

    /// Return the maximum degree of the index graph
    fn max_degree(&self) -> usize;

    /// Set a start point if one doesn't already exist.
    /// If there is already a start point, this is a no-op.
    fn maybe_set_start_point(&self, context: &Context, data: &[u8]) -> ANNResult<()>;

    /// Check if a vector exists by its internal id.
    /// Returns true if the vector exists and false otherwise.
    fn internal_id_exists(&self, context: &Context, id: u32) -> bool;

    /// Check if a vector exists by its external id.
    /// Returns true if the vector exists false otherwise.
    fn external_id_exists(&self, context: &Context, id: &GarnetId) -> bool;

    /// Train the quantizer.
    /// Returns true if training was successful and false otherwise.
    fn train_quantizer(&self, context: &Context) -> bool;

    /// Quantize a group of previously inserted vectors.
    /// This function will be called `task_count` times with `task_idx` as a zero-based
    /// identifier of the group. This will attempt to quantize `total_vectors / task_count`
    /// vectors and returns true if it was successful and false otherwise.
    fn backfill_quant_vectors(&self, context: &Context, task_idx: usize, task_count: usize)
    -> bool;

    /// Return `count` random vectors from the index.
    /// Returns true on success and false otherwise.
    fn random_members(&self, context: &Context, count: u32, output: &mut SearchResults<'_>)
    -> bool;

    /// Returns the neighbors of and distances from the target vector
    fn neighbors(&self, context: &Context, id: &GarnetId) -> ANNResult<Vec<Neighbor<GarnetId>>>;

    /// Log a message to Garnet. The context term can be used to scope the log
    /// message to an area (e.g. `Term::Quantized` for quantization related
    /// messages).
    fn log(&self, context: &Context, msg: &str);

    /// Set the state of the quantizer.
    /// Returns true on success and false otherwise.
    fn set_quant_state(&self, context: &Context, state: &[u8]) -> bool;

    /// Returns whether imported terms are accepted, without changing the import status.
    fn can_import(&self, context: &Context) -> bool;

    /// Import an index term.
    fn import_term(&self, context: &Context, term: Term, id: &[u8], value: &[u8]) -> bool;

    /// Verify one import partition.
    fn verify_import(&self, context: &Context, task_idx: usize, task_count: usize) -> bool;

    /// Finalize an import.
    fn finish_import(&self, context: &Context) -> bool;
}

impl<T: VectorRepr> DynIndex for GarnetProvider<T> {
    /// Inserts a type erased vector into the index.
    ///
    /// The data slice here must be aligned to `T` or this will panic.
    fn insert(&self, context: &Context, id: &GarnetId, data: &[u8], attrs: &[u8]) -> ANNResult<()> {
        if !self.disable_import(context) {
            return Err(GarnetProviderError::Garnet(GarnetError::Write).into());
        }
        self.run(async {
            let _pending = self.reserve_external_id(id).await?;

            let data = bytemuck::cast_slice::<u8, T>(data);
            let guard = self.set_element(context, id, (data, attrs))?;
            let mut insert = self.insert_access(context, data)?;
            algorithms::insert::insert(&mut insert, guard.id(), self.graph_config()).await?;

            guard.complete();
            Ok(())
        })
    }

    fn set_attributes(&self, context: &Context, id: &GarnetId, data: &[u8]) -> ANNResult<()> {
        if !self.disable_import(context) {
            return Err(GarnetProviderError::Garnet(GarnetError::Write).into());
        }
        self.run(async {
            let _pending = self.reserve_external_id(id).await?;
            self.set_attributes(context, id, data)
                .map_err(|error| error.into())
        })
    }

    fn delete_attributes(&self, context: &Context, id: &GarnetId) -> ANNResult<()> {
        if !self.disable_import(context) {
            return Err(GarnetProviderError::Garnet(GarnetError::Write).into());
        }
        self.run(async {
            let _pending = self.reserve_external_id(id).await?;
            self.delete_attributes(context, id)
                .map_err(|error| error.into())
        })
    }

    fn search_vector(
        &self,
        context: &Context,
        data: &[u8],
        params: search::Knn,
        output: &mut SearchResults<'_>,
    ) -> ANNResult<SearchStats> {
        if !self.disable_import(context) {
            return Err(GarnetProviderError::Garnet(GarnetError::Write).into());
        }

        self.run(async {
            let query = bytemuck::cast_slice::<u8, T>(data);
            let mut search = self.search_accessor(context, query)?;
            let post_process = search.default_post_processor();
            <_ as search::Search<_>>::search(params, &mut search, post_process, output).await
        })
    }

    fn search_element(
        &self,
        context: &Context,
        id: &GarnetId,
        params: search::Knn,
        output: &mut SearchResults<'_>,
    ) -> ANNResult<SearchStats> {
        if !self.disable_import(context) {
            return Err(GarnetProviderError::Garnet(GarnetError::Write).into());
        }
        self.run(async {
            // Look up internal ID
            let iid = self.to_internal_id(context, id)?;
            let data = self.get_full_vector(context, iid)?;
            let mut search = self.search_accessor(context, &data)?;
            let post_process = search.default_post_processor();

            <_ as search::Search<_>>::search(params, &mut search, post_process, output).await
        })
    }

    fn filtered_search_vector(
        &self,
        context: &Context,
        data: &[u8],
        params: search::filtered::InlineFilterSearch,
        output: &mut SearchResults<'_>,
    ) -> ANNResult<SearchStats> {
        if !self.disable_import(context) {
            return Err(GarnetProviderError::Garnet(GarnetError::Write).into());
        }
        self.run(async {
            let query = bytemuck::cast_slice::<u8, T>(data);
            let mut search = self.search_accessor(context, query)?;
            let post_process = search.default_post_processor();
            <_ as search::FilteredSearch<_>>::filtered_search(
                params,
                &mut search,
                post_process,
                output,
            )
            .await
        })
    }

    fn filtered_search_element(
        &self,
        context: &Context,
        id: &GarnetId,
        params: search::filtered::InlineFilterSearch,
        output: &mut SearchResults<'_>,
    ) -> ANNResult<SearchStats> {
        if !self.disable_import(context) {
            return Err(GarnetProviderError::Garnet(GarnetError::Write).into());
        }
        // Look up internal ID
        self.run(async {
            let iid = self.to_internal_id(context, id)?;
            let data = self.get_full_vector(context, iid)?;

            let mut search = self.search_accessor(context, &data)?;
            let post_process = search.default_post_processor();

            <_ as search::FilteredSearch<_>>::filtered_search(
                params,
                &mut search,
                post_process,
                output,
            )
            .await
        })
    }

    fn remove(&self, context: &Context, id: &GarnetId) -> ANNResult<()> {
        use algorithms::inplace_delete::{TwoHopAndOneHop, Workspace};

        const REPLACEMENTS: NonZeroUsize = NonZeroUsize::new(3).unwrap();

        if !self.disable_import(context) {
            return Err(GarnetProviderError::Garnet(GarnetError::Write).into());
        }

        // Sequence:
        //
        // 1. Reserve the external ID to prevent concurrent modifications.
        // 2. Get the current internal ID for the external ID.
        // 3. Create the necessary accessors.
        // 4. Delete the itme.
        // 5. Run the inplace-delete algorithm.
        //
        // Potential concerns:
        //
        // 1. If `two_hop_and_one_hop` fails, `id` may not be completely patched around.
        //    However, since it is deleted first, it will still be removed from the dataset.
        //
        // 2. The external ID is reserved for the duration of this call, but not necessarily
        //    the internal ID. An insert operation reusing the internal ID *could* conflict
        //    with inplace-delete. This is not a major concern since inplace-delete will not
        //    form edges to `id` - but this could result in silently dropping some otherwise
        //    valid edges.
        self.run(async {
            let _pending = self.reserve_external_id(id).await?;
            let internal_id = self.to_internal_id(context, id)?;

            let kind = TwoHopAndOneHop {
                replacements: REPLACEMENTS,
            };

            let mut access = self.inplace_delete_access(context)?;
            let mut workspace = Workspace::new();

            // Mark this entry as deleted. The inplace delete algorithm will be best-effort
            // to patch around the delete.
            self.delete(context, id)?;
            workspace
                .two_hop_and_one_hop(&kind, &mut access, internal_id, self.graph_config())
                .await
        })
    }

    fn approximate_count(&self, context: &Context) -> ANNResult<u64> {
        if !self.disable_import(context) {
            return Err(GarnetProviderError::Garnet(GarnetError::Write).into());
        }
        Ok(self.total_used() as u64)
    }

    fn max_degree(&self) -> usize {
        <GarnetProvider<T>>::max_degree(self)
    }

    fn maybe_set_start_point(&self, context: &Context, data: &[u8]) -> ANNResult<()> {
        if !self.disable_import(context) {
            return Err(GarnetProviderError::Garnet(GarnetError::Write).into());
        }
        self.maybe_set_start_point(context, bytemuck::cast_slice::<u8, T>(data))
            .map_err(|e| e.into())
    }

    fn internal_id_exists(&self, context: &Context, id: u32) -> bool {
        if !self.disable_import(context) {
            return false;
        }
        self.vector_iid_exists(context, id)
    }

    fn external_id_exists(&self, context: &Context, id: &GarnetId) -> bool {
        if !self.disable_import(context) {
            return false;
        }
        self.vector_id_exists(context, id)
    }

    fn train_quantizer(&self, context: &Context) -> bool {
        if !self.disable_import(context) {
            return false;
        }
        <GarnetProvider<T>>::train_quantizer(self, context)
    }

    fn backfill_quant_vectors(
        &self,
        context: &Context,
        task_idx: usize,
        task_count: usize,
    ) -> bool {
        if !self.disable_import(context) {
            return false;
        }
        <GarnetProvider<T>>::backfill_quant_vectors(self, context, task_idx, task_count)
    }

    fn random_members(
        &self,
        context: &Context,
        count: u32,
        output: &mut SearchResults<'_>,
    ) -> bool {
        if !self.disable_import(context) {
            return false;
        }
        <GarnetProvider<T>>::random_members(self, context, count, output)
    }

    fn neighbors(&self, context: &Context, id: &GarnetId) -> ANNResult<Vec<Neighbor<GarnetId>>> {
        if !self.disable_import(context) {
            return Err(GarnetProviderError::Garnet(GarnetError::Write).into());
        }
        <GarnetProvider<T>>::neighbors(self, context, id)
    }

    fn log(&self, context: &Context, msg: &str) {
        <GarnetProvider<T>>::log(self, context, msg)
    }

    fn set_quant_state(&self, context: &Context, state: &[u8]) -> bool {
        <GarnetProvider<T>>::set_quant_state(self, context, state)
    }

    fn can_import(&self, context: &Context) -> bool {
        <GarnetProvider<T>>::can_import(self, context)
    }

    fn import_term(&self, context: &Context, term: Term, id: &[u8], value: &[u8]) -> bool {
        <GarnetProvider<T>>::import_term(self, context, term, id, value)
    }

    fn verify_import(&self, context: &Context, task_idx: usize, task_count: usize) -> bool {
        <GarnetProvider<T>>::verify_import(self, context, task_idx, task_count)
    }

    fn finish_import(&self, context: &Context) -> bool {
        <GarnetProvider<T>>::finish_import(self, context)
    }
}
