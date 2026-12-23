/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Bridges between [`Index`] and the access traits of [`diskann::graph::algorithms`].

use std::{borrow::BorrowMut, collections::HashMap, sync::Arc};

use diskann::{
    error::RankedError,
    graph::{
        algorithms::{batch, inplace_delete, insert},
        glue::{PruneAccessor, SearchAccessor},
        AdjacencyList,
    },
    utils::VectorRepr,
    ANNError, ANNResult, HasId,
};
use diskann_utils::{
    future::SendFuture,
    views::rowmajor::{self, Matrix},
};

use super::{Index, QuantStore};
use crate::BfTreeId;

//--------//
// Insert //
//--------//

/// Implementation of [`insert::Access`] from a pair of search and prune accessors.
#[derive(Debug)]
pub(super) struct Insert<S, P> {
    search: S,
    prune: P,
}

impl<S, P> Insert<S, P> {
    pub(super) fn new(search: S, prune: P) -> Self {
        Self { search, prune }
    }
}

impl<S, P> HasId for Insert<S, P>
where
    S: HasId,
{
    type Id = S::Id;
}

impl<S, P> insert::Access for Insert<S, P>
where
    S: SearchAccessor + Send,
    P: PruneAccessor<Id = S::Id> + Send,
{
    type SearchAccessor<'x>
        = S
    where
        Self: 'x;

    type PruneAccessor<'x>
        = P
    where
        Self: 'x;

    fn search_accessor(&mut self) -> impl BorrowMut<S> + Send {
        &mut self.search
    }

    fn prune_accessor(&mut self) -> impl BorrowMut<P> + Send {
        &mut self.prune
    }
}

//----------------//
// Inplace Delete //
//----------------//

/// Implementation of [`inplace_delete::Access`] and (when `S` is a [`SearchAccessor`])
/// [`inplace_delete::TopKAccess`].
///
/// Liveness is determined by the presence of the full-precision vector.
pub(super) struct InplaceDelete<'a, T, Q, I, P, S = ()>
where
    T: VectorRepr,
    I: BfTreeId,
{
    index: &'a Index<T, Q, I>,
    prune: P,
    search: S,
    buffer: Box<[T]>,
}

impl<'a, T, Q, I, P> InplaceDelete<'a, T, Q, I, P>
where
    T: VectorRepr,
    I: BfTreeId,
{
    pub(super) fn new(index: &'a Index<T, Q, I>, prune: P) -> Self {
        Self {
            index,
            prune,
            search: (),
            buffer: (0..index.dim()).map(|_| T::default()).collect(),
        }
    }

    /// Attach a [`SearchAccessor`] for use with [`inplace_delete::VisitedAndTopK`].
    pub(super) fn with_search<S>(self, search: S) -> InplaceDelete<'a, T, Q, I, P, S> {
        InplaceDelete {
            index: self.index,
            prune: self.prune,
            search,
            buffer: self.buffer,
        }
    }
}

impl<T, Q, I, P, S> HasId for InplaceDelete<'_, T, Q, I, P, S>
where
    T: VectorRepr,
    I: BfTreeId,
{
    type Id = I;
}

impl<T, Q, I, P, S> inplace_delete::Access for InplaceDelete<'_, T, Q, I, P, S>
where
    T: VectorRepr,
    Q: Send + Sync,
    I: BfTreeId,
    P: PruneAccessor<Id = I> + Send,
    S: Send,
{
    type PruneAccessor<'x>
        = P
    where
        Self: 'x;

    fn prune_accessor(&mut self) -> impl BorrowMut<P> + Send {
        &mut self.prune
    }

    fn keep_live(&mut self, ids: &mut AdjacencyList<I>) -> impl SendFuture<ANNResult<()>> {
        let full_vectors = &self.index.full_vectors;
        let buffer = &mut self.buffer;
        let mut error: Option<ANNError> = None;
        ids.retain(|id| {
            if error.is_some() {
                return false;
            }
            match full_vectors.get_vector_into(id.as_index(), buffer) {
                Ok(()) => true,
                Err(RankedError::Transient(_)) => false,
                Err(RankedError::Error(err)) => {
                    error = Some(err);
                    false
                }
            }
        });
        std::future::ready(error.map_or(Ok(()), Err))
    }
}

impl<T, Q, I, P, S> inplace_delete::TopKAccess for InplaceDelete<'_, T, Q, I, P, S>
where
    T: VectorRepr,
    Q: Send + Sync,
    I: BfTreeId,
    P: PruneAccessor<Id = I> + Send,
    S: SearchAccessor<Id = I> + Send,
{
    type SearchAccessor<'x>
        = S
    where
        Self: 'x;

    fn search_accessor(&mut self) -> impl BorrowMut<S> + Send {
        &mut self.search
    }
}

//--------------//
// Batch Insert //
//--------------//

struct BatchInsertInner<T, Q, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    index: Arc<Index<T, Q, I>>,
    data: rowmajor::Owned<T>,
    positions: HashMap<I, usize>,
}

/// Implementation of [`batch::insert::Standard`].
///
/// All clones share the same batch data. Vectors must be written to the index before
/// running batch insert.
pub(super) struct BatchInsert<T, Q, I>(Arc<BatchInsertInner<T, Q, I>>)
where
    T: VectorRepr,
    I: BfTreeId;

impl<T, Q, I> BatchInsert<T, Q, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    /// Construct a new [`BatchInsert`] where row `i` of `data` is the vector for `ids[i]`.
    ///
    /// Returns an error if `ids` contains duplicates or does not match the number of rows
    /// in `data`.
    pub(super) fn new(
        index: Arc<Index<T, Q, I>>,
        data: rowmajor::Owned<T>,
        ids: &[I],
    ) -> ANNResult<Self> {
        if ids.len() != data.nrows() {
            return Err(ANNError::message(format!(
                "batch insert received {} ids for {} vectors",
                ids.len(),
                data.nrows(),
            )));
        }

        let positions: HashMap<I, usize> =
            ids.iter().enumerate().map(|(pos, id)| (*id, pos)).collect();
        if positions.len() != ids.len() {
            return Err(ANNError::message("batch insert ids must be unique"));
        }

        Ok(Self(Arc::new(BatchInsertInner {
            index,
            data,
            positions,
        })))
    }

    /// Return the ids in the batch and their associated vectors.
    pub(super) fn rows(&self) -> impl Iterator<Item = (I, &[T])> {
        self.0
            .positions
            .iter()
            .map(|(id, pos)| (*id, self.0.data.row(*pos)))
    }
}

impl<T, Q, I> Clone for BatchInsert<T, Q, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T, Q, I> std::fmt::Debug for BatchInsert<T, Q, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BatchInsert")
            .field("len", &self.0.positions.len())
            .finish_non_exhaustive()
    }
}

impl<T, Q, I> HasId for BatchInsert<T, Q, I>
where
    T: VectorRepr,
    I: BfTreeId,
{
    type Id = I;
}

impl<T, Q, I> batch::insert::Standard for BatchInsert<T, Q, I>
where
    T: VectorRepr,
    Q: QuantStore<T, I>,
    I: BfTreeId,
{
    type InsertAccessor<'a> = Insert<Q::Search<'a>, Q::Prune<'a>>;
    type PruneAccessor<'a> = Q::Prune<'a>;

    fn insert_accessor(
        &mut self,
        id: I,
    ) -> ANNResult<impl BorrowMut<Self::InsertAccessor<'_>> + Send> {
        let inner = &*self.0;
        let position = inner.positions.get(&id).ok_or_else(|| {
            ANNError::message(format!("id {id:?} is not part of the batch being inserted"))
        })?;
        let vector = inner.data.row(*position);

        Ok(Insert::new(
            Q::search_accessor(&inner.index, vector)?,
            Q::prune_accessor(&inner.index)?,
        ))
    }

    fn prune_accessor(&mut self) -> ANNResult<impl BorrowMut<Self::PruneAccessor<'_>> + Send> {
        Q::prune_accessor(&self.0.index)
    }
}
