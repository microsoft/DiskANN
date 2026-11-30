/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::{borrow::BorrowMut, sync::Arc};

use crate::{
    ANNResult,
    graph::{self, AdjacencyList, adjacencylist::Empty, algorithms, workingset},
    id::has_id,
    utils::Bool,
};

#[cfg(any(test, feature = "testing"))]
use crate::ANNError;

use super::{AccessedInvalidId, Index, Options, accessors};

//--------//
// Insert //
//--------//

#[derive(Debug)]
pub(super) struct Insert<'a> {
    search: accessors::Search<'a>,
    prune: accessors::Prune<'a>,
}

impl<'a> Insert<'a> {
    pub(super) fn new(search: accessors::Search<'a>, prune: accessors::Prune<'a>) -> Self {
        Self { search, prune }
    }
}

has_id!(Insert<'_> = u32);

impl<'a> graph::algorithms::insert::Access for Insert<'a> {
    type SearchAccessor<'b>
        = accessors::Search<'a>
    where
        Self: 'b;

    type PruneAccessor<'b>
        = accessors::Prune<'a>
    where
        Self: 'b;

    fn search_accessor(&mut self) -> impl BorrowMut<accessors::Search<'a>> + Send {
        &mut self.search
    }
    fn prune_accessor(&mut self) -> impl BorrowMut<accessors::Prune<'a>> + Send {
        &mut self.prune
    }
}

//-------------//
// BatchInsert //
//-------------//

#[derive(Debug)]
pub(super) struct BatchInsert {
    index: Arc<Index>,
    overlay: workingset::map::Overlay<u32, workingset::map::Ref<[f32]>>,
    options: Options,
}

impl BatchInsert {
    pub(super) fn new(
        index: Arc<Index>,
        overlay: workingset::map::Overlay<u32, workingset::map::Ref<[f32]>>,
        options: Options,
    ) -> Self {
        Self {
            index,
            overlay,
            options,
        }
    }
}

has_id!(BatchInsert = u32);

impl algorithms::batch::insert::Standard for BatchInsert {
    type InsertAccessor<'a> = Insert<'a>;
    type PruneAccessor<'a> = accessors::Prune<'a>;

    fn insert_accessor(
        &mut self,
        id: u32,
    ) -> ANNResult<impl std::borrow::BorrowMut<Self::InsertAccessor<'_>> + Send> {
        let Some(vector) = self.overlay.get(&id) else {
            return Err(ANNError::message(format!(
                "id {id} is not part of the batch"
            )));
        };

        Ok(self
            .index
            .insert_accessor(vector, &self.options, Some(&self.overlay))?)
    }

    fn prune_accessor(
        &mut self,
    ) -> ANNResult<impl std::borrow::BorrowMut<Self::PruneAccessor<'_>> + Send> {
        Ok(self
            .index
            .prune_accessor(&self.options, Some(&self.overlay)))
    }
}

//-------------//
// Consolidate //
//-------------//

#[derive(Debug)]
pub(in crate::graph::test) struct Consolidate<'a> {
    parent: &'a Index,
    prune: accessors::Prune<'a>,
}

impl<'a> Consolidate<'a> {
    pub(super) fn new(parent: &'a Index, prune: accessors::Prune<'a>) -> Self {
        Self { parent, prune }
    }
}

has_id!(Consolidate<'_> = u32);

impl<'a> graph::algorithms::consolidate::Access for Consolidate<'a> {
    type PruneAccessor<'b>
        = accessors::Prune<'a>
    where
        Self: 'b;

    fn prune_accessor(&mut self) -> impl BorrowMut<Self::PruneAccessor<'_>> + Send {
        &mut self.prune
    }

    async fn neighbors(&mut self, id: u32, neighbors: Empty<'_, u32>) -> ANNResult<Bool> {
        match self.parent.get_neighbors(id, neighbors) {
            Ok(is_valid) => Ok(is_valid.into()),
            Err(AccessedInvalidId(_)) => Ok(false.into()),
        }
    }

    async fn partition_live(
        &mut self,
        ids: &mut AdjacencyList<u32>,
        deleted: Option<Empty<'_, u32>>,
    ) -> ANNResult<()> {
        self.parent.partition_live(ids, deleted);
        Ok(())
    }
}

//----------------//
// Inplace Delete //
//----------------//

#[derive(Debug)]
pub(super) struct InplaceDelete<'a> {
    prune: accessors::Prune<'a>,
}

impl<'a> InplaceDelete<'a> {
    pub(super) fn new(prune: accessors::Prune<'a>) -> Self {
        Self { prune }
    }
}

has_id!(InplaceDelete<'_> = u32);

impl<'a> graph::algorithms::inplace_delete::Access for InplaceDelete<'a> {
    type PruneAccessor<'x>
        = accessors::Prune<'a>
    where
        Self: 'x;

    fn prune_accessor(&mut self) -> impl BorrowMut<accessors::Prune<'a>> + Send {
        &mut self.prune
    }

    async fn keep_live(&mut self, ids: &mut AdjacencyList<u32>) -> ANNResult<()> {
        self.prune.provider().partition_live(ids, None);
        Ok(())
    }
}

#[derive(Debug)]
pub(super) struct TopKInplaceDelete<'a> {
    inplace: InplaceDelete<'a>,
    search: accessors::Search<'a>,
}

impl<'a> TopKInplaceDelete<'a> {
    pub(super) fn new(inplace: InplaceDelete<'a>, search: accessors::Search<'a>) -> Self {
        Self { inplace, search }
    }
}

has_id!(TopKInplaceDelete<'_> = u32);

impl<'a> graph::algorithms::inplace_delete::Access for TopKInplaceDelete<'a> {
    type PruneAccessor<'x>
        = accessors::Prune<'a>
    where
        Self: 'x;

    fn prune_accessor(&mut self) -> impl BorrowMut<accessors::Prune<'a>> + Send {
        self.inplace.prune_accessor()
    }

    async fn keep_live(&mut self, ids: &mut AdjacencyList<u32>) -> ANNResult<()> {
        self.inplace.keep_live(ids).await
    }
}

impl<'a> graph::algorithms::inplace_delete::TopKAccess for TopKInplaceDelete<'a> {
    type SearchAccessor<'x>
        = accessors::Search<'a>
    where
        Self: 'x;

    fn search_accessor(&mut self) -> impl BorrowMut<accessors::Search<'a>> + Send {
        &mut self.search
    }
}

//--------------------//
// BatchInplaceDelete //
//--------------------//

#[derive(Debug)]
pub(super) struct BatchInplaceDelete {
    index: Arc<Index>,
    kind: graph::algorithms::inplace_delete::InplaceDeleteMethod,
    options: Options,
}

impl BatchInplaceDelete {
    pub(super) fn new(
        index: Arc<Index>,
        kind: graph::algorithms::inplace_delete::InplaceDeleteMethod,
        options: Options,
    ) -> Self {
        Self {
            index,
            kind,
            options,
        }
    }
}

has_id!(BatchInplaceDelete = u32);

impl graph::algorithms::batch::inplace_delete::Standard for BatchInplaceDelete {
    type PruneAccessor<'a> = accessors::Prune<'a>;

    async fn discover(
        &mut self,
        id: u32,
        workspace: &mut graph::algorithms::batch::inplace_delete::Workspace<u32>,
        edges: &mut graph::algorithms::batch::inplace_delete::Edges<u32>,
        config: &graph::Config,
    ) -> ANNResult<()> {
        use graph::algorithms::inplace_delete::InplaceDeleteMethod as IDM;

        let mut access = InplaceDelete::new(self.index.prune_accessor(&self.options, None));
        match &self.kind {
            IDM::OneHop(one_hop) => {
                workspace
                    .find_one_hop(edges, &mut access, one_hop, id)
                    .await?;
            }
            IDM::TwoHopAndOneHop(two_hop) => {
                workspace
                    .find_two_hop_and_one_hop(edges, &mut access, two_hop, id)
                    .await?;
            }
            IDM::VisitedAndTopK(topk) => {
                // Attempt to retrieve the data to create a search accessor.
                //
                // Contractually, these ids should be protected so we expect retrieval to
                // succeed.
                let Some(data) = self.index.get(id, |v| -> Box<[_]> { v.into() })? else {
                    return Err(ANNError::message(
                        "expected batch inplace delete IDs to be protected",
                    ));
                };
                let search = self.index.search_accessor(&data)?;
                let mut access = TopKInplaceDelete::new(access, search);
                workspace
                    .find_visited_and_top_k(edges, &mut access, topk, id, config)
                    .await?;
            }
        }
        Ok(())
    }

    fn prune_accessor(&mut self) -> ANNResult<impl BorrowMut<Self::PruneAccessor<'_>> + Send> {
        Ok(self.index.prune_accessor(&self.options, None))
    }
}
