/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Posting lists that fail on request, to check what the index guarantees when maintenance
//! fails.

use std::{
    num::NonZeroUsize,
    sync::{Arc, Mutex},
};

use diskann::{ANNResult, HasId};

use crate::{
    clustering::{Centers, KMeans},
    lists::{AssignList, Fit, Moves, Postings, RoutedBatch},
    ListId,
};

/// A call that can be made to fail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Call {
    Fit,
    AssignList,
    Reassign,
}

/// The calls that fail next. Shared with the test because the index lends out its lists only
/// immutably.
#[derive(Debug, Default)]
pub(crate) struct Fault(Mutex<Vec<Call>>);

impl Fault {
    /// Fail the next `call`, once.
    pub(crate) fn arm(&self, call: Call) {
        self.0.lock().unwrap().push(call);
    }

    fn check(&self, call: Call) -> Result<(), Injected> {
        let mut armed = self.0.lock().unwrap();
        match armed.iter().position(|&next| next == call) {
            Some(next) => Err(Injected(armed.remove(next))),
            None => Ok(()),
        }
    }
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[error("injected failure of {0:?}")]
pub(crate) struct Injected(pub(crate) Call);

diskann::convert_error!(Injected);

/// `inner`, except that each call armed in `fault` fails once.
#[derive(Debug)]
pub(crate) struct Faulty<L> {
    /// The lists that handle every call that doesn't fail.
    inner: L,
    /// The calls that fail next.
    fault: Arc<Fault>,
}

impl<L> Faulty<L> {
    pub(crate) fn new(inner: L, fault: Arc<Fault>) -> Self {
        Self { inner, fault }
    }
}

impl<L: Postings> HasId for Faulty<L> {
    type Id = L::Id;
}

impl<L: Postings> Postings for Faulty<L> {
    type Element = L::Element;

    fn dim(&self) -> NonZeroUsize {
        self.inner.dim()
    }

    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    fn members(&self, list: ListId) -> Option<&[L::Id]> {
        self.inner.members(list)
    }

    fn list_of(&self, id: L::Id) -> Option<ListId> {
        self.inner.list_of(id)
    }

    fn create_list(&mut self, list: ListId) -> ANNResult<()> {
        self.inner.create_list(list)
    }

    fn retire_list(&mut self, list: ListId) -> ANNResult<()> {
        self.inner.retire_list(list)
    }

    fn insert(&mut self, batch: &RoutedBatch<'_, L::Id, L::Element>) -> ANNResult<()> {
        self.inner.insert(batch)
    }

    fn reassign(&mut self, moves: &Moves<L::Id>) -> ANNResult<()> {
        self.fault.check(Call::Reassign)?;
        self.inner.reassign(moves)
    }

    fn delete(&mut self, ids: &[L::Id]) -> ANNResult<Vec<ListId>> {
        self.inner.delete(ids)
    }
}

impl<L: Fit> Fit for Faulty<L> {
    fn fit(&self, list: ListId, kmeans: &KMeans) -> ANNResult<Centers> {
        self.fault.check(Call::Fit)?;
        self.inner.fit(list, kmeans)
    }
}

impl<L: AssignList> AssignList for Faulty<L> {
    fn assign_list(&self, list: ListId, centers: &Centers) -> ANNResult<Vec<Vec<L::Id>>> {
        self.fault.check(Call::AssignList)?;
        self.inner.assign_list(list, centers)
    }
}
