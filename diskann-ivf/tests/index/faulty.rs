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

use diskann::provider::HasId;
use diskann_ivf::{
    clustering::{Centers, KMeans},
    lists::{AssignList, Fit, ListError, Moves, Postings, RoutedBatch},
    ListId,
};

/// A call that can be made to fail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Call {
    Fit,
    AssignList,
    Reassign,
}

/// The call that fails next, and whether it reports broken bookkeeping rather than a storage
/// failure. Shared with the test because the index lends out its lists only immutably.
#[derive(Debug, Default)]
pub(crate) struct Fault(Mutex<Option<(Call, bool)>>);

impl Fault {
    /// Fail the next `call`, once, as a storage failure.
    pub(crate) fn arm(&self, call: Call) {
        *self.0.lock().unwrap() = Some((call, false));
    }

    /// Fail the next `call`, once, as broken bookkeeping.
    pub(crate) fn arm_inconsistent(&self, call: Call) {
        *self.0.lock().unwrap() = Some((call, true));
    }

    fn check<I: Default>(&self, call: Call) -> Result<(), ListError<I>> {
        let mut armed = self.0.lock().unwrap();
        match *armed {
            Some((next, inconsistent)) if next == call => {
                *armed = None;
                Err(if inconsistent {
                    ListError::Inconsistent(I::default())
                } else {
                    ListError::Storage(Injected(call).into())
                })
            }
            _ => Ok(()),
        }
    }
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[error("injected failure of {0:?}")]
pub(crate) struct Injected(pub(crate) Call);

diskann::convert_error!(Injected);

/// `inner`, except that the call armed in `fault` fails once, as a storage failure.
#[derive(Debug)]
pub(crate) struct Faulty<L> {
    inner: L,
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

    fn create_list(&mut self, list: ListId) -> Result<(), ListError<L::Id>> {
        self.inner.create_list(list)
    }

    fn retire_list(&mut self, list: ListId) -> Result<(), ListError<L::Id>> {
        self.inner.retire_list(list)
    }

    fn insert(
        &mut self,
        batch: &RoutedBatch<'_, L::Id, L::Element>,
    ) -> Result<(), ListError<L::Id>> {
        self.inner.insert(batch)
    }

    fn reassign(&mut self, moves: &Moves<L::Id>) -> Result<(), ListError<L::Id>> {
        self.fault.check(Call::Reassign)?;
        self.inner.reassign(moves)
    }

    fn delete(&mut self, ids: &[L::Id]) -> Result<Vec<ListId>, ListError<L::Id>> {
        self.inner.delete(ids)
    }
}

impl<L: Fit> Fit for Faulty<L> {
    fn fit(&self, list: ListId, kmeans: &KMeans) -> Result<Centers, ListError<L::Id>> {
        self.fault.check(Call::Fit)?;
        self.inner.fit(list, kmeans)
    }
}

impl<L: AssignList> AssignList for Faulty<L> {
    fn assign_list(
        &self,
        list: ListId,
        centers: &Centers,
    ) -> Result<Vec<Vec<L::Id>>, ListError<L::Id>> {
        self.fault.check(Call::AssignList)?;
        self.inner.assign_list(list, centers)
    }
}
