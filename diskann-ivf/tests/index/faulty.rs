/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! A store that fails on request, to check what the index guarantees when maintenance fails.

use std::{
    num::NonZeroUsize,
    sync::{Arc, Mutex},
};

use diskann::{error::IntoANNResult, ANNError, ANNResult};
use diskann_ivf::{
    clustering::{Centers, KMeans},
    store::{Members, Placement, Relocation, VectorStore},
    ListId,
};

/// A store call that can be made to fail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Call {
    Fit,
    Nearest,
    Relocate,
}

/// The call that fails next, shared with the test because the index lends out its store only
/// immutably.
#[derive(Debug, Default)]
pub(crate) struct Fault(Mutex<Option<Call>>);

impl Fault {
    /// Fail the next `call`, once.
    pub(crate) fn arm(&self, call: Call) {
        *self.0.lock().unwrap() = Some(call);
    }

    fn check(&self, call: Call) -> Result<(), Injected> {
        let mut armed = self.0.lock().unwrap();
        if *armed == Some(call) {
            *armed = None;
            return Err(Injected(call));
        }
        Ok(())
    }
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[error("injected failure of {0:?}")]
pub(crate) struct Injected(pub(crate) Call);

diskann::convert_error!(Injected);

/// `inner`, except that the call armed in `fault` fails once.
#[derive(Debug)]
pub(crate) struct Faulty<S> {
    inner: S,
    fault: Arc<Fault>,
}

impl<S> Faulty<S> {
    pub(crate) fn new(inner: S, fault: Arc<Fault>) -> Self {
        Self { inner, fault }
    }
}

impl<S: VectorStore> VectorStore for Faulty<S> {
    type Element = S::Element;
    type Error = ANNError;

    fn logical_dim(&self) -> NonZeroUsize {
        self.inner.logical_dim()
    }

    fn create_list(&mut self, list: ListId) -> ANNResult<()> {
        self.inner.create_list(list).into_ann_result()
    }

    fn retire_empty_list(&mut self, list: ListId) -> ANNResult<()> {
        self.inner.retire_empty_list(list).into_ann_result()
    }

    fn insert(&mut self, point: Placement, row: &[S::Element]) -> ANNResult<()> {
        self.inner.insert(point, row).into_ann_result()
    }

    fn relocate(&mut self, change: Relocation) -> ANNResult<()> {
        self.fault.check(Call::Relocate)?;
        self.inner.relocate(change).into_ann_result()
    }

    fn remove(&mut self, point: Placement) -> ANNResult<()> {
        self.inner.remove(point).into_ann_result()
    }

    fn fit_centers(&self, members: Members<'_>, kmeans: &KMeans) -> ANNResult<Centers> {
        self.fault.check(Call::Fit)?;
        self.inner.fit_centers(members, kmeans).into_ann_result()
    }

    fn nearest_centers(&self, members: Members<'_>, centers: &Centers) -> ANNResult<Vec<usize>> {
        self.fault.check(Call::Nearest)?;
        self.inner
            .nearest_centers(members, centers)
            .into_ann_result()
    }
}
