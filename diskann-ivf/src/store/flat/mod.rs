/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Rows in fixed-width slots keyed by point ID, independent of list membership.

mod slots;

use std::{collections::TryReserveError, num::NonZeroUsize};

use diskann::ANNError;
use diskann_utils::views::rowmajor::{self, LayoutError, Matrix, MatrixMut};
use thiserror::Error;

use super::{format::RowFormat, Members, Placement, Relocation, VectorStore};
use crate::{
    clustering::{Centers, KMeans, KMeansError},
    ListId, PointId,
};
use slots::Slots;

/// Errors from [`FlatStore`]. A rejected call leaves the stored rows unchanged.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum FlatStoreError<E> {
    #[error("expected {expected} columns but found {actual}")]
    Dimension { expected: usize, actual: usize },
    #[error("{0:?} is already stored")]
    AlreadyStored(PointId),
    #[error("unknown point {0:?}")]
    UnknownPoint(PointId),
    #[error("could not reserve space for stored rows")]
    Reserve(#[from] TryReserveError),
    #[error("the rows of a list are too large to gather")]
    TooLarge(#[from] LayoutError),
    #[error("could not fit centers to a list")]
    Fit(#[from] KMeansError),
    /// The row format rejected a row.
    #[error(transparent)]
    Format(E),
    /// Slot bookkeeping is broken for this point. This is a bug, not bad input.
    #[error("store bookkeeping is inconsistent for {0:?}")]
    Inconsistent(PointId),
}

impl<E> From<FlatStoreError<E>> for ANNError
where
    E: std::error::Error + Send + Sync + 'static,
{
    #[track_caller]
    fn from(error: FlatStoreError<E>) -> Self {
        Self::new(error)
    }
}

/// Stores each point's row, encoded by `F`, in one fixed-width slot.
///
/// Slots are keyed by point ID, so list changes and moves need no work. Removing a point frees
/// its slot for a later insert; surviving rows never shift. Fitting decodes a list's rows into
/// one matrix; finding nearest centers decodes one row at a time.
#[derive(Debug)]
pub struct FlatStore<F: RowFormat> {
    format: F,
    slots: Slots<F::Unit>,
    /// One encoded row. Encoding finishes here before any slot changes, so a row the format
    /// rejects needs no rollback.
    scratch: Vec<F::Unit>,
}

impl<F: RowFormat> FlatStore<F> {
    pub fn new(format: F) -> Self {
        let width = format.slot_width();
        Self {
            format,
            slots: Slots::new(width),
            scratch: vec![F::Unit::default(); width],
        }
    }

    /// Decode the stored row of `id` into `out`.
    fn decode(&self, id: PointId, out: &mut [f32]) -> Result<(), FlatStoreError<F::Error>> {
        let units = self.slots.get::<F::Error>(id)?;
        self.format
            .decode(units, out)
            .map_err(FlatStoreError::Format)
    }
}

impl<F: RowFormat> VectorStore for FlatStore<F> {
    type Element = F::Element;
    type Error = FlatStoreError<F::Error>;

    fn logical_dim(&self) -> NonZeroUsize {
        self.format.logical_dim()
    }

    // Rows are keyed by point, so list lifecycle and moves need no storage work.

    fn create_list(&mut self, _list: ListId) -> Result<(), Self::Error> {
        Ok(())
    }

    fn retire_empty_list(&mut self, _list: ListId) -> Result<(), Self::Error> {
        Ok(())
    }

    fn insert(&mut self, point: Placement, row: &[F::Element]) -> Result<(), Self::Error> {
        let dim = self.format.logical_dim().get();

        if row.len() != dim {
            return Err(FlatStoreError::Dimension {
                expected: dim,
                actual: row.len(),
            });
        }

        self.format
            .write_row(row, &mut self.scratch)
            .map_err(FlatStoreError::Format)?;

        self.slots.insert(point.id(), &self.scratch)
    }

    fn relocate(&mut self, _change: Relocation) -> Result<(), Self::Error> {
        Ok(())
    }

    fn remove(&mut self, point: Placement) -> Result<(), Self::Error> {
        self.slots.remove(point.id())
    }

    fn fit_centers(&self, members: Members<'_>, kmeans: &KMeans) -> Result<Centers, Self::Error> {
        let ids = members.ids();
        let dim = self.format.logical_dim().get();
        let mut rows = rowmajor::Owned::try_from_element(ids.len(), dim, 0.0)?;
        for (&id, row) in ids.iter().zip(rows.rows_mut()) {
            self.decode(id, row)?;
        }

        Ok(kmeans.fit(rows.as_view())?)
    }

    fn nearest_centers(
        &self,
        members: Members<'_>,
        centers: &Centers,
    ) -> Result<Vec<usize>, Self::Error> {
        let dim = self.format.logical_dim().get();
        if centers.dim() != dim {
            return Err(FlatStoreError::Dimension {
                expected: dim,
                actual: centers.dim(),
            });
        }

        let mut row = vec![0.0; dim];
        members
            .ids()
            .iter()
            .map(|&id| {
                self.decode(id, &mut row)?;
                Ok(centers.nearest(&row))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use half::f16;

    use super::*;
    use crate::store::{format::sealed::Sealed, LengthMismatch, Plain};

    type PlainError = FlatStoreError<LengthMismatch>;

    const LIST: ListId = ListId::new(0);
    /// Every test row has two coordinates.
    const DIM: NonZeroUsize = NonZeroUsize::new(2).unwrap();

    fn point(id: u32) -> Placement {
        Placement::new(PointId::new(id), LIST)
    }

    /// The decoded rows of `ids`, concatenated. Fitting one center per row with no iterations
    /// returns the rows themselves.
    fn read<F: RowFormat>(
        store: &FlatStore<F>,
        ids: &[u32],
    ) -> Result<Vec<f32>, FlatStoreError<F::Error>> {
        let ids: Vec<PointId> = ids.iter().copied().map(PointId::new).collect();
        let Some(k) = NonZeroUsize::new(ids.len()) else {
            return Ok(Vec::new());
        };
        let centers = store.fit_centers(Members::new(LIST, &ids), &KMeans::new(k, 0))?;
        Ok(centers.rows().flatten().copied().collect())
    }

    /// A distinct two-coordinate row for each ID.
    fn row(id: u32) -> [f32; 2] {
        [id as f32, id as f32 + 0.5]
    }

    #[test]
    fn live_rows_survive_removals_and_reinserts() -> Result<(), PlainError> {
        let mut store = FlatStore::new(Plain::<f32>::new(DIM));
        for id in [1, 2, 3] {
            store.insert(point(id), &row(id))?;
        }

        store.remove(point(2))?;
        assert!(matches!(
            read(&store, &[2]),
            Err(FlatStoreError::UnknownPoint(_))
        ));
        assert_eq!(read(&store, &[3, 1])?, [row(3), row(1)].concat());

        // Point 4 reuses the freed slot and 5 appends; then 6 reuses the slot freed by 5.
        for id in [4, 5] {
            store.insert(point(id), &row(id))?;
        }
        store.remove(point(1))?;
        store.remove(point(5))?;
        store.insert(point(6), &row(6))?;
        assert_eq!(read(&store, &[4, 6, 3])?, [row(4), row(6), row(3)].concat());
        Ok(())
    }

    #[test]
    fn f16_rows_widen_when_decoded() -> Result<(), PlainError> {
        let mut store = FlatStore::new(Plain::<f16>::new(DIM));
        store.insert(point(7), &[0.5, -1.25].map(f16::from_f32))?;
        store.insert(point(8), &[3.0, 0.0].map(f16::from_f32))?;
        assert_eq!(read(&store, &[8, 7])?, [3.0, 0.0, 0.5, -1.25]);
        Ok(())
    }

    /// Writes `f32` rows, then rejects any row containing NaN, leaving a partial encoding behind.
    #[derive(Debug)]
    struct RejectNan;

    #[derive(Debug, PartialEq, thiserror::Error)]
    #[error("row contains NaN")]
    struct NanRow;

    impl Sealed for RejectNan {}

    impl RowFormat for RejectNan {
        type Element = f32;
        type Unit = f32;
        type Error = NanRow;

        fn logical_dim(&self) -> NonZeroUsize {
            DIM
        }

        fn slot_width(&self) -> usize {
            DIM.get()
        }

        fn write_row(&self, row: &[f32], slot: &mut [f32]) -> Result<(), NanRow> {
            slot.copy_from_slice(row);
            if row.iter().any(|x| x.is_nan()) {
                Err(NanRow)
            } else {
                Ok(())
            }
        }

        fn decode(&self, slot: &[f32], out: &mut [f32]) -> Result<(), NanRow> {
            out.copy_from_slice(slot);
            Ok(())
        }
    }

    #[test]
    fn rejected_encodings_change_nothing() -> Result<(), FlatStoreError<NanRow>> {
        use FlatStoreError::Format;

        let mut store = FlatStore::new(RejectNan);
        store.insert(point(1), &[1.0; 2])?;
        store.insert(point(2), &[2.0; 2])?;
        store.remove(point(1))?;

        // A rejected row that would reuse the free slot.
        let before = store.slots.clone();
        assert!(matches!(
            store.insert(point(3), &[f32::NAN, 3.0]),
            Err(Format(NanRow))
        ));
        assert_eq!(store.slots, before);

        // A retry succeeds. A rejected row that would append a slot also changes nothing.
        store.insert(point(3), &[3.0; 2])?;
        let before = store.slots.clone();
        assert!(matches!(
            store.insert(point(4), &[f32::NAN, 4.0]),
            Err(Format(NanRow))
        ));
        assert_eq!(store.slots, before);

        assert_eq!(read(&store, &[3, 2])?, [3.0, 3.0, 2.0, 2.0]);
        Ok(())
    }

    #[test]
    fn invalid_calls_change_nothing() -> Result<(), FlatStoreError<LengthMismatch>> {
        use FlatStoreError::*;

        let mut store = FlatStore::new(Plain::<f32>::new(DIM));
        store.insert(point(1), &[1.0; 2])?;
        store.insert(point(2), &[2.0; 2])?;
        let before = store.slots.clone();

        assert!(matches!(
            store.insert(point(3), &[0.0; 3]),
            Err(Dimension {
                expected: 2,
                actual: 3
            })
        ));
        assert!(
            matches!(store.insert(point(1), &[0.0; 2]), Err(AlreadyStored(p)) if p == point(1).id())
        );
        assert!(matches!(store.remove(point(9)), Err(UnknownPoint(p)) if p == point(9).id()));

        let ids = [point(1).id(), point(2).id()];
        let wide = Centers::new(rowmajor::Owned::from_element(1, 3, 0.0)).unwrap();
        assert!(matches!(
            store.nearest_centers(Members::new(LIST, &ids), &wide),
            Err(Dimension {
                expected: 2,
                actual: 3
            })
        ));
        let three = KMeans::new(NonZeroUsize::new(3).unwrap(), 1);
        assert!(matches!(
            store.fit_centers(Members::new(LIST, &ids), &three),
            Err(Fit(KMeansError::TooFewRows { rows: 2, k: 3 }))
        ));
        assert!(matches!(read(&store, &[1, 9]), Err(UnknownPoint(p)) if p == point(9).id()));

        assert_eq!(store.slots, before);
        Ok(())
    }
}
