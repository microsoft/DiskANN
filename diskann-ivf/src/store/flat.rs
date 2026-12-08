/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

//! Rows in fixed-width slots keyed by point ID, independent of list membership.

use std::{
    collections::{HashMap, TryReserveError},
    ops::Range,
};

use diskann::ANNError;
use diskann_utils::views::rowmajor::{self, Matrix, MatrixMut};
use thiserror::Error;

use super::{format::RowFormat, Placement, Relocation, VectorStore};
use crate::{ListId, PointId};

/// Errors from [`FlatStore`]. A rejected call leaves the stored rows unchanged.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum FlatStoreError<E> {
    #[error("expected {expected} rows, one per placement, but found {actual}")]
    RowCount { expected: usize, actual: usize },
    #[error("expected {expected} columns but found {actual}")]
    Dimension { expected: usize, actual: usize },
    #[error("{0:?} is already stored")]
    AlreadyStored(PointId),
    #[error("unknown point {0:?}")]
    UnknownPoint(PointId),
    #[error("could not reserve space for stored rows")]
    Reserve(#[from] TryReserveError),
    /// The row format rejected a row.
    #[error(transparent)]
    Format(E),
    /// A point's slot lies outside the stored rows. This is a bug, not bad input.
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
/// its slot for a later insert; surviving rows never shift.
#[derive(Debug)]
pub struct FlatStore<F: RowFormat> {
    format: F,
    /// Slot `s` occupies units `s * w..(s + 1) * w`, where `w` is the format's slot width.
    rows: Vec<F::Unit>,
    slot_of: HashMap<PointId, usize>,
    /// Each slot is either in `slot_of` or listed here exactly once, so the slot count is
    /// `slot_of.len() + free_slots.len()` even when slots are zero units wide.
    free_slots: Vec<usize>,
}

impl<F: RowFormat> FlatStore<F> {
    pub fn new(format: F) -> Self {
        Self {
            format,
            rows: Vec::new(),
            slot_of: HashMap::new(),
            free_slots: Vec::new(),
        }
    }

    /// Encode `row` into `slot`, which is not yet published.
    fn write(
        &mut self,
        id: PointId,
        slot: usize,
        row: &[F::Element],
    ) -> Result<(), FlatStoreError<F::Error>> {
        let units = slot_units(slot, self.format.slot_width())
            .and_then(|units| self.rows.get_mut(units))
            .ok_or(FlatStoreError::Inconsistent(id))?;
        self.format
            .write_row(row, units)
            .map_err(FlatStoreError::Format)
    }
}

/// The units of `slot`, or `None` if the range overflows.
fn slot_units(slot: usize, width: usize) -> Option<Range<usize>> {
    let start = slot.checked_mul(width)?;
    Some(start..start.checked_add(width)?)
}

impl<F: RowFormat> VectorStore for FlatStore<F> {
    type Element = F::Element;
    type Error = FlatStoreError<F::Error>;

    fn logical_dim(&self) -> usize {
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
        let id = point.id();
        let dim = self.format.logical_dim();
        if row.len() != dim {
            return Err(FlatStoreError::Dimension {
                expected: dim,
                actual: row.len(),
            });
        }
        if self.slot_of.contains_key(&id) {
            return Err(FlatStoreError::AlreadyStored(id));
        }
        self.slot_of.try_reserve(1)?;

        // Reuse the most recently freed slot, or append one. Publish only after the write.
        let old_len = self.rows.len();
        let reused = self.free_slots.last().copied();
        let slot = match reused {
            Some(slot) => slot,
            None => {
                let width = self.format.slot_width();
                self.rows.try_reserve(width)?;
                self.rows.resize(old_len + width, F::Unit::default());
                self.slot_of.len()
            }
        };
        if let Err(error) = self.write(id, slot, row) {
            // Drop an appended slot. A failed write into a free slot stays unreachable.
            self.rows.truncate(old_len);
            return Err(error);
        }

        if reused.is_some() {
            self.free_slots.pop();
        }
        self.slot_of.insert(id, slot);
        Ok(())
    }

    fn relocate(&mut self, _change: Relocation) -> Result<(), Self::Error> {
        Ok(())
    }

    fn remove(&mut self, point: Placement) -> Result<(), Self::Error> {
        let id = point.id();
        self.free_slots.try_reserve(1)?;
        let slot = self
            .slot_of
            .remove(&id)
            .ok_or(FlatStoreError::UnknownPoint(id))?;
        self.free_slots.push(slot);
        Ok(())
    }

    fn read_for_fit(
        &self,
        points: &[Placement],
        mut out: rowmajor::Mut<'_, f32>,
    ) -> Result<(), Self::Error> {
        let dim = self.format.logical_dim();
        if out.ncols() != dim {
            return Err(FlatStoreError::Dimension {
                expected: dim,
                actual: out.ncols(),
            });
        }
        if out.nrows() != points.len() {
            return Err(FlatStoreError::RowCount {
                expected: points.len(),
                actual: out.nrows(),
            });
        }

        let width = self.format.slot_width();
        for (placement, coordinates) in points.iter().zip(out.rows_mut()) {
            let id = placement.id();
            let &slot = self
                .slot_of
                .get(&id)
                .ok_or(FlatStoreError::UnknownPoint(id))?;
            let units = slot_units(slot, width)
                .and_then(|units| self.rows.get(units))
                .ok_or(FlatStoreError::Inconsistent(id))?;
            self.format
                .read_for_fit(units, coordinates)
                .map_err(FlatStoreError::Format)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
