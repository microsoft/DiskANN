/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use diskann_utils::views::rowmajor::{self, Matrix};

use super::ListError;
use crate::{ListId, PointId};

/// A borrowed insert batch with one point ID and destination per row.
/// Only the counts are checked here; row width and membership belong to the posting lists.
#[derive(Debug)]
pub struct RoutedInsert<'a, E> {
    ids: &'a [PointId],
    rows: rowmajor::Ref<'a, E>,
    destinations: &'a [ListId],
}

impl<'a, E> RoutedInsert<'a, E> {
    /// # Errors
    /// The number of rows or destinations differs from the number of point IDs.
    pub fn try_new(
        ids: &'a [PointId],
        rows: rowmajor::Ref<'a, E>,
        destinations: &'a [ListId],
    ) -> Result<Self, ListError> {
        if destinations.len() != ids.len() {
            return Err(ListError::DestinationCountMismatch {
                ids: ids.len(),
                destinations: destinations.len(),
            });
        }
        if rows.nrows() != ids.len() {
            return Err(ListError::RowCountMismatch {
                ids: ids.len(),
                rows: rows.nrows(),
            });
        }
        Ok(Self {
            ids,
            rows,
            destinations,
        })
    }

    pub fn rows(&self) -> rowmajor::Ref<'a, E> {
        self.rows
    }

    /// Each point and its destination, in row order.
    pub fn routes(&self) -> impl ExactSizeIterator<Item = (PointId, ListId)> + '_ {
        self.ids
            .iter()
            .copied()
            .zip(self.destinations.iter().copied())
    }
}

/// Members assigned to one destination, in the order they should move.
#[derive(Debug)]
pub struct MovesTo {
    pub to: ListId,
    pub points: Vec<PointId>,
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    #[test]
    fn insert_shape_checks_destinations_then_rows() {
        let ids = [PointId::new(1)];
        let rows = rowmajor::Ref::column_vector(&[1.0, 2.0]);
        assert_matches!(
            RoutedInsert::try_new(&ids, rows, &[]),
            Err(ListError::DestinationCountMismatch {
                ids: 1,
                destinations: 0
            })
        );
        assert_matches!(
            RoutedInsert::try_new(&ids, rows, &[ListId::new(0)]),
            Err(ListError::RowCountMismatch { ids: 1, rows: 2 })
        );
    }
}
