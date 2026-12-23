/*
 * Copyright (c) Microsoft Corporation.
 * Licensed under the MIT license.
 */

use std::collections::{BTreeMap, HashSet};

use diskann::{ANNError, Id};
use diskann_utils::views::rowmajor::{self, Matrix};
use thiserror::Error;

use crate::ListId;

/// Errors from [`RoutedBatch::try_new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum RoutedBatchError<I> {
    #[error("expected one destination per point: {ids} IDs, {destinations} destinations")]
    DestinationCountMismatch { ids: usize, destinations: usize },
    #[error("expected one row per point: {ids} IDs, {rows} rows")]
    RowCountMismatch { ids: usize, rows: usize },
    #[error(transparent)]
    RepeatedPoint(#[from] RepeatedPoint<I>),
}

impl<I: Id> From<RoutedBatchError<I>> for ANNError {
    #[track_caller]
    fn from(error: RoutedBatchError<I>) -> Self {
        Self::new(error)
    }
}

/// A batch names a point more than once.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("point {0} appears more than once in the batch")]
pub struct RepeatedPoint<I>(pub I);

impl<I: Id> From<RepeatedPoint<I>> for ANNError {
    #[track_caller]
    fn from(error: RepeatedPoint<I>) -> Self {
        Self::new(error)
    }
}

/// A borrowed insert batch: distinct point IDs, each with one row and one destination.
///
/// Construction checks everything that depends only on the batch, and counts the points bound
/// for each list. The posting lists check the rest against their own state: the row width,
/// IDs that are already live, and destinations that are not.
#[derive(Debug)]
pub struct RoutedBatch<'a, I, E> {
    ids: &'a [I],
    rows: rowmajor::Ref<'a, E>,
    destinations: &'a [ListId],
    /// The number of points bound for each destination list.
    arrivals_by_list: BTreeMap<ListId, usize>,
}

impl<'a, I: Id, E> RoutedBatch<'a, I, E> {
    /// Construct a new [`RoutedBatch`] in which point `ids[i]` has row `i` of `rows` and
    /// destination `destinations[i]`.
    ///
    /// # Errors
    ///
    /// Returns [`RoutedBatchError::DestinationCountMismatch`] or
    /// [`RoutedBatchError::RowCountMismatch`] if `destinations` or `rows` do not match `ids` in
    /// length, and [`RoutedBatchError::RepeatedPoint`] if an ID repeats.
    pub fn try_new(
        ids: &'a [I],
        rows: rowmajor::Ref<'a, E>,
        destinations: &'a [ListId],
    ) -> Result<Self, RoutedBatchError<I>> {
        if destinations.len() != ids.len() {
            return Err(RoutedBatchError::DestinationCountMismatch {
                ids: ids.len(),
                destinations: destinations.len(),
            });
        }
        if rows.nrows() != ids.len() {
            return Err(RoutedBatchError::RowCountMismatch {
                ids: ids.len(),
                rows: rows.nrows(),
            });
        }
        let arrivals_by_list = count_arrivals(std::iter::zip(
            ids.iter().copied(),
            destinations.iter().copied(),
        ))?;
        Ok(Self {
            ids,
            rows,
            destinations,
            arrivals_by_list,
        })
    }

    /// Return the rows, in the order of [`Self::routes`].
    pub fn rows(&self) -> rowmajor::Ref<'a, E> {
        self.rows
    }

    /// Return each point and its destination, in row order.
    pub fn routes(&self) -> impl ExactSizeIterator<Item = (I, ListId)> + '_ {
        self.ids
            .iter()
            .copied()
            .zip(self.destinations.iter().copied())
    }

    /// Return each destination and the number of points bound for it, in [`ListId`] order.
    pub fn arrivals_by_list(&self) -> impl ExactSizeIterator<Item = (ListId, usize)> + '_ {
        self.arrivals_by_list
            .iter()
            .map(|(&list, &count)| (list, count))
    }
}

/// The points that move to one destination.
#[derive(Debug)]
pub struct MovesTo<I> {
    /// The destination list.
    pub to: ListId,
    /// The points to move.
    pub points: Vec<I>,
}

/// A reassignment batch: groups of points, distinct across the whole batch, and their
/// destinations.
#[derive(Debug)]
pub struct Moves<I> {
    groups: Vec<MovesTo<I>>,
    /// The number of points bound for each destination list.
    arrivals_by_list: BTreeMap<ListId, usize>,
}

impl<I: Id> Moves<I> {
    /// Construct a new [`Moves`] from `groups`.
    ///
    /// # Errors
    ///
    /// Returns [`RepeatedPoint`] if a point appears more than once across the groups.
    pub fn try_new(groups: Vec<MovesTo<I>>) -> Result<Self, RepeatedPoint<I>> {
        let arrivals_by_list = count_arrivals(routes(&groups))?;
        Ok(Self {
            groups,
            arrivals_by_list,
        })
    }

    /// Return each point and its destination, in no particular order.
    pub fn routes(&self) -> impl Iterator<Item = (I, ListId)> + '_ {
        routes(&self.groups)
    }

    /// Return each destination and the number of points bound for it, in [`ListId`] order. An
    /// empty group adds no destination.
    pub fn arrivals_by_list(&self) -> impl ExactSizeIterator<Item = (ListId, usize)> + '_ {
        self.arrivals_by_list
            .iter()
            .map(|(&list, &count)| (list, count))
    }
}

/// Return each point in `groups` and its destination.
fn routes<I: Copy>(groups: &[MovesTo<I>]) -> impl Iterator<Item = (I, ListId)> + '_ {
    groups
        .iter()
        .flat_map(|group| group.points.iter().map(move |&id| (id, group.to)))
}

/// Check that no point repeats, and count the points bound for each list.
fn count_arrivals<I: Id>(
    routes: impl Iterator<Item = (I, ListId)>,
) -> Result<BTreeMap<ListId, usize>, RepeatedPoint<I>> {
    let mut seen = HashSet::with_capacity(routes.size_hint().0);
    let mut arrivals_by_list = BTreeMap::new();
    for (id, to) in routes {
        if !seen.insert(id) {
            return Err(RepeatedPoint(id));
        }
        *arrivals_by_list.entry(to).or_default() += 1;
    }
    Ok(arrivals_by_list)
}

#[cfg(test)]
mod tests {
    use std::assert_matches;

    use super::*;

    #[test]
    fn insert_shape_checks_destinations_then_rows() {
        let ids = [1u32];
        let rows = rowmajor::Ref::column_vector(&[1.0, 2.0]);
        assert_matches!(
            RoutedBatch::try_new(&ids, rows, &[]),
            Err(RoutedBatchError::DestinationCountMismatch {
                ids: 1,
                destinations: 0
            })
        );
        assert_matches!(
            RoutedBatch::try_new(&ids, rows, &[ListId::new(0)]),
            Err(RoutedBatchError::RowCountMismatch { ids: 1, rows: 2 })
        );
    }

    #[test]
    fn an_insert_has_distinct_ids_and_counts_its_arrivals() {
        let [low, high] = [2, 7].map(ListId::new);
        let rows = rowmajor::Ref::column_vector(&[1.0, 2.0, 3.0]);
        let destinations = [high, low, high];
        let ids = [4u32, 9, 6];
        let batch = RoutedBatch::try_new(&ids, rows, &destinations).unwrap();
        assert_eq!(
            batch.arrivals_by_list().collect::<Vec<_>>(),
            [(low, 1), (high, 2)]
        );

        let ids = [4u32, 9, 4];
        assert_matches!(
            RoutedBatch::try_new(&ids, rows, &destinations),
            Err(RoutedBatchError::RepeatedPoint(RepeatedPoint(id))) if id == ids[0]
        );
    }

    #[test]
    fn moves_have_distinct_points_and_count_their_arrivals() {
        let [low, high, gone] = [2, 7, 9].map(ListId::new);
        let group = |to, ids: &[u32]| MovesTo {
            to,
            points: ids.to_vec(),
        };
        let moves = Moves::try_new(vec![
            group(high, &[4]),
            group(gone, &[]),
            group(low, &[9]),
            group(high, &[6]),
        ])
        .unwrap();
        assert_eq!(
            moves.arrivals_by_list().collect::<Vec<_>>(),
            [(low, 1), (high, 2)]
        );
        let mut routes: Vec<_> = moves.routes().collect();
        routes.sort_unstable();
        assert_eq!(routes, [(4u32, high), (6, high), (9, low)]);

        assert_matches!(
            Moves::try_new(vec![group(high, &[4]), group(low, &[9, 4])]),
            Err(RepeatedPoint(4))
        );
    }
}
